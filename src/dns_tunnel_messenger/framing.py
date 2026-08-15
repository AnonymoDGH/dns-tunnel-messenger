"""Message framing: chunking, sequence numbers, and ACK frames.

A tunnel message is split into frames, each of which rides inside one DNS
query name. The frame layout is deliberately simple so it survives any
codec:

    +--------+--------+--------+--------+--------+--------+--------+
    | flags  | msg_id (2)      | seq (2)         | total (2)       |
    +--------+--------+--------+--------+--------+--------+--------+
    | payload ...
    +--------+

flags bits:
    0x01  FIN   last frame of the message (total is authoritative)
    0x02  ACK   acknowledgment frame; payload is a list of 2-byte seqs
    0x04  SOLO  single-frame message (seq == 0, total == 1)

An ACK frame carries the message id in its header and the acknowledged
sequence numbers in its payload, so one ACK can retire several chunks.
Frames are built with build_frame() and parsed with parse_frame(); the
MessageChunker walks a payload and emits frame payloads of the right size
for a given zone and codec.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence

from .codec import (
    DEFAULT_CODEC, CodecError, MAX_LABEL, MAX_NAME, clean_zone, get_codec,
)

__all__ = [
    "FRAME_HEADER", "FLAG_FIN", "FLAG_ACK", "FLAG_SOLO",
    "MAX_MSG_ID", "MAX_SEQ", "MAX_TOTAL",
    "FrameError", "Frame",
    "build_frame", "parse_frame",
    "build_ack_frame", "parse_ack_seqs",
    "new_message_id",
    "chunk_payload_size", "chunk_count", "MessageChunker",
    "pack_frames", "unpack_frames",
]

#: Frame header width in bytes: flags + msg_id + seq + total.
FRAME_HEADER = 7

FLAG_FIN = 0x01
FLAG_ACK = 0x02
FLAG_SOLO = 0x04

MAX_MSG_ID = 0xFFFF
MAX_SEQ = 0xFFFF
MAX_TOTAL = 0xFFFF


class FrameError(ValueError):
    """Raised when a frame cannot be built or parsed."""


@dataclass(frozen=True)
class Frame:
    """A parsed tunnel frame."""

    flags: int
    msg_id: int
    seq: int
    total: int
    payload: bytes

    @property
    def fin(self) -> bool:
        """True if this is the last frame of its message."""
        return bool(self.flags & FLAG_FIN)

    @property
    def ack(self) -> bool:
        """True if this is an acknowledgment frame."""
        return bool(self.flags & FLAG_ACK)

    @property
    def solo(self) -> bool:
        """True if the whole message fits in this single frame."""
        return bool(self.flags & FLAG_SOLO)


def _check_range(value: int, limit: int, field: str) -> None:
    if not 0 <= value <= limit:
        raise FrameError(f"{field} must be in 0..{limit}, got {value}")


def build_frame(msg_id: int, seq: int, total: int, payload: bytes,
                fin: bool = False, ack: bool = False,
                solo: bool = False) -> bytes:
    """Serialize one frame: 7-byte header followed by the payload.

    Consistency rules enforced here:
    - solo implies fin, seq == 0 and total == 1;
    - fin requires seq == total - 1;
    - ack frames must not also be solo;
    - total must be >= 1.
    """
    _check_range(msg_id, MAX_MSG_ID, "msg_id")
    _check_range(seq, MAX_SEQ, "seq")
    _check_range(total, MAX_TOTAL, "total")
    if total < 1:
        raise FrameError("total must be >= 1")
    flags = 0
    if fin:
        flags |= FLAG_FIN
    if ack:
        flags |= FLAG_ACK
    if solo:
        flags |= FLAG_SOLO
    if solo and ack:
        raise FrameError("a frame cannot be both solo and ack")
    if solo:
        if seq != 0 or total != 1:
            raise FrameError("solo frames need seq=0 and total=1")
        flags |= FLAG_FIN
    if flags & FLAG_FIN and seq != total - 1:
        raise FrameError(f"fin frame must carry seq total-1 ({total - 1}), got {seq}")
    header = bytes([flags]) + msg_id.to_bytes(2, "big") \
        + seq.to_bytes(2, "big") + total.to_bytes(2, "big")
    return header + bytes(payload)


def parse_frame(data: bytes) -> Frame:
    """Parse bytes produced by build_frame(). Raises FrameError on junk."""
    data = bytes(data)
    if len(data) < FRAME_HEADER:
        raise FrameError(f"frame too short: {len(data)} < {FRAME_HEADER}")
    flags = data[0]
    msg_id = int.from_bytes(data[1:3], "big")
    seq = int.from_bytes(data[3:5], "big")
    total = int.from_bytes(data[5:7], "big")
    payload = data[FRAME_HEADER:]
    if total < 1:
        raise FrameError("frame total must be >= 1")
    if flags & FLAG_SOLO and (seq != 0 or total != 1):
        raise FrameError("solo frame with bad seq/total")
    if flags & FLAG_FIN and seq != total - 1:
        raise FrameError("fin flag on non-final seq")
    return Frame(flags=flags, msg_id=msg_id, seq=seq, total=total, payload=payload)


def build_ack_frame(msg_id: int, seqs: Sequence[int]) -> bytes:
    """Build an ACK frame acknowledging the given sequence numbers.

    Duplicate seqs are collapsed while preserving first-seen order. An
    empty seq list is a protocol error: send nothing instead.
    """
    _check_range(msg_id, MAX_MSG_ID, "msg_id")
    seen = []
    for seq in seqs:
        _check_range(seq, MAX_SEQ, "ack seq")
        if seq not in seen:
            seen.append(seq)
    if not seen:
        raise FrameError("ack frame needs at least one seq")
    payload = b"".join(seq.to_bytes(2, "big") for seq in seen)
    return build_frame(msg_id, seq=0, total=1, payload=payload, ack=True)


def parse_ack_seqs(frame: Frame) -> List[int]:
    """Extract the acknowledged sequence numbers from an ACK frame."""
    if not frame.ack:
        raise FrameError("not an ack frame")
    if len(frame.payload) % 2:
        raise FrameError("ack payload must be a multiple of 2 bytes")
    return [
        int.from_bytes(frame.payload[i:i + 2], "big")
        for i in range(0, len(frame.payload), 2)
    ]


_id_counter = itertools.count(1)


def new_message_id(rng: Optional[object] = None) -> int:
    """Allocate a fresh 16-bit message id.

    With no argument ids count up from 1 within the process (wrapping at
    0xFFFF). Pass a random.Random to draw ids uniformly instead, which
    hides message ordering from observers.
    """
    if rng is not None:
        return int(rng.randint(1, MAX_MSG_ID))  # type: ignore[attr-defined]
    return next(_id_counter) % (MAX_MSG_ID + 1) or 1


def chunk_payload_size(zone: str, codec: str = DEFAULT_CODEC,
                       overhead: int = 0) -> int:
    """Payload bytes per frame for the given zone and codec.

    The per-frame budget is the single-name capacity of the zone minus the
    frame header and any extra overhead (e.g. a crypto envelope). Raises
    FrameError when the zone is too small to carry even one frame.
    """
    from .codec import capacity_for_name

    codec_obj = get_codec(codec)
    capacity = capacity_for_name(zone, codec_obj)
    size = capacity - FRAME_HEADER - max(0, overhead)
    if size < 1:
        raise FrameError(
            f"zone {zone!r} too small: capacity {capacity}B cannot hold a "
            f"{FRAME_HEADER}-byte frame header plus {overhead}B overhead"
        )
    return size


def chunk_count(payload_len: int, chunk_size: int) -> int:
    """How many chunks a payload of payload_len bytes needs."""
    if chunk_size < 1:
        raise FrameError("chunk_size must be >= 1")
    if payload_len < 0:
        raise FrameError("payload length must not be negative")
    if payload_len == 0:
        return 1
    return -(-payload_len // chunk_size)


class MessageChunker:
    """Splits one message into frame payloads ready for encoding.

    The chunker fixes the message id and total chunk count up front, so
    every frame it emits is self-describing: a receiver that sees any
    single frame learns how many more to expect.
    """

    def __init__(self, payload: bytes, zone: str, codec: str = DEFAULT_CODEC,
                 msg_id: Optional[int] = None, overhead: int = 0,
                 rng: Optional[object] = None):
        self.payload = bytes(payload)
        self.zone = clean_zone(zone)
        self.codec = get_codec(codec)
        self.chunk_size = chunk_payload_size(self.zone, self.codec, overhead)
        self.total = chunk_count(len(self.payload), self.chunk_size)
        self.msg_id = new_message_id(rng) if msg_id is None else msg_id
        _check_range(self.msg_id, MAX_MSG_ID, "msg_id")

    def frame_payload(self, seq: int) -> bytes:
        """Build the serialized frame for chunk seq."""
        if not 0 <= seq < self.total:
            raise FrameError(f"seq {seq} outside 0..{self.total - 1}")
        start = seq * self.chunk_size
        chunk = self.payload[start:start + self.chunk_size]
        fin = seq == self.total - 1
        solo = self.total == 1
        return build_frame(self.msg_id, seq, self.total, chunk,
                           fin=fin, solo=solo)

    def frames(self) -> Iterator[bytes]:
        """Yield every frame payload in sequence order."""
        for seq in range(self.total):
            yield self.frame_payload(seq)

    def frame_names(self) -> List[str]:
        """Encode every frame into its dotted query name under the zone."""
        from .codec import encode_to_name

        return [
            encode_to_name(frame, self.zone, self.codec)
            for frame in self.frames()
        ]

    def wire_sizes(self) -> List[int]:
        """Textual length of each frame's query name (for capacity stats)."""
        return [len(name) for name in self.frame_names()]


def pack_frames(frames: Sequence[bytes]) -> bytes:
    """Pack several serialized frames into one envelope.

    Each frame is prefixed with its 2-byte big-endian length, so a single
    TXT answer can carry an ACK plus one or more reply frames. An empty
    frame list packs to an empty envelope.
    """
    out = bytearray()
    for frame in frames:
        frame = bytes(frame)
        if len(frame) > 0xFFFF:
            raise FrameError(f"frame too long for envelope: {len(frame)}")
        out.extend(len(frame).to_bytes(2, "big"))
        out.extend(frame)
    return bytes(out)


def unpack_frames(envelope: bytes) -> List[bytes]:
    """Unpack an envelope produced by pack_frames().

    Raises FrameError on truncation or a zero-length entry (every real
    frame is at least FRAME_HEADER bytes).
    """
    envelope = bytes(envelope)
    frames: List[bytes] = []
    pos = 0
    while pos < len(envelope):
        if pos + 2 > len(envelope):
            raise FrameError("envelope truncated in length prefix")
        length = int.from_bytes(envelope[pos:pos + 2], "big")
        pos += 2
        if length < FRAME_HEADER:
            raise FrameError(f"envelope entry too short: {length}")
        if pos + length > len(envelope):
            raise FrameError("envelope truncated in frame body")
        frames.append(envelope[pos:pos + length])
        pos += length
    return frames


def split_payload(payload: bytes, chunk_size: int) -> List[bytes]:
    """Slice a payload into chunk_size pieces (last piece may be short).

    An empty payload yields a single empty chunk so that zero-length
    messages still produce one frame.
    """
    if chunk_size < 1:
        raise FrameError("chunk_size must be >= 1")
    payload = bytes(payload)
    if not payload:
        return [b""]
    return [payload[i:i + chunk_size] for i in range(0, len(payload), chunk_size)]


def random_padding(nbytes: int, rng: Optional[object] = None) -> bytes:
    """Generate nbytes of random padding (seedable for tests)."""
    if nbytes < 0:
        raise FrameError("padding size must not be negative")
    if rng is not None:
        return bytes(int(rng.randrange(256)) for _ in range(nbytes))  # type: ignore[attr-defined]
    return os.urandom(nbytes)
