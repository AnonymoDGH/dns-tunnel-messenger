"""Reliable tunnel client: retries, windowing, and file transfer.

The client ships a message as framed, optionally encrypted DNS queries and
drives the sliding-window ACK protocol against a TunnelServer:

- frames are sent while the window has room;
- every TXT answer is parsed for ACK frames (which retire window slots)
  and for server reply frames (which are reassembled separately);
- when the window is full, the oldest unacknowledged frame is
  retransmitted after the retransmission timeout (rto) expires;
- a per-frame retry budget bounds the effort, after which the send is
  reported unsuccessful with the ACK count achieved so far.

Network access is injectable: pass socket_factory and sleep to run the
whole protocol against an in-memory fake in tests. A progress callback
fires after every wire exchange.
"""

from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .codec import clean_zone, encode_to_name, get_codec
from .crypto import NONCE_SIZE, AuthError, open_frame, protect_frame
from .framing import (
    Frame, FrameError, MessageChunker, parse_ack_seqs, parse_frame,
    unpack_frames,
)
from .packets import QTYPE_TXT, build_query, first_txt_payload, parse_packet, random_txid
from .reassembly import ReassemblyBuffer, ReassemblyError, SlidingWindow
from .server import CRYPTO_OVERHEAD

__all__ = ["SendResult", "TunnelClient", "ProgressCallback"]

ProgressCallback = Callable[[int, int, int, int], None]
SocketFactory = Callable[[], socket.socket]


@dataclass
class SendResult:
    """Outcome of one client send."""

    msg_id: int
    total: int
    acked: int
    retransmits: int
    queries_sent: int
    replies: List[bytes] = field(default_factory=list)
    success: bool = False
    elapsed: float = 0.0

    def as_dict(self) -> dict:
        """Plain-dict view for JSON output and tests."""
        return {
            "msg_id": self.msg_id, "total": self.total, "acked": self.acked,
            "retransmits": self.retransmits, "queries_sent": self.queries_sent,
            "replies": len(self.replies), "success": self.success,
            "elapsed": round(self.elapsed, 4),
        }


class TunnelClient:
    """Sends framed messages to a tunnel server over UDP.

    Parameters mirror the server: zone, address, optional shared key,
    codec. Protocol knobs: window_size (unacked frames in flight), rto
    (seconds before a frame is eligible for retransmit), max_retries per
    frame, timeout per query round-trip.

    Inject socket_factory, sleep, and clock for hermetic tests.
    """

    def __init__(self, zone: str, server: str = "127.0.0.1", port: int = 53,
                 key: Optional[bytes] = None, codec: str = "base32",
                 window_size: int = 4, rto: float = 0.3,
                 max_retries: int = 5, timeout: float = 2.0,
                 socket_factory: Optional[SocketFactory] = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic,
                 rng: Optional[object] = None):
        self.zone = clean_zone(zone)
        self.server = server
        self.port = port
        self.key = bytes(key) if key else None
        self.codec = get_codec(codec)
        self.window_size = max(1, window_size)
        self.rto = rto
        self.max_retries = max_retries
        self.timeout = timeout
        self.socket_factory = socket_factory or self._default_socket
        self.sleep = sleep
        self.clock = clock
        self.rng = rng

    def _default_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(self.timeout)
        return sock

    # -- public API --------------------------------------------------------

    def send_message(self, data: bytes,
                     progress: Optional[ProgressCallback] = None) -> SendResult:
        """Send one message reliably. Returns the SendResult.

        The progress callback, when given, is invoked after every wire
        exchange with (queries_sent, acked, total, retransmits).
        """
        data = bytes(data)
        started = self.clock()
        overhead = CRYPTO_OVERHEAD if self.key is not None else 0
        chunker = MessageChunker(data, self.zone, codec=self.codec,
                                 overhead=overhead, rng=self.rng)
        total = chunker.total
        window = SlidingWindow(self.window_size, clock=self.clock)
        names: Dict[int, str] = {}
        for seq in range(total):
            frame = chunker.frame_payload(seq)
            if self.key is not None:
                frame = protect_frame(frame, self.key)
            names[seq] = encode_to_name(frame, self.zone, self.codec)
        retries: Dict[int, int] = {}
        reply_buffers: Dict[int, ReassemblyBuffer] = {}
        replies: List[bytes] = []
        queries_sent = 0

        while not window.is_complete(total):
            seq: Optional[int] = None
            if window.next_seq < total and window.can_send():
                seq = window.claim()
                window.mark_sent(seq)
            else:
                pending = window.pending_acks()
                if not pending:
                    break
                expired = window.expired(self.rto)
                if not expired:
                    self.sleep(self.rto)
                    expired = window.expired(self.rto)
                seq = expired[0] if expired else pending[0]
                if retries.get(seq, 0) >= self.max_retries:
                    break
                retries[seq] = retries.get(seq, 0) + 1
                window.mark_retransmit(seq)
            queries_sent += 1
            response = self._transmit(names[seq])
            frames = self._response_frames(response)
            self._apply_frames(frames, chunker.msg_id, window,
                               reply_buffers, replies)
            if progress is not None:
                progress(queries_sent, window.base, total, window.retransmits)

        success = window.is_complete(total)
        return SendResult(
            msg_id=chunker.msg_id, total=total, acked=window.base,
            retransmits=window.retransmits, queries_sent=queries_sent,
            replies=replies, success=success,
            elapsed=self.clock() - started,
        )

    def send_file(self, path: str | os.PathLike,
                  progress: Optional[ProgressCallback] = None) -> SendResult:
        """Read a file and send its bytes as one message."""
        with open(path, "rb") as handle:
            data = handle.read()
        return self.send_message(data, progress=progress)

    # -- wire --------------------------------------------------------------

    def _transmit(self, name: str) -> Optional[bytes]:
        """Send one query and wait for the answer. None on timeout."""
        sock = self.socket_factory()
        try:
            txid = random_txid(self.rng)
            sock.sendto(build_query(name, qtype=QTYPE_TXT, txid=txid),
                        (self.server, self.port))
            data, _ = sock.recvfrom(65535)
            return data
        except (socket.timeout, TimeoutError, OSError):
            return None
        finally:
            sock.close()

    def _response_frames(self, response: Optional[bytes]) -> List[Frame]:
        """Extract tunnel frames from a server response, if any."""
        if not response:
            return []
        try:
            packet = parse_packet(response)
        except Exception:
            return []
        payload = first_txt_payload(packet)
        if not payload:
            return []
        if self.key is not None:
            try:
                _, payload = open_frame(payload, self.key,
                                        nonce_size=NONCE_SIZE)
            except (AuthError, Exception):
                return []
        try:
            raw_frames = unpack_frames(payload)
        except FrameError:
            return []
        frames: List[Frame] = []
        for raw in raw_frames:
            try:
                frames.append(parse_frame(raw))
            except FrameError:
                continue
        return frames

    def _apply_frames(self, frames: List[Frame], msg_id: int,
                      window: SlidingWindow,
                      reply_buffers: Dict[int, ReassemblyBuffer],
                      replies: List[bytes]) -> None:
        """Feed response frames into the window and reply reassemblers."""
        for frame in frames:
            if frame.ack:
                if frame.msg_id != msg_id:
                    continue
                try:
                    seqs = parse_ack_seqs(frame)
                except FrameError:
                    continue
                for seq in seqs:
                    window.ack(seq)
            else:
                buffer = reply_buffers.get(frame.msg_id)
                if buffer is None:
                    buffer = ReassemblyBuffer(expected_total=frame.total,
                                              clock=self.clock)
                    reply_buffers[frame.msg_id] = buffer
                try:
                    buffer.put(frame.seq, frame.payload)
                except (ReassemblyError, ValueError):
                    continue
                if buffer.is_complete():
                    replies.append(buffer.assemble())
