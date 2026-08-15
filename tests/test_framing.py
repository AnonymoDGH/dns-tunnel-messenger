"""Tests for message framing: headers, ACK frames, chunking."""

import random

import pytest

from dns_tunnel_messenger.codec import capacity_for_name, decode_from_name
from dns_tunnel_messenger.framing import (
    FLAG_ACK, FLAG_FIN, FLAG_SOLO, FRAME_HEADER, MAX_MSG_ID,
    Frame, FrameError, MessageChunker,
    build_ack_frame, build_frame, chunk_count, chunk_payload_size,
    new_message_id, parse_ack_seqs, parse_frame, random_padding, split_payload,
)

ZONE = "t.example.com"


class TestBuildParseFrame:
    def test_roundtrip(self):
        frame = build_frame(0x1234, seq=3, total=10, payload=b"cargo")
        parsed = parse_frame(frame)
        assert parsed.msg_id == 0x1234
        assert parsed.seq == 3
        assert parsed.total == 10
        assert parsed.payload == b"cargo"
        assert not parsed.fin and not parsed.ack and not parsed.solo

    def test_header_layout(self):
        frame = build_frame(1, 2, 3, b"")
        assert frame[:7] == bytes([0x00, 0x00, 0x01, 0x00, 0x02, 0x00, 0x03])
        assert len(frame) == FRAME_HEADER

    def test_fin_flag(self):
        frame = build_frame(7, seq=4, total=5, payload=b"end", fin=True)
        parsed = parse_frame(frame)
        assert parsed.fin
        assert parsed.flags & FLAG_FIN

    def test_solo_flag_implies_fin(self):
        frame = build_frame(7, seq=0, total=1, payload=b"all", solo=True)
        parsed = parse_frame(frame)
        assert parsed.solo and parsed.fin

    def test_fin_requires_last_seq(self):
        with pytest.raises(FrameError):
            build_frame(1, seq=2, total=5, payload=b"", fin=True)

    def test_solo_requires_seq0_total1(self):
        with pytest.raises(FrameError):
            build_frame(1, seq=1, total=1, payload=b"", solo=True)
        with pytest.raises(FrameError):
            build_frame(1, seq=0, total=2, payload=b"", solo=True)

    def test_solo_and_ack_conflict(self):
        with pytest.raises(FrameError):
            build_frame(1, 0, 1, b"", ack=True, solo=True)

    def test_range_checks(self):
        with pytest.raises(FrameError):
            build_frame(MAX_MSG_ID + 1, 0, 1, b"")
        with pytest.raises(FrameError):
            build_frame(1, 0x10000, 0x10001, b"")
        with pytest.raises(FrameError):
            build_frame(1, 0, 0, b"")
        with pytest.raises(FrameError):
            build_frame(-1, 0, 1, b"")

    def test_parse_short_frame(self):
        with pytest.raises(FrameError):
            parse_frame(b"\x00" * (FRAME_HEADER - 1))

    def test_parse_corrupt_solo_seq(self):
        # Hand-build a frame claiming SOLO but with seq != 0.
        header = bytes([FLAG_SOLO | FLAG_FIN]) + (1).to_bytes(2, "big") \
            + (5).to_bytes(2, "big") + (1).to_bytes(2, "big")
        with pytest.raises(FrameError):
            parse_frame(header + b"x")

    def test_parse_corrupt_fin_seq(self):
        # FIN flag set but seq is not total-1.
        header = bytes([FLAG_FIN]) + (1).to_bytes(2, "big") \
            + (1).to_bytes(2, "big") + (5).to_bytes(2, "big")
        with pytest.raises(FrameError):
            parse_frame(header + b"x")

    def test_parse_zero_total_rejected(self):
        bad = bytes([0x00]) + (1).to_bytes(2, "big") + (0).to_bytes(2, "big") \
            + (0).to_bytes(2, "big")
        with pytest.raises(FrameError):
            parse_frame(bad)

    def test_frame_is_frozen_dataclass(self):
        frame = parse_frame(build_frame(1, 0, 1, b"x"))
        with pytest.raises(Exception):
            frame.seq = 5  # type: ignore[misc]

    def test_empty_payload_frame(self):
        parsed = parse_frame(build_frame(9, 0, 1, b"", solo=True))
        assert parsed.payload == b""


class TestAckFrames:
    def test_roundtrip(self):
        frame = parse_frame(build_ack_frame(0xBEEF, [0, 3, 7]))
        assert frame.ack
        assert frame.msg_id == 0xBEEF
        assert parse_ack_seqs(frame) == [0, 3, 7]

    def test_duplicates_collapsed_in_order(self):
        frame = parse_frame(build_ack_frame(1, [5, 2, 5, 2, 9]))
        assert parse_ack_seqs(frame) == [5, 2, 9]

    def test_empty_ack_rejected(self):
        with pytest.raises(FrameError):
            build_ack_frame(1, [])

    def test_ack_seq_range(self):
        with pytest.raises(FrameError):
            build_ack_frame(1, [0x10000])

    def test_parse_ack_seqs_on_non_ack(self):
        frame = parse_frame(build_frame(1, 0, 1, b"x"))
        with pytest.raises(FrameError):
            parse_ack_seqs(frame)

    def test_odd_ack_payload_rejected(self):
        frame = parse_frame(build_ack_frame(1, [1]))
        bad = Frame(flags=frame.flags, msg_id=1, seq=0, total=1, payload=b"\x00\x01\x02")
        with pytest.raises(FrameError):
            parse_ack_seqs(bad)

    def test_many_acks_fit(self):
        seqs = list(range(0, 200, 3))
        frame = parse_frame(build_ack_frame(2, seqs))
        assert parse_ack_seqs(frame) == seqs


class TestMessageIds:
    def test_counter_increments(self):
        a = new_message_id()
        b = new_message_id()
        assert b == a + 1 or (a == MAX_MSG_ID and b == 1)

    def test_rng_ids_in_range_and_seeded(self):
        rng = random.Random(1234)
        ids = [new_message_id(rng) for _ in range(50)]
        assert all(1 <= i <= MAX_MSG_ID for i in ids)
        rng2 = random.Random(1234)
        assert ids == [new_message_id(rng2) for _ in range(50)]


class TestChunking:
    def test_chunk_payload_size_matches_capacity(self):
        size = chunk_payload_size(ZONE)
        assert size == capacity_for_name(ZONE) - FRAME_HEADER

    def test_chunk_payload_size_with_overhead(self):
        base = chunk_payload_size(ZONE)
        assert chunk_payload_size(ZONE, overhead=24) == base - 24

    def test_tiny_zone_rejected(self):
        with pytest.raises(FrameError):
            chunk_payload_size("z" * 250 + ".com")

    def test_chunk_count(self):
        assert chunk_count(0, 10) == 1
        assert chunk_count(1, 10) == 1
        assert chunk_count(10, 10) == 1
        assert chunk_count(11, 10) == 2
        assert chunk_count(100, 10) == 10
        with pytest.raises(FrameError):
            chunk_count(5, 0)
        with pytest.raises(FrameError):
            chunk_count(-1, 5)

    def test_split_payload(self):
        assert split_payload(b"abcde", 2) == [b"ab", b"cd", b"e"]
        assert split_payload(b"", 5) == [b""]
        assert split_payload(b"abcd", 2) == [b"ab", b"cd"]
        with pytest.raises(FrameError):
            split_payload(b"x", 0)


class TestMessageChunker:
    def test_small_message_is_solo(self):
        chunker = MessageChunker(b"tiny", ZONE, msg_id=1)
        assert chunker.total == 1
        frames = list(chunker.frames())
        assert len(frames) == 1
        parsed = parse_frame(frames[0])
        assert parsed.solo and parsed.fin
        assert parsed.payload == b"tiny"

    def test_large_message_splits_and_rejoins(self):
        payload = bytes(range(256)) * 4  # 1024 bytes -> several chunks
        chunker = MessageChunker(payload, ZONE, msg_id=42)
        assert chunker.total > 1
        chunks = []
        for raw in chunker.frames():
            frame = parse_frame(raw)
            assert frame.msg_id == 42
            assert frame.total == chunker.total
            chunks.append((frame.seq, frame.payload))
        chunks.sort()
        rejoined = b"".join(payload for _, payload in chunks)
        assert rejoined == payload
        # last frame carries FIN, others do not
        last = parse_frame(chunker.frame_payload(chunker.total - 1))
        assert last.fin and not last.solo

    def test_frame_names_fit_and_roundtrip(self):
        payload = b"named frames " * 40
        chunker = MessageChunker(payload, ZONE, msg_id=7)
        names = chunker.frame_names()
        assert len(names) == chunker.total
        for name, size in zip(names, chunker.wire_sizes()):
            assert len(name) == size <= 253
            frame = parse_frame(decode_from_name(name, ZONE))
            assert frame.msg_id == 7

    def test_seq_bounds(self):
        chunker = MessageChunker(b"x", ZONE, msg_id=1)
        with pytest.raises(FrameError):
            chunker.frame_payload(1)
        with pytest.raises(FrameError):
            chunker.frame_payload(-1)

    def test_empty_message(self):
        chunker = MessageChunker(b"", ZONE, msg_id=3)
        assert chunker.total == 1
        parsed = parse_frame(next(chunker.frames()))
        assert parsed.solo and parsed.payload == b""

    def test_msg_id_range_checked(self):
        with pytest.raises(FrameError):
            MessageChunker(b"x", ZONE, msg_id=MAX_MSG_ID + 1)

    def test_codec_selection_changes_chunk_size(self):
        b32 = MessageChunker(b"x", ZONE, codec="base32", msg_id=1)
        hx = MessageChunker(b"x", ZONE, codec="hex", msg_id=1)
        assert hx.chunk_size < b32.chunk_size

    def test_overhead_shrinks_chunks(self):
        plain = MessageChunker(b"x", ZONE, msg_id=1)
        crypto = MessageChunker(b"x", ZONE, msg_id=1, overhead=24)
        assert crypto.chunk_size == plain.chunk_size - 24


class TestRandomPadding:
    def test_length(self):
        assert len(random_padding(16)) == 16
        assert random_padding(0) == b""

    def test_seeded_deterministic(self):
        rng = random.Random(5)
        assert random_padding(8, rng) == random_padding(8, random.Random(5))

    def test_negative_rejected(self):
        with pytest.raises(FrameError):
            random_padding(-1)
