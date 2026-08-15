"""Deterministic fuzz tests: seeded random payloads through every layer.

These tests shake the whole stack with a seeded RNG: random payloads
through codecs, random frames through build/parse, random chunked
messages through encode/reassemble, and random junk at the parsers to
prove they fail with typed errors instead of crashing. Every test seeds
its RNG, so failures are reproducible; the FUZZ_ROUNDS constant keeps the
suite fast while still covering thousands of cases in aggregate.
"""

from __future__ import annotations

import random

import pytest

from dns_tunnel_messenger.codec import (
    CODECS, ChecksumError, CodecError, append_checksum, decode_from_name,
    encode_to_name, slice_labels, verify_checksum,
)
from dns_tunnel_messenger.crypto import (
    AuthError, derive_key, open_frame, protect_frame,
)
from dns_tunnel_messenger.framing import (
    FRAME_HEADER, FrameError, MessageChunker, build_frame, parse_frame,
)
from dns_tunnel_messenger.packets import PacketError, parse_packet
from dns_tunnel_messenger.reassembly import (
    IncompleteMessage, ReassemblyBuffer, ReassemblyError,
)

FUZZ_ROUNDS = 150
ZONE = "fuzz.example.com"


def random_bytes(rng: random.Random, max_len: int = 600) -> bytes:
    return bytes(rng.randrange(256) for _ in range(rng.randrange(0, max_len + 1)))


# ---------------------------------------------------------------------------
# Codec fuzz
# ---------------------------------------------------------------------------

class TestCodecFuzz:
    @pytest.mark.parametrize("codec_name", sorted(CODECS))
    def test_codec_roundtrip_random_payloads(self, codec_name):
        rng = random.Random(1000 + hash(codec_name) % 97)
        codec = CODECS[codec_name]
        for _ in range(FUZZ_ROUNDS):
            payload = random_bytes(rng, 300)
            assert codec.decode(codec.encode(payload)) == payload

    @pytest.mark.parametrize("codec_name", sorted(CODECS))
    def test_name_roundtrip_random_payloads(self, codec_name):
        rng = random.Random(2000)
        from dns_tunnel_messenger.codec import capacity_for_name
        cap = capacity_for_name(ZONE, codec_name)
        for _ in range(FUZZ_ROUNDS):
            payload = random_bytes(rng, cap)
            if not payload:
                payload = b"\x00"
            name = encode_to_name(payload, ZONE, codec_name)
            assert len(name) <= 253
            assert decode_from_name(name, ZONE, codec_name) == payload

    def test_checksum_survives_random_payloads(self):
        rng = random.Random(3000)
        for _ in range(FUZZ_ROUNDS):
            payload = random_bytes(rng, 200)
            for algo in ("crc16", "crc32"):
                frame = append_checksum(payload, algo)
                assert verify_checksum(frame, algo) == payload

    def test_checksum_detects_single_bit_flips(self):
        rng = random.Random(3001)
        for _ in range(50):
            payload = random_bytes(rng, 100) or b"x"
            frame = bytearray(append_checksum(payload, "crc32"))
            pos = rng.randrange(len(frame))
            frame[pos] ^= 1 << rng.randrange(8)
            if bytes(frame) == append_checksum(payload, "crc32"):
                continue  # flip hit padding-equivalent; skip
            with pytest.raises(ChecksumError):
                verify_checksum(bytes(frame), "crc32")

    def test_slice_labels_random_text(self):
        rng = random.Random(3002)
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
        for _ in range(FUZZ_ROUNDS):
            n = rng.randrange(1, 400)
            text = "".join(rng.choice(alphabet) for _ in range(n))
            max_label = rng.randrange(1, 64)
            labels = slice_labels(text, max_label)
            assert "".join(labels) == text
            assert all(1 <= len(label) <= max_label for label in labels)


# ---------------------------------------------------------------------------
# Framing fuzz
# ---------------------------------------------------------------------------

class TestFramingFuzz:
    def test_frame_roundtrip_random(self):
        rng = random.Random(4000)
        for _ in range(FUZZ_ROUNDS):
            msg_id = rng.randrange(0, 0x10000)
            total = rng.randrange(1, 50)
            seq = rng.randrange(0, total)
            payload = random_bytes(rng, 200)
            fin = seq == total - 1
            solo = total == 1 and seq == 0
            frame = build_frame(msg_id, seq, total, payload,
                                fin=fin, solo=solo)
            parsed = parse_frame(frame)
            assert parsed.msg_id == msg_id
            assert parsed.seq == seq
            assert parsed.total == total
            assert parsed.payload == payload
            assert parsed.fin == fin

    def test_parse_random_junk_never_crashes(self):
        rng = random.Random(4001)
        errors = 0
        for _ in range(FUZZ_ROUNDS):
            junk = random_bytes(rng, 64)
            try:
                parse_frame(junk)
            except FrameError:
                errors += 1
            except Exception as exc:  # pragma: no cover - must not happen
                pytest.fail(f"parse_frame crashed on junk: {exc!r}")
        assert errors > 50  # most junk must be rejected

    def test_truncated_frames_rejected(self):
        rng = random.Random(4002)
        frame = build_frame(7, 0, 1, random_bytes(rng, 50), solo=True)
        for cut in range(FRAME_HEADER):
            with pytest.raises(FrameError):
                parse_frame(frame[:cut])


# ---------------------------------------------------------------------------
# Chunking + reassembly fuzz
# ---------------------------------------------------------------------------

class TestChunkReassemblyFuzz:
    @pytest.mark.parametrize("codec_name", sorted(CODECS))
    def test_chunk_and_reassemble_random_messages(self, codec_name):
        rng = random.Random(5000)
        for _ in range(40):
            payload = random_bytes(rng, 2000)
            chunker = MessageChunker(payload, ZONE, codec=codec_name,
                                     rng=rng)
            buffer = ReassemblyBuffer()
            seqs = list(range(chunker.total))
            rng.shuffle(seqs)  # deliver out of order
            for seq in seqs:
                frame = parse_frame(chunker.frame_payload(seq))
                buffer.set_total(frame.total)
                buffer.put(frame.seq, frame.payload)
            assert buffer.is_complete()
            assert buffer.assemble() == payload

    def test_duplicate_delivery_idempotent(self):
        rng = random.Random(5001)
        payload = random_bytes(rng, 800) or b"dup"
        chunker = MessageChunker(payload, ZONE, rng=rng)
        buffer = ReassemblyBuffer()
        for seq in range(chunker.total):
            frame = parse_frame(chunker.frame_payload(seq))
            buffer.set_total(frame.total)
            buffer.put(frame.seq, frame.payload)
            buffer.put(frame.seq, frame.payload)  # duplicate
        assert buffer.assemble() == payload

    def test_missing_frame_raises_incomplete(self):
        rng = random.Random(5002)
        payload = random_bytes(rng, 900) or b"gap"
        chunker = MessageChunker(payload, ZONE, rng=rng)
        if chunker.total < 2:
            pytest.skip("payload fit in one frame")
        buffer = ReassemblyBuffer()
        for seq in range(chunker.total - 1):  # drop the last frame
            frame = parse_frame(chunker.frame_payload(seq))
            buffer.set_total(frame.total)
            buffer.put(frame.seq, frame.payload)
        assert not buffer.is_complete()
        with pytest.raises(IncompleteMessage):
            buffer.assemble()


# ---------------------------------------------------------------------------
# Crypto fuzz
# ---------------------------------------------------------------------------

class TestCryptoFuzz:
    def test_protect_open_random_payloads(self):
        rng = random.Random(6000)
        key = derive_key("fuzz-secret")
        for _ in range(FUZZ_ROUNDS):
            payload = random_bytes(rng, 300)
            nonce = bytes(rng.randrange(256) for _ in range(8))
            sealed = protect_frame(payload, key, nonce)
            got_nonce, got_payload = open_frame(sealed, key)
            assert got_nonce == nonce
            assert got_payload == payload

    def test_tampered_ciphertext_always_rejected(self):
        rng = random.Random(6001)
        key = derive_key("fuzz-secret")
        for _ in range(80):
            payload = random_bytes(rng, 120) or b"t"
            nonce = bytes(rng.randrange(256) for _ in range(8))
            sealed = bytearray(protect_frame(payload, key, nonce))
            sealed[rng.randrange(len(sealed))] ^= 1 << rng.randrange(8)
            with pytest.raises(AuthError):
                open_frame(bytes(sealed), key)

    def test_wrong_nonce_rejected(self):
        rng = random.Random(6002)
        key = derive_key("k")
        payload = random_bytes(rng, 64) or b"n"
        nonce = bytes(rng.randrange(256) for _ in range(8))
        sealed = protect_frame(payload, key, nonce)
        # flip one bit inside the nonce prefix: tag must no longer verify
        mutated = bytearray(sealed)
        mutated[rng.randrange(8)] ^= 0x01
        with pytest.raises(AuthError):
            open_frame(bytes(mutated), key)


# ---------------------------------------------------------------------------
# Packet parser fuzz
# ---------------------------------------------------------------------------

class TestPacketFuzz:
    def test_random_junk_never_crashes(self):
        rng = random.Random(7000)
        rejected = 0
        for _ in range(FUZZ_ROUNDS):
            junk = random_bytes(rng, 128)
            try:
                parse_packet(junk)
            except PacketError:
                rejected += 1
            except Exception as exc:  # pragma: no cover - must not happen
                pytest.fail(f"parse_packet crashed on junk: {exc!r}")
        assert rejected > 100

    def test_mutated_valid_queries_rejected_or_parsed(self):
        """Flip random bits in a valid query; parser must never crash."""
        from dns_tunnel_messenger.packets import build_query
        rng = random.Random(7001)
        base = bytearray(build_query("abc.def.t.example.com"))
        for _ in range(FUZZ_ROUNDS):
            mutant = bytearray(base)
            pos = rng.randrange(len(mutant))
            mutant[pos] ^= 1 << rng.randrange(8)
            try:
                parse_packet(bytes(mutant))
            except PacketError:
                pass
            except Exception as exc:  # pragma: no cover
                pytest.fail(f"parse_packet crashed on mutant: {exc!r}")
