"""Tests for the replay module: nonce ledger, timestamps, handshake."""

from __future__ import annotations

import random

import pytest

from dns_tunnel_messenger.crypto import hmac_tag
from dns_tunnel_messenger.framing import build_frame, parse_frame
from dns_tunnel_messenger.replay import (
    CHALLENGE_SIZE, ChallengeVerifier, ClientHandshake, HANDSHAKE_ACCEPT,
    HANDSHAKE_MSG_ID, HANDSHAKE_REJECT, HANDSHAKE_RESPONSE, NonceLedger,
    ReplayError, TimestampWindow, build_accept_payload, build_challenge,
    build_challenge_payload, build_reject_payload, build_response_payload,
    digest_nonce, pack_timestamp, parse_challenge_payload,
    parse_response_payload, unpack_timestamp,
)
from dns_tunnel_messenger.simulator import FakeClock


# ---------------------------------------------------------------------------
# NonceLedger
# ---------------------------------------------------------------------------

class TestNonceLedger:
    def test_fresh_then_replay(self):
        ledger = NonceLedger()
        assert ledger.check_and_record(b"n1") is True
        assert ledger.check_and_record(b"n1") is False
        assert ledger.replays_blocked == 1

    def test_record_raises_on_repeat(self):
        ledger = NonceLedger()
        ledger.record(b"x")
        with pytest.raises(ReplayError, match="replayed"):
            ledger.record(b"x")

    def test_check_does_not_record(self):
        ledger = NonceLedger()
        assert ledger.check(b"a") is True
        assert ledger.check(b"a") is True  # still fresh
        ledger.record(b"a")
        assert ledger.check(b"a") is False

    def test_ttl_expiry(self):
        clock = FakeClock()
        ledger = NonceLedger(ttl=10.0, clock=clock)
        ledger.record(b"old")
        clock.advance(11.0)
        assert ledger.check(b"old") is True  # expired -> fresh again
        assert ledger.evicted == 1

    def test_ttl_not_expired_yet(self):
        clock = FakeClock()
        ledger = NonceLedger(ttl=10.0, clock=clock)
        ledger.record(b"n")
        clock.advance(9.9)
        assert ledger.check(b"n") is False

    def test_capacity_eviction(self):
        ledger = NonceLedger(ttl=1000.0, capacity=3)
        for i in range(5):
            ledger.record(bytes([i]))
        assert len(ledger) == 3
        assert ledger.check(bytes([0])) is True   # evicted
        assert ledger.check(bytes([4])) is False  # kept

    def test_contains_and_len(self):
        ledger = NonceLedger()
        ledger.record(b"z")
        assert b"z" in ledger
        assert b"q" not in ledger
        assert len(ledger) == 1

    def test_empty_nonce_rejected(self):
        ledger = NonceLedger()
        with pytest.raises(ReplayError):
            ledger.check(b"")

    def test_bad_params(self):
        with pytest.raises(ReplayError):
            NonceLedger(ttl=0)
        with pytest.raises(ReplayError):
            NonceLedger(capacity=0)

    def test_stats(self):
        ledger = NonceLedger(ttl=5.0, capacity=10)
        ledger.record(b"a")
        ledger.check_and_record(b"a")
        s = ledger.stats()
        assert s["entries"] == 1.0
        assert s["replays_blocked"] == 1.0
        assert s["ttl"] == 5.0


class TestDigestNonce:
    def test_stable_and_sized(self):
        a = digest_nonce(b"frame-bytes")
        b = digest_nonce(b"frame-bytes")
        assert a == b
        assert len(a) == 16

    def test_differs_for_different_input(self):
        assert digest_nonce(b"a") != digest_nonce(b"b")


# ---------------------------------------------------------------------------
# TimestampWindow
# ---------------------------------------------------------------------------

class TestTimestampWindow:
    def test_within_window(self):
        w = TimestampWindow(window=30.0)
        assert w.accept(100.0, 110.0) is True
        assert w.accept(100.0, 70.0) is True    # future skew ok
        assert w.accept(100.0, 130.0) is True   # boundary inclusive

    def test_outside_window(self):
        w = TimestampWindow(window=30.0)
        assert w.accept(100.0, 130.1) is False
        assert w.accept(100.0, 69.9) is False
        assert w.rejected == 2

    def test_check_raises(self):
        w = TimestampWindow(window=5.0)
        with pytest.raises(ReplayError, match="outside window"):
            w.check(0.0, 100.0)

    def test_bad_window(self):
        with pytest.raises(ReplayError):
            TimestampWindow(window=0.0)

    def test_stats(self):
        w = TimestampWindow(window=1.0)
        w.accept(0.0, 0.5)
        w.accept(0.0, 5.0)
        assert w.stats() == {"window": 1.0, "accepted": 1.0, "rejected": 1.0}

    def test_pack_unpack_timestamp(self):
        for ts in (0.0, 1234567890.125, -5.5):
            assert unpack_timestamp(pack_timestamp(ts)) == ts

    def test_unpack_bad_length(self):
        with pytest.raises(ReplayError):
            unpack_timestamp(b"short")


# ---------------------------------------------------------------------------
# Challenge payloads
# ---------------------------------------------------------------------------

class TestChallengePayloads:
    def test_build_challenge_seeded(self):
        a = build_challenge(random.Random(1))
        b = build_challenge(random.Random(1))
        assert a == b
        assert len(a) == CHALLENGE_SIZE

    def test_challenge_payload_roundtrip(self):
        ch = build_challenge(random.Random(2))
        assert parse_challenge_payload(build_challenge_payload(ch)) == ch

    def test_challenge_payload_wrong_size(self):
        with pytest.raises(ReplayError):
            build_challenge_payload(b"short")

    def test_parse_challenge_wrong_tag(self):
        with pytest.raises(ReplayError, match="not a challenge"):
            parse_challenge_payload(bytes([HANDSHAKE_ACCEPT]) + b"x" * 16)

    def test_parse_challenge_wrong_length(self):
        with pytest.raises(ReplayError, match="wrong length"):
            parse_challenge_payload(bytes([0x01]) + b"x" * 5)

    def test_response_payload_roundtrip(self):
        ch = build_challenge(random.Random(3))
        payload = build_response_payload(ch, b"key", b"client-9")
        challenge, client_id, mac = parse_response_payload(payload)
        assert challenge == ch
        assert client_id == b"client-9"
        assert mac == hmac_tag(b"key", ch + b"client-9")

    def test_response_empty_client_id(self):
        ch = build_challenge(random.Random(4))
        payload = build_response_payload(ch, b"k")
        challenge, client_id, mac = parse_response_payload(payload)
        assert client_id == b""

    def test_response_bad_challenge_size(self):
        with pytest.raises(ReplayError):
            build_response_payload(b"tiny", b"k")

    def test_parse_response_truncated(self):
        with pytest.raises(ReplayError):
            parse_response_payload(bytes([HANDSHAKE_RESPONSE]) + b"x" * 3)

    def test_parse_response_wrong_tag(self):
        with pytest.raises(ReplayError, match="not a response"):
            parse_response_payload(bytes([0x7f]) + b"x" * 40)

    def test_accept_reject_payloads(self):
        assert build_accept_payload() == bytes([HANDSHAKE_ACCEPT])
        rej = build_reject_payload("bad mac")
        assert rej[0] == HANDSHAKE_REJECT
        assert rej[1:] == b"bad mac"


# ---------------------------------------------------------------------------
# Full handshake
# ---------------------------------------------------------------------------

def _challenge_frame(verifier: ChallengeVerifier) -> bytes:
    _, frame = verifier.issue()
    return frame


class TestHandshake:
    def test_full_success(self):
        rng = random.Random(10)
        server = ChallengeVerifier(b"shared-key", rng=rng)
        client = ClientHandshake(b"shared-key", client_id=b"alice")
        challenge_frame = _challenge_frame(server)
        response = client.answer(challenge_frame)
        ok, reply = server.verify(response)
        assert ok is True
        assert client.handle_reply(reply) is True
        assert client.accepted and not client.rejected
        assert server.stats()["verified"] == 1.0

    def test_wrong_key_rejected(self):
        server = ChallengeVerifier(b"right-key", rng=random.Random(1))
        client = ClientHandshake(b"wrong-key", client_id=b"bob")
        response = client.answer(_challenge_frame(server))
        ok, reply = server.verify(response)
        assert ok is False
        assert client.handle_reply(reply) is False
        assert client.rejected
        assert server.stats()["rejected"] == 1.0

    def test_challenge_single_use(self):
        server = ChallengeVerifier(b"k", rng=random.Random(2))
        client = ClientHandshake(b"k")
        response = client.answer(_challenge_frame(server))
        assert server.verify(response)[0] is True
        # replaying the same response fails: challenge consumed
        assert server.verify(response)[0] is False

    def test_unknown_challenge_rejected(self):
        server = ChallengeVerifier(b"k", rng=random.Random(3))
        ch = build_challenge(random.Random(99))  # never issued
        from dns_tunnel_messenger.replay import _handshake_frame
        response = _handshake_frame(build_response_payload(ch, b"k"))
        ok, reply = server.verify(response)
        assert ok is False
        parsed = parse_frame(reply)
        assert parsed.payload[0] == HANDSHAKE_REJECT

    def test_malformed_response_rejected(self):
        server = ChallengeVerifier(b"k")
        ok, _ = server.verify(b"junk")
        assert ok is False
        ok2, _ = server.verify(build_frame(1, 0, 1, b"no-tag", ack=True))
        assert ok2 is False

    def test_challenge_ttl_expiry(self):
        clock = FakeClock()
        server = ChallengeVerifier(b"k", ttl=10.0, clock=clock)
        client = ClientHandshake(b"k")
        response = client.answer(_challenge_frame(server))
        clock.advance(11.0)  # challenge expires
        ok, _ = server.verify(response)
        assert ok is False

    def test_cross_client_splice_rejected(self):
        """A response computed for client A must not work with B's id."""
        server = ChallengeVerifier(b"k", rng=random.Random(5))
        challenge, _ = server.issue()
        mac = hmac_tag(b"k", challenge + b"alice")
        from dns_tunnel_messenger.replay import _handshake_frame
        # splice: alice's mac but claim to be bob
        payload = (bytes([HANDSHAKE_RESPONSE]) + challenge
                   + bytes([3]) + b"bob" + mac)
        ok, _ = server.verify(_handshake_frame(payload))
        assert ok is False

    def test_client_answer_wrong_msgid(self):
        client = ClientHandshake(b"k")
        frame = build_frame(123, 0, 1, build_challenge_payload(b"x" * 16),
                            ack=True)
        with pytest.raises(ReplayError, match="msg id"):
            client.answer(frame)

    def test_client_handle_reply_unknown_tag(self):
        client = ClientHandshake(b"k")
        frame = build_frame(HANDSHAKE_MSG_ID, 0, 1, bytes([0x7f]), ack=True)
        with pytest.raises(ReplayError, match="unknown handshake reply"):
            client.handle_reply(frame)

    def test_handshake_frame_uses_reserved_id(self):
        server = ChallengeVerifier(b"k", rng=random.Random(6))
        _, frame = server.issue()
        parsed = parse_frame(frame)
        assert parsed.msg_id == HANDSHAKE_MSG_ID
        assert parsed.ack

    def test_empty_key_rejected(self):
        with pytest.raises(ReplayError):
            ChallengeVerifier(b"")
        with pytest.raises(ReplayError):
            ClientHandshake(b"")
        with pytest.raises(ReplayError):
            ChallengeVerifier(b"k", ttl=0)

    def test_open_challenges_count(self):
        server = ChallengeVerifier(b"k", rng=random.Random(7))
        server.issue()
        server.issue()
        assert server.open_challenges == 2
