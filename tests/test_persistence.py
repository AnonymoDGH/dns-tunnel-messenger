"""Tests for the persistence module: session save/load round-trips."""

from __future__ import annotations

import json

import pytest

from dns_tunnel_messenger.persistence import (
    SCHEMA_TAG, SCHEMA_VERSION, PendingMessage, PersistenceError,
    SessionState, fingerprint_state, load_session, save_session,
)


def make_state() -> SessionState:
    return SessionState(
        zone="t.example.com",
        client_id="alpha",
        next_msg_id=42,
        pending=[
            PendingMessage(msg_id=7, payload_hex=b"hello".hex(), total=3,
                           acked_seqs=[0, 2], retransmits=1),
            PendingMessage(msg_id=9, payload_hex=b"".hex(), total=1),
        ],
        completed_msg_ids=[1, 2, 3],
        queries_sent=100,
        bytes_sent=4096,
        acks_received=90,
        retransmits=4,
        created_at=1000.0,
        extra={"codec": "base32"},
    )


class TestPendingMessage:
    def test_roundtrip(self):
        m = PendingMessage(msg_id=1, payload_hex=b"abc".hex(), total=2,
                           acked_seqs=[1])
        clone = PendingMessage.from_dict(m.as_dict())
        assert clone == m
        assert clone.payload == b"abc"

    def test_complete_and_missing(self):
        m = PendingMessage(msg_id=1, payload_hex=b"x".hex(), total=3,
                           acked_seqs=[0, 2])
        assert not m.complete
        assert m.missing_seqs() == [1]
        m.ack(1)
        assert m.complete
        assert m.missing_seqs() == []

    def test_ack_dedup(self):
        m = PendingMessage(msg_id=1, payload_hex=b"".hex(), total=2)
        assert m.ack(0) is True
        assert m.ack(0) is False
        assert m.acked_seqs == [0]

    def test_ack_keeps_sorted(self):
        m = PendingMessage(msg_id=1, payload_hex=b"".hex(), total=5)
        m.ack(3)
        m.ack(1)
        assert m.acked_seqs == [1, 3]

    @pytest.mark.parametrize("bad", [
        {"msg_id": 1, "payload_hex": "zz", "total": 1},          # bad hex
        {"msg_id": 1, "payload_hex": "", "total": 0},            # total < 1
        {"msg_id": 70000, "payload_hex": "", "total": 1},        # id range
        {"msg_id": 1, "payload_hex": "", "total": 2,
         "acked_seqs": [5]},                                     # seq range
        {"payload_hex": "", "total": 1},                         # no msg_id
    ])
    def test_from_dict_rejects_bad(self, bad):
        with pytest.raises(PersistenceError):
            PendingMessage.from_dict(bad)


class TestSessionState:
    def test_dict_roundtrip(self):
        s = make_state()
        clone = SessionState.from_dict(s.as_dict())
        assert clone == s

    def test_missing_zone(self):
        with pytest.raises(PersistenceError, match="zone"):
            SessionState.from_dict({})
        with pytest.raises(PersistenceError, match="zone"):
            SessionState.from_dict({"zone": "   "})

    def test_defaults(self):
        s = SessionState.from_dict({"zone": "z.io"})
        assert s.next_msg_id == 1
        assert s.pending == []
        assert s.extra == {}

    def test_summary(self):
        s = make_state()
        summ = s.summary()
        assert summ["pending_messages"] == 2
        assert summ["pending_frames"] == 2  # msg 7 missing seq 1; msg 9 missing 0
        assert summ["completed_messages"] == 3
        assert summ["zone"] == "t.example.com"


class TestFingerprint:
    def test_deterministic_and_key_order_free(self):
        a = {"x": 1, "y": [1, 2]}
        b = {"y": [1, 2], "x": 1}
        assert fingerprint_state(a) == fingerprint_state(b)

    def test_changes_with_content(self):
        assert fingerprint_state({"x": 1}) != fingerprint_state({"x": 2})


class TestSaveLoad:
    def test_roundtrip(self, tmp_path):
        path = tmp_path / "session.json"
        fp = save_session(make_state(), path, now=1234.5)
        loaded = load_session(path)
        assert loaded == make_state()
        doc = json.loads(path.read_text())
        assert doc["schema"] == SCHEMA_TAG
        assert doc["version"] == SCHEMA_VERSION
        assert doc["saved_at"] == 1234.5
        assert doc["fingerprint"] == fp

    def test_atomic_write_replaces(self, tmp_path):
        path = tmp_path / "s.json"
        save_session(make_state(), path, now=1.0)
        state2 = make_state()
        state2.next_msg_id = 99
        save_session(state2, path, now=2.0)
        assert load_session(path).next_msg_id == 99
        # no stray temp files left behind
        leftovers = [p for p in tmp_path.iterdir() if p.name != "s.json"]
        assert leftovers == []

    def test_tampered_state_detected(self, tmp_path):
        path = tmp_path / "s.json"
        save_session(make_state(), path)
        doc = json.loads(path.read_text())
        doc["state"]["queries_sent"] = 999999
        path.write_text(json.dumps(doc))
        with pytest.raises(PersistenceError, match="fingerprint mismatch"):
            load_session(path)

    def test_verify_false_skips_fingerprint(self, tmp_path):
        path = tmp_path / "s.json"
        save_session(make_state(), path)
        doc = json.loads(path.read_text())
        doc["state"]["queries_sent"] = 5
        path.write_text(json.dumps(doc))
        loaded = load_session(path, verify=False)
        assert loaded.queries_sent == 5

    def test_wrong_schema_tag(self, tmp_path):
        path = tmp_path / "s.json"
        save_session(make_state(), path)
        doc = json.loads(path.read_text())
        doc["schema"] = "something.else"
        path.write_text(json.dumps(doc))
        with pytest.raises(PersistenceError, match="schema tag"):
            load_session(path)

    def test_wrong_version(self, tmp_path):
        path = tmp_path / "s.json"
        save_session(make_state(), path)
        doc = json.loads(path.read_text())
        doc["version"] = 99
        path.write_text(json.dumps(doc))
        with pytest.raises(PersistenceError, match="version"):
            load_session(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(PersistenceError, match="not found"):
            load_session(tmp_path / "nope.json")

    def test_not_json(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text("{{{ not json")
        with pytest.raises(PersistenceError, match="JSON"):
            load_session(path)

    def test_root_not_object(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text("[1, 2, 3]")
        with pytest.raises(PersistenceError, match="JSON object"):
            load_session(path)

    def test_missing_state_object(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text(json.dumps({"schema": SCHEMA_TAG,
                                    "version": SCHEMA_VERSION,
                                    "fingerprint": "x"}))
        with pytest.raises(PersistenceError, match="state"):
            load_session(path)

    def test_resume_scenario(self, tmp_path):
        """Simulate crash + resume: pending work survives the round trip."""
        path = tmp_path / "s.json"
        state = make_state()
        save_session(state, path)
        resumed = load_session(path)
        msg = resumed.pending[0]
        assert msg.msg_id == 7
        assert msg.missing_seqs() == [1]
        assert resumed.next_msg_id == 42
        # resume continues counters
        resumed.queries_sent += 1
        assert resumed.queries_sent == 101
