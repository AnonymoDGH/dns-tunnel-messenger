"""Session persistence: save and resume client state across restarts.

A long-running tunnel client keeps state that is expensive to rebuild:
which messages are still pending, which sequence numbers were already
acknowledged, message-id counters, and traffic counters. This module
serializes that state to a JSON file and restores it, so a client that
crashes or is restarted can resume instead of retransmitting everything.

File format (versioned, self-describing):

    {
      "schema": "dns-tunnel-messenger.session",
      "version": 1,
      "saved_at": <unix epoch seconds>,
      "fingerprint": <sha256 hex of the canonical state blob>,
      "state": { ... }
    }

The fingerprint covers the state blob serialized with sorted keys, so any
corruption or tampering of the state is detected on load. Loading a file
with a wrong schema tag, an unsupported version, or a bad fingerprint
raises PersistenceError rather than handing back half-broken state.

SessionState itself is a plain dataclass with dict round-trip methods;
nothing here touches the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

__all__ = [
    "SCHEMA_TAG", "SCHEMA_VERSION", "PersistenceError",
    "SessionState", "PendingMessage",
    "fingerprint_state", "save_session", "load_session",
]

#: JSON "schema" field value identifying our session files.
SCHEMA_TAG = "dns-tunnel-messenger.session"
#: Bump when the state layout changes incompatibly.
SCHEMA_VERSION = 1


class PersistenceError(ValueError):
    """Raised when session state cannot be saved, loaded, or verified."""


@dataclass
class PendingMessage:
    """One in-flight message: what was sent and what is still unacked."""

    msg_id: int
    payload_hex: str
    total: int
    acked_seqs: List[int] = field(default_factory=list)
    retransmits: int = 0

    @property
    def payload(self) -> bytes:
        return bytes.fromhex(self.payload_hex)

    @property
    def complete(self) -> bool:
        return len(self.acked_seqs) >= self.total

    def missing_seqs(self) -> List[int]:
        acked = set(self.acked_seqs)
        return [s for s in range(self.total) if s not in acked]

    def ack(self, seq: int) -> bool:
        """Record an ack; True if it was new."""
        if seq in self.acked_seqs:
            return False
        self.acked_seqs.append(seq)
        self.acked_seqs.sort()
        return True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "msg_id": self.msg_id,
            "payload_hex": self.payload_hex,
            "total": self.total,
            "acked_seqs": list(self.acked_seqs),
            "retransmits": self.retransmits,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PendingMessage":
        try:
            msg = cls(
                msg_id=int(d["msg_id"]),
                payload_hex=str(d["payload_hex"]),
                total=int(d["total"]),
                acked_seqs=[int(s) for s in d.get("acked_seqs", [])],
                retransmits=int(d.get("retransmits", 0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PersistenceError(f"malformed pending message: {exc}") from exc
        try:
            bytes.fromhex(msg.payload_hex)  # validates hex eagerly
        except ValueError as exc:
            raise PersistenceError(f"payload_hex is not valid hex: {exc}") from exc
        if msg.total < 1:
            raise PersistenceError("pending message total must be >= 1")
        if not 0 <= msg.msg_id <= 0xFFFF:
            raise PersistenceError("pending message msg_id out of range")
        if any(not 0 <= s < msg.total for s in msg.acked_seqs):
            raise PersistenceError("acked seq outside 0..total-1")
        return msg


@dataclass
class SessionState:
    """Complete resumable client session state."""

    zone: str
    client_id: str = ""
    next_msg_id: int = 1
    pending: List[PendingMessage] = field(default_factory=list)
    completed_msg_ids: List[int] = field(default_factory=list)
    queries_sent: int = 0
    bytes_sent: int = 0
    acks_received: int = 0
    retransmits: int = 0
    created_at: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "zone": self.zone,
            "client_id": self.client_id,
            "next_msg_id": self.next_msg_id,
            "pending": [m.as_dict() for m in self.pending],
            "completed_msg_ids": list(self.completed_msg_ids),
            "queries_sent": self.queries_sent,
            "bytes_sent": self.bytes_sent,
            "acks_received": self.acks_received,
            "retransmits": self.retransmits,
            "created_at": self.created_at,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SessionState":
        try:
            zone = str(d["zone"])
        except (KeyError, TypeError) as exc:
            raise PersistenceError("session state missing 'zone'") from exc
        if not zone.strip():
            raise PersistenceError("session zone must not be empty")
        try:
            return cls(
                zone=zone,
                client_id=str(d.get("client_id", "")),
                next_msg_id=int(d.get("next_msg_id", 1)),
                pending=[PendingMessage.from_dict(m)
                         for m in d.get("pending", [])],
                completed_msg_ids=[int(x) for x in d.get("completed_msg_ids", [])],
                queries_sent=int(d.get("queries_sent", 0)),
                bytes_sent=int(d.get("bytes_sent", 0)),
                acks_received=int(d.get("acks_received", 0)),
                retransmits=int(d.get("retransmits", 0)),
                created_at=float(d.get("created_at", 0.0)),
                extra=dict(d.get("extra", {})),
            )
        except (TypeError, ValueError) as exc:
            raise PersistenceError(f"malformed session state: {exc}") from exc

    def summary(self) -> Dict[str, Any]:
        """Compact human-readable summary (for the CLI)."""
        return {
            "zone": self.zone,
            "client_id": self.client_id,
            "pending_messages": len(self.pending),
            "pending_frames": sum(len(m.missing_seqs()) for m in self.pending),
            "completed_messages": len(self.completed_msg_ids),
            "queries_sent": self.queries_sent,
            "bytes_sent": self.bytes_sent,
            "acks_received": self.acks_received,
            "retransmits": self.retransmits,
        }


def fingerprint_state(state_dict: Dict[str, Any]) -> str:
    """SHA-256 hex digest of the canonical JSON form of a state dict.

    Canonical means: sorted keys, no insignificant whitespace, UTF-8.
    Two logically equal states always fingerprint identically.
    """
    blob = json.dumps(state_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_session(state: SessionState, path: str | os.PathLike,
                 now: Optional[float] = None) -> str:
    """Write session state to path atomically; returns the fingerprint.

    The file is written to a temporary sibling and renamed into place, so
    a crash mid-write never leaves a truncated session file. `now` is
    injectable for deterministic tests.
    """
    path = os.fspath(path)
    state_dict = state.as_dict()
    doc = {
        "schema": SCHEMA_TAG,
        "version": SCHEMA_VERSION,
        "saved_at": float(now if now is not None else time.time()),
        "fingerprint": fingerprint_state(state_dict),
        "state": state_dict,
    }
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".session-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=True)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return doc["fingerprint"]


def load_session(path: str | os.PathLike,
                 verify: bool = True) -> SessionState:
    """Load and verify session state from path.

    Checks, in order: file exists and is JSON; schema tag matches; version
    is supported; fingerprint matches the state blob (unless verify=False).
    Any failure raises PersistenceError with a specific message.
    """
    path = os.fspath(path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
    except FileNotFoundError as exc:
        raise PersistenceError(f"session file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise PersistenceError(f"session file is not valid JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise PersistenceError("session file root must be a JSON object")
    if doc.get("schema") != SCHEMA_TAG:
        raise PersistenceError(
            f"wrong schema tag: {doc.get('schema')!r} (expected {SCHEMA_TAG!r})"
        )
    version = doc.get("version")
    if version != SCHEMA_VERSION:
        raise PersistenceError(
            f"unsupported session version: {version!r} "
            f"(this build understands {SCHEMA_VERSION})"
        )
    state_dict = doc.get("state")
    if not isinstance(state_dict, dict):
        raise PersistenceError("session file missing 'state' object")
    if verify:
        expected = doc.get("fingerprint")
        actual = fingerprint_state(state_dict)
        if expected != actual:
            raise PersistenceError(
                f"fingerprint mismatch: file says {str(expected)[:12]}..., "
                f"state hashes to {actual[:12]}... (corrupt or tampered)"
            )
    return SessionState.from_dict(state_dict)
