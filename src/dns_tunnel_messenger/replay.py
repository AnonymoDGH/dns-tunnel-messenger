"""Replay protection: nonce ledger, timestamp windows, challenge-response.

A passive attacker who records tunnel queries can re-inject them later to
duplicate messages or to re-trigger server actions. This module provides
three independent defenses that compose:

- NonceLedger: remembers every nonce (or message digest) it has seen and
  rejects repeats. The ledger is bounded: entries expire after a TTL and
  the oldest entries are evicted past a capacity, so memory stays flat on
  a long-running server.
- TimestampWindow: accepts a sender timestamp only if it lies within
  +/- window seconds of the receiver's clock, bounding the lifetime of a
  recorded packet.
- Challenge-response handshake: before accepting data, the server issues
  a random challenge; the client must answer with an HMAC over the
  challenge under the shared key. Handshake payloads ride inside ordinary
  ACK-flagged frames addressed to the reserved handshake message id, so
  no wire format changes were needed.

All time comes from injectable clocks and all randomness from injectable
random.Random instances, keeping tests deterministic.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import random
import struct
import time
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

from .crypto import TAG_SIZE, hmac_tag, verify_tag
from .framing import build_frame, parse_frame

__all__ = [
    "ReplayError", "NonceLedger", "TimestampWindow",
    "CHALLENGE_SIZE", "HANDSHAKE_MSG_ID",
    "HANDSHAKE_CHALLENGE", "HANDSHAKE_RESPONSE", "HANDSHAKE_ACCEPT",
    "HANDSHAKE_REJECT",
    "build_challenge", "build_challenge_payload", "parse_challenge_payload",
    "build_response_payload", "parse_response_payload",
    "build_accept_payload", "build_reject_payload",
    "ChallengeVerifier", "ClientHandshake",
    "digest_nonce",
]

Clock = Callable[[], float]

#: Bytes in a handshake challenge.
CHALLENGE_SIZE = 16
#: Reserved message id for handshake frames (never used for data).
HANDSHAKE_MSG_ID = 0xFFFF

# Handshake payload type tags (first byte of the frame payload).
HANDSHAKE_CHALLENGE = 0x01   # server -> client: here is a challenge
HANDSHAKE_RESPONSE = 0x02    # client -> server: HMAC(challenge)
HANDSHAKE_ACCEPT = 0x03      # server -> client: handshake ok
HANDSHAKE_REJECT = 0x04      # server -> client: handshake failed


class ReplayError(ValueError):
    """Raised when a packet fails replay protection."""


def digest_nonce(data: bytes) -> bytes:
    """Derive a stable 16-byte nonce from arbitrary frame bytes.

    Frames that do not carry an explicit nonce can still be replay-checked
    by ledgering the first half of their SHA-256 digest.
    """
    return hashlib.sha256(bytes(data)).digest()[:16]


# ---------------------------------------------------------------------------
# Nonce ledger
# ---------------------------------------------------------------------------

class NonceLedger:
    """Bounded, TTL-expiring set of seen nonces.

    check(nonce) reports whether a nonce is fresh without recording it;
    record(nonce) marks it seen (raising ReplayError if it was already
    seen). check_and_record() does both atomically and returns True for a
    fresh nonce, False for a replay — the convenient path for servers.

    Expiry: entries older than `ttl` seconds (injectable clock) are
    dropped lazily on every operation; once the ledger still exceeds
    `capacity`, the oldest entries are evicted. A replay of a nonce that
    already expired is accepted again — TTL must therefore exceed any
    realistic attacker recording window.
    """

    def __init__(self, ttl: float = 300.0, capacity: int = 10000,
                 clock: Clock | None = None):
        if ttl <= 0:
            raise ReplayError("ttl must be > 0")
        if capacity < 1:
            raise ReplayError("capacity must be >= 1")
        self.ttl = float(ttl)
        self.capacity = int(capacity)
        self.clock: Clock = clock if clock is not None else time.monotonic
        self._seen: "OrderedDict[bytes, float]" = OrderedDict()
        self.replays_blocked = 0
        self.evicted = 0

    def _prune(self) -> None:
        now = self.clock()
        cutoff = now - self.ttl
        while self._seen:
            nonce, ts = next(iter(self._seen.items()))
            if ts >= cutoff:
                break
            self._seen.popitem(last=False)
            self.evicted += 1
        while len(self._seen) > self.capacity:
            self._seen.popitem(last=False)
            self.evicted += 1

    def check(self, nonce: bytes) -> bool:
        """True if the nonce has NOT been seen within the TTL window."""
        nonce = bytes(nonce)
        if not nonce:
            raise ReplayError("nonce must not be empty")
        self._prune()
        return nonce not in self._seen

    def record(self, nonce: bytes) -> None:
        """Mark a nonce seen; raises ReplayError on a repeat."""
        if not self.check(nonce):
            self.replays_blocked += 1
            raise ReplayError("replayed nonce rejected")
        self._seen[bytes(nonce)] = self.clock()

    def check_and_record(self, nonce: bytes) -> bool:
        """Record the nonce; True if fresh, False if it was a replay."""
        try:
            self.record(nonce)
            return True
        except ReplayError:
            return False

    def __contains__(self, nonce: bytes) -> bool:
        self._prune()
        return bytes(nonce) in self._seen

    def __len__(self) -> int:
        self._prune()
        return len(self._seen)

    def stats(self) -> Dict[str, float]:
        return {"entries": float(len(self)), "ttl": self.ttl,
                "capacity": float(self.capacity),
                "replays_blocked": float(self.replays_blocked),
                "evicted": float(self.evicted)}


# ---------------------------------------------------------------------------
# Timestamp window
# ---------------------------------------------------------------------------

class TimestampWindow:
    """Validates sender timestamps against a +/- window.

    accept(timestamp, now) is True when |now - timestamp| <= window,
    tolerating the usual clock skew between tunnel endpoints. Timestamps
    are float seconds; the wire encoding helper pack_timestamp() uses a
    big-endian double.
    """

    def __init__(self, window: float = 30.0):
        if window <= 0:
            raise ReplayError("window must be > 0")
        self.window = float(window)
        self.accepted = 0
        self.rejected = 0

    def accept(self, timestamp: float, now: float) -> bool:
        """True if timestamp falls within the window around now."""
        ok = abs(now - float(timestamp)) <= self.window
        if ok:
            self.accepted += 1
        else:
            self.rejected += 1
        return ok

    def check(self, timestamp: float, now: float) -> None:
        """Like accept() but raises ReplayError on a stale timestamp."""
        if not self.accept(timestamp, now):
            drift = abs(now - float(timestamp))
            raise ReplayError(
                f"timestamp outside window: drift {drift:.1f}s > {self.window}s"
            )

    def stats(self) -> Dict[str, float]:
        return {"window": self.window, "accepted": float(self.accepted),
                "rejected": float(self.rejected)}


def pack_timestamp(ts: float) -> bytes:
    """Encode a timestamp as 8 big-endian bytes (wire helper)."""
    return struct.pack(">d", float(ts))


def unpack_timestamp(data: bytes) -> float:
    """Decode bytes produced by pack_timestamp()."""
    if len(data) != 8:
        raise ReplayError("timestamp must be exactly 8 bytes")
    return struct.unpack(">d", data)[0]


# ---------------------------------------------------------------------------
# Challenge-response handshake
# ---------------------------------------------------------------------------

def build_challenge(rng: Optional[random.Random] = None) -> bytes:
    """Draw a fresh CHALLENGE_SIZE-byte challenge (seedable for tests)."""
    if rng is not None:
        return bytes(rng.randrange(256) for _ in range(CHALLENGE_SIZE))
    return os.urandom(CHALLENGE_SIZE)


def build_challenge_payload(challenge: bytes) -> bytes:
    """Server->client payload: type tag + challenge."""
    challenge = bytes(challenge)
    if len(challenge) != CHALLENGE_SIZE:
        raise ReplayError(f"challenge must be {CHALLENGE_SIZE} bytes")
    return bytes([HANDSHAKE_CHALLENGE]) + challenge


def parse_challenge_payload(payload: bytes) -> bytes:
    """Extract the challenge from a HANDSHAKE_CHALLENGE payload."""
    payload = bytes(payload)
    if not payload or payload[0] != HANDSHAKE_CHALLENGE:
        raise ReplayError("not a challenge payload")
    if len(payload) != 1 + CHALLENGE_SIZE:
        raise ReplayError("challenge payload has wrong length")
    return payload[1:]


def build_response_payload(challenge: bytes, key: bytes,
                           client_id: bytes = b"") -> bytes:
    """Client->server payload: tag + challenge + HMAC(key, challenge|client_id).

    Binding the client_id into the MAC stops one client's response from
    being replayed against another client's challenge session.
    """
    challenge = bytes(challenge)
    if len(challenge) != CHALLENGE_SIZE:
        raise ReplayError(f"challenge must be {CHALLENGE_SIZE} bytes")
    mac = hmac_tag(bytes(key), challenge + bytes(client_id))
    return (bytes([HANDSHAKE_RESPONSE]) + challenge
            + bytes([len(client_id)]) + bytes(client_id) + mac)


def parse_response_payload(payload: bytes) -> Tuple[bytes, bytes, bytes]:
    """Split a HANDSHAKE_RESPONSE payload into (challenge, client_id, mac)."""
    payload = bytes(payload)
    if not payload or payload[0] != HANDSHAKE_RESPONSE:
        raise ReplayError("not a response payload")
    if len(payload) < 2 + CHALLENGE_SIZE:
        raise ReplayError("response payload too short")
    challenge = payload[1:1 + CHALLENGE_SIZE]
    id_len = payload[1 + CHALLENGE_SIZE]
    rest = payload[2 + CHALLENGE_SIZE:]
    if len(rest) < id_len + TAG_SIZE:
        raise ReplayError("response payload truncated")
    client_id = rest[:id_len]
    mac = rest[id_len:id_len + TAG_SIZE]
    return challenge, client_id, mac


def build_accept_payload() -> bytes:
    """Server->client payload confirming a successful handshake."""
    return bytes([HANDSHAKE_ACCEPT])


def build_reject_payload(reason: str = "") -> bytes:
    """Server->client payload rejecting a handshake (optional reason)."""
    reason_bytes = reason.encode("utf-8")[:200]
    return bytes([HANDSHAKE_REJECT]) + reason_bytes


def _handshake_frame(payload: bytes) -> bytes:
    """Wrap a handshake payload in a frame under the reserved msg id.

    Handshake frames use the ACK flag with seq=0/total=1 so they parse
    with the existing framing code, but their reserved msg_id keeps them
    out of any reassembly buffer.
    """
    return build_frame(HANDSHAKE_MSG_ID, seq=0, total=1, payload=payload,
                       ack=True)


class ChallengeVerifier:
    """Server side of the challenge-response handshake.

    issue() creates a challenge for a client and remembers it; verify()
    checks the client's response MAC and that the echoed challenge is the
    one actually issued (defeating cross-session splicing). Each challenge
    is single-use: verifying consumes it.
    """

    def __init__(self, key: bytes, rng: Optional[random.Random] = None,
                 ttl: float = 60.0, clock: Clock | None = None):
        if not key:
            raise ReplayError("handshake needs a non-empty key")
        if ttl <= 0:
            raise ReplayError("ttl must be > 0")
        self.key = bytes(key)
        self.rng = rng
        self.ttl = float(ttl)
        self.clock: Clock = clock if clock is not None else time.monotonic
        self._open: Dict[bytes, float] = {}
        self.verified = 0
        self.rejected = 0

    def issue(self) -> Tuple[bytes, bytes]:
        """Create a challenge; returns (challenge, frame bytes to send)."""
        self._prune()
        challenge = build_challenge(self.rng)
        while challenge in self._open:  # pragma: no cover - 2^-128 odds
            challenge = build_challenge(self.rng)
        self._open[challenge] = self.clock()
        return challenge, _handshake_frame(build_challenge_payload(challenge))

    def verify(self, frame: bytes) -> Tuple[bool, bytes]:
        """Check a client response frame.

        Returns (ok, reply_frame_bytes). The reply is an ACCEPT frame on
        success and a REJECT frame otherwise; both ride the reserved
        handshake msg id.
        """
        self._prune()
        try:
            parsed = parse_frame(bytes(frame))
            challenge, client_id, mac = parse_response_payload(parsed.payload)
        except Exception:
            self.rejected += 1
            return False, _handshake_frame(build_reject_payload("malformed"))
        if challenge not in self._open:
            self.rejected += 1
            return False, _handshake_frame(build_reject_payload("unknown challenge"))
        del self._open[challenge]  # single use
        expected = hmac_tag(self.key, challenge + client_id)
        if hmac.compare_digest(expected, mac):
            self.verified += 1
            return True, _handshake_frame(build_accept_payload())
        self.rejected += 1
        return False, _handshake_frame(build_reject_payload("bad mac"))

    def _prune(self) -> None:
        cutoff = self.clock() - self.ttl
        stale = [c for c, ts in self._open.items() if ts < cutoff]
        for c in stale:
            del self._open[c]

    @property
    def open_challenges(self) -> int:
        self._prune()
        return len(self._open)

    def stats(self) -> Dict[str, float]:
        return {"open": float(self.open_challenges),
                "verified": float(self.verified),
                "rejected": float(self.rejected)}


class ClientHandshake:
    """Client side of the challenge-response handshake.

    Feed it the server's challenge frame; answer() returns the response
    frame bytes. The client keeps the challenge it answered so it can
    recognize the server's ACCEPT/REJECT.
    """

    def __init__(self, key: bytes, client_id: bytes = b""):
        if not key:
            raise ReplayError("handshake needs a non-empty key")
        self.key = bytes(key)
        self.client_id = bytes(client_id)
        self.pending_challenge: Optional[bytes] = None
        self.accepted = False
        self.rejected = False

    def answer(self, challenge_frame: bytes) -> bytes:
        """Parse a server challenge frame and build the response frame."""
        parsed = parse_frame(bytes(challenge_frame))
        if parsed.msg_id != HANDSHAKE_MSG_ID:
            raise ReplayError("challenge frame has wrong msg id")
        challenge = parse_challenge_payload(parsed.payload)
        self.pending_challenge = challenge
        return _handshake_frame(
            build_response_payload(challenge, self.key, self.client_id)
        )

    def handle_reply(self, reply_frame: bytes) -> bool:
        """Interpret the server's ACCEPT/REJECT; True when accepted."""
        parsed = parse_frame(bytes(reply_frame))
        if parsed.msg_id != HANDSHAKE_MSG_ID or not parsed.payload:
            raise ReplayError("not a handshake reply frame")
        tag = parsed.payload[0]
        if tag == HANDSHAKE_ACCEPT:
            self.accepted = True
            return True
        if tag == HANDSHAKE_REJECT:
            self.rejected = True
            return False
        raise ReplayError(f"unknown handshake reply tag {tag:#04x}")
