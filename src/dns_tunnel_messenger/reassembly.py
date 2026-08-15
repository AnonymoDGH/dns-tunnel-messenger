"""Out-of-order reassembly and sliding-window flow control.

DNS queries can arrive reordered (different resolver paths, retransmits,
load-balanced authoritative servers) and duplicated (client retries). This
module provides the two state machines that make a tunnel robust to both:

- ReassemblyBuffer collects (seq, payload) pairs for one message and emits
  the joined payload once every sequence number up to the declared total
  has arrived, regardless of arrival order.
- SlidingWindow is the sender-side flow controller: it caps the number of
  unacknowledged chunks in flight, tracks per-sequence transmission
  timestamps, and reports which chunks have timed out and need a
  retransmit.

Both classes accept an injectable clock so tests stay deterministic.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Set

__all__ = [
    "ReassemblyError", "IncompleteMessage", "ReassemblyBuffer",
    "SlidingWindow",
]

Clock = Callable[[], float]


class ReassemblyError(Exception):
    """Base class for reassembly protocol violations."""


class IncompleteMessage(ReassemblyError):
    """Raised when assembling a buffer that is still missing chunks."""

    def __init__(self, missing: List[int]):
        self.missing = list(missing)
        plural = "s" if len(self.missing) != 1 else ""
        super().__init__(
            f"message incomplete: missing chunk{plural} {self.missing}"
        )


class ReassemblyBuffer:
    """Collects chunks for one message until it can be reassembled.

    The buffer accepts chunks in any order, silently absorbs duplicates,
    and learns the expected chunk count either at construction time or
    later via set_total() (mirroring how a tunnel receiver learns the
    total from the first frame that carries one).
    """

    def __init__(self, expected_total: Optional[int] = None,
                 clock: Clock = time.monotonic):
        if expected_total is not None and expected_total < 1:
            raise ValueError("expected_total must be >= 1 or None")
        self.expected_total = expected_total
        self._clock = clock
        self._chunks: Dict[int, bytes] = {}
        #: How many duplicate chunk deliveries were absorbed.
        self.duplicates = 0
        #: Timestamp of the first accepted chunk (clock units).
        self.first_put_at: Optional[float] = None
        #: Timestamp of the most recent accepted chunk (clock units).
        self.last_put_at: Optional[float] = None

    # -- ingestion ---------------------------------------------------------

    def put(self, seq: int, payload: bytes) -> bool:
        """Store one chunk. Returns True if it was new, False if duplicate.

        Raises ValueError for negative sequence numbers and
        ReassemblyError when the sequence number lies beyond the declared
        total.
        """
        if seq < 0:
            raise ValueError(f"sequence number must not be negative, got {seq}")
        if self.expected_total is not None and seq >= self.expected_total:
            raise ReassemblyError(
                f"seq {seq} beyond declared total {self.expected_total}"
            )
        now = self._clock()
        if self.first_put_at is None:
            self.first_put_at = now
        self.last_put_at = now
        if seq in self._chunks:
            self.duplicates += 1
            return False
        self._chunks[seq] = bytes(payload)
        return True

    def set_total(self, total: int) -> None:
        """Declare the expected chunk count, if not already known.

        Raises ReassemblyError on a conflicting total or when
        already-stored chunks would fall outside the new bound.
        """
        if total < 1:
            raise ReassemblyError(f"total must be >= 1, got {total}")
        if self.expected_total is None:
            if self._chunks and max(self._chunks) >= total:
                raise ReassemblyError(
                    f"total {total} conflicts with stored seq {max(self._chunks)}"
                )
            self.expected_total = total
        elif self.expected_total != total:
            raise ReassemblyError(
                f"conflicting totals: {self.expected_total} vs {total}"
            )

    # -- queries -----------------------------------------------------------

    def __contains__(self, seq: int) -> bool:
        return seq in self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    def is_complete(self) -> bool:
        """True when every seq in 0..total-1 has been stored."""
        if self.expected_total is None:
            return False
        return len(self._chunks) == self.expected_total

    def missing(self) -> List[int]:
        """Sorted list of sequence numbers not yet stored.

        Empty when the total is unknown (nothing to compare against).
        """
        if self.expected_total is None:
            return []
        return [seq for seq in range(self.expected_total) if seq not in self._chunks]

    def progress(self) -> float:
        """Fraction of the message received, in [0.0, 1.0]."""
        if not self.expected_total:
            return 0.0
        return len(self._chunks) / self.expected_total

    def gap_count(self) -> int:
        """Number of holes in the received sequence space."""
        return len(self.missing())

    # -- output ------------------------------------------------------------

    def assemble(self) -> bytes:
        """Join all chunks in sequence order.

        Raises IncompleteMessage (carrying the missing seq list) until the
        buffer is complete.
        """
        if not self.is_complete():
            raise IncompleteMessage(self.missing())
        return b"".join(self._chunks[seq] for seq in range(self.expected_total))

    def stats(self) -> dict:
        """Snapshot of buffer counters for telemetry and tests."""
        return {
            "expected_total": self.expected_total,
            "received": len(self._chunks),
            "duplicates": self.duplicates,
            "missing": len(self.missing()),
            "progress": self.progress(),
            "complete": self.is_complete(),
            "first_put_at": self.first_put_at,
            "last_put_at": self.last_put_at,
        }


class SlidingWindow:
    """Fixed-size sender window with per-seq ACKs and retransmit timing.

    The window covers sequence numbers base .. base + size - 1. The sender
    claims the next number inside the window with claim(), records the
    transmission time with mark_sent(), and retires numbers through ack().
    The window slides forward whenever the base sequence is acknowledged;
    out-of-order ACKs are remembered so a late base ACK can jump the window
    past a whole acknowledged prefix.

    The clock is injectable for deterministic tests; explicit now
    arguments override it per call.
    """

    def __init__(self, size: int = 8, clock: Clock = time.monotonic):
        if size < 1:
            raise ValueError(f"window size must be >= 1, got {size}")
        self.size = size
        #: Oldest unacknowledged sequence number.
        self.base = 0
        #: Next sequence number to be claimed.
        self.next_seq = 0
        #: Total retransmissions performed (updated by mark_retransmit).
        self.retransmits = 0
        #: ACKs ignored because they were stale, duplicate, or ahead.
        self.acks_ignored = 0
        self._clock = clock
        self._unacked: Dict[int, float] = {}   # seq -> last transmit time
        self._acked: Set[int] = set()          # acked ahead of base

    # -- sending -----------------------------------------------------------

    def now(self) -> float:
        """Current time according to the window's clock."""
        return self._clock()

    def can_send(self) -> bool:
        """True while the window still has an unclaimed slot."""
        return self.next_seq < self.base + self.size

    def free_slots(self) -> int:
        """How many more sequences may be claimed right now."""
        return max(0, self.base + self.size - self.next_seq)

    def claim(self) -> Optional[int]:
        """Reserve and return the next sequence number, or None if full."""
        if not self.can_send():
            return None
        seq = self.next_seq
        self.next_seq += 1
        return seq

    def mark_sent(self, seq: int, now: Optional[float] = None) -> None:
        """Record that seq went on the wire at time now."""
        if not (self.base <= seq < self.next_seq):
            raise ValueError(
                f"seq {seq} outside active window [{self.base}, {self.next_seq})"
            )
        if seq in self._acked:
            raise ValueError(f"seq {seq} already acknowledged")
        self._unacked[seq] = self.now() if now is None else now

    # -- acknowledging -----------------------------------------------------

    def ack(self, seq: int) -> bool:
        """Acknowledge one sequence number.

        Returns True when the ACK was new and inside the window. Duplicate,
        stale (below base), and ahead-of-window ACKs are counted in
        acks_ignored and return False. When the base sequence is
        acknowledged the window slides over every contiguously acknowledged
        number.
        """
        if seq < self.base or seq >= self.next_seq or seq in self._acked:
            self.acks_ignored += 1
            return False
        self._acked.add(seq)
        self._unacked.pop(seq, None)
        while self.base in self._acked:
            self._acked.discard(self.base)
            self.base += 1
        return True

    # -- retransmission ----------------------------------------------------

    def in_flight(self) -> int:
        """Chunks sent but not yet acknowledged."""
        return len(self._unacked)

    def pending_acks(self) -> List[int]:
        """Sorted sequence numbers still awaiting an ACK."""
        return sorted(self._unacked)

    def expired(self, rto: float, now: Optional[float] = None) -> List[int]:
        """Sorted in-flight sequences whose last send is >= rto old."""
        moment = self.now() if now is None else now
        return sorted(
            seq for seq, sent_at in self._unacked.items()
            if moment - sent_at >= rto
        )

    def mark_retransmit(self, seq: int, now: Optional[float] = None) -> None:
        """Refresh the transmit timestamp of seq after a retransmit."""
        if seq not in self._unacked:
            raise ValueError(f"seq {seq} is not in flight")
        self._unacked[seq] = self.now() if now is None else now
        self.retransmits += 1

    # -- completion --------------------------------------------------------

    def is_complete(self, total: int) -> bool:
        """True once every sequence below total is acknowledged."""
        return self.base >= total

    def stats(self) -> dict:
        """Snapshot of window counters for telemetry and tests."""
        return {
            "size": self.size,
            "base": self.base,
            "next_seq": self.next_seq,
            "in_flight": self.in_flight(),
            "free_slots": self.free_slots(),
            "retransmits": self.retransmits,
            "acks_ignored": self.acks_ignored,
        }
