"""Tests for reassembly buffers and the sliding window."""

import pytest

from dns_tunnel_messenger.reassembly import (
    IncompleteMessage, ReassemblyBuffer, ReassemblyError, SlidingWindow,
)


class FakeClock:
    """Deterministic manually-advanced clock."""

    def __init__(self, start: float = 0.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


class TestReassemblyBuffer:
    def test_in_order(self):
        buf = ReassemblyBuffer(expected_total=3)
        assert buf.put(0, b"he")
        assert buf.put(1, b"llo")
        assert not buf.is_complete()
        assert buf.put(2, b"!")
        assert buf.is_complete()
        assert buf.assemble() == b"hello!"

    def test_out_of_order(self):
        buf = ReassemblyBuffer(expected_total=4)
        for seq, chunk in [(2, b"c"), (0, b"a"), (3, b"d"), (1, b"b")]:
            buf.put(seq, chunk)
        assert buf.assemble() == b"abcd"

    def test_duplicates_absorbed(self):
        buf = ReassemblyBuffer(expected_total=2)
        assert buf.put(0, b"x")
        assert not buf.put(0, b"x")
        assert not buf.put(0, b"DIFFERENT")  # first copy wins
        buf.put(1, b"y")
        assert buf.duplicates == 2
        assert buf.assemble() == b"xy"

    def test_missing_and_progress(self):
        buf = ReassemblyBuffer(expected_total=5)
        buf.put(0, b"a")
        buf.put(3, b"d")
        assert buf.missing() == [1, 2, 4]
        assert buf.gap_count() == 3
        assert buf.progress() == pytest.approx(0.4)
        assert not buf.is_complete()

    def test_assemble_incomplete_raises(self):
        buf = ReassemblyBuffer(expected_total=3)
        buf.put(1, b"b")
        with pytest.raises(IncompleteMessage) as excinfo:
            buf.assemble()
        assert excinfo.value.missing == [0, 2]
        assert "0" in str(excinfo.value)

    def test_total_learned_late(self):
        buf = ReassemblyBuffer()
        buf.put(1, b"b")
        buf.put(0, b"a")
        assert not buf.is_complete()  # total unknown
        assert buf.missing() == []
        buf.set_total(2)
        assert buf.is_complete()
        assert buf.assemble() == b"ab"

    def test_set_total_conflicts(self):
        buf = ReassemblyBuffer(expected_total=3)
        with pytest.raises(ReassemblyError):
            buf.set_total(4)
        late = ReassemblyBuffer()
        late.put(5, b"x")
        with pytest.raises(ReassemblyError):
            late.set_total(3)
        with pytest.raises(ReassemblyError):
            late.set_total(0)

    def test_seq_beyond_total_rejected(self):
        buf = ReassemblyBuffer(expected_total=2)
        with pytest.raises(ReassemblyError):
            buf.put(2, b"nope")
        with pytest.raises(ValueError):
            buf.put(-1, b"nope")

    def test_contains_and_len(self):
        buf = ReassemblyBuffer(expected_total=3)
        buf.put(1, b"b")
        assert 1 in buf and 0 not in buf
        assert len(buf) == 1

    def test_stats_snapshot(self):
        clock = FakeClock(10.0)
        buf = ReassemblyBuffer(expected_total=2, clock=clock)
        buf.put(0, b"a")
        clock.advance(1.5)
        buf.put(0, b"a")
        stats = buf.stats()
        assert stats["received"] == 1
        assert stats["duplicates"] == 1
        assert stats["missing"] == 1
        assert stats["progress"] == pytest.approx(0.5)
        assert stats["complete"] is False
        assert stats["first_put_at"] == 10.0
        assert stats["last_put_at"] == 11.5

    def test_invalid_expected_total(self):
        with pytest.raises(ValueError):
            ReassemblyBuffer(expected_total=0)

    def test_empty_chunks_supported(self):
        buf = ReassemblyBuffer(expected_total=1)
        buf.put(0, b"")
        assert buf.assemble() == b""


class TestSlidingWindow:
    def test_claim_until_full(self):
        win = SlidingWindow(size=3)
        assert [win.claim() for _ in range(3)] == [0, 1, 2]
        assert win.claim() is None
        assert win.can_send() is False
        assert win.free_slots() == 0

    def test_ack_slides_window(self):
        win = SlidingWindow(size=2)
        for seq in (0, 1):
            win.claim()
            win.mark_sent(seq, now=float(seq))
        assert win.ack(0)
        assert win.base == 1
        assert win.can_send()
        assert win.claim() == 2

    def test_out_of_order_acks_jump_base(self):
        win = SlidingWindow(size=4)
        for seq in range(4):
            win.claim()
            win.mark_sent(seq, now=0.0)
        assert win.ack(1)
        assert win.ack(2)
        assert win.base == 0  # still waiting on 0
        assert win.ack(0)
        assert win.base == 3  # jumped over the acked prefix
        assert win.free_slots() == 3

    def test_duplicate_and_stale_acks_ignored(self):
        win = SlidingWindow(size=2)
        win.claim()
        win.mark_sent(0, now=0.0)
        assert win.ack(0)
        assert not win.ack(0)   # duplicate
        assert not win.ack(99)  # ahead of anything claimed
        assert win.acks_ignored == 2

    def test_expired_detection(self):
        clock = FakeClock()
        win = SlidingWindow(size=3, clock=clock)
        for seq in range(3):
            win.claim()
            win.mark_sent(seq)
        clock.advance(0.4)
        assert win.expired(rto=0.5) == []
        clock.advance(0.2)
        assert win.expired(rto=0.5) == [0, 1, 2]

    def test_retransmit_refreshes_timer(self):
        clock = FakeClock()
        win = SlidingWindow(size=2, clock=clock)
        win.claim()
        win.mark_sent(0)
        clock.advance(1.0)
        assert win.expired(rto=0.5) == [0]
        win.mark_retransmit(0)
        assert win.expired(rto=0.5) == []
        assert win.retransmits == 1
        clock.advance(1.0)
        assert win.expired(rto=0.5) == [0]

    def test_mark_sent_outside_window_raises(self):
        win = SlidingWindow(size=2)
        with pytest.raises(ValueError):
            win.mark_sent(0)  # never claimed
        win.claim()
        win.mark_sent(0, now=0.0)
        with pytest.raises(ValueError):
            win.mark_sent(5)

    def test_mark_retransmit_not_in_flight(self):
        win = SlidingWindow(size=1)
        with pytest.raises(ValueError):
            win.mark_retransmit(0)

    def test_in_flight_and_pending(self):
        win = SlidingWindow(size=4)
        for seq in range(3):
            win.claim()
            win.mark_sent(seq, now=0.0)
        assert win.in_flight() == 3
        assert win.pending_acks() == [0, 1, 2]
        win.ack(1)
        assert win.pending_acks() == [0, 2]

    def test_is_complete(self):
        win = SlidingWindow(size=2)
        total = 5
        seq = win.claim()
        while seq is not None and not win.is_complete(total):
            win.mark_sent(seq, now=0.0)
            win.ack(seq)
            seq = win.claim()
        # drive remaining
        while not win.is_complete(total):
            seq = win.claim()
            assert seq is not None
            win.mark_sent(seq, now=0.0)
            win.ack(seq)
        assert win.base == total

    def test_invalid_size(self):
        with pytest.raises(ValueError):
            SlidingWindow(size=0)

    def test_stats(self):
        win = SlidingWindow(size=3)
        win.claim()
        win.mark_sent(0, now=0.0)
        stats = win.stats()
        assert stats["size"] == 3
        assert stats["in_flight"] == 1
        assert stats["free_slots"] == 2
        assert stats["base"] == 0
        assert stats["next_seq"] == 1

    def test_now_uses_clock(self):
        clock = FakeClock(42.0)
        win = SlidingWindow(size=1, clock=clock)
        assert win.now() == 42.0
        clock.advance(1.0)
        assert win.now() == 43.0
