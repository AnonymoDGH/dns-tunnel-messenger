"""Tests for the shaping module: jitter profiles, scheduling, pacing."""

from __future__ import annotations

import random

import pytest

from dns_tunnel_messenger.packets import (
    RCODE_FORMERR, RCODE_NOERROR, RCODE_REFUSED, RCODE_SERVFAIL,
)
from dns_tunnel_messenger.shaping import (
    AdaptivePacer, BeaconScheduler, JitterProfile, PROFILES, ShapePlan,
    ShapingError, TokenBucket, plan_transmission,
)
from dns_tunnel_messenger.simulator import FakeClock


# ---------------------------------------------------------------------------
# JitterProfile
# ---------------------------------------------------------------------------

class TestJitterProfile:
    def test_constant_profile_exact(self):
        p = JitterProfile("constant", interval=2.0)
        assert p.delays(5) == [2.0] * 5
        assert p.mean_delay() == 2.0

    def test_uniform_profile_bounds(self):
        rng = random.Random(7)
        p = JitterProfile("uniform", interval=1.0, spread=0.5, rng=rng)
        delays = p.delays(200)
        assert all(0.5 <= d <= 1.5 for d in delays)
        assert min(delays) < 0.6 and max(delays) > 1.4  # spread is used
        assert p.mean_delay() == 1.0

    def test_poisson_profile_mean_close(self):
        rng = random.Random(11)
        p = JitterProfile("poisson", interval=0.5, rng=rng)
        delays = p.delays(4000)
        mean = sum(delays) / len(delays)
        assert abs(mean - 0.5) < 0.05
        assert all(d > 0 for d in delays)
        assert p.mean_delay() == 0.5

    def test_bursty_profile_structure(self):
        rng = random.Random(3)
        p = JitterProfile("bursty", interval=1.0, burst_size=4,
                          burst_speedup=10.0, gap_range=(5.0, 5.0), rng=rng)
        delays = p.delays(8)
        fast = 1.0 / 10.0
        # first 3 gaps are fast, 4th is the quiet gap, then repeats
        assert delays[0] == delays[1] == delays[2] == fast
        assert delays[3] == 5.0
        assert delays[4] == delays[5] == delays[6] == fast
        assert delays[7] == 5.0

    def test_bursty_mean_delay(self):
        p = JitterProfile("bursty", interval=1.0, burst_size=5,
                          burst_speedup=10.0, gap_range=(8.0, 12.0))
        # cycle: 4 fast (0.1) + 1 quiet (mean 10) over 5 queries
        assert p.mean_delay() == pytest.approx((4 * 0.1 + 10.0) / 5)

    def test_seeded_profiles_reproducible(self):
        a = JitterProfile("poisson", interval=1.0, rng=random.Random(42))
        b = JitterProfile("poisson", interval=1.0, rng=random.Random(42))
        assert a.delays(50) == b.delays(50)

    def test_unknown_profile_rejected(self):
        with pytest.raises(ShapingError, match="unknown jitter profile"):
            JitterProfile("gaussian")

    @pytest.mark.parametrize("kwargs", [
        dict(name="constant", interval=0.0),
        dict(name="constant", interval=-1.0),
        dict(name="uniform", interval=1.0, spread=1.0),
        dict(name="uniform", interval=1.0, spread=-0.1),
        dict(name="bursty", interval=1.0, burst_size=0),
        dict(name="bursty", interval=1.0, burst_speedup=0.0),
        dict(name="bursty", interval=1.0, gap_range=(0.0, 5.0)),
        dict(name="bursty", interval=1.0, gap_range=(9.0, 5.0)),
    ])
    def test_bad_parameters_rejected(self, kwargs):
        with pytest.raises(ShapingError):
            JitterProfile(**kwargs)

    def test_negative_count_rejected(self):
        p = JitterProfile("constant")
        with pytest.raises(ShapingError):
            p.delays(-1)

    def test_describe(self):
        p = JitterProfile("constant", interval=0.25)
        d = p.describe()
        assert d["profile"] == "constant"
        assert d["effective_qps"] == 4.0

    def test_profiles_registry_lists_all(self):
        assert set(PROFILES) == {"constant", "uniform", "poisson", "bursty"}


# ---------------------------------------------------------------------------
# BeaconScheduler
# ---------------------------------------------------------------------------

class TestBeaconScheduler:
    def test_constant_schedule(self):
        sched = BeaconScheduler(JitterProfile("constant", interval=1.5),
                                start=10.0)
        assert sched.schedule(4) == [10.0, 11.5, 13.0, 14.5]
        assert sched.next_timestamp == 16.0

    def test_history_and_gaps(self):
        sched = BeaconScheduler(JitterProfile("constant", interval=2.0))
        sched.schedule(3)
        assert sched.history == [0.0, 2.0, 4.0]
        assert sched.gaps() == [2.0, 2.0]
        s = sched.summary()
        assert s["beacons"] == 3.0
        assert s["mean_gap"] == 2.0

    def test_schedule_reanchor_never_goes_backwards(self):
        sched = BeaconScheduler(JitterProfile("constant", interval=1.0))
        sched.schedule(5)  # now anchored at 5.0
        ts = sched.schedule(2, start=2.0)  # start in the past: ignored
        assert ts[0] == 5.0
        ts2 = sched.schedule(2, start=100.0)  # start in the future: honored
        assert ts2[0] == 100.0

    def test_negative_start_rejected(self):
        with pytest.raises(ShapingError):
            BeaconScheduler(JitterProfile("constant"), start=-1.0)

    def test_summary_empty(self):
        sched = BeaconScheduler(JitterProfile("constant"))
        assert sched.summary() == {"beacons": 0.0}

    def test_negative_schedule_count(self):
        sched = BeaconScheduler(JitterProfile("constant"))
        with pytest.raises(ShapingError):
            sched.schedule(-2)


# ---------------------------------------------------------------------------
# TokenBucket
# ---------------------------------------------------------------------------

class TestTokenBucket:
    def test_burst_then_throttle(self):
        clock = FakeClock()
        bucket = TokenBucket(rate=2.0, capacity=3.0, clock=clock)
        assert [bucket.take() for _ in range(3)] == [True] * 3
        assert bucket.take() is False
        clock.advance(0.5)  # one token accrues at 2/s
        assert bucket.take() is True
        assert bucket.take() is False

    def test_capacity_caps_accrual(self):
        clock = FakeClock()
        bucket = TokenBucket(rate=10.0, capacity=2.0, clock=clock)
        clock.advance(1000.0)
        assert bucket.tokens == pytest.approx(2.0)

    def test_wait_time(self):
        clock = FakeClock()
        bucket = TokenBucket(rate=4.0, capacity=1.0, clock=clock)
        assert bucket.take() is True
        assert bucket.wait_time() == pytest.approx(0.25)
        clock.advance(0.1)
        assert bucket.wait_time() == pytest.approx(0.15)

    def test_stats_and_counters(self):
        clock = FakeClock()
        bucket = TokenBucket(rate=1.0, capacity=1.0, clock=clock)
        bucket.take()
        bucket.take()  # denied
        s = bucket.stats()
        assert s["taken"] == 1.0 and s["denied"] == 1.0
        assert s["rate"] == 1.0

    def test_invalid_params(self):
        with pytest.raises(ShapingError):
            TokenBucket(rate=0.0)
        with pytest.raises(ShapingError):
            TokenBucket(rate=1.0, capacity=0.5)
        bucket = TokenBucket(rate=1.0)
        with pytest.raises(ShapingError):
            bucket.take(0)
        with pytest.raises(ShapingError):
            bucket.wait_time(-1)

    def test_default_capacity_is_rate(self):
        clock = FakeClock()
        bucket = TokenBucket(rate=5.0, clock=clock)
        assert bucket.capacity == 5.0


# ---------------------------------------------------------------------------
# AdaptivePacer
# ---------------------------------------------------------------------------

class TestAdaptivePacer:
    def test_refused_triggers_exponential_backoff(self):
        pacer = AdaptivePacer(base_interval=1.0, max_interval=100.0,
                              backoff_factor=2.0)
        assert pacer.record_rcode(RCODE_REFUSED) == 2.0
        assert pacer.record_rcode(RCODE_REFUSED) == 4.0
        assert pacer.record_rcode(RCODE_SERVFAIL) == 8.0
        assert pacer.state.backoffs == 3
        assert pacer.state.refusals == 3

    def test_backoff_capped_at_max(self):
        pacer = AdaptivePacer(base_interval=1.0, max_interval=5.0,
                              backoff_factor=10.0)
        assert pacer.record_rcode(RCODE_REFUSED) == 5.0
        assert pacer.record_rcode(RCODE_REFUSED) == 5.0

    def test_timeout_uses_gentler_factor(self):
        pacer = AdaptivePacer(base_interval=1.0, timeout_factor=1.5)
        assert pacer.record_timeout() == 1.5
        assert pacer.state.failures == 1

    def test_recovery_only_every_n_successes(self):
        pacer = AdaptivePacer(base_interval=1.0, max_interval=100.0,
                              backoff_factor=2.0, recovery_factor=0.5,
                              recovery_every=3)
        pacer.record_rcode(RCODE_REFUSED)  # 2.0
        pacer.record_rcode(RCODE_NOERROR)
        pacer.record_rcode(RCODE_NOERROR)
        assert pacer.interval == 2.0  # no recovery yet
        pacer.record_rcode(RCODE_NOERROR)  # 3rd success
        assert pacer.interval == 1.0
        # never below base
        for _ in range(12):
            pacer.record_rcode(RCODE_NOERROR)
        assert pacer.interval == 1.0

    def test_other_rcodes_neutral_but_reset_streak(self):
        pacer = AdaptivePacer(base_interval=1.0, backoff_factor=2.0,
                              recovery_factor=0.5, recovery_every=2)
        pacer.record_rcode(RCODE_REFUSED)  # 2.0
        pacer.record_rcode(RCODE_NOERROR)  # streak 1
        pacer.record_rcode(RCODE_FORMERR)  # resets streak, interval kept
        pacer.record_rcode(RCODE_NOERROR)  # streak 1 again
        assert pacer.interval == 2.0

    def test_next_interval_jitter_bounds(self):
        pacer = AdaptivePacer(base_interval=1.0, jitter=0.2,
                              rng=random.Random(5))
        vals = [pacer.next_interval() for _ in range(100)]
        assert all(0.8 <= v <= 1.2 for v in vals)
        assert len(set(vals)) > 50

    def test_next_interval_no_jitter_exact(self):
        pacer = AdaptivePacer(base_interval=0.5)
        assert pacer.next_interval() == 0.5

    def test_reset(self):
        pacer = AdaptivePacer(base_interval=1.0)
        pacer.record_rcode(RCODE_REFUSED)
        pacer.reset()
        assert pacer.interval == 1.0
        assert pacer.state.backoffs == 0

    def test_state_as_dict(self):
        pacer = AdaptivePacer(base_interval=1.0)
        pacer.record_rcode(RCODE_REFUSED)
        d = pacer.state.as_dict()
        assert d["interval"] == 2.0
        assert d["last_rcode"] == "REFUSED"
        assert d["multiplier"] == 2.0

    @pytest.mark.parametrize("kwargs", [
        dict(base_interval=0.0),
        dict(base_interval=2.0, max_interval=1.0),
        dict(backoff_factor=1.0),
        dict(recovery_factor=1.0),
        dict(recovery_factor=0.0),
        dict(recovery_every=0),
        dict(jitter=1.0),
    ])
    def test_bad_params_rejected(self, kwargs):
        with pytest.raises(ShapingError):
            AdaptivePacer(**kwargs)


# ---------------------------------------------------------------------------
# plan_transmission
# ---------------------------------------------------------------------------

class TestPlanTransmission:
    def test_constant_plan(self):
        profile = JitterProfile("constant", interval=0.5)
        plan = plan_transmission(4, profile)
        assert plan.frames == 4
        assert plan.delays == [0.5] * 4
        assert plan.timestamps == [0.5, 1.0, 1.5, 2.0]
        assert plan.total_seconds == pytest.approx(2.0)
        assert plan.effective_qps == pytest.approx(2.0)
        assert plan.rate_limited is False

    def test_rate_limit_stretches_delays(self):
        profile = JitterProfile("constant", interval=0.1)
        plan = plan_transmission(3, profile, rate_limit=5.0)  # min gap 0.2
        assert plan.delays == [0.2, 0.2, 0.2]
        assert plan.rate_limited is True
        assert plan.effective_qps == pytest.approx(5.0)

    def test_rate_limit_not_needed(self):
        profile = JitterProfile("constant", interval=1.0)
        plan = plan_transmission(2, profile, rate_limit=5.0)
        assert plan.rate_limited is False
        assert plan.delays == [1.0, 1.0]

    def test_zero_frames(self):
        plan = plan_transmission(0, JitterProfile("constant"))
        assert plan.frames == 0
        assert plan.total_seconds == 0.0
        assert plan.effective_qps == 0.0
        assert plan.as_dict()["max_delay"] == 0.0

    def test_start_offset(self):
        plan = plan_transmission(2, JitterProfile("constant", interval=1.0),
                                 start=100.0)
        assert plan.timestamps == [101.0, 102.0]

    def test_bursty_plan_deterministic(self):
        a = plan_transmission(10, JitterProfile("bursty", rng=random.Random(9)))
        b = plan_transmission(10, JitterProfile("bursty", rng=random.Random(9)))
        assert a.delays == b.delays

    def test_invalid_inputs(self):
        with pytest.raises(ShapingError):
            plan_transmission(-1, JitterProfile("constant"))
        with pytest.raises(ShapingError):
            plan_transmission(1, JitterProfile("constant"), rate_limit=0.0)

    def test_as_dict_shape(self):
        plan = plan_transmission(3, JitterProfile("poisson", interval=1.0,
                                                  rng=random.Random(1)))
        d = plan.as_dict()
        assert d["frames"] == 3
        assert d["profile"] == "poisson"
        assert d["total_seconds"] > 0
        assert d["max_delay"] >= d["first_delay"] >= 0
