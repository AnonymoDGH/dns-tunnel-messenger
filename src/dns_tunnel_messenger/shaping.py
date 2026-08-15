"""Traffic shaping: beacon scheduling, adaptive pacing, and backoff.

A tunnel that hammers the resolver at a constant rate is trivially
detectable. This module provides the sending-side pacing machinery:

- JitterProfile: draws inter-query delays from one of several statistical
  profiles (constant, uniform, poisson, bursty), all seedable so tests
  and replays are deterministic.
- BeaconScheduler: turns a profile into a concrete send timetable and
  keeps a history of actual send timestamps for later analysis.
- TokenBucket: the classic leaky rate limiter used to cap queries per
  second regardless of the profile's wishes.
- AdaptivePacer: watches resolver feedback (RCODEs and timeouts) and
  stretches or shrinks the inter-query interval: exponential backoff on
  RCODE_REFUSED / SERVFAIL, slow multiplicative recovery on success.
- plan_transmission(): computes a full transmission plan (delays,
  cumulative timestamps, estimated completion) for a given frame count,
  which the CLI's `shape-plan` subcommand prints.

Everything is pure standard library; time comes from an injectable clock
and randomness from an injectable random.Random, so no test ever sleeps
for real.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .packets import (
    RCODE_NAMES, RCODE_NOERROR, RCODE_REFUSED, RCODE_SERVFAIL,
)

__all__ = [
    "ShapingError", "JitterProfile", "PROFILES",
    "BeaconScheduler", "TokenBucket", "AdaptivePacer",
    "ShapePlan", "plan_transmission",
]

Clock = Callable[[], float]


class ShapingError(ValueError):
    """Raised for invalid shaping parameters."""


# ---------------------------------------------------------------------------
# Jitter profiles
# ---------------------------------------------------------------------------

class JitterProfile:
    """Draws inter-query delays from a named statistical profile.

    Supported profiles:

    =========  ============================================================
    constant   every delay is exactly `interval` seconds.
    uniform    delay uniform in [interval * (1 - spread), interval * (1 + spread)].
    poisson    exponentially distributed delays with mean `interval`
               (i.e. query arrivals form a Poisson process).
    bursty     alternates active bursts of `burst_size` fast queries
               (spacing `interval / burst_speedup`) with quiet gaps drawn
               uniformly from [gap_min, gap_max] multiples of `interval`.
    =========  ============================================================

    All randomness comes from the seeded `rng`, so a given seed always
    produces the same delay stream.
    """

    NAMES = ("constant", "uniform", "poisson", "bursty")

    def __init__(self, name: str = "constant", interval: float = 1.0,
                 spread: float = 0.25, burst_size: int = 5,
                 burst_speedup: float = 10.0,
                 gap_range: Sequence[float] = (8.0, 24.0),
                 rng: Optional[random.Random] = None):
        name = name.strip().lower()
        if name not in self.NAMES:
            raise ShapingError(
                f"unknown jitter profile {name!r}; choose from: {', '.join(self.NAMES)}"
            )
        if interval <= 0:
            raise ShapingError("interval must be > 0")
        if name == "uniform" and not 0.0 <= spread < 1.0:
            raise ShapingError("uniform spread must be in [0, 1)")
        if name == "bursty":
            if burst_size < 1:
                raise ShapingError("burst_size must be >= 1")
            if burst_speedup <= 0:
                raise ShapingError("burst_speedup must be > 0")
            lo, hi = float(gap_range[0]), float(gap_range[1])
            if lo <= 0 or hi < lo:
                raise ShapingError("gap_range must satisfy 0 < lo <= hi")
        self.name = name
        self.interval = float(interval)
        self.spread = float(spread)
        self.burst_size = int(burst_size)
        self.burst_speedup = float(burst_speedup)
        self.gap_range = (float(gap_range[0]), float(gap_range[1]))
        self.rng = rng if rng is not None else random.Random()
        self._burst_left = 0

    def next_delay(self) -> float:
        """Draw the next inter-query delay in seconds."""
        if self.name == "constant":
            return self.interval
        if self.name == "uniform":
            lo = self.interval * (1.0 - self.spread)
            hi = self.interval * (1.0 + self.spread)
            return self.rng.uniform(lo, hi)
        if self.name == "poisson":
            # expovariate with mean == interval; guard against a zero draw.
            return max(self.rng.expovariate(1.0 / self.interval), 1e-9)
        # bursty
        if self._burst_left > 0:
            self._burst_left -= 1
            if self._burst_left == 0:
                lo, hi = self.gap_range
                return self.interval * self.rng.uniform(lo, hi)
            return self.interval / self.burst_speedup
        self._burst_left = self.burst_size - 1
        return self.interval / self.burst_speedup

    def delays(self, count: int) -> List[float]:
        """Draw `count` delays as a list."""
        if count < 0:
            raise ShapingError("count must not be negative")
        return [self.next_delay() for _ in range(count)]

    def mean_delay(self) -> float:
        """Analytic mean delay of the profile (for planning estimates)."""
        if self.name == "constant":
            return self.interval
        if self.name == "uniform":
            return self.interval
        if self.name == "poisson":
            return self.interval
        # bursty: (burst_size - 1) fast gaps + one quiet gap per cycle,
        # averaged over burst_size queries.
        lo, hi = self.gap_range
        quiet = self.interval * (lo + hi) / 2.0
        fast = self.interval / self.burst_speedup
        return ((self.burst_size - 1) * fast + quiet) / self.burst_size

    def describe(self) -> Dict[str, object]:
        """Machine-readable parameter summary."""
        return {
            "profile": self.name,
            "interval": self.interval,
            "mean_delay": round(self.mean_delay(), 6),
            "effective_qps": round(1.0 / self.mean_delay(), 6),
        }


#: Registry of profile names for validation and CLI choices.
PROFILES: tuple = JitterProfile.NAMES


# ---------------------------------------------------------------------------
# Beacon scheduler
# ---------------------------------------------------------------------------

class BeaconScheduler:
    """Turns a jitter profile into a send timetable.

    The scheduler is stateful: next_time() advances the internal clock
    position by one profile delay (clamped to never go backwards), and
    every emitted timestamp is recorded in `history` so tests and the
    stats module can inspect the realized cadence.
    """

    def __init__(self, profile: JitterProfile, start: float = 0.0):
        if start < 0:
            raise ShapingError("start must be >= 0")
        self.profile = profile
        self._next = float(start)
        self.history: List[float] = []

    @property
    def next_timestamp(self) -> float:
        """When the next beacon should fire (without consuming it)."""
        return self._next

    def next_time(self) -> float:
        """Consume and return the next send timestamp."""
        ts = self._next
        self.history.append(ts)
        self._next = ts + self.profile.next_delay()
        return ts

    def schedule(self, count: int, start: Optional[float] = None) -> List[float]:
        """Return the next `count` send timestamps, advancing state.

        With `start` given, the timetable is re-anchored to that instant
        first (useful after a long backoff pause).
        """
        if count < 0:
            raise ShapingError("count must not be negative")
        if start is not None:
            self._next = max(float(start), self._next)
        return [self.next_time() for _ in range(count)]

    def gaps(self) -> List[float]:
        """Realized inter-send gaps from the history."""
        return [b - a for a, b in zip(self.history, self.history[1:])]

    def summary(self) -> Dict[str, float]:
        """Realized cadence statistics."""
        gaps = self.gaps()
        out: Dict[str, float] = {"beacons": float(len(self.history))}
        if gaps:
            out["min_gap"] = min(gaps)
            out["max_gap"] = max(gaps)
            out["mean_gap"] = sum(gaps) / len(gaps)
        return out


# ---------------------------------------------------------------------------
# Token bucket rate limiter
# ---------------------------------------------------------------------------

class TokenBucket:
    """Classic token bucket for capping queries per second.

    Tokens accrue at `rate` per second up to `capacity`. take() succeeds
    only when a token is available, so a caller loop `while not bucket.take():
    wait` provably stays under the configured rate over any window longer
    than the burst size. Time comes from the injectable clock.
    """

    def __init__(self, rate: float, capacity: Optional[float] = None,
                 clock: Clock | None = None):
        if rate <= 0:
            raise ShapingError("rate must be > 0")
        self.rate = float(rate)
        self.capacity = float(capacity if capacity is not None else max(1.0, rate))
        if self.capacity < 1.0:
            raise ShapingError("capacity must be >= 1")
        self.clock: Clock = clock if clock is not None else _monotonic_stub
        self._tokens = self.capacity
        self._last = self.clock()
        self.taken = 0
        self.denied = 0

    def _refill(self) -> None:
        now = self.clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)

    def take(self, tokens: float = 1.0) -> bool:
        """Try to consume `tokens`; True on success, False when throttled."""
        if tokens <= 0:
            raise ShapingError("tokens must be > 0")
        self._refill()
        if self._tokens >= tokens:
            self._tokens -= tokens
            self.taken += 1
            return True
        self.denied += 1
        return False

    def wait_time(self, tokens: float = 1.0) -> float:
        """Seconds until `tokens` would be available (0 if available now)."""
        if tokens <= 0:
            raise ShapingError("tokens must be > 0")
        self._refill()
        if self._tokens >= tokens:
            return 0.0
        return (tokens - self._tokens) / self.rate

    @property
    def tokens(self) -> float:
        """Current token level (after refill)."""
        self._refill()
        return self._tokens

    def stats(self) -> Dict[str, float]:
        return {"rate": self.rate, "capacity": self.capacity,
                "taken": float(self.taken), "denied": float(self.denied)}


def _monotonic_stub() -> float:
    """Fallback clock; tests always inject a FakeClock."""
    import time
    return time.monotonic()


# ---------------------------------------------------------------------------
# Adaptive pacing with RCODE feedback
# ---------------------------------------------------------------------------

@dataclass
class PacerState:
    """Snapshot of the adaptive pacer's control loop."""
    interval: float
    multiplier: float
    refusals: int = 0
    failures: int = 0
    successes: int = 0
    backoffs: int = 0
    last_rcode: int = RCODE_NOERROR

    def as_dict(self) -> Dict[str, object]:
        return {
            "interval": round(self.interval, 6),
            "multiplier": round(self.multiplier, 4),
            "refusals": self.refusals,
            "failures": self.failures,
            "successes": self.successes,
            "backoffs": self.backoffs,
            "last_rcode": RCODE_NAMES.get(self.last_rcode, str(self.last_rcode)),
        }


class AdaptivePacer:
    """Adjusts the inter-query interval from resolver feedback.

    The pacer starts at `base_interval`. Feedback rules:

    - RCODE_REFUSED or SERVFAIL: multiply the interval by `backoff_factor`
      (exponential backoff), capped at `max_interval`.
    - timeout (rcode None): treated like a failure but with a gentler
      `timeout_factor`.
    - NOERROR: shrink the interval by `recovery_factor` toward the base,
      but only every `recovery_every` consecutive successes, so recovery
      is cautious rather than eager.

    The realized interval is always in [base_interval, max_interval].
    """

    def __init__(self, base_interval: float = 0.1, max_interval: float = 30.0,
                 backoff_factor: float = 2.0, timeout_factor: float = 1.5,
                 recovery_factor: float = 0.9, recovery_every: int = 8,
                 rng: Optional[random.Random] = None,
                 jitter: float = 0.0):
        if base_interval <= 0 or max_interval < base_interval:
            raise ShapingError("need 0 < base_interval <= max_interval")
        if backoff_factor <= 1.0:
            raise ShapingError("backoff_factor must be > 1")
        if not 0.0 < recovery_factor < 1.0:
            raise ShapingError("recovery_factor must be in (0, 1)")
        if recovery_every < 1:
            raise ShapingError("recovery_every must be >= 1")
        if not 0.0 <= jitter < 1.0:
            raise ShapingError("jitter must be in [0, 1)")
        self.base_interval = float(base_interval)
        self.max_interval = float(max_interval)
        self.backoff_factor = float(backoff_factor)
        self.timeout_factor = float(timeout_factor)
        self.recovery_factor = float(recovery_factor)
        self.recovery_every = int(recovery_every)
        self.jitter = float(jitter)
        self.rng = rng if rng is not None else random.Random()
        self._interval = self.base_interval
        self._streak = 0
        self.state = PacerState(interval=self._interval, multiplier=1.0)

    @property
    def interval(self) -> float:
        """Current smoothed interval (no jitter applied)."""
        return self._interval

    def next_interval(self) -> float:
        """Interval to wait before the next query, with optional jitter."""
        if self.jitter <= 0:
            return self._interval
        lo = self._interval * (1.0 - self.jitter)
        hi = self._interval * (1.0 + self.jitter)
        return self.rng.uniform(lo, hi)

    def record_rcode(self, rcode: int) -> float:
        """Feed one resolver response code; returns the new interval."""
        self.state.last_rcode = rcode
        if rcode in (RCODE_REFUSED, RCODE_SERVFAIL):
            self.state.refusals += 1
            self.state.backoffs += 1
            self._streak = 0
            self._interval = min(self._interval * self.backoff_factor,
                                 self.max_interval)
        elif rcode == RCODE_NOERROR:
            self.state.successes += 1
            self._streak += 1
            if self._streak % self.recovery_every == 0:
                self._interval = max(self._interval * self.recovery_factor,
                                     self.base_interval)
        else:
            # Other rcodes (FORMERR, NXDOMAIN...) are not rate signals;
            # leave the interval untouched but reset the success streak.
            self._streak = 0
        self.state.interval = self._interval
        self.state.multiplier = self._interval / self.base_interval
        return self._interval

    def record_timeout(self) -> float:
        """Feed one timeout; gentler than a refusal. Returns new interval."""
        self.state.failures += 1
        self.state.backoffs += 1
        self._streak = 0
        self._interval = min(self._interval * self.timeout_factor,
                             self.max_interval)
        self.state.interval = self._interval
        self.state.multiplier = self._interval / self.base_interval
        return self._interval

    def reset(self) -> None:
        """Return to the base interval (e.g. after a session change)."""
        self._interval = self.base_interval
        self._streak = 0
        self.state = PacerState(interval=self._interval, multiplier=1.0)


# ---------------------------------------------------------------------------
# Transmission planning
# ---------------------------------------------------------------------------

@dataclass
class ShapePlan:
    """A complete transmission plan for a batch of frames."""

    frames: int
    profile: str
    interval: float
    delays: List[float] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)
    total_seconds: float = 0.0
    effective_qps: float = 0.0
    rate_limited: bool = False

    def as_dict(self) -> Dict[str, object]:
        return {
            "frames": self.frames,
            "profile": self.profile,
            "interval": self.interval,
            "total_seconds": round(self.total_seconds, 4),
            "effective_qps": round(self.effective_qps, 6),
            "rate_limited": self.rate_limited,
            "first_delay": round(self.delays[0], 6) if self.delays else 0.0,
            "max_delay": round(max(self.delays), 6) if self.delays else 0.0,
        }


def plan_transmission(frames: int, profile: JitterProfile,
                      rate_limit: Optional[float] = None,
                      start: float = 0.0) -> ShapePlan:
    """Compute the send timetable for `frames` queries.

    When `rate_limit` (queries/second) is given, each profile delay is
    stretched to at least 1/rate_limit seconds, mimicking a token bucket
    that never lets the sender exceed the cap. The returned ShapePlan lists
    every delay and cumulative timestamp, so the CLI can print it and
    tests can assert on it without running a real sender.
    """
    if frames < 0:
        raise ShapingError("frames must not be negative")
    if rate_limit is not None and rate_limit <= 0:
        raise ShapingError("rate_limit must be > 0")
    min_gap = 0.0 if rate_limit is None else 1.0 / rate_limit
    delays: List[float] = []
    timestamps: List[float] = []
    now = float(start)
    rate_limited = False
    for _ in range(frames):
        delay = profile.next_delay()
        if delay < min_gap:
            delay = min_gap
            rate_limited = True
        now += delay
        delays.append(delay)
        timestamps.append(now)
    total = now - start
    return ShapePlan(
        frames=frames,
        profile=profile.name,
        interval=profile.interval,
        delays=delays,
        timestamps=timestamps,
        total_seconds=total,
        effective_qps=(frames / total) if total > 0 else 0.0,
        rate_limited=rate_limited,
    )
