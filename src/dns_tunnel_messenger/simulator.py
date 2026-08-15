"""Traffic simulator: N clients, packet loss, jitter — no real network.

The simulator proves the retry/window logic works under adverse
conditions without touching a socket. Each simulated client is a real
TunnelClient whose UDP layer is replaced by a FakeUdpEndpoint wired
straight into a TunnelServer.handle_packet(). Between them sit:

- a LossModel that drops datagrams with a seeded probability, in either
  direction, so retransmission logic gets exercised;
- a JitterModel that perturbs the simulated round-trip time, so the
  window's timeout bookkeeping sees non-uniform timing.

Everything runs on an injectable fake clock: a full simulation of
hundreds of messages over a 30% loss channel completes in milliseconds
and reproduces bit-for-bit under the same seed.

The module also generates cover traffic — realistic-looking query names
drawn from the corpus module — for testing detection tooling against a
mixed stream of innocent and tunneled queries.
"""

from __future__ import annotations

import random
import socket
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from .client import TunnelClient
from .corpus import random_realistic_name
from .server import TunnelServer

__all__ = [
    "LossModel", "JitterModel", "FakeClock", "FakeUdpEndpoint",
    "SimClientResult", "SimReport", "TrafficSimulator",
    "generate_cover_traffic",
]


class FakeClock:
    """Manually advanced monotonic clock shared by a whole simulation."""

    def __init__(self, start: float = 0.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        if dt < 0:
            raise ValueError("clock cannot go backwards")
        self.t += dt


class LossModel:
    """Seeded packet-loss decision maker.

    drop() returns True when the current datagram should vanish. The
    decision stream is deterministic for a given seed, and the model can
    be disabled at runtime by setting loss_rate to 0.
    """

    def __init__(self, loss_rate: float = 0.0, seed: int = 0):
        if not 0.0 <= loss_rate <= 1.0:
            raise ValueError(f"loss_rate must be in [0, 1], got {loss_rate}")
        self.loss_rate = loss_rate
        self.rng = random.Random(seed)
        self.dropped = 0
        self.passed = 0

    def drop(self) -> bool:
        """Decide the fate of one datagram."""
        lost = self.rng.random() < self.loss_rate
        if lost:
            self.dropped += 1
        else:
            self.passed += 1
        return lost

    def stats(self) -> dict:
        total = self.dropped + self.passed
        return {
            "loss_rate": self.loss_rate,
            "dropped": self.dropped,
            "passed": self.passed,
            "observed_rate": self.dropped / total if total else 0.0,
        }


class JitterModel:
    """Perturbs a base round-trip time with seeded uniform jitter.

    delay() returns base_rtt plus a draw from [-jitter, +jitter], floored
    at a small positive minimum so time always moves forward.
    """

    def __init__(self, base_rtt: float = 0.01, jitter: float = 0.0,
                 seed: int = 0, min_delay: float = 0.0005):
        if base_rtt < 0 or jitter < 0:
            raise ValueError("base_rtt and jitter must not be negative")
        if min_delay <= 0:
            raise ValueError("min_delay must be positive")
        self.base_rtt = base_rtt
        self.jitter = jitter
        self.min_delay = min_delay
        self.rng = random.Random(seed)
        self.samples: List[float] = []

    def delay(self) -> float:
        """Draw the next simulated round-trip delay."""
        value = self.base_rtt + self.rng.uniform(-self.jitter, self.jitter)
        value = max(self.min_delay, value)
        self.samples.append(value)
        return value

    def stats(self) -> dict:
        if not self.samples:
            return {"count": 0, "mean": 0.0, "max": 0.0}
        return {
            "count": len(self.samples),
            "mean": sum(self.samples) / len(self.samples),
            "max": max(self.samples),
        }


class FakeUdpEndpoint:
    """A socket lookalike wired to a server through loss and jitter models.

    sendto() parks the datagram; recvfrom() consults the loss model for
    both directions, advances the shared clock by the jittered RTT, and
    either raises socket.timeout (lost) or returns the server's response.
    """

    def __init__(self, server: TunnelServer, addr: Tuple[str, int],
                 loss: LossModel, jitter: JitterModel, clock: FakeClock):
        self.server = server
        self.addr = addr
        self.loss = loss
        self.jitter = jitter
        self.clock = clock
        self._pending: Optional[bytes] = None
        self._timeout: Optional[float] = None

    def settimeout(self, value: Optional[float]) -> None:
        self._timeout = value

    def sendto(self, data: bytes, address: Tuple[str, int]) -> int:
        self._pending = bytes(data)
        return len(data)

    def recvfrom(self, bufsize: int) -> Tuple[bytes, Tuple[str, int]]:
        if self._pending is None:
            raise socket.timeout("recvfrom before sendto")
        query = self._pending
        self._pending = None
        self.clock.advance(self.jitter.delay())
        if self.loss.drop():          # query lost on the way out
            raise socket.timeout("simulated query loss")
        response = self.server.handle_packet(query, self.addr)
        self.clock.advance(self.jitter.delay())
        if response is None or self.loss.drop():   # answer lost coming back
            raise socket.timeout("simulated response loss")
        return response[:bufsize], self.addr

    def close(self) -> None:
        self._pending = None


@dataclass
class SimClientResult:
    """Outcome of one simulated client."""

    client_id: str
    messages_sent: int
    messages_acked: int
    queries: int
    retransmits: int
    failed: int

    @property
    def success_rate(self) -> float:
        if not self.messages_sent:
            return 1.0
        return self.messages_acked / self.messages_sent


@dataclass
class SimReport:
    """Aggregate outcome of a simulation run."""

    clients: List[SimClientResult] = field(default_factory=list)
    loss: dict = field(default_factory=dict)
    jitter: dict = field(default_factory=dict)
    elapsed: float = 0.0

    @property
    def total_messages(self) -> int:
        return sum(c.messages_sent for c in self.clients)

    @property
    def total_acked(self) -> int:
        return sum(c.messages_acked for c in self.clients)

    @property
    def overall_success_rate(self) -> float:
        if not self.total_messages:
            return 1.0
        return self.total_acked / self.total_messages

    def as_dict(self) -> dict:
        """Plain-dict view for JSON output and tests."""
        return {
            "clients": [
                {
                    "client_id": c.client_id,
                    "messages_sent": c.messages_sent,
                    "messages_acked": c.messages_acked,
                    "queries": c.queries,
                    "retransmits": c.retransmits,
                    "failed": c.failed,
                    "success_rate": round(c.success_rate, 4),
                }
                for c in self.clients
            ],
            "total_messages": self.total_messages,
            "total_acked": self.total_acked,
            "overall_success_rate": round(self.overall_success_rate, 4),
            "loss": self.loss,
            "jitter": self.jitter,
            "elapsed": round(self.elapsed, 4),
        }


class TrafficSimulator:
    """Runs N simulated clients against a server over a lossy channel.

    The server is driven through handle_packet() — no sockets are opened.
    Each client sends messages_per_client payloads of payload_size bytes
    through a TunnelClient whose transport is a FakeUdpEndpoint.
    """

    def __init__(self, server: TunnelServer, n_clients: int = 3,
                 messages_per_client: int = 5, payload_size: int = 64,
                 loss_rate: float = 0.0, jitter: float = 0.005,
                 base_rtt: float = 0.01, seed: int = 0,
                 window_size: int = 4, rto: float = 0.05,
                 max_retries: int = 8):
        if n_clients < 1:
            raise ValueError("n_clients must be >= 1")
        if messages_per_client < 0:
            raise ValueError("messages_per_client must not be negative")
        if payload_size < 0:
            raise ValueError("payload_size must not be negative")
        self.server = server
        self.n_clients = n_clients
        self.messages_per_client = messages_per_client
        self.payload_size = payload_size
        self.seed = seed
        self.window_size = window_size
        self.rto = rto
        self.max_retries = max_retries
        self.clock = FakeClock()
        self.loss = LossModel(loss_rate, seed=seed)
        self.jitter_model = JitterModel(base_rtt=base_rtt, jitter=jitter,
                                        seed=seed + 1)

    def _make_client(self, index: int) -> TunnelClient:
        addr = ("127.0.0.1", 40000 + index)

        def factory() -> FakeUdpEndpoint:
            return FakeUdpEndpoint(self.server, addr, self.loss,
                                   self.jitter_model, self.clock)

        def fake_sleep(dt: float) -> None:
            self.clock.advance(dt)

        return TunnelClient(
            self.server.zone, server=addr[0], port=addr[1],
            key=self.server.key, codec=self.server.codec.name,
            window_size=self.window_size, rto=self.rto,
            max_retries=self.max_retries, timeout=1.0,
            socket_factory=factory, sleep=fake_sleep,
            clock=self.clock, rng=random.Random(self.seed + 100 + index),
        )

    def run(self) -> SimReport:
        """Execute the simulation and return the aggregate report."""
        report = SimReport()
        payload_rng = random.Random(self.seed + 7)
        for index in range(self.n_clients):
            client = self._make_client(index)
            result = SimClientResult(client_id=f"client-{index}",
                                     messages_sent=0, messages_acked=0,
                                     queries=0, retransmits=0, failed=0)
            for message_index in range(self.messages_per_client):
                payload = bytes(
                    payload_rng.randrange(256) for _ in range(self.payload_size)
                )
                outcome = client.send_message(payload)
                result.messages_sent += 1
                result.queries += outcome.queries_sent
                result.retransmits += outcome.retransmits
                if outcome.success:
                    result.messages_acked += 1
                else:
                    result.failed += 1
            report.clients.append(result)
        report.loss = self.loss.stats()
        report.jitter = self.jitter_model.stats()
        report.elapsed = self.clock.t
        return report


def generate_cover_traffic(count: int, zone: str = "example.com",
                           seed: int = 0) -> List[str]:
    """Generate realistic-looking query names under zone.

    Useful for mixing into a test stream so detection tooling sees both
    innocent and tunneled names. Deterministic for a given seed.
    """
    if count < 0:
        raise ValueError("count must not be negative")
    rng = random.Random(seed)
    return [random_realistic_name(rng, zone=zone) for _ in range(count)]
