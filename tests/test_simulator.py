"""Tests for the traffic simulator: loss, jitter, cover traffic."""

import pytest

from dns_tunnel_messenger.codec import encode_to_name
from dns_tunnel_messenger.server import TunnelServer
from dns_tunnel_messenger.simulator import (
    FakeClock, JitterModel, LossModel, TrafficSimulator,
    generate_cover_traffic,
)
from dns_tunnel_messenger.stats import score_detectability

ZONE = "t.example.com"


class TestFakeClock:
    def test_advance(self):
        clock = FakeClock(10.0)
        assert clock() == 10.0
        clock.advance(2.5)
        assert clock() == 12.5

    def test_backwards_rejected(self):
        clock = FakeClock()
        with pytest.raises(ValueError):
            clock.advance(-1)


class TestLossModel:
    def test_zero_loss_never_drops(self):
        model = LossModel(0.0, seed=1)
        assert not any(model.drop() for _ in range(100))
        assert model.stats()["dropped"] == 0

    def test_full_loss_always_drops(self):
        model = LossModel(1.0, seed=1)
        assert all(model.drop() for _ in range(100))

    def test_seeded_deterministic(self):
        a = LossModel(0.3, seed=7)
        b = LossModel(0.3, seed=7)
        assert [a.drop() for _ in range(50)] == [b.drop() for _ in range(50)]

    def test_observed_rate_near_target(self):
        model = LossModel(0.25, seed=3)
        for _ in range(4000):
            model.drop()
        assert model.stats()["observed_rate"] == pytest.approx(0.25, abs=0.03)

    def test_invalid_rate(self):
        with pytest.raises(ValueError):
            LossModel(1.5)
        with pytest.raises(ValueError):
            LossModel(-0.1)


class TestJitterModel:
    def test_no_jitter_is_constant(self):
        model = JitterModel(base_rtt=0.02, jitter=0.0, seed=0)
        assert all(model.delay() == 0.02 for _ in range(10))

    def test_jitter_bounds(self):
        model = JitterModel(base_rtt=0.02, jitter=0.01, seed=5)
        for _ in range(200):
            assert 0.01 <= model.delay() <= 0.03

    def test_min_delay_floor(self):
        model = JitterModel(base_rtt=0.001, jitter=0.5, seed=5,
                            min_delay=0.0005)
        assert all(model.delay() >= 0.0005 for _ in range(200))

    def test_stats(self):
        model = JitterModel(base_rtt=0.01, jitter=0.005, seed=2)
        assert model.stats()["count"] == 0
        for _ in range(10):
            model.delay()
        stats = model.stats()
        assert stats["count"] == 10
        assert 0.005 <= stats["mean"] <= 0.015

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            JitterModel(base_rtt=-1)
        with pytest.raises(ValueError):
            JitterModel(jitter=-1)
        with pytest.raises(ValueError):
            JitterModel(min_delay=0)


class TestTrafficSimulator:
    def test_lossless_run(self):
        server = TunnelServer(ZONE)
        sim = TrafficSimulator(server, n_clients=3, messages_per_client=4,
                               payload_size=48, loss_rate=0.0, seed=1)
        report = sim.run()
        assert report.total_messages == 12
        assert report.total_acked == 12
        assert report.overall_success_rate == 1.0
        assert len(server.messages()) == 12
        assert report.loss["dropped"] == 0

    def test_lossy_run_still_delivers(self):
        """The headline demo: 25% loss, everything still arrives."""
        server = TunnelServer(ZONE)
        sim = TrafficSimulator(server, n_clients=2, messages_per_client=5,
                               payload_size=120, loss_rate=0.25, seed=11,
                               window_size=2, rto=0.05, max_retries=25)
        report = sim.run()
        assert report.total_messages == 10
        assert report.total_acked == 10
        assert report.loss["dropped"] > 0
        total_retransmits = sum(c.retransmits for c in report.clients)
        assert total_retransmits > 0
        assert len(server.messages()) == 10

    def test_deterministic_for_seed(self):
        def run_once(seed: int):
            server = TunnelServer(ZONE)
            sim = TrafficSimulator(server, n_clients=2,
                                   messages_per_client=3, payload_size=64,
                                   loss_rate=0.2, seed=seed)
            return sim.run()

        a, b = run_once(99), run_once(99)
        assert a.as_dict() == b.as_dict()

    def test_report_structure(self):
        server = TunnelServer(ZONE)
        sim = TrafficSimulator(server, n_clients=2, messages_per_client=2,
                               payload_size=16, seed=4)
        report = sim.run()
        data = report.as_dict()
        assert data["total_messages"] == 4
        assert len(data["clients"]) == 2
        assert "loss" in data and "jitter" in data
        for client in data["clients"]:
            assert 0.0 <= client["success_rate"] <= 1.0

    def test_zero_messages(self):
        server = TunnelServer(ZONE)
        sim = TrafficSimulator(server, n_clients=2, messages_per_client=0)
        report = sim.run()
        assert report.total_messages == 0
        assert report.overall_success_rate == 1.0

    def test_invalid_params(self):
        server = TunnelServer(ZONE)
        with pytest.raises(ValueError):
            TrafficSimulator(server, n_clients=0)
        with pytest.raises(ValueError):
            TrafficSimulator(server, messages_per_client=-1)
        with pytest.raises(ValueError):
            TrafficSimulator(server, payload_size=-1)

    def test_crypto_simulation(self):
        key = b"sim-key"
        server = TunnelServer(ZONE, key=key)
        sim = TrafficSimulator(server, n_clients=2, messages_per_client=3,
                               payload_size=40, loss_rate=0.1, seed=6)
        report = sim.run()
        assert report.total_acked == report.total_messages
        assert all(len(m) == 40 for _, m in server.messages())


class TestCoverTraffic:
    def test_count_and_zone(self):
        names = generate_cover_traffic(20, zone="example.com", seed=1)
        assert len(names) == 20
        assert all(name.endswith(".example.com") for name in names)

    def test_deterministic(self):
        assert (generate_cover_traffic(10, seed=5)
                == generate_cover_traffic(10, seed=5))

    def test_negative_rejected(self):
        with pytest.raises(ValueError):
            generate_cover_traffic(-1)

    def test_cover_scores_benign_vs_tunnel_flagrant(self):
        """Mixed stream: cover names score low, tunnel names score high."""
        cover = generate_cover_traffic(15, zone="example.com", seed=2)
        tunnel = encode_to_name(b"exfiltrated records " * 5, "example.com")
        cover_scores = [score_detectability(n, "example.com").score
                        for n in cover]
        tunnel_score = score_detectability(tunnel, "example.com").score
        assert tunnel_score > max(cover_scores)
