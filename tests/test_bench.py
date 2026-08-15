"""Tests for the bench module: deterministic benchmarks and capacity."""

from __future__ import annotations

import pytest

from dns_tunnel_messenger.bench import (
    BenchError, bench_chunker, bench_codec, bench_name_roundtrip,
    capacity_table, format_bench_report, zone_sweep,
)
from dns_tunnel_messenger.codec import CODECS, capacity_for_name
from dns_tunnel_messenger.framing import FRAME_HEADER

ZONE = "t.example.com"


class FakeTimer:
    """Deterministic timer: each call advances by step seconds."""

    def __init__(self, step: float = 0.001):
        self.step = step
        self.now = 0.0
        self.calls = 0

    def __call__(self) -> float:
        self.calls += 1
        self.now += self.step
        return self.now


class TestBenchCodec:
    def test_deterministic_with_fake_timer(self):
        # the timer is read exactly twice (start + end), so elapsed == step
        timer = FakeTimer(step=0.01)
        r = bench_codec(b"hello world", "base32", iterations=100, timer=timer)
        assert r["iterations"] == 100
        assert r["elapsed_seconds"] == pytest.approx(0.01, rel=1e-6)
        assert r["ops_per_second"] == pytest.approx(10000.0, rel=1e-6)
        assert r["codec"] == "base32"
        assert r["payload_bytes"] == 11
        assert timer.calls == 2

    def test_all_codecs_roundtrip_verified(self):
        payload = bytes(range(64))
        for name in CODECS:
            r = bench_codec(payload, name, iterations=10, timer=FakeTimer())
            assert r["codec"] == name
            assert r["ops_per_second"] > 0

    def test_empty_payload_rejected(self):
        with pytest.raises(BenchError, match="empty"):
            bench_codec(b"", timer=FakeTimer())

    def test_bad_iterations(self):
        with pytest.raises(BenchError, match="iterations"):
            bench_codec(b"x", iterations=0, timer=FakeTimer())

    def test_unknown_codec(self):
        with pytest.raises(Exception):
            bench_codec(b"x", "rot13", timer=FakeTimer())


class TestBenchNameRoundtrip:
    def test_reports_name_length(self):
        timer = FakeTimer(step=0.002)
        r = bench_name_roundtrip(b"abc", ZONE, "base32", iterations=50,
                                 timer=timer)
        assert r["bench"] == "name-roundtrip"
        assert r["names_per_second"] == pytest.approx(25000.0, rel=1e-6)
        assert r["name_length"] > len(ZONE)
        assert r["zone"] == ZONE

    def test_payload_too_big(self):
        cap = capacity_for_name(ZONE, "base32")
        with pytest.raises(BenchError, match="capacity"):
            bench_name_roundtrip(bytes(cap + 1), ZONE, timer=FakeTimer())

    def test_max_payload_ok(self):
        cap = capacity_for_name(ZONE, "base32")
        r = bench_name_roundtrip(bytes(cap), ZONE, "base32", iterations=5,
                                 timer=FakeTimer())
        assert r["payload_bytes"] == cap


class TestBenchChunker:
    def test_frames_per_message(self):
        timer = FakeTimer(step=0.005)
        payload = bytes(range(256)) * 3
        r = bench_chunker(payload, ZONE, "base32", iterations=10, timer=timer)
        assert r["bench"] == "chunker"
        assert r["frames_per_message"] >= 2
        assert r["frames_per_second"] == pytest.approx(
            r["frames_per_message"] * 10 / r["elapsed_seconds"], rel=1e-6)
        assert r["messages_per_second"] == pytest.approx(
            10 / r["elapsed_seconds"], rel=1e-6)

    def test_single_frame_message(self):
        r = bench_chunker(b"tiny", ZONE, iterations=3, timer=FakeTimer())
        assert r["frames_per_message"] == 1


class TestCapacityTable:
    def test_all_codecs_present(self):
        table = capacity_table(ZONE, queries_per_second=10.0)
        assert set(table) == set(CODECS)
        for name, row in table.items():
            assert row["framed_payload_bytes"] == (
                row["name_capacity_bytes"] - FRAME_HEADER)
            assert row["bytes_per_second"] == (
                row["framed_payload_bytes"] * 10.0)
            assert row["bits_per_second"] > 0

    def test_density_ordering(self):
        table = capacity_table(ZONE)
        # base64url is densest, hex least dense
        assert (table["base64url"]["framed_payload_bytes"]
                > table["base32"]["framed_payload_bytes"]
                > table["hex"]["framed_payload_bytes"])

    def test_codec_subset(self):
        table = capacity_table(ZONE, codecs=["hex"])
        assert set(table) == {"hex"}

    def test_bad_rate(self):
        with pytest.raises(BenchError):
            capacity_table(ZONE, queries_per_second=0.0)

    def test_short_zone_smaller_capacity(self):
        long_zone = capacity_table("a.b.c.example.com")
        short_zone = capacity_table("x.io")
        assert (short_zone["base32"]["framed_payload_bytes"]
                > long_zone["base32"]["framed_payload_bytes"])


class TestZoneSweep:
    def test_default_sweep(self):
        rows = zone_sweep()
        assert len(rows) == 5
        lengths = [r["zone_length"] for r in rows]
        assert lengths == [10, 14, 18, 22, 26]
        for r in rows:
            assert len(r["zone"]) == r["zone_length"]

    def test_capacity_grows_with_shorter_zone(self):
        rows = zone_sweep([10, 30, 60])
        caps = [r["framed_payload_bytes"] for r in rows]
        assert caps[0] > caps[1] > caps[2]

    def test_bad_length(self):
        with pytest.raises(BenchError, match="outside"):
            zone_sweep([3])
        with pytest.raises(BenchError, match="outside"):
            zone_sweep([201])

    def test_bad_rate(self):
        with pytest.raises(BenchError):
            zone_sweep(queries_per_second=-1.0)


class TestFormatReport:
    def test_formats_all_bench_kinds(self):
        results = [
            bench_codec(b"data", "base32", iterations=10, timer=FakeTimer()),
            bench_name_roundtrip(b"data", ZONE, iterations=5, timer=FakeTimer()),
            bench_chunker(b"data" * 100, ZONE, iterations=5, timer=FakeTimer()),
            {"bench": "capacity", "note": "custom"},
        ]
        text = format_bench_report(results)
        lines = text.split("\n")
        assert len(lines) == 4
        assert lines[0].startswith("codec base32")
        assert lines[1].startswith("name  base32")
        assert lines[2].startswith("chunk base32")
        assert "custom" in lines[3]

    def test_empty_report(self):
        assert format_bench_report([]) == ""
