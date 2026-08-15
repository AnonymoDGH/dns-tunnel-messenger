"""Tests for the extended CLI subcommands (bench, capacity, shape-plan,
session-save/load). All tests capture stdout and run fully offline."""

from __future__ import annotations

import json

import pytest

from dns_tunnel_messenger.cli import main
from dns_tunnel_messenger.persistence import (
    PendingMessage, SessionState, save_session,
)


@pytest.fixture
def out(capsys):
    """Run main() and return captured stdout."""

    def run(*argv: str) -> str:
        rc = main(list(argv))
        assert rc == 0
        return capsys.readouterr().out

    return run


class TestBenchCli:
    def test_bench_codec_text(self, out):
        text = out("bench", "codec", "--size", "32", "--iterations", "20")
        assert "codec base32" in text
        assert "ops/s" in text

    def test_bench_name(self, out):
        text = out("bench", "name", "--zone", "t.example.com",
                   "--size", "16", "--iterations", "10")
        assert "name  base32" in text
        assert "names/s" in text

    def test_bench_chunker(self, out):
        text = out("bench", "chunker", "--zone", "t.example.com",
                   "--size", "64", "--iterations", "10")
        assert "chunk base32" in text
        assert "frames/s" in text

    def test_bench_capacity_json(self, out):
        text = out("bench", "capacity", "--zone", "t.example.com", "--json")
        table = json.loads(text)
        assert set(table) == {"base32", "base64url", "hex"}
        assert table["base32"]["framed_payload_bytes"] > 0

    def test_bench_capacity_text(self, out):
        text = out("bench", "capacity", "--zone", "t.example.com")
        assert "capacity for zone t.example.com" in text
        assert "B/name" in text

    def test_bench_all_json(self, out):
        text = out("bench", "all", "--zone", "t.example.com",
                   "--size", "16", "--iterations", "10", "--json")
        results = json.loads(text)
        kinds = {r["bench"] for r in results}
        assert kinds == {"codec", "name-roundtrip", "chunker"}

    def test_bench_large_size_clamped_for_name(self, out):
        # size bigger than one name's capacity must not crash the name bench
        text = out("bench", "name", "--zone", "t.example.com",
                   "--size", "500", "--iterations", "5")
        assert "names/s" in text


class TestCapacityCli:
    def test_capacity_text(self, out):
        text = out("capacity", "--zone", "x.io")
        assert "capacity for zone x.io" in text
        assert "base64url" in text

    def test_capacity_json(self, out):
        table = json.loads(out("capacity", "--zone", "x.io", "--json"))
        assert table["hex"]["name_capacity_bytes"] > 0

    def test_capacity_sweep(self, out):
        text = out("capacity", "--sweep", "--codec", "base32")
        assert "zone len" in text
        assert text.count("B/name") == 5

    def test_capacity_sweep_json(self, out):
        rows = json.loads(out("capacity", "--sweep", "--json"))
        assert len(rows) == 5
        assert all("framed_payload_bytes" in r for r in rows)


class TestShapePlanCli:
    def test_constant_plan(self, out):
        text = out("shape-plan", "4", "--profile", "constant",
                   "--interval", "0.5")
        assert "profile=constant" in text
        assert "frames=4" in text
        assert "total=2.000s" in text

    def test_verbose_lists_every_frame(self, out):
        text = out("shape-plan", "3", "--profile", "constant",
                   "--interval", "1.0", "--verbose")
        assert "frame     0" in text
        assert "frame     2" in text
        assert text.count("frame ") == 3

    def test_rate_limited_flag(self, out):
        text = out("shape-plan", "5", "--profile", "constant",
                   "--interval", "0.01", "--rate-limit", "10")
        assert "[rate-limited]" in text

    def test_json_output(self, out):
        plan = json.loads(out("shape-plan", "6", "--profile", "poisson",
                              "--interval", "1.0", "--seed", "7", "--json"))
        assert plan["frames"] == 6
        assert plan["profile"] == "poisson"
        assert plan["total_seconds"] > 0

    def test_seeded_reproducible(self, out, capsys):
        a = out("shape-plan", "8", "--profile", "bursty", "--seed", "3",
                "--json")
        b = out("shape-plan", "8", "--profile", "bursty", "--seed", "3",
                "--json")
        assert json.loads(a)["total_seconds"] == json.loads(b)["total_seconds"]

    def test_bad_profile_rejected_by_argparse(self):
        with pytest.raises(SystemExit):
            main(["shape-plan", "3", "--profile", "gaussian"])


class TestSessionCli:
    def test_save_then_load(self, out, tmp_path):
        path = tmp_path / "s.json"
        text = out("session-save", str(path), "--zone", "t.example.com",
                   "--client-id", "cli-1")
        assert "saved fresh session" in text
        assert "fingerprint" in text
        text = out("session-load", str(path))
        assert "zone" in text and "t.example.com" in text
        assert "pending_messages" in text

    def test_load_json(self, out, tmp_path):
        path = tmp_path / "s.json"
        state = SessionState(zone="z.io", next_msg_id=5,
                             pending=[PendingMessage(msg_id=1,
                                                     payload_hex=b"hi".hex(),
                                                     total=1)])
        save_session(state, path)
        doc = json.loads(out("session-load", str(path), "--json"))
        assert doc["zone"] == "z.io"
        assert doc["next_msg_id"] == 5
        assert doc["pending"][0]["payload_hex"] == b"hi".hex()

    def test_load_missing_file_errors(self, capsys, tmp_path):
        with pytest.raises(Exception):
            main(["session-load", str(tmp_path / "nope.json")])

    def test_load_tampered_fails_verify(self, tmp_path):
        path = tmp_path / "s.json"
        state = SessionState(zone="z.io")
        save_session(state, path)
        doc = json.loads(path.read_text())
        doc["state"]["queries_sent"] = 12345
        path.write_text(json.dumps(doc))
        with pytest.raises(Exception):
            main(["session-load", str(path)])
        # --no-verify bypasses the check
        assert main(["session-load", str(path), "--no-verify"]) == 0


class TestOriginalCommandsStillWork:
    def test_encode_decode_roundtrip(self, out):
        name = out("encode", "hello cli", "--zone", "t.example.com").strip()
        assert name.endswith("t.example.com")
        msg = out("decode", "--name", name, "--zone", "t.example.com").strip()
        assert msg == "hello cli"

    def test_no_args_exits(self):
        with pytest.raises(SystemExit):
            main([])
