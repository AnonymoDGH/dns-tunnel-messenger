"""Throughput benchmarks: encode/decode rates and capacity planning.

The benchmark helpers here measure the pure CPU cost of the tunnel's hot
path — turning frame bytes into dotted names and back — without any
network. They exist to answer two questions:

1. How fast is the codec path? bench_codec() times encode+decode loops
   for a payload size and reports frames/sec and MB/s.
2. What throughput can a zone actually carry? capacity_table() combines
   the per-name payload capacity of each codec with a query rate to
   project bytes/sec for different zone lengths.

Timing uses time.perf_counter over a fixed number of iterations (or a
time budget), and every function accepts an injectable timer so tests can
run benchmarks deterministically with a fake timer. Results are plain
dicts, ready for JSON output from the CLI's `bench` subcommand.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

from .codec import (
    CODECS, DEFAULT_CODEC, Codec, capacity_for_name, clean_zone,
    decode_from_name, encode_to_name, get_codec,
)
from .framing import FRAME_HEADER, MessageChunker
from .stats import throughput_bps

__all__ = [
    "BenchError", "Timer", "perf_timer",
    "bench_codec", "bench_name_roundtrip", "bench_chunker",
    "capacity_table", "zone_sweep", "format_bench_report",
]

Timer = Callable[[], float]


class BenchError(ValueError):
    """Raised for invalid benchmark parameters."""


def perf_timer() -> float:
    """Default high-resolution timer."""
    return time.perf_counter()


def _check_iterations(iterations: int) -> None:
    if iterations < 1:
        raise BenchError("iterations must be >= 1")


def _check_payload(data: bytes) -> bytes:
    data = bytes(data)
    if not data:
        raise BenchError("benchmark payload must not be empty")
    return data


# ---------------------------------------------------------------------------
# Codec benchmarks
# ---------------------------------------------------------------------------

def bench_codec(payload: bytes, codec: str | Codec = DEFAULT_CODEC,
                iterations: int = 1000,
                timer: Timer = perf_timer) -> Dict[str, object]:
    """Time encode+decode of a payload through one codec.

    Each iteration encodes the payload to text and decodes it back, and
    the result is verified against the input. Reports iterations, elapsed
    seconds, ops/sec (one op = encode+decode), and MB/s of payload moved.
    """
    codec_obj = get_codec(codec)
    payload = _check_payload(payload)
    _check_iterations(iterations)
    start = timer()
    for _ in range(iterations):
        text = codec_obj.encode(payload)
        back = codec_obj.decode(text)
        if back != payload:
            raise BenchError("codec roundtrip mismatch during benchmark")
    elapsed = max(timer() - start, 1e-9)
    ops = iterations / elapsed
    return {
        "bench": "codec",
        "codec": codec_obj.name,
        "payload_bytes": len(payload),
        "iterations": iterations,
        "elapsed_seconds": round(elapsed, 6),
        "ops_per_second": round(ops, 1),
        "mb_per_second": round(ops * len(payload) / 1e6, 3),
        "micros_per_op": round(elapsed / iterations * 1e6, 3),
    }


def bench_name_roundtrip(payload: bytes, zone: str,
                         codec: str | Codec = DEFAULT_CODEC,
                         iterations: int = 500,
                         timer: Timer = perf_timer) -> Dict[str, object]:
    """Time the full name path: encode_to_name + decode_from_name.

    This is the actual per-query hot path of the tunnel. The payload must
    fit in a single name under the zone (BenchError otherwise).
    """
    codec_obj = get_codec(codec)
    payload = _check_payload(payload)
    zone = clean_zone(zone)
    _check_iterations(iterations)
    capacity = capacity_for_name(zone, codec_obj)
    if len(payload) > capacity:
        raise BenchError(
            f"payload {len(payload)}B exceeds {capacity}B single-name capacity"
        )
    start = timer()
    for _ in range(iterations):
        name = encode_to_name(payload, zone, codec_obj)
        back = decode_from_name(name, zone, codec_obj)
        if back != payload:
            raise BenchError("name roundtrip mismatch during benchmark")
    elapsed = max(timer() - start, 1e-9)
    ops = iterations / elapsed
    return {
        "bench": "name-roundtrip",
        "codec": codec_obj.name,
        "zone": zone,
        "payload_bytes": len(payload),
        "name_length": len(encode_to_name(payload, zone, codec_obj)),
        "iterations": iterations,
        "elapsed_seconds": round(elapsed, 6),
        "names_per_second": round(ops, 1),
        "mb_per_second": round(ops * len(payload) / 1e6, 3),
    }


def bench_chunker(payload: bytes, zone: str,
                  codec: str | Codec = DEFAULT_CODEC,
                  iterations: int = 200,
                  timer: Timer = perf_timer) -> Dict[str, object]:
    """Time chunking a payload into frame names (the send-side path).

    One iteration builds a MessageChunker and renders every frame name.
    Reports frames/sec, which is the number that matters when planning a
    real send.
    """
    codec_obj = get_codec(codec)
    payload = _check_payload(payload)
    zone = clean_zone(zone)
    _check_iterations(iterations)
    frames_total = 0
    start = timer()
    for _ in range(iterations):
        chunker = MessageChunker(payload, zone, codec=codec_obj)
        names = chunker.frame_names()
        frames_total += len(names)
    elapsed = max(timer() - start, 1e-9)
    frames_per_iter = frames_total // iterations
    fps = frames_total / elapsed
    return {
        "bench": "chunker",
        "codec": codec_obj.name,
        "zone": zone,
        "payload_bytes": len(payload),
        "frames_per_message": frames_per_iter,
        "iterations": iterations,
        "elapsed_seconds": round(elapsed, 6),
        "frames_per_second": round(fps, 1),
        "messages_per_second": round(iterations / elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Capacity planning
# ---------------------------------------------------------------------------

def capacity_table(zone: str, queries_per_second: float = 10.0,
                   codecs: Optional[Sequence[str]] = None) -> Dict[str, dict]:
    """Project per-codec throughput for a zone at a given query rate.

    For each codec: the payload bytes that fit in one name, and the
    resulting bytes/sec and human-readable bps at the configured rate.
    Frame header cost is included, so the numbers reflect framed tunnel
    traffic, not raw codec capacity.
    """
    zone = clean_zone(zone)
    if queries_per_second <= 0:
        raise BenchError("queries_per_second must be > 0")
    names = list(codecs) if codecs is not None else sorted(CODECS)
    out: Dict[str, dict] = {}
    for name in names:
        codec_obj = get_codec(name)
        capacity = capacity_for_name(zone, codec_obj)
        payload = max(0, capacity - FRAME_HEADER)
        bps = throughput_bps(payload, queries_per_second)
        out[codec_obj.name] = {
            "name_capacity_bytes": capacity,
            "framed_payload_bytes": payload,
            "queries_per_second": queries_per_second,
            "bytes_per_second": payload * queries_per_second,
            "bits_per_second": bps,
        }
    return out


def zone_sweep(zone_lengths: Sequence[int] = (10, 14, 18, 22, 26),
               codec: str | Codec = DEFAULT_CODEC,
               queries_per_second: float = 10.0) -> List[Dict[str, object]]:
    """Capacity across synthetic zone lengths.

    Builds zones of the requested textual lengths ("zzz...z.io") and
    reports the framed payload capacity and projected bytes/sec for each.
    Useful for choosing how short a vanity zone can be before capacity
    collapses.
    """
    codec_obj = get_codec(codec)
    if queries_per_second <= 0:
        raise BenchError("queries_per_second must be > 0")
    rows: List[Dict[str, object]] = []
    for length in zone_lengths:
        if not 4 <= length <= 200:
            raise BenchError(f"zone length {length} outside 4..200")
        tld = ".io"
        body = "z" * (length - len(tld))
        zone = body + tld
        capacity = capacity_for_name(zone, codec_obj)
        payload = max(0, capacity - FRAME_HEADER)
        rows.append({
            "zone": zone,
            "zone_length": length,
            "codec": codec_obj.name,
            "framed_payload_bytes": payload,
            "bytes_per_second": payload * queries_per_second,
        })
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_bench_report(results: Sequence[Dict[str, object]]) -> str:
    """Render benchmark dicts as aligned plain-text lines for the CLI."""
    lines: List[str] = []
    for r in results:
        bench = r.get("bench", "capacity")
        if bench == "codec":
            lines.append(
                "codec {:<10} {:>6}B  {:>12,.0f} ops/s  {:>8.2f} MB/s".format(
                    r["codec"], r["payload_bytes"],
                    r["ops_per_second"], r["mb_per_second"])
            )
        elif bench == "name-roundtrip":
            lines.append(
                "name  {:<10} {:>6}B  {:>12,.0f} names/s  name len {}".format(
                    r["codec"], r["payload_bytes"],
                    r["names_per_second"], r["name_length"])
            )
        elif bench == "chunker":
            lines.append(
                "chunk {:<10} {:>6}B  {:>12,.0f} frames/s  ({} frames/msg)".format(
                    r["codec"], r["payload_bytes"],
                    r["frames_per_second"], r["frames_per_message"])
            )
        else:
            lines.append(str(r))
    return "\n".join(lines)

