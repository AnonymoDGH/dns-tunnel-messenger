"""Command-line interface for the DNS Tunneling Messenger.

Subcommands:

    send / listen / encode / decode   the original message path
    bench                             CPU benchmarks + capacity planning
    capacity                          per-codec throughput table for a zone
    shape-plan                        print a shaped transmission timetable
    session-save / session-load       persist and inspect client session state
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from . import decode, encode, listen, parse_query_name, send


def cmd_send(args: argparse.Namespace) -> None:
    name = send(args.message, args.zone, args.server, args.port)
    print(f"[+] Sent as:  {name}")
    print(f"[+] To:       {args.server}:{args.port}")


def cmd_listen(args: argparse.Namespace) -> None:
    listen(host=args.host, port=args.port, zone=args.zone)


def cmd_encode(args: argparse.Namespace) -> None:
    print(encode(args.message, args.zone))


def cmd_decode(args: argparse.Namespace) -> None:
    print(decode(args.name, args.zone))


def cmd_bench(args: argparse.Namespace) -> None:
    from .bench import (
        bench_chunker, bench_codec, bench_name_roundtrip, capacity_table,
        format_bench_report,
    )

    payload = bytes((i % 251) for i in range(args.size)) or b"x"
    results = []
    if args.what in ("codec", "all"):
        results.append(bench_codec(payload, args.codec,
                                   iterations=args.iterations))
    if args.what in ("name", "all"):
        from .codec import capacity_for_name
        cap = capacity_for_name(args.zone, args.codec)
        name_payload = payload[:max(1, cap)]
        results.append(bench_name_roundtrip(name_payload, args.zone,
                                            args.codec,
                                            iterations=args.iterations))
    if args.what in ("chunker", "all"):
        results.append(bench_chunker(payload * args.repeat, args.zone,
                                     args.codec,
                                     iterations=max(1, args.iterations // 5)))
    if args.what == "capacity":
        table = capacity_table(args.zone, queries_per_second=args.qps)
        if args.json:
            print(json.dumps(table, indent=2, sort_keys=True))
            return
        print(f"capacity for zone {args.zone} at {args.qps} qps:")
        for name, row in sorted(table.items()):
            print(f"  {name:<10} {row['framed_payload_bytes']:>4} B/name  "
                  f"{row['bytes_per_second']:>10.1f} B/s")
        return
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(format_bench_report(results))


def cmd_capacity(args: argparse.Namespace) -> None:
    from .bench import capacity_table, zone_sweep

    if args.sweep:
        rows = zone_sweep(codec=args.codec, queries_per_second=args.qps)
        if args.json:
            print(json.dumps(rows, indent=2))
            return
        for row in rows:
            print(f"  zone len {row['zone_length']:>3}  "
                  f"{row['framed_payload_bytes']:>4} B/name  "
                  f"{row['bytes_per_second']:>10.1f} B/s")
        return
    table = capacity_table(args.zone, queries_per_second=args.qps)
    if args.json:
        print(json.dumps(table, indent=2, sort_keys=True))
        return
    print(f"capacity for zone {args.zone} at {args.qps} qps:")
    for name, row in sorted(table.items()):
        print(f"  {name:<10} {row['framed_payload_bytes']:>4} B/name  "
              f"{row['bytes_per_second']:>10.1f} B/s")


def cmd_shape_plan(args: argparse.Namespace) -> None:
    from .shaping import JitterProfile, plan_transmission

    rng = random.Random(args.seed)
    profile = JitterProfile(args.profile, interval=args.interval, rng=rng)
    plan = plan_transmission(args.frames, profile,
                             rate_limit=args.rate_limit, start=args.start)
    if args.json:
        print(json.dumps(plan.as_dict(), indent=2))
        return
    print(f"profile={plan.profile} interval={plan.interval}s "
          f"frames={plan.frames}")
    print(f"total={plan.total_seconds:.3f}s "
          f"effective={plan.effective_qps:.3f} qps"
          + ("  [rate-limited]" if plan.rate_limited else ""))
    if args.verbose:
        for i, (delay, ts) in enumerate(zip(plan.delays, plan.timestamps)):
            print(f"  frame {i:>5}  +{delay:9.4f}s  at t={ts:12.4f}s")


def cmd_session_save(args: argparse.Namespace) -> None:
    from .persistence import SessionState, save_session

    state = SessionState(zone=args.zone, client_id=args.client_id)
    fp = save_session(state, args.file)
    print(f"[+] saved fresh session for zone {state.zone} -> {args.file}")
    print(f"[+] fingerprint {fp[:16]}...")


def cmd_session_load(args: argparse.Namespace) -> None:
    from .persistence import load_session

    state = load_session(args.file, verify=not args.no_verify)
    if args.json:
        print(json.dumps(state.as_dict(), indent=2, sort_keys=True))
        return
    for key, value in state.summary().items():
        print(f"  {key:<18} {value}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="dns-tunnel",
        description="Smuggle messages inside DNS queries.",
        epilog="Example: dns-tunnel send 'meet at dawn' --zone t.example.com --server 127.0.0.1",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_send = sub.add_parser("send", help="ship a message as a DNS query")
    p_send.add_argument("message", help="the message to smuggle")
    p_send.add_argument("--zone", required=True, help="your zone, e.g. t.example.com")
    p_send.add_argument("--server", default="127.0.0.1", help="listener address")
    p_send.add_argument("--port", type=int, default=53, help="listener port (default 53)")
    p_send.set_defaults(fn=cmd_send)

    p_listen = sub.add_parser("listen", help="decode incoming DNS queries")
    p_listen.add_argument("--host", default="0.0.0.0")
    p_listen.add_argument("--port", type=int, default=53)
    p_listen.add_argument("--zone", default=None, help="strip your zone before decoding")
    p_listen.set_defaults(fn=cmd_listen)

    p_enc = sub.add_parser("encode", help="just print the encoded name")
    p_enc.add_argument("message")
    p_enc.add_argument("--zone", required=True)
    p_enc.set_defaults(fn=cmd_encode)

    p_dec = sub.add_parser("decode", help="decode a name back into a message")
    p_dec.add_argument("--name", required=True, help="the dotted name")
    p_dec.add_argument("--zone", default=None, help="zone to strip")
    p_dec.set_defaults(fn=cmd_decode)

    p_bench = sub.add_parser("bench", help="run CPU benchmarks")
    p_bench.add_argument("what", choices=["codec", "name", "chunker",
                                          "capacity", "all"],
                         help="which benchmark to run")
    p_bench.add_argument("--zone", default="t.example.com")
    p_bench.add_argument("--codec", default="base32")
    p_bench.add_argument("--size", type=int, default=64,
                         help="payload size in bytes")
    p_bench.add_argument("--iterations", type=int, default=200)
    p_bench.add_argument("--repeat", type=int, default=4,
                         help="payload multiplier for the chunker bench")
    p_bench.add_argument("--qps", type=float, default=10.0,
                         help="queries/sec for capacity projections")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(fn=cmd_bench)

    p_cap = sub.add_parser("capacity", help="capacity table for a zone")
    p_cap.add_argument("--zone", default="t.example.com")
    p_cap.add_argument("--codec", default="base32",
                       help="codec for --sweep mode")
    p_cap.add_argument("--qps", type=float, default=10.0)
    p_cap.add_argument("--sweep", action="store_true",
                       help="sweep synthetic zone lengths instead")
    p_cap.add_argument("--json", action="store_true")
    p_cap.set_defaults(fn=cmd_capacity)

    p_shape = sub.add_parser("shape-plan",
                             help="plan a shaped transmission timetable")
    p_shape.add_argument("frames", type=int, help="number of frames to plan")
    p_shape.add_argument("--profile", default="constant",
                         choices=["constant", "uniform", "poisson", "bursty"])
    p_shape.add_argument("--interval", type=float, default=1.0,
                         help="mean inter-query interval in seconds")
    p_shape.add_argument("--rate-limit", type=float, default=None,
                         help="cap in queries/second")
    p_shape.add_argument("--start", type=float, default=0.0)
    p_shape.add_argument("--seed", type=int, default=0)
    p_shape.add_argument("--verbose", action="store_true",
                         help="print every delay and timestamp")
    p_shape.add_argument("--json", action="store_true")
    p_shape.set_defaults(fn=cmd_shape_plan)

    p_ss = sub.add_parser("session-save",
                          help="save a fresh client session state file")
    p_ss.add_argument("file", help="output path for the session JSON")
    p_ss.add_argument("--zone", required=True)
    p_ss.add_argument("--client-id", default="")
    p_ss.set_defaults(fn=cmd_session_save)

    p_sl = sub.add_parser("session-load",
                          help="load and verify a session state file")
    p_sl.add_argument("file", help="session JSON file to load")
    p_sl.add_argument("--no-verify", action="store_true",
                      help="skip the fingerprint check")
    p_sl.add_argument("--json", action="store_true")
    p_sl.set_defaults(fn=cmd_session_load)

    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
