"""Command-line interface for the DNS Tunneling Messenger."""

from __future__ import annotations

import argparse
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

    args = p.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
