"""DNS Tunneling Messenger — smuggle messages inside DNS queries.

A message is base32-encoded, sliced into DNS label-sized chunks, and shipped
as subdomains of a zone you control. A listener on the receiving side parses
the query names and reassembles the message. Nobody looks twice at DNS.

Pure standard library. For novel research and lab testing on your own hosts.
"""

from __future__ import annotations

import base64
import socket

MAX_LABEL = 63
QUERY_TIMEOUT = 30


def encode(message: str, zone: str) -> str:
    """Encode a message into a dotted DNS name under `zone`."""
    raw = message.encode("utf-8")
    b32 = base64.b32encode(raw).decode("ascii").rstrip("=")
    chunks = [b32[i:i + MAX_LABEL] for i in range(0, len(b32), MAX_LABEL)]
    return ".".join(chunks + [_clean_zone(zone)])


def decode(name: str, zone: str | None = None) -> str:
    """Decode a dotted DNS name back into the original message."""
    labels = name.rstrip(".").split(".")
    if zone:
        z = _clean_zone(zone).split(".")
        while z and labels and labels[-1] == z[-1]:
            labels.pop()
            z.pop()
    b32 = "".join(labels).upper()
    pad = "=" * ((8 - len(b32) % 8) % 8)
    raw = base64.b32decode(b32 + pad)
    return raw.decode("utf-8")


def _clean_zone(zone: str) -> str:
    return zone.strip().lower().rstrip(".")


def parse_query_name(packet: bytes) -> str | None:
    """Pull the first query name out of a raw DNS packet (no dependencies).

    Skips the 12-byte header and reads length-prefixed labels. Returns None
    if the packet is not a plain DNS query we can understand.
    """
    if len(packet) < 13 or packet[0] & 0x80:  # needs a name, must be a query
        return None
    i = 12
    labels = []
    while i < len(packet):
        n = packet[i]
        if n == 0:
            break
        if n > MAX_LABEL or i + 1 + n > len(packet):
            return None
        labels.append(packet[i + 1:i + 1 + n].decode("ascii", "replace"))
        i += 1 + n
    return ".".join(labels)


def build_query(name: str) -> bytes:
    """Wrap a name in a minimal DNS query packet (header + name + type A)."""
    header = bytes([0x12, 0x34, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x00])
    body = b""
    for label in name.split("."):
        body += bytes([len(label)]) + label.encode("ascii")
    body += b"\x00\x00\x01\x00\x01"
    return header + body


def send(message: str, zone: str, server: str = "127.0.0.1",
         port: int = 53, timeout: float = QUERY_TIMEOUT) -> str:
    """Ship a message to a listener as a DNS query. Returns the wire name."""
    name = encode(message, zone)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout)
    try:
        sock.sendto(build_query(name), (server, port))
    finally:
        sock.close()
    return name


def listen(host: str = "0.0.0.0", port: int = 53, zone: str | None = None,
           timeout: float | None = None) -> None:
    """Listen for DNS queries and print decoded messages until killed."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((host, port))
    if timeout is not None:
        sock.settimeout(timeout)
    print(f"[+] Listening on udp://{host}:{port}"
          + (f" for zone {_clean_zone(zone)}" if zone else ""))
    print("[+] Ctrl+C to stop.")
    while True:
        try:
            packet, addr = sock.recvfrom(4096)
        except socket.timeout:
            break
        name = parse_query_name(packet)
        if not name:
            continue
        try:
            msg = decode(name, zone)
        except Exception:
            print(f"  [?] {addr[0]}: unparseable name {name}")
            continue
        print(f"  [*] {addr[0]} -> {msg}")


__all__ = [
    "MAX_LABEL", "QUERY_TIMEOUT",
    "encode", "decode", "parse_query_name", "build_query",
    "send", "listen",
]
