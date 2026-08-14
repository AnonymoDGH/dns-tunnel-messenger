import socket
import threading

from dns_tunnel_messenger import (
    build_query, decode, encode, listen, parse_query_name, send,
)


ZONE = "t.example.com"


def test_roundtrip_encode_decode():
    for msg in ("hello", "meet at dawn", "π ≈ 3.14159 — ¡hola!", "x" * 500):
        name = encode(msg, ZONE)
        assert decode(name, ZONE) == msg


def test_encoded_name_is_valid_dns_shape():
    name = encode("the package is loose", ZONE)
    assert name.endswith("." + ZONE)
    for label in name.split(".")[:-3]:
        assert 1 <= len(label) <= 63


def test_parse_query_name():
    packet = build_query(encode("saludos", ZONE))
    assert parse_query_name(packet) == encode("saludos", ZONE)


def test_decode_strips_zone():
    # base32("hello") == NBSWY3DP
    assert decode("NBSWY3DP.t.example.com", ZONE) == "hello"


def test_end_to_end_udp():
    """A real send() reaching a real listen() over loopback."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

    got = {}

    def listener():
        sock.settimeout(5)
        try:
            packet, _ = sock.recvfrom(4096)
            got["name"] = parse_query_name(packet)
        except socket.timeout:
            got["name"] = None
        finally:
            sock.close()

    t = threading.Thread(target=listener)
    t.start()
    send("eyes only", ZONE, server="127.0.0.1", port=port)
    t.join(timeout=6)

    assert got.get("name") == encode("eyes only", ZONE)
