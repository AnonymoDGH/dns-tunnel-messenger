"""Tests for the authoritative-style tunnel server."""

import socket

import pytest

from dns_tunnel_messenger.codec import encode_to_name
from dns_tunnel_messenger.crypto import protect_frame, open_frame
from dns_tunnel_messenger.framing import (
    build_ack_frame, build_frame, pack_frames, parse_frame, unpack_frames,
)
from dns_tunnel_messenger.packets import (
    QTYPE_A, QTYPE_TXT, RCODE_NOERROR, RCODE_REFUSED, RCODE_SERVFAIL,
    build_query, first_txt_payload, parse_packet,
)
from dns_tunnel_messenger.server import TunnelServer

ZONE = "t.example.com"
KEY = b"shared-lab-key"


class FakeClock:
    def __init__(self, start: float = 0.0):
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def make_server(**kwargs) -> TunnelServer:
    kwargs.setdefault("clock", FakeClock())
    return TunnelServer(ZONE, **kwargs)


def tunnel_query(frame: bytes, codec: str = "base32", key=None,
                 txid: int = 0x1234, qtype: int = QTYPE_TXT,
                 zone: str = ZONE) -> bytes:
    raw = protect_frame(frame, key) if key is not None else frame
    name = encode_to_name(raw, zone, codec)
    return build_query(name, qtype=qtype, txid=txid)


def response_frames(response: bytes, key=None):
    packet = parse_packet(response)
    payload = first_txt_payload(packet)
    if not payload:
        return packet, []
    if key is not None:
        _, payload = open_frame(payload, key)
    return packet, [parse_frame(raw) for raw in unpack_frames(payload)]


ADDR = ("127.0.0.1", 50001)


class TestRouting:
    def test_unparseable_returns_none(self):
        server = make_server()
        assert server.handle_packet(b"\x00", ADDR) is None
        assert server.handle_packet(b"", ADDR) is None

    def test_response_packet_ignored(self):
        server = make_server()
        # QR bit set -> not a query
        packet = build_query("x." + ZONE)
        response_ish = bytearray(packet)
        response_ish[2] |= 0x80
        assert server.handle_packet(bytes(response_ish), ADDR) is None

    def test_foreign_zone_refused(self):
        server = make_server()
        response = server.handle_packet(build_query("x.other.net"), ADDR)
        packet, frames = response_frames(response)
        assert packet.rcode == RCODE_REFUSED
        assert frames == []
        assert server.counters["foreign_zone"] == 1

    def test_zone_itself_accepted(self):
        server = make_server()
        frame = build_frame(1, 0, 1, b"hi", solo=True)
        response = server.handle_packet(tunnel_query(frame), ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_NOERROR

    def test_non_txt_gets_empty_answer(self):
        server = make_server()
        frame = build_frame(1, 0, 1, b"hi", solo=True)
        response = server.handle_packet(
            tunnel_query(frame, qtype=QTYPE_A), ADDR)
        packet, frames = response_frames(response)
        assert packet.rcode == RCODE_NOERROR
        assert frames == []
        assert server.counters["non_txt"] == 1

    def test_garbage_name_servfail(self):
        server = make_server()
        # valid DNS name, but not valid tunnel payload
        query = build_query("not-base32-!!!." + ZONE, qtype=QTYPE_TXT)
        response = server.handle_packet(query, ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_SERVFAIL
        assert server.counters["decode_errors"] >= 1


class TestInboundMessages:
    def test_single_frame_message(self):
        server = make_server()
        frame = build_frame(7, 0, 1, b"hello server", solo=True)
        response = server.handle_packet(tunnel_query(frame), ADDR)
        packet, frames = response_frames(response)
        assert packet.rcode == RCODE_NOERROR
        assert len(frames) == 1
        ack = frames[0]
        assert ack.ack and ack.msg_id == 7
        assert server.messages() == [(f"{ADDR[0]}:{ADDR[1]}", b"hello server")]

    def test_multi_frame_out_of_order(self):
        server = make_server()
        frames = [
            build_frame(9, 2, 3, b"c", fin=True),
            build_frame(9, 0, 3, b"a"),
            build_frame(9, 1, 3, b"b"),
        ]
        for frame in frames:
            response = server.handle_packet(tunnel_query(frame), ADDR)
            packet, acks = response_frames(response)
            assert packet.rcode == RCODE_NOERROR
            assert len(acks) == 1 and acks[0].ack
        assert server.messages() == [(f"{ADDR[0]}:{ADDR[1]}", b"abc")]
        assert server.counters["messages_received"] == 1

    def test_duplicate_frames_absorbed(self):
        server = make_server()
        frame = build_frame(3, 0, 1, b"once", solo=True)
        server.handle_packet(tunnel_query(frame), ADDR)
        server.handle_packet(tunnel_query(frame), ADDR)
        assert len(server.messages()) == 1
        assert server.counters["messages_received"] == 1

    def test_bad_frame_header_servfail(self):
        server = make_server()
        response = server.handle_packet(tunnel_query(b"\x00\x01"), ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_SERVFAIL
        assert server.counters["frame_errors"] >= 1

    def test_seq_beyond_total_servfail(self):
        server = make_server()
        frame = build_frame(5, 0, 1, b"x", solo=True)
        bad = bytearray(frame)
        bad[3] = 0x02  # seq = 2 with total = 1
        bad[0] = 0x00  # clear solo/fin flags
        response = server.handle_packet(tunnel_query(bytes(bad)), ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_SERVFAIL


class TestReplyChannel:
    def test_reply_rides_in_txt_answer(self):
        server = make_server(reply_handler=lambda msg, cid: b"pong:" + msg)
        frame = build_frame(1, 0, 1, b"ping", solo=True)
        response = server.handle_packet(tunnel_query(frame), ADDR)
        packet, frames = response_frames(response)
        assert packet.rcode == RCODE_NOERROR
        data_frames = [f for f in frames if not f.ack]
        assert len(data_frames) == 1
        assert data_frames[0].payload == b"pong:ping"
        assert server.counters["replies_queued"] == 1

    def test_large_reply_spans_queries(self):
        big = b"R" * 1500  # needs several frames under this zone

        def reply_once(msg, cid):
            return big if msg == b"kick" else None

        server = make_server(reply_handler=reply_once)
        frame = build_frame(1, 0, 1, b"kick", solo=True)
        groups: dict = {}

        def collect(response):
            _, frames = response_frames(response)
            for f in frames:
                if not f.ack:
                    groups.setdefault(f.msg_id, []).append(f)

        # The server piggybacks reply frames onto the very response that
        # completes the inbound message, so the kick's ACK response must
        # be collected too.
        collect(server.handle_packet(tunnel_query(frame), ADDR))
        for _ in range(20):
            poke = build_frame(2, 0, 1, b"nudge", solo=True)
            collect(server.handle_packet(tunnel_query(poke), ADDR))
            done = any(len(fs) >= fs[0].total for fs in groups.values())
            if done:
                break
        complete = [fs for fs in groups.values() if len(fs) >= fs[0].total]
        assert complete, "reply frames never fully drained"
        reply_frames = sorted(complete[0], key=lambda f: f.seq)
        total = reply_frames[0].total
        assert b"".join(f.payload for f in reply_frames[:total]) == big

    def test_no_reply_when_handler_returns_none(self):
        server = make_server(reply_handler=lambda msg, cid: None)
        frame = build_frame(1, 0, 1, b"x", solo=True)
        response = server.handle_packet(tunnel_query(frame), ADDR)
        _, frames = response_frames(response)
        assert all(f.ack for f in frames)

    def test_client_ack_recorded(self):
        server = make_server()
        ack = build_ack_frame(42, [0, 1, 2])
        response = server.handle_packet(tunnel_query(ack), ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_NOERROR
        assert server.counters["acks_received"] == 3
        session = list(server.sessions.values())[0]
        assert session.acked[42] == {0, 1, 2}


class TestCryptoMode:
    def test_protected_roundtrip(self):
        server = make_server(key=KEY)
        frame = build_frame(1, 0, 1, b"encrypted hello", solo=True)
        response = server.handle_packet(tunnel_query(frame, key=KEY), ADDR)
        packet, frames = response_frames(response, key=KEY)
        assert packet.rcode == RCODE_NOERROR
        assert frames[0].ack
        assert server.messages()[0][1] == b"encrypted hello"

    def test_wrong_key_refused(self):
        server = make_server(key=KEY)
        frame = build_frame(1, 0, 1, b"x", solo=True)
        response = server.handle_packet(
            tunnel_query(frame, key=b"wrong-key"), ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_REFUSED
        assert server.counters["auth_failures"] == 1

    def test_cleartext_to_crypto_server_refused(self):
        server = make_server(key=KEY)
        frame = build_frame(1, 0, 1, b"x", solo=True)
        response = server.handle_packet(tunnel_query(frame), ADDR)
        packet, _ = response_frames(response)
        assert packet.rcode == RCODE_REFUSED


class TestRateLimitAndSessions:
    def test_rate_limit(self):
        clock = FakeClock()
        server = TunnelServer(ZONE, rate_limit=3, rate_window=1.0, clock=clock)
        frame = build_frame(1, 0, 1, b"x", solo=True)
        query = tunnel_query(frame)
        for _ in range(3):
            packet, _ = response_frames(server.handle_packet(query, ADDR))
            assert packet.rcode == RCODE_NOERROR
        packet, _ = response_frames(server.handle_packet(query, ADDR))
        assert packet.rcode == RCODE_REFUSED
        assert server.counters["rate_limited"] == 1
        clock.advance(1.1)
        packet, _ = response_frames(server.handle_packet(query, ADDR))
        assert packet.rcode == RCODE_NOERROR

    def test_rate_limit_per_client(self):
        clock = FakeClock()
        server = TunnelServer(ZONE, rate_limit=1, rate_window=1.0, clock=clock)
        frame = build_frame(1, 0, 1, b"x", solo=True)
        query = tunnel_query(frame)
        packet, _ = response_frames(server.handle_packet(query, ADDR))
        assert packet.rcode == RCODE_NOERROR
        other = ("127.0.0.1", 50002)
        packet, _ = response_frames(server.handle_packet(query, other))
        assert packet.rcode == RCODE_NOERROR  # different client, fresh budget

    def test_session_reaping(self):
        clock = FakeClock()
        server = TunnelServer(ZONE, session_ttl=10.0, clock=clock)
        frame = build_frame(1, 0, 1, b"x", solo=True)
        server.handle_packet(tunnel_query(frame), ADDR)
        assert len(server.sessions) == 1
        clock.advance(5.0)
        assert server.reap_sessions() == 0
        clock.advance(6.0)
        assert server.reap_sessions() == 1
        assert len(server.sessions) == 0
        assert server.counters["sessions_reaped"] == 1

    def test_stats_snapshot(self):
        server = make_server()
        frame = build_frame(1, 0, 1, b"x", solo=True)
        server.handle_packet(tunnel_query(frame), ADDR)
        stats = server.stats()
        assert stats["zone"] == ZONE
        assert stats["sessions"] == 1
        assert stats["counters"]["queries"] == 1
        session_stats = list(stats["session_stats"].values())[0]
        assert session_stats["queries"] == 1
        assert session_stats["messages"] == 1


class TestLoopbackSocket:
    def test_start_stop_and_real_udp(self):
        server = TunnelServer(ZONE, host="127.0.0.1", port=0)
        port = server.start()
        try:
            assert port > 0
            frame = build_frame(1, 0, 1, b"over the wire", solo=True)
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.settimeout(3.0)
            try:
                sock.sendto(tunnel_query(frame), ("127.0.0.1", port))
                data, _ = sock.recvfrom(65535)
            finally:
                sock.close()
            packet, frames = response_frames(data)
            assert packet.rcode == RCODE_NOERROR
            assert frames[0].ack
            assert server.messages()[0][1] == b"over the wire"
        finally:
            server.stop()
        assert server._thread is None

    def test_double_start_rejected(self):
        server = TunnelServer(ZONE, host="127.0.0.1", port=0)
        server.start()
        try:
            with pytest.raises(RuntimeError):
                server.start()
        finally:
            server.stop()

    def test_stop_without_start_is_noop(self):
        server = TunnelServer(ZONE)
        server.stop()  # must not raise
