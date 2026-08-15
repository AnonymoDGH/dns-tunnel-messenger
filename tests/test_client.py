"""Tests for the reliable tunnel client."""

import socket

import pytest

from dns_tunnel_messenger.client import SendResult, TunnelClient
from dns_tunnel_messenger.framing import parse_frame, unpack_frames
from dns_tunnel_messenger.packets import first_txt_payload, parse_packet
from dns_tunnel_messenger.server import TunnelServer
from dns_tunnel_messenger.simulator import FakeClock, FakeUdpEndpoint, JitterModel, LossModel

ZONE = "t.example.com"
KEY = b"client-server-key"


class FakeClockLite(FakeClock):
    pass


def wired_client(server: TunnelServer, loss_rate: float = 0.0, seed: int = 0,
                 key=None, **kwargs) -> TunnelClient:
    """A TunnelClient whose transport talks straight to the server."""
    clock = FakeClockLite()
    loss = LossModel(loss_rate, seed=seed)
    jitter = JitterModel(base_rtt=0.001, jitter=0.0, seed=seed)
    addr = ("127.0.0.1", 41000)

    def factory():
        return FakeUdpEndpoint(server, addr, loss, jitter, clock)

    def fake_sleep(dt: float) -> None:
        clock.advance(dt)

    client = TunnelClient(
        ZONE, server=addr[0], port=addr[1], key=key,
        socket_factory=factory, sleep=fake_sleep, clock=clock, **kwargs)
    client._test_loss = loss  # type: ignore[attr-defined]
    return client


class TestSendResult:
    def test_as_dict(self):
        result = SendResult(msg_id=1, total=3, acked=3, retransmits=1,
                            queries_sent=4, success=True, elapsed=0.5)
        data = result.as_dict()
        assert data["success"] is True
        assert data["acked"] == 3
        assert data["replies"] == 0


class TestSendReliable:
    def test_small_message_no_loss(self):
        server = TunnelServer(ZONE)
        client = wired_client(server)
        result = client.send_message(b"hello")
        assert result.success
        assert result.total == 1
        assert result.acked == 1
        assert result.retransmits == 0
        assert server.messages()[0][1] == b"hello"

    def test_large_message_no_loss(self):
        server = TunnelServer(ZONE)
        client = wired_client(server, window_size=3)
        payload = bytes(range(256)) * 3
        result = client.send_message(payload)
        assert result.success
        assert result.total > 1
        assert result.acked == result.total
        assert server.messages()[0][1] == payload

    def test_message_survives_heavy_loss(self):
        """30% loss in both directions still delivers (retries work)."""
        server = TunnelServer(ZONE)
        client = wired_client(server, loss_rate=0.3, seed=42,
                              window_size=2, rto=0.05, max_retries=20)
        payload = b"resilient cargo " * 20
        result = client.send_message(payload)
        assert result.success
        assert result.retransmits > 0
        assert server.messages()[0][1] == payload

    def test_total_loss_gives_up(self):
        server = TunnelServer(ZONE)
        client = wired_client(server, loss_rate=1.0, seed=1, max_retries=3)
        result = client.send_message(b"never arrives")
        assert not result.success
        assert result.acked == 0
        assert server.messages() == []

    def test_progress_callback(self):
        server = TunnelServer(ZONE)
        client = wired_client(server, window_size=2)
        payload = b"p" * 600
        events = []
        result = client.send_message(
            payload, progress=lambda q, a, t, r: events.append((q, a, t, r)))
        assert result.success
        assert events
        queries, acked, total, retransmits = events[-1]
        assert total == result.total
        assert acked == result.total
        assert queries == result.queries_sent
        # acked never decreases across events
        acks = [a for _, a, _, _ in events]
        assert acks == sorted(acks)

    def test_reply_collected(self):
        server = TunnelServer(ZONE, reply_handler=lambda m, c: b"echo:" + m)
        client = wired_client(server)
        result = client.send_message(b"ping")
        assert result.success
        assert result.replies == [b"echo:ping"]

    def test_crypto_mode_end_to_end(self):
        server = TunnelServer(ZONE, key=KEY)
        client = wired_client(server, key=KEY)
        payload = b"encrypted end to end"
        result = client.send_message(payload)
        assert result.success
        assert server.messages()[0][1] == payload

    def test_crypto_mismatch_fails(self):
        server = TunnelServer(ZONE, key=KEY)
        client = wired_client(server, key=b"different", max_retries=2)
        result = client.send_message(b"nope")
        assert not result.success
        assert server.messages() == []

    def test_empty_message(self):
        server = TunnelServer(ZONE)
        client = wired_client(server)
        result = client.send_message(b"")
        assert result.success
        assert server.messages()[0][1] == b""

    def test_send_file(self, tmp_path):
        server = TunnelServer(ZONE)
        client = wired_client(server)
        path = tmp_path / "cargo.bin"
        payload = bytes(range(256)) * 2
        path.write_bytes(payload)
        result = client.send_file(path)
        assert result.success
        assert server.messages()[0][1] == payload


class TestRealUdp:
    def test_loopback_send(self):
        """Client and server over a real loopback UDP socket."""
        server = TunnelServer(ZONE, host="127.0.0.1", port=0)
        port = server.start()
        try:
            client = TunnelClient(ZONE, server="127.0.0.1", port=port,
                                  timeout=2.0, rto=0.2, max_retries=5)
            result = client.send_message(b"real udp cargo")
            assert result.success
            assert server.messages()[0][1] == b"real udp cargo"
        finally:
            server.stop()

    def test_loopback_with_reply(self):
        server = TunnelServer(ZONE, host="127.0.0.1", port=0,
                              reply_handler=lambda m, c: b"ack:" + m)
        port = server.start()
        try:
            client = TunnelClient(ZONE, server="127.0.0.1", port=port,
                                  timeout=2.0)
            result = client.send_message(b"ping")
            assert result.success
            assert result.replies == [b"ack:ping"]
        finally:
            server.stop()

    def test_no_server_times_out(self):
        # Bind a socket to grab a free port, then close it: nothing listens.
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        client = TunnelClient(ZONE, server="127.0.0.1", port=port,
                              timeout=0.05, rto=0.05, max_retries=1)
        result = client.send_message(b"shout into the void")
        assert not result.success
        assert result.acked == 0


class TestResponseParsing:
    def test_garbage_response_ignored(self):
        """A non-DNS response must not crash the client."""
        class GarbageSocket:
            def settimeout(self, value):
                pass

            def sendto(self, data, addr):
                return len(data)

            def recvfrom(self, bufsize):
                return b"\xde\xad\xbe\xef", ("127.0.0.1", 1)

            def close(self):
                pass

        client = TunnelClient(ZONE, socket_factory=GarbageSocket,
                              sleep=lambda dt: None, max_retries=1, rto=0.01)
        result = client.send_message(b"x")
        assert not result.success

    def test_txt_without_envelope_ignored(self):
        from dns_tunnel_messenger.packets import build_txt_response
        from dns_tunnel_messenger.packets import parse_packet as pp

        class TxtSocket:
            def settimeout(self, value):
                pass

            def sendto(self, data, addr):
                query = pp(data)
                self.response = build_txt_response(query, b"not-an-envelope")
                return len(data)

            def recvfrom(self, bufsize):
                return self.response, ("127.0.0.1", 1)

            def close(self):
                pass

        client = TunnelClient(ZONE, socket_factory=TxtSocket,
                              sleep=lambda dt: None, max_retries=1, rto=0.01)
        result = client.send_message(b"x")
        assert not result.success
