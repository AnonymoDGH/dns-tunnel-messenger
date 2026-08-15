"""Authoritative-style tunnel server with a bidirectional TXT channel.

The server binds UDP, answers every well-formed query for its zone with a
real DNS response, and uses the TXT answer record as a reply channel:

- inbound query names are decoded, authenticated (optional shared key),
  and reassembled into complete messages;
- ACK frames for received chunks ride back in the same TXT answer, so
  clients learn what to retransmit without a second channel;
- application replies produced by a reply handler are chunked into frames
  and queued per client, drained a little on every subsequent query.

Per-client state (keyed by address) lives in a TunnelSession with its own
reassembly buffers, reply queue, and counters. A token-bucket-style rate
limiter drops clients that exceed a query budget per window, and stale
sessions are reaped by TTL.

The server runs its recv loop on a daemon thread; handle_packet() is also
callable directly, which is how the tests drive it without any sockets.
"""

from __future__ import annotations

import socket
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

from .codec import capacity_for_name, clean_zone, decode_from_name, get_codec
from .crypto import NONCE_SIZE, TAG_SIZE, AuthError, CryptoError, open_frame, protect_frame
from .framing import (
    Frame, FrameError, MessageChunker, build_ack_frame, new_message_id,
    pack_frames, parse_ack_seqs, parse_frame, unpack_frames,
)
from .packets import (
    QTYPE_TXT, RCODE_NOERROR, RCODE_REFUSED, RCODE_SERVFAIL,
    build_txt_response, parse_packet,
)
from .reassembly import ReassemblyBuffer, ReassemblyError

__all__ = ["TunnelSession", "TunnelServer", "CRYPTO_OVERHEAD"]

#: Bytes a protected frame adds on top of its plaintext (nonce + tag).
CRYPTO_OVERHEAD = NONCE_SIZE + TAG_SIZE
#: Envelope bytes reserved for the ACK frame that accompanies every
#: response (2-byte length prefix + frame header + one 2-byte seq).
ACK_RESERVE = 2 + 7 + 2

ReplyHandler = Callable[[bytes, str], Optional[bytes]]


@dataclass
class TunnelSession:
    """Per-client state: reassembly buffers, reply queue, counters."""

    client_id: str
    created_at: float
    last_seen: float
    #: Reassembly buffer per inbound message id.
    buffers: Dict[int, ReassemblyBuffer] = field(default_factory=dict)
    #: Fully reassembled inbound messages, oldest first.
    messages: List[bytes] = field(default_factory=list)
    #: Serialized frames waiting to ride out in TXT answers.
    reply_frames: List[bytes] = field(default_factory=list)
    #: Sequence numbers acknowledged per inbound message id.
    acked: Dict[int, set] = field(default_factory=dict)
    #: Message ids already delivered; late duplicates are acked, not re-added.
    completed_msgs: set = field(default_factory=set)
    queries: int = 0
    frames_received: int = 0
    frames_sent: int = 0
    auth_failures: int = 0

    def stats(self) -> dict:
        """Snapshot of this session's counters."""
        return {
            "client_id": self.client_id,
            "queries": self.queries,
            "frames_received": self.frames_received,
            "frames_sent": self.frames_sent,
            "auth_failures": self.auth_failures,
            "messages": len(self.messages),
            "pending_reply_frames": len(self.reply_frames),
            "open_buffers": len(self.buffers),
            "last_seen": self.last_seen,
        }


class TunnelServer:
    """UDP server that decodes tunnel queries and answers with TXT data.

    Parameters
    ----------
    zone: the zone this server is "authoritative" for.
    key: optional shared secret; when set, payloads are authenticated and
        encrypted with the crypto module (both ends must agree).
    codec: wire codec for inbound names (outbound TXT payloads are raw).
    rate_limit / rate_window: per-client query budget per window.
    session_ttl: seconds of silence before a session is reaped.
    reply_handler: called with (message, client_id) for each complete
        inbound message; its return value (if not None) is queued as the
        reply for that client.
    clock: injectable monotonic clock for deterministic tests.
    """

    def __init__(self, zone: str, host: str = "127.0.0.1", port: int = 0,
                 key: Optional[bytes] = None, codec: str = "base32",
                 rate_limit: int = 200, rate_window: float = 1.0,
                 session_ttl: float = 300.0,
                 clock: Callable[[], float] = time.monotonic,
                 reply_handler: Optional[ReplyHandler] = None,
                 max_sessions: int = 1024,
                 reply_ttl: int = 0):
        self.zone = clean_zone(zone)
        self.host = host
        self.port = port
        self.key = bytes(key) if key else None
        self.codec = get_codec(codec)
        self.rate_limit = rate_limit
        self.rate_window = rate_window
        self.session_ttl = session_ttl
        self.clock = clock
        self.reply_handler = reply_handler
        self.max_sessions = max_sessions
        self.reply_ttl = reply_ttl
        self.sessions: Dict[str, TunnelSession] = {}
        self._rate: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        #: Server-wide counters.
        self.counters = {
            "queries": 0, "foreign_zone": 0, "non_txt": 0,
            "decode_errors": 0, "auth_failures": 0, "frame_errors": 0,
            "rate_limited": 0, "messages_received": 0, "replies_queued": 0,
            "acks_received": 0, "sessions_reaped": 0,
        }

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> int:
        """Bind the socket and start the serve thread. Returns the port."""
        if self._thread is not None:
            raise RuntimeError("server already started")
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self.host, self.port))
        self.port = self._sock.getsockname()[1]
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve_loop, name="tunnel-server", daemon=True)
        self._thread.start()
        return self.port

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the serve thread and close the socket."""
        if self._thread is None:
            return
        self._stop.set()
        # Wake the recv loop out of its timeout wait.
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.sendto(b"\x00", (self.host, self.port))
            probe.close()
        except OSError:
            pass
        self._thread.join(timeout)
        self._thread = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _serve_loop(self) -> None:
        assert self._sock is not None
        self._sock.settimeout(0.1)
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            response = self.handle_packet(data, addr)
            if response is not None and self._sock is not None:
                try:
                    self._sock.sendto(response, addr)
                except OSError:
                    break
        self.reap_sessions()

    # -- packet handling ---------------------------------------------------

    def handle_packet(self, data: bytes,
                      addr: Tuple[str, int]) -> Optional[bytes]:
        """Process one query datagram and build the response (or None).

        Never raises: malformed input becomes a SERVFAIL or REFUSED
        response, or None when the packet is not even parseable DNS.
        """
        try:
            query = parse_packet(data)
        except Exception:
            return None
        if query.is_response or not query.questions:
            return None
        question = query.questions[0]
        self.counters["queries"] += 1
        name = question.name.lower()
        if not (name == self.zone or name.endswith("." + self.zone)):
            self.counters["foreign_zone"] += 1
            return build_txt_response(query, b"", rcode=RCODE_REFUSED)
        if question.qtype != QTYPE_TXT:
            self.counters["non_txt"] += 1
            return build_txt_response(query, b"", rcode=RCODE_NOERROR)
        client_id = f"{addr[0]}:{addr[1]}"
        if not self._allow(client_id):
            self.counters["rate_limited"] += 1
            return build_txt_response(query, b"", rcode=RCODE_REFUSED)
        session = self._get_session(client_id)
        session.queries += 1
        session.last_seen = self.clock()
        rcode, payload = self._process_query(session, question.name)
        return build_txt_response(query, payload, ttl=self.reply_ttl, rcode=rcode)

    def _process_query(self, session: TunnelSession,
                       name: str) -> Tuple[int, bytes]:
        """Decode the name, feed frames in, and pack frames out."""
        try:
            raw = decode_from_name(name, self.zone, self.codec)
        except Exception:
            self.counters["decode_errors"] += 1
            return RCODE_SERVFAIL, b""
        if self.key is not None:
            try:
                _, raw = open_frame(raw, self.key)
            except AuthError:
                self.counters["auth_failures"] += 1
                session.auth_failures += 1
                return RCODE_REFUSED, b""
            except CryptoError:
                # Too short to even carry a tag: treat like a bad key.
                self.counters["auth_failures"] += 1
                session.auth_failures += 1
                return RCODE_REFUSED, b""
        try:
            frame = parse_frame(raw)
        except FrameError:
            self.counters["frame_errors"] += 1
            return RCODE_SERVFAIL, b""
        session.frames_received += 1
        new_seqs: List[int] = []
        if frame.ack:
            try:
                seqs = parse_ack_seqs(frame)
            except FrameError:
                self.counters["frame_errors"] += 1
                return RCODE_SERVFAIL, b""
            self.counters["acks_received"] += len(seqs)
            session.acked.setdefault(frame.msg_id, set()).update(seqs)
        else:
            outcome = self._ingest(session, frame)
            if outcome is not None:
                return outcome
            new_seqs = [frame.seq]
        out_frames: List[bytes] = []
        if new_seqs:
            out_frames.append(build_ack_frame(frame.msg_id, new_seqs))
        self._drain_replies(session, out_frames)
        envelope = pack_frames(out_frames)
        session.frames_sent += len(out_frames)
        if self.key is not None and envelope:
            envelope = protect_frame(envelope, self.key)
        return RCODE_NOERROR, envelope

    def _ingest(self, session: TunnelSession,
                frame: Frame) -> Optional[Tuple[int, bytes]]:
        """Feed one data frame into its reassembly buffer."""
        if frame.msg_id in session.completed_msgs:
            # A retransmit of an already-delivered message: ack it again
            # (the caller builds the ack) but do not re-deliver.
            return None
        buffer = session.buffers.get(frame.msg_id)
        if buffer is None:
            buffer = ReassemblyBuffer(expected_total=frame.total,
                                      clock=self.clock)
            session.buffers[frame.msg_id] = buffer
        try:
            buffer.put(frame.seq, frame.payload)
        except (ReassemblyError, ValueError):
            self.counters["frame_errors"] += 1
            return RCODE_SERVFAIL, b""
        if not buffer.is_complete():
            return None
        message = buffer.assemble()
        del session.buffers[frame.msg_id]
        session.completed_msgs.add(frame.msg_id)
        session.messages.append(message)
        self.counters["messages_received"] += 1
        if self.reply_handler is not None:
            reply = self.reply_handler(message, session.client_id)
            if reply is not None:
                self._queue_reply(session, bytes(reply))
        return None

    def _queue_reply(self, session: TunnelSession, reply: bytes) -> None:
        """Chunk a reply into frames and append them to the send queue.

        Each frame rides in the envelope behind a 2-byte length prefix and
        shares the response with the ACK frame for the inbound query, so
        the chunk budget is reduced by the frame's own envelope prefix,
        the ACK reservation, and the crypto envelope when a key is set.
        That guarantees a queued frame always fits a single response.
        """
        overhead = 2 + ACK_RESERVE + (CRYPTO_OVERHEAD if self.key is not None else 0)
        chunker = MessageChunker(reply, self.zone, codec=self.codec,
                                 overhead=overhead)
        session.reply_frames.extend(chunker.frames())
        self.counters["replies_queued"] += chunker.total

    def _drain_replies(self, session: TunnelSession,
                       out_frames: List[bytes]) -> None:
        """Pack queued reply frames into this response while they fit."""
        capacity = capacity_for_name(self.zone, self.codec)
        if self.key is not None:
            capacity -= CRYPTO_OVERHEAD
        budget = capacity - len(pack_frames(out_frames))
        while session.reply_frames:
            frame = session.reply_frames[0]
            cost = len(frame) + 2
            if cost > budget and out_frames:
                break
            if cost > capacity:
                # A frame that can never fit is dropped, not queued forever.
                session.reply_frames.pop(0)
                continue
            out_frames.append(session.reply_frames.pop(0))
            budget -= cost

    # -- sessions and rate limiting ----------------------------------------

    def _get_session(self, client_id: str) -> TunnelSession:
        with self._lock:
            session = self.sessions.get(client_id)
            if session is None:
                if len(self.sessions) >= self.max_sessions:
                    self.reap_sessions(force=True)
                now = self.clock()
                session = TunnelSession(client_id=client_id,
                                        created_at=now, last_seen=now)
                self.sessions[client_id] = session
            return session

    def _allow(self, client_id: str) -> bool:
        """Token-window rate limiter: at most rate_limit queries per window."""
        now = self.clock()
        window = self._rate.setdefault(client_id, deque())
        while window and now - window[0] >= self.rate_window:
            window.popleft()
        if len(window) >= self.rate_limit:
            return False
        window.append(now)
        return True

    def reap_sessions(self, force: bool = False) -> int:
        """Drop sessions idle beyond the TTL (or all of them if forced)."""
        now = self.clock()
        expired = [
            client_id for client_id, session in self.sessions.items()
            if force or now - session.last_seen > self.session_ttl
        ]
        for client_id in expired:
            del self.sessions[client_id]
            self._rate.pop(client_id, None)
        self.counters["sessions_reaped"] += len(expired)
        return len(expired)

    # -- inspection ----------------------------------------------------------

    def messages(self) -> List[Tuple[str, bytes]]:
        """All complete inbound messages as (client_id, payload) pairs."""
        out: List[Tuple[str, bytes]] = []
        for session in self.sessions.values():
            out.extend((session.client_id, message) for message in session.messages)
        return out

    def stats(self) -> dict:
        """Server-wide counters plus a per-session snapshot."""
        return {
            "zone": self.zone,
            "sessions": len(self.sessions),
            "counters": dict(self.counters),
            "session_stats": {
                client_id: session.stats()
                for client_id, session in self.sessions.items()
            },
        }
