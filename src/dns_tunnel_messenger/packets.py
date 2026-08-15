"""Full DNS packet builder and parser.

The legacy helpers in the package root build and parse bare query names.
This module goes further: it models the whole packet — header flags,
opcodes, rcodes, question and resource-record sections, TXT answer records
(the response channel), name compression pointers, and EDNS0 OPT records.

The parser is defensive: every offset is bounds-checked, compression
pointer chains are depth-limited, and malformed input raises PacketError
instead of returning garbage. The builder can emit compressed responses
through NameCompressor, which shrinks replies that repeat the query name.

Layout reference (RFC 1035 section 4.1):

    +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
    |                      ID                       |
    +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
    |QR| Opcode |AA|TC|RD|RA| Z|AD|CD|    RCODE     |
    +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
    |  QDCOUNT  |  ANCOUNT  |  NSCOUNT  |  ARCOUNT  |
    +--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+--+
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .codec import MAX_LABEL

__all__ = [
    "FLAG_QR", "FLAG_AA", "FLAG_TC", "FLAG_RD", "FLAG_RA", "FLAG_AD", "FLAG_CD",
    "OPCODE_QUERY", "OPCODE_IQUERY", "OPCODE_STATUS",
    "RCODE_NOERROR", "RCODE_FORMERR", "RCODE_SERVFAIL", "RCODE_NXDOMAIN",
    "RCODE_NOTIMP", "RCODE_REFUSED", "RCODE_NAMES",
    "QTYPE_A", "QTYPE_NS", "QTYPE_CNAME", "QTYPE_SOA", "QTYPE_MX",
    "QTYPE_TXT", "QTYPE_OPT", "QTYPE_ANY", "QTYPE_NAMES",
    "QCLASS_IN", "QCLASS_CH", "QCLASS_ANY",
    "EDNS_OPT_CLIENT_SUBNET", "EDNS_OPT_COOKIE", "EDNS_OPT_PADDING",
    "HEADER_SIZE", "MAX_UDP_PAYLOAD", "MAX_POINTER_DEPTH",
    "PacketError", "DnsQuestion", "EdnsOption", "DnsRecord", "DnsPacket",
    "encode_name", "build_header", "parse_header",
    "build_query", "parse_name", "parse_packet",
    "build_txt_rdata", "parse_txt_rdata",
    "NameCompressor", "build_txt_response", "first_txt_payload",
    "build_edns_opt_record", "random_txid",
]

# -- header flag bits -------------------------------------------------------
FLAG_QR = 0x8000   # 1 = response, 0 = query
FLAG_AA = 0x0400   # authoritative answer
FLAG_TC = 0x0200   # truncated
FLAG_RD = 0x0100   # recursion desired
FLAG_RA = 0x0080   # recursion available
FLAG_AD = 0x0020   # authenticated data
FLAG_CD = 0x0010   # checking disabled

OPCODE_QUERY = 0
OPCODE_IQUERY = 1
OPCODE_STATUS = 2

RCODE_NOERROR = 0
RCODE_FORMERR = 1
RCODE_SERVFAIL = 2
RCODE_NXDOMAIN = 3
RCODE_NOTIMP = 4
RCODE_REFUSED = 5
RCODE_NAMES = {
    RCODE_NOERROR: "NOERROR", RCODE_FORMERR: "FORMERR",
    RCODE_SERVFAIL: "SERVFAIL", RCODE_NXDOMAIN: "NXDOMAIN",
    RCODE_NOTIMP: "NOTIMP", RCODE_REFUSED: "REFUSED",
}

# -- types and classes ------------------------------------------------------
QTYPE_A = 1
QTYPE_NS = 2
QTYPE_CNAME = 5
QTYPE_SOA = 6
QTYPE_MX = 15
QTYPE_TXT = 16
QTYPE_OPT = 41     # EDNS0 pseudo-record
QTYPE_ANY = 255
QTYPE_NAMES = {
    QTYPE_A: "A", QTYPE_NS: "NS", QTYPE_CNAME: "CNAME", QTYPE_SOA: "SOA",
    QTYPE_MX: "MX", QTYPE_TXT: "TXT", QTYPE_OPT: "OPT", QTYPE_ANY: "ANY",
}

QCLASS_IN = 1
QCLASS_CH = 3
QCLASS_ANY = 255

# -- EDNS0 option codes -----------------------------------------------------
EDNS_OPT_CLIENT_SUBNET = 8
EDNS_OPT_COOKIE = 10
EDNS_OPT_PADDING = 12

HEADER_SIZE = 12
MAX_UDP_PAYLOAD = 65535
MAX_POINTER_DEPTH = 16


class PacketError(ValueError):
    """Raised when a DNS packet cannot be built or parsed."""


@dataclass(frozen=True)
class DnsQuestion:
    """One entry of the question section."""
    name: str
    qtype: int
    qclass: int

    @property
    def qtype_name(self) -> str:
        return QTYPE_NAMES.get(self.qtype, f"TYPE{self.qtype}")


@dataclass(frozen=True)
class EdnsOption:
    """One EDNS0 option carried inside an OPT record."""
    code: int
    data: bytes


@dataclass(frozen=True)
class DnsRecord:
    """One resource record from any section."""
    name: str
    rtype: int
    rclass: int
    ttl: int
    rdata: bytes

    @property
    def rtype_name(self) -> str:
        return QTYPE_NAMES.get(self.rtype, f"TYPE{self.rtype}")

    def txt_payload(self) -> Optional[bytes]:
        """Joined TXT character-strings, or None for non-TXT records."""
        if self.rtype != QTYPE_TXT:
            return None
        return parse_txt_rdata(self.rdata)


@dataclass
class DnsPacket:
    """A fully parsed DNS packet."""
    txid: int
    flags: int
    questions: List[DnsQuestion] = field(default_factory=list)
    answers: List[DnsRecord] = field(default_factory=list)
    authorities: List[DnsRecord] = field(default_factory=list)
    additionals: List[DnsRecord] = field(default_factory=list)

    @property
    def is_response(self) -> bool:
        return bool(self.flags & FLAG_QR)

    @property
    def opcode(self) -> int:
        return (self.flags >> 11) & 0x0F

    @property
    def rcode(self) -> int:
        return self.flags & 0x0F

    @property
    def rcode_name(self) -> str:
        return RCODE_NAMES.get(self.rcode, f"RCODE{self.rcode}")

    @property
    def authoritative(self) -> bool:
        return bool(self.flags & FLAG_AA)

    @property
    def truncated(self) -> bool:
        return bool(self.flags & FLAG_TC)

    @property
    def recursion_desired(self) -> bool:
        return bool(self.flags & FLAG_RD)

    def edns_records(self) -> List[DnsRecord]:
        """OPT pseudo-records from the additional section."""
        return [rr for rr in self.additionals if rr.rtype == QTYPE_OPT]

    def edns_options(self) -> List[EdnsOption]:
        """All EDNS0 options across every OPT record."""
        options: List[EdnsOption] = []
        for rr in self.edns_records():
            options.extend(parse_edns_options(rr.rdata))
        return options

    def edns_udp_size(self) -> Optional[int]:
        """Advertised UDP payload size of the first OPT record, if any."""
        records = self.edns_records()
        return records[0].rclass if records else None


# ---------------------------------------------------------------------------
# Name encoding / decoding
# ---------------------------------------------------------------------------

def encode_name(name: str) -> bytes:
    """Encode a dotted name as length-prefixed labels plus the root octet.

    Accepts a trailing root dot. Raises PacketError on empty labels,
    over-long labels, or a name that cannot fit on the wire.
    """
    name = name.strip().rstrip(".")
    if not name:
        raise PacketError("cannot encode an empty name")
    out = bytearray()
    for label in name.split("."):
        if not label:
            raise PacketError(f"empty label in name {name!r}")
        try:
            raw = label.encode("ascii")
        except UnicodeEncodeError as exc:
            raise PacketError(f"label {label!r} is not ASCII") from exc
        if len(raw) > MAX_LABEL:
            raise PacketError(f"label {label!r} exceeds {MAX_LABEL} octets")
        out.append(len(raw))
        out.extend(raw)
    out.append(0)
    if len(out) > 255:
        raise PacketError(f"encoded name exceeds 255 octets: {name!r}")
    return bytes(out)


def parse_name(data: bytes, offset: int) -> Tuple[str, int]:
    """Parse a possibly-compressed name starting at offset.

    Returns (dotted name, offset just past the name in the original
    stream). Compression pointers (top two bits set) are followed with a
    depth limit; the returned offset always reflects only the first pointer
    hop, per RFC 1035 section 4.1.4. Raises PacketError on truncation,
    out-of-bounds pointers, and pointer loops.
    """
    data = bytes(data)
    labels: List[str] = []
    visited: set = set()
    end_offset: Optional[int] = None
    pos = offset
    depth = 0
    while True:
        if pos >= len(data):
            raise PacketError("name runs past end of packet")
        length = data[pos]
        if length == 0:
            if end_offset is None:
                end_offset = pos + 1
            break
        if length & 0xC0 == 0xC0:
            if pos + 1 >= len(data):
                raise PacketError("truncated compression pointer")
            target = ((length & 0x3F) << 8) | data[pos + 1]
            if end_offset is None:
                end_offset = pos + 2
            if target >= len(data):
                raise PacketError(f"compression pointer {target} out of bounds")
            if target in visited or depth >= MAX_POINTER_DEPTH:
                raise PacketError("compression pointer loop detected")
            visited.add(target)
            pos = target
            depth += 1
            continue
        if length & 0xC0:
            raise PacketError(f"reserved label type {length:#04x}")
        if pos + 1 + length > len(data):
            raise PacketError("label runs past end of packet")
        labels.append(data[pos + 1:pos + 1 + length].decode("ascii", "replace"))
        pos += 1 + length
    return ".".join(labels), end_offset if end_offset is not None else pos + 1


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

def build_header(txid: int, flags: int, qdcount: int = 1, ancount: int = 0,
                 nscount: int = 0, arcount: int = 0) -> bytes:
    """Serialize the 12-byte DNS header."""
    for value, name, limit in (
        (txid, "txid", 0xFFFF), (flags, "flags", 0xFFFF),
        (qdcount, "qdcount", 0xFFFF), (ancount, "ancount", 0xFFFF),
        (nscount, "nscount", 0xFFFF), (arcount, "arcount", 0xFFFF),
    ):
        if not 0 <= value <= limit:
            raise PacketError(f"{name} out of range: {value}")
    return struct.pack(">HHHHHH", txid, flags, qdcount, ancount, nscount, arcount)


def parse_header(data: bytes) -> Tuple[int, int, int, int, int, int]:
    """Parse the 12-byte header into (txid, flags, qd, an, ns, ar)."""
    if len(data) < HEADER_SIZE:
        raise PacketError(f"packet shorter than header: {len(data)} bytes")
    return struct.unpack(">HHHHHH", data[:HEADER_SIZE])  # type: ignore[return-value]


def random_txid(rng: Optional[object] = None) -> int:
    """Draw a random 16-bit transaction id (seedable for tests)."""
    if rng is not None:
        return int(rng.randint(0, 0xFFFF))  # type: ignore[attr-defined]
    return int.from_bytes(os.urandom(2), "big")


# ---------------------------------------------------------------------------
# Query building / parsing
# ---------------------------------------------------------------------------

def build_query(name: str, qtype: int = QTYPE_A, qclass: int = QCLASS_IN,
                txid: int = 0x1234, recursion: bool = True,
                edns_udp_size: Optional[int] = None,
                edns_options: Optional[List[Tuple[int, bytes]]] = None) -> bytes:
    """Build a complete DNS query packet.

    With edns_udp_size set, an OPT record is appended to the additional
    section (optionally carrying raw EDNS0 options), which is how real
    resolvers advertise larger UDP buffers.
    """
    flags = FLAG_RD if recursion else 0
    arcount = 1 if edns_udp_size is not None else 0
    out = bytearray(build_header(txid, flags, qdcount=1, arcount=arcount))
    out.extend(encode_name(name))
    out.extend(struct.pack(">HH", qtype, qclass))
    if edns_udp_size is not None:
        out.extend(build_edns_opt_record(udp_size=edns_udp_size,
                                         options=edns_options or []))
    return bytes(out)


def _parse_records(data: bytes, offset: int, count: int) -> Tuple[List[DnsRecord], int]:
    records: List[DnsRecord] = []
    pos = offset
    for _ in range(count):
        name, pos = parse_name(data, pos)
        if pos + 10 > len(data):
            raise PacketError("resource record header truncated")
        rtype, rclass, ttl, rdlength = struct.unpack(">HHIH", data[pos:pos + 10])
        pos += 10
        if pos + rdlength > len(data):
            raise PacketError("resource record data truncated")
        rdata = data[pos:pos + rdlength]
        pos += rdlength
        records.append(DnsRecord(name=name, rtype=rtype, rclass=rclass,
                                 ttl=ttl, rdata=rdata))
    return records, pos


def parse_packet(data: bytes) -> DnsPacket:
    """Parse a full DNS packet (query or response).

    Raises PacketError for anything structurally invalid. The result keeps
    raw rdata per record; helpers like DnsRecord.txt_payload() interpret it.
    """
    data = bytes(data)
    txid, flags, qd, an, ns, ar = parse_header(data)
    pos = HEADER_SIZE
    questions: List[DnsQuestion] = []
    for _ in range(qd):
        name, pos = parse_name(data, pos)
        if pos + 4 > len(data):
            raise PacketError("question section truncated")
        qtype, qclass = struct.unpack(">HH", data[pos:pos + 4])
        pos += 4
        questions.append(DnsQuestion(name=name, qtype=qtype, qclass=qclass))
    answers, pos = _parse_records(data, pos, an)
    authorities, pos = _parse_records(data, pos, ns)
    additionals, pos = _parse_records(data, pos, ar)
    return DnsPacket(txid=txid, flags=flags, questions=questions,
                     answers=answers, authorities=authorities,
                     additionals=additionals)


# ---------------------------------------------------------------------------
# TXT records
# ---------------------------------------------------------------------------

def build_txt_rdata(payload: bytes) -> bytes:
    """Split payload into DNS character-strings (each <= 255 octets).

    An empty payload produces one empty string, as required for a valid
    TXT record with zero data.
    """
    payload = bytes(payload)
    if not payload:
        return b"\x00"
    out = bytearray()
    for i in range(0, len(payload), 255):
        piece = payload[i:i + 255]
        out.append(len(piece))
        out.extend(piece)
    return bytes(out)


def parse_txt_rdata(rdata: bytes) -> bytes:
    """Join the character-strings of a TXT rdata blob."""
    rdata = bytes(rdata)
    out = bytearray()
    pos = 0
    while pos < len(rdata):
        length = rdata[pos]
        if pos + 1 + length > len(rdata):
            raise PacketError("TXT character-string truncated")
        out.extend(rdata[pos + 1:pos + 1 + length])
        pos += 1 + length
    return bytes(out)


def first_txt_payload(packet: DnsPacket) -> Optional[bytes]:
    """Payload of the first TXT answer record, or None if there is none."""
    for record in packet.answers:
        payload = record.txt_payload()
        if payload is not None:
            return payload
    return None


# ---------------------------------------------------------------------------
# EDNS0
# ---------------------------------------------------------------------------

def parse_edns_options(rdata: bytes) -> List[EdnsOption]:
    """Parse the option list of an OPT record rdata blob."""
    rdata = bytes(rdata)
    options: List[EdnsOption] = []
    pos = 0
    while pos < len(rdata):
        if pos + 4 > len(rdata):
            raise PacketError("EDNS0 option header truncated")
        code, length = struct.unpack(">HH", rdata[pos:pos + 4])
        pos += 4
        if pos + length > len(rdata):
            raise PacketError("EDNS0 option data truncated")
        options.append(EdnsOption(code=code, data=rdata[pos:pos + length]))
        pos += length
    return options


def build_edns_opt_record(udp_size: int = 4096, extended_rcode: int = 0,
                          version: int = 0, dnssec_ok: bool = False,
                          options: Optional[List[Tuple[int, bytes]]] = None) -> bytes:
    """Build an OPT pseudo-record for the additional section.

    The record name is the root, type is OPT (41), class carries the
    advertiser's UDP payload size, and the TTL field packs the extended
    rcode, version, and the DO (DNSSEC OK) bit.
    """
    if not 0 <= udp_size <= 0xFFFF:
        raise PacketError(f"udp_size out of range: {udp_size}")
    ttl = ((extended_rcode & 0xFF) << 24) | ((version & 0xFF) << 16)
    if dnssec_ok:
        ttl |= 0x8000
    rdata = bytearray()
    for code, data in options or []:
        if not 0 <= code <= 0xFFFF:
            raise PacketError(f"EDNS0 option code out of range: {code}")
        if len(data) > 0xFFFF:
            raise PacketError("EDNS0 option data too long")
        rdata.extend(struct.pack(">HH", code, len(data)))
        rdata.extend(bytes(data))
    out = bytearray(b"\x00")                      # root name
    out.extend(struct.pack(">HHIH", QTYPE_OPT, udp_size, ttl, len(rdata)))
    out.extend(rdata)
    return bytes(out)


# ---------------------------------------------------------------------------
# Response building
# ---------------------------------------------------------------------------

class NameCompressor:
    """Tracks wire offsets of emitted names so repeats become pointers.

    Feed it the bytes you have written so far via note(); ask it to render
    a name with render(). When a suffix of the name already appears on the
    wire, the tail is replaced by a two-byte pointer. Only whole-label
    suffixes are candidates, which keeps the compressor correct by
    construction.
    """

    def __init__(self) -> None:
        self._offsets: Dict[str, int] = {}

    def note(self, name: str, offset: int) -> None:
        """Remember that name starts at offset, and where each suffix starts.

        The wire form of "a.b.c" is [1]a[1]b[1]c[0], so label "a" sits at
        offset, label "b" at offset + 1 + len(a), and so on. Each suffix is
        recorded at the offset of its first label so later names can point
        into the middle of this one.
        """
        labels = name.strip().rstrip(".").lower().split(".")
        pos = offset
        for start in range(len(labels)):
            suffix = ".".join(labels[start:])
            if suffix and suffix not in self._offsets:
                self._offsets[suffix] = pos
            pos += 1 + len(labels[start].encode("ascii"))

    def render(self, name: str, offset: int) -> bytes:
        """Encode name at offset, using a pointer for a known suffix.

        The name's own position is recorded first so later names can point
        back at it. While emitting, if a suffix is already on the wire at a
        different position, the tail is replaced by a two-byte pointer. The
        guard against pointing at the byte we are about to write keeps a
        first-time render from ever compressing against itself.
        """
        self.note(name, offset)
        labels = name.strip().rstrip(".").split(".")
        out = bytearray()
        for start in range(len(labels)):
            suffix = ".".join(labels[start:]).lower()
            target = self._offsets.get(suffix)
            # The pointer field is 14 bits wide, so targets beyond 0x3FFF
            # cannot be represented and are emitted literally instead.
            if (target is not None and target != offset + len(out)
                    and target <= 0x3FFF):
                out.extend(struct.pack(">H", 0xC000 | target))
                return bytes(out)
            label = labels[start].encode("ascii")
            if len(label) > MAX_LABEL:
                raise PacketError(f"label too long for compression: {labels[start]!r}")
            out.append(len(label))
            out.extend(label)
        out.append(0)
        return bytes(out)


def build_txt_response(query: DnsPacket, payload: bytes, ttl: int = 0,
                       rcode: int = RCODE_NOERROR,
                       compress: bool = True) -> bytes:
    """Build an authoritative TXT response answering the packet's question.

    The response echoes the query's txid and question, sets QR and AA, and
    carries payload in one TXT record. With compress=True the answer name
    is emitted as a pointer back at the question name (offset 12), which is
    exactly what real authoritative servers do.
    """
    if not query.questions:
        raise PacketError("query has no question to answer")
    question = query.questions[0]
    flags = FLAG_QR | FLAG_AA | FLAG_RD | rcode
    header = build_header(query.txid, flags, qdcount=1, ancount=1)
    body = bytearray()
    if compress:
        compressor = NameCompressor()
        question_wire = compressor.render(question.name, HEADER_SIZE)
        body.extend(question_wire)
        body.extend(struct.pack(">HH", question.qtype, question.qclass))
        answer_name = compressor.render(question.name, HEADER_SIZE + len(body))
    else:
        body.extend(encode_name(question.name))
        body.extend(struct.pack(">HH", question.qtype, question.qclass))
        answer_name = encode_name(question.name)
    rdata = build_txt_rdata(payload)
    body.extend(answer_name)
    body.extend(struct.pack(">HHIH", QTYPE_TXT, QCLASS_IN, ttl, len(rdata)))
    body.extend(rdata)
    return header + bytes(body)
