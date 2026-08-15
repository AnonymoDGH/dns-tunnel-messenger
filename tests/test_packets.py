"""Tests for the DNS packet builder and parser."""

import random
import struct

import pytest

from dns_tunnel_messenger.packets import (
    EDNS_OPT_COOKIE, EDNS_OPT_PADDING, FLAG_AA, FLAG_QR, FLAG_RD,
    HEADER_SIZE, QCLASS_IN, QTYPE_A, QTYPE_OPT, QTYPE_TXT,
    RCODE_NAMES, RCODE_NXDOMAIN, RCODE_REFUSED,
    DnsPacket, DnsQuestion, NameCompressor, PacketError,
    build_edns_opt_record, build_header, build_query, build_txt_rdata,
    build_txt_response, encode_name, first_txt_payload, parse_edns_options,
    parse_header, parse_name, parse_packet, parse_txt_rdata, random_txid,
)

ZONE = "t.example.com"


class TestNames:
    def test_encode_name(self):
        assert encode_name("a.bc") == b"\x01a\x02bc\x00"

    def test_encode_strips_root_dot(self):
        assert encode_name("a.bc.") == encode_name("a.bc")

    def test_encode_rejects_empty(self):
        with pytest.raises(PacketError):
            encode_name("")
        with pytest.raises(PacketError):
            encode_name("a..b")

    def test_encode_rejects_long_label(self):
        with pytest.raises(PacketError):
            encode_name("x" * 64 + ".com")

    def test_encode_rejects_non_ascii(self):
        with pytest.raises(PacketError):
            encode_name("ñ.com")

    def test_parse_name_plain(self):
        wire = encode_name("www.example.com")
        name, offset = parse_name(wire, 0)
        assert name == "www.example.com"
        assert offset == len(wire)

    def test_parse_name_with_pointer(self):
        # "example.com" at offset 0, then a pointer-only name after it
        wire = bytearray(encode_name("example.com"))
        pointer_pos = len(wire)
        wire += struct.pack(">H", 0xC000 | 0)
        name, offset = parse_name(bytes(wire), pointer_pos)
        assert name == "example.com"
        assert offset == pointer_pos + 2

    def test_parse_name_mixed_labels_and_pointer(self):
        wire = bytearray(encode_name("example.com"))
        tail_pos = len(wire)
        wire += b"\x03www" + struct.pack(">H", 0xC000 | 0)
        name, offset = parse_name(bytes(wire), tail_pos)
        assert name == "www.example.com"
        assert offset == tail_pos + 4 + 2

    def test_parse_name_pointer_loop(self):
        wire = struct.pack(">H", 0xC000 | 0)  # points at itself
        with pytest.raises(PacketError):
            parse_name(wire, 0)

    def test_parse_name_mutual_loop(self):
        wire = struct.pack(">H", 0xC000 | 2) + struct.pack(">H", 0xC000 | 0)
        with pytest.raises(PacketError):
            parse_name(wire, 0)

    def test_parse_name_out_of_bounds_pointer(self):
        wire = b"\x01a" + struct.pack(">H", 0xC000 | 200)
        with pytest.raises(PacketError):
            parse_name(wire, 0)

    def test_parse_name_truncated(self):
        with pytest.raises(PacketError):
            parse_name(b"\x05ab", 0)
        with pytest.raises(PacketError):
            parse_name(b"", 0)

    def test_parse_name_reserved_label_type(self):
        with pytest.raises(PacketError):
            parse_name(b"\x80\x00", 0)


class TestHeader:
    def test_roundtrip(self):
        header = build_header(0xABCD, FLAG_QR | FLAG_RD, 1, 2, 3, 4)
        assert parse_header(header) == (0xABCD, FLAG_QR | FLAG_RD, 1, 2, 3, 4)

    def test_range_checks(self):
        with pytest.raises(PacketError):
            build_header(0x10000, 0, 1)
        with pytest.raises(PacketError):
            build_header(1, -1, 1)

    def test_short_header(self):
        with pytest.raises(PacketError):
            parse_header(b"\x00" * 11)


class TestBuildQuery:
    def test_default_query_parses(self):
        packet = parse_packet(build_query("www.example.com"))
        assert not packet.is_response
        assert packet.txid == 0x1234
        assert packet.recursion_desired
        assert len(packet.questions) == 1
        q = packet.questions[0]
        assert q.name == "www.example.com"
        assert q.qtype == QTYPE_A and q.qclass == QCLASS_IN
        assert q.qtype_name == "A"

    def test_txt_query(self):
        packet = parse_packet(build_query(ZONE, qtype=QTYPE_TXT, txid=77,
                                          recursion=False))
        assert packet.txid == 77
        assert not packet.recursion_desired
        assert packet.questions[0].qtype == QTYPE_TXT

    def test_edns_query(self):
        query = build_query(ZONE, edns_udp_size=4096,
                            edns_options=[(EDNS_OPT_COOKIE, b"\x01" * 8),
                                          (EDNS_OPT_PADDING, b"\x00" * 12)])
        packet = parse_packet(query)
        assert packet.edns_udp_size() == 4096
        options = packet.edns_options()
        assert [o.code for o in options] == [EDNS_OPT_COOKIE, EDNS_OPT_PADDING]
        assert options[0].data == b"\x01" * 8
        assert len(options[1].data) == 12

    def test_no_edns_means_no_opt(self):
        packet = parse_packet(build_query(ZONE))
        assert packet.edns_udp_size() is None
        assert packet.edns_options() == []


class TestTxtRdata:
    def test_roundtrip(self):
        for payload in (b"", b"short", b"x" * 255, b"y" * 600):
            assert parse_txt_rdata(build_txt_rdata(payload)) == payload

    def test_empty_payload_is_one_empty_string(self):
        assert build_txt_rdata(b"") == b"\x00"
        assert parse_txt_rdata(b"\x00") == b""

    def test_255_split(self):
        rdata = build_txt_rdata(b"a" * 256)
        assert rdata[0] == 255 and rdata[256] == 1

    def test_truncated_rdata(self):
        with pytest.raises(PacketError):
            parse_txt_rdata(b"\x05ab")


class TestParsePacket:
    def test_full_response_roundtrip(self):
        query = parse_packet(build_query("data.t.example.com", txid=0xBEEF))
        response = build_txt_response(query, b"secret reply", ttl=60)
        packet = parse_packet(response)
        assert packet.is_response
        assert packet.authoritative
        assert packet.txid == 0xBEEF
        assert packet.rcode == 0 and packet.rcode_name == "NOERROR"
        assert packet.questions[0].name == "data.t.example.com"
        assert len(packet.answers) == 1
        answer = packet.answers[0]
        assert answer.rtype == QTYPE_TXT
        assert answer.rtype_name == "TXT"
        assert answer.ttl == 60
        assert answer.txt_payload() == b"secret reply"
        assert first_txt_payload(packet) == b"secret reply"

    def test_compressed_response_is_smaller(self):
        query = parse_packet(build_query("very.long.name.t.example.com"))
        compressed = build_txt_response(query, b"x", compress=True)
        plain = build_txt_response(query, b"x", compress=False)
        assert len(compressed) < len(plain)
        # both parse to the same answer name
        assert (parse_packet(compressed).answers[0].name
                == parse_packet(plain).answers[0].name
                == "very.long.name.t.example.com")

    def test_error_rcode(self):
        query = parse_packet(build_query(ZONE))
        response = build_txt_response(query, b"", rcode=RCODE_NXDOMAIN)
        packet = parse_packet(response)
        assert packet.rcode == RCODE_NXDOMAIN
        assert packet.rcode_name == "NXDOMAIN"

    def test_response_requires_question(self):
        empty = DnsPacket(txid=1, flags=0)
        with pytest.raises(PacketError):
            build_txt_response(empty, b"x")

    def test_parse_garbage_raises(self):
        # header claims one question, then a bogus pointer follows
        garbage = build_header(1, 0, qdcount=1) + b"\xff\xff\xff"
        with pytest.raises(PacketError):
            parse_packet(garbage)

    def test_parse_empty_sections_ok(self):
        # a header-only packet with zero counts is structurally valid
        packet = parse_packet(build_header(9, 0, qdcount=0))
        assert packet.questions == [] and packet.answers == []

    def test_parse_truncated_question(self):
        header = build_header(1, 0, qdcount=1)
        with pytest.raises(PacketError):
            parse_packet(header + b"\x03ab")

    def test_parse_truncated_rr(self):
        query = parse_packet(build_query(ZONE))
        response = bytearray(build_txt_response(query, b"payload"))
        with pytest.raises(PacketError):
            parse_packet(bytes(response[:-3]))

    def test_first_txt_payload_none(self):
        packet = parse_packet(build_query(ZONE))
        assert first_txt_payload(packet) is None

    def test_txt_payload_on_non_txt_is_none(self):
        query = parse_packet(build_query(ZONE))
        response = parse_packet(build_txt_response(query, b"x"))
        record = response.answers[0]
        a_record = record.__class__(name=record.name, rtype=QTYPE_A,
                                    rclass=QCLASS_IN, ttl=0,
                                    rdata=b"\x7f\x00\x00\x01")
        assert a_record.txt_payload() is None


class TestEdns:
    def test_build_opt_record_layout(self):
        record = build_edns_opt_record(udp_size=1232, dnssec_ok=True,
                                       options=[(EDNS_OPT_PADDING, b"\x00" * 4)])
        assert record[0] == 0  # root name
        rtype, rclass, ttl, rdlen = struct.unpack(">HHIH", record[1:11])
        assert rtype == QTYPE_OPT
        assert rclass == 1232
        assert ttl & 0x8000  # DO bit
        assert rdlen == 8
        options = parse_edns_options(record[11:])
        assert options[0].code == EDNS_OPT_PADDING

    def test_opt_record_range_checks(self):
        with pytest.raises(PacketError):
            build_edns_opt_record(udp_size=70000)
        with pytest.raises(PacketError):
            build_edns_opt_record(options=[(-1, b"")])

    def test_parse_edns_options_truncated(self):
        with pytest.raises(PacketError):
            parse_edns_options(b"\x00\x08\x00\x05ab")


class TestNameCompressor:
    def test_first_render_is_plain(self):
        compressor = NameCompressor()
        wire = compressor.render("www.example.com", 12)
        assert wire == encode_name("www.example.com")

    def test_second_render_is_pointer(self):
        compressor = NameCompressor()
        first = compressor.render("www.example.com", 12)
        second = compressor.render("www.example.com", 12 + len(first))
        assert second == struct.pack(">H", 0xC000 | 12)

    def test_suffix_pointer(self):
        compressor = NameCompressor()
        first = compressor.render("www.example.com", 12)
        # "sub.example.com" shares the "example.com" suffix at offset 16
        second = compressor.render("sub.example.com", 100)
        expected = b"\x03sub" + struct.pack(">H", 0xC000 | 16)
        assert second == expected

    def test_parse_compressed_pair(self):
        compressor = NameCompressor()
        first = compressor.render("a.b.example.com", 0)
        second = compressor.render("c.b.example.com", len(first))
        wire = first + second
        name1, off1 = parse_name(wire, 0)
        name2, off2 = parse_name(wire, off1)
        assert name1 == "a.b.example.com"
        assert name2 == "c.b.example.com"
        assert off2 == len(wire)

    def test_duplicate_labels_no_self_pointer(self):
        compressor = NameCompressor()
        wire = compressor.render("a.a.a", 0)
        assert wire == encode_name("a.a.a")

    def test_long_label_rejected(self):
        compressor = NameCompressor()
        with pytest.raises(PacketError):
            compressor.render("x" * 64 + ".com", 0)


class TestRandomTxid:
    def test_range(self):
        for _ in range(20):
            assert 0 <= random_txid() <= 0xFFFF

    def test_seeded(self):
        assert random_txid(random.Random(3)) == random_txid(random.Random(3))


class TestRcodeNames:
    def test_known(self):
        assert RCODE_NAMES[RCODE_REFUSED] == "REFUSED"

    def test_packet_unknown_rcode(self):
        packet = DnsPacket(txid=1, flags=15)
        assert packet.rcode_name == "RCODE15"
