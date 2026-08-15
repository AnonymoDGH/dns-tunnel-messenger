"""Tests for the codec module: alphabets, labels, capacity, checksums."""

import random

import pytest

from dns_tunnel_messenger.codec import (
    CODECS, MAX_LABEL, MAX_NAME,
    Base32Codec, Base64UrlCodec, ChecksumError, Codec, CodecError, HexCodec,
    append_checksum, capacity_for_name, checksummed_decode, checksummed_encode,
    clean_zone, crc16_ccitt, crc32, decode_from_name, encode_to_name,
    fits_in_name, get_codec, join_labels, name_length, randomize_label_case,
    slice_labels, split_checksum, verify_checksum,
)

ZONE = "t.example.com"
PAYLOADS = [
    b"",
    b"a",
    b"hello world",
    "π ≈ 3.14159 — ¡hola!".encode("utf-8"),
    bytes(range(256)),
    b"\x00" * 100,
    b"x" * 1000,
]


class TestCleanZone:
    def test_normalizes_case_and_dot(self):
        assert clean_zone("  T.Example.COM. ") == "t.example.com"

    def test_rejects_empty(self):
        with pytest.raises(CodecError):
            clean_zone("   ")
        with pytest.raises(CodecError):
            clean_zone("...")


class TestCodecs:
    @pytest.mark.parametrize("name", sorted(CODECS))
    @pytest.mark.parametrize("payload", PAYLOADS)
    def test_roundtrip(self, name, payload):
        codec = get_codec(name)
        assert codec.decode(codec.encode(payload)) == payload

    @pytest.mark.parametrize("name", sorted(CODECS))
    def test_encoded_text_is_dns_safe(self, name):
        codec = get_codec(name)
        text = codec.encode(bytes(range(256)) * 4)
        assert text.isascii()
        assert "." not in text and " " not in text
        assert "=" not in text  # padding-free

    def test_base32_is_padding_free_and_upper(self):
        codec = Base32Codec()
        text = codec.encode(b"hello")
        assert text == "NBSWY3DP"
        assert codec.decode("nbswy3dp") == b"hello"  # case folded

    def test_base64url_roundtrip_and_case_sensitivity(self):
        codec = Base64UrlCodec()
        assert codec.case_sensitive is True
        data = bytes(range(64))
        text = codec.encode(data)
        assert codec.decode(text) == data
        # urlsafe alphabet only: never the standard-alphabet + and /
        assert "+" not in text and "/" not in text
        # bytes 0xFB 0xEF 0xFF force both urlsafe specials into the output
        specials = codec.encode(b"\xfb\xef\xff\xfb")
        assert "-" in specials and "_" in specials
        assert codec.decode(specials) == b"\xfb\xef\xff\xfb"
        # case matters for this codec
        assert codec.decode(text) != codec.decode(text.swapcase()) or text == text.swapcase()

    def test_hex_roundtrip_lowercase(self):
        codec = HexCodec()
        assert codec.encode(b"\xde\xad\xbe\xef") == "deadbeef"
        assert codec.decode("DEADBEEF") == b"\xde\xad\xbe\xef"

    def test_invalid_text_raises(self):
        with pytest.raises(CodecError):
            Base32Codec().decode("89!!")  # 8 and 9 are not base32 letters
        with pytest.raises(CodecError):
            Base64UrlCodec().decode("####")
        with pytest.raises(CodecError):
            HexCodec().decode("zz")

    def test_empty_roundtrip(self):
        for codec in CODECS.values():
            assert codec.decode(codec.encode(b"")) == b""

    def test_get_codec_passthrough_and_unknown(self):
        codec = Base32Codec()
        assert get_codec(codec) is codec
        assert get_codec("BASE32") is CODECS["base32"]
        with pytest.raises(CodecError):
            get_codec("rot13")

    def test_length_math(self):
        b32 = Base32Codec()
        assert b32.encoded_length(5) == 8      # 40 bits / 5
        assert b32.encoded_length(6) == 10     # 48 bits -> 10 chars
        assert b32.decoded_length(8) == 5
        assert HexCodec().encoded_length(3) == 6
        assert Base64UrlCodec().decoded_length(8) == 6
        with pytest.raises(CodecError):
            b32.encoded_length(-1)
        with pytest.raises(CodecError):
            b32.decoded_length(-1)

    def test_codec_is_abstract(self):
        with pytest.raises(TypeError):
            Codec()  # type: ignore[abstract]

    def test_repr(self):
        assert "base32" in repr(Base32Codec())


class TestLabels:
    def test_slice_and_join(self):
        text = "A" * 150
        labels = slice_labels(text)
        assert [len(l) for l in labels] == [63, 63, 24]
        assert join_labels(labels) == text

    def test_slice_custom_width(self):
        labels = slice_labels("abcdefghij", max_label=4)
        assert labels == ["abcd", "efgh", "ij"]

    def test_slice_rejects_empty_and_bad_width(self):
        with pytest.raises(CodecError):
            slice_labels("")
        with pytest.raises(CodecError):
            slice_labels("abc", max_label=0)
        with pytest.raises(CodecError):
            slice_labels("abc", max_label=64)

    def test_name_length_counts_dots(self):
        # labels "ab","cd" under zone "z.io": "ab.cd.z.io" is 10 chars
        assert name_length(["ab", "cd"], "z.io") == len("ab.cd.z.io") == 10

    def test_fits_in_name(self):
        assert fits_in_name(["abc"], ZONE)
        assert not fits_in_name([], ZONE)
        assert not fits_in_name([""], ZONE)
        assert not fits_in_name(["x" * 64], ZONE)
        long_labels = ["x" * 60] * 10
        assert not fits_in_name(long_labels, ZONE)


class TestCapacity:
    @pytest.mark.parametrize("codec", sorted(CODECS))
    def test_capacity_boundary_exact(self, codec):
        """capacity bytes fit; capacity+1 bytes do not."""
        cap = capacity_for_name(ZONE, codec)
        assert cap > 0
        name = encode_to_name(b"q" * cap, ZONE, codec)
        assert len(name) <= MAX_NAME
        with pytest.raises(CodecError):
            encode_to_name(b"q" * (cap + 1), ZONE, codec)

    def test_capacity_ordering_by_density(self):
        assert (capacity_for_name(ZONE, "hex")
                < capacity_for_name(ZONE, "base32")
                < capacity_for_name(ZONE, "base64url"))

    def test_capacity_huge_zone_is_zero(self):
        zone = "z" * 250 + ".com"
        assert capacity_for_name(zone, "base32") == 0

    def test_capacity_single_label_zone(self):
        assert capacity_for_name("lab", "base32") > 100


class TestNameRoundtrip:
    @pytest.mark.parametrize("codec", sorted(CODECS))
    @pytest.mark.parametrize("payload", [b"hi", bytes(range(100)), b"\x00\xff" * 30])
    def test_roundtrip(self, codec, payload):
        name = encode_to_name(payload, ZONE, codec)
        assert name.endswith("." + ZONE)
        assert decode_from_name(name, ZONE, codec) == payload

    def test_root_dot_tolerated(self):
        name = encode_to_name(b"hi", ZONE) + "."
        assert decode_from_name(name, ZONE) == b"hi"

    def test_zone_mismatch_raises(self):
        name = encode_to_name(b"hi", ZONE)
        with pytest.raises(CodecError):
            decode_from_name(name, "other.example.com")

    def test_zone_only_name_raises(self):
        with pytest.raises(CodecError):
            decode_from_name(ZONE, ZONE)

    def test_case_insensitive_zone_match(self):
        name = encode_to_name(b"hi", ZONE)
        assert decode_from_name(name.upper(), ZONE) == b"hi"

    def test_oversized_payload_mentions_capacity(self):
        cap = capacity_for_name(ZONE)
        with pytest.raises(CodecError, match="capacity"):
            encode_to_name(b"x" * (cap + 5), ZONE)


class TestChecksums:
    def test_crc16_reference_vector(self):
        assert crc16_ccitt(b"123456789") == 0x29B1

    def test_crc16_empty_is_init(self):
        assert crc16_ccitt(b"") == 0xFFFF

    def test_crc32_reference_vector(self):
        assert crc32(b"123456789") == 0xCBF43926

    @pytest.mark.parametrize("algo", ["crc16", "crc32"])
    def test_append_split_verify(self, algo):
        payload = b"the quick brown fox"
        frame = append_checksum(payload, algo)
        assert len(frame) == len(payload) + (2 if algo == "crc16" else 4)
        body, digest = split_checksum(frame, algo)
        assert body == payload
        assert verify_checksum(frame, algo) == payload

    @pytest.mark.parametrize("algo", ["crc16", "crc32"])
    def test_corruption_detected(self, algo):
        frame = bytearray(append_checksum(b"important data", algo))
        frame[3] ^= 0x40
        with pytest.raises(ChecksumError):
            verify_checksum(bytes(frame), algo)

    def test_short_frame_rejected(self):
        with pytest.raises(ChecksumError):
            split_checksum(b"\x00", "crc16")
        with pytest.raises(ChecksumError):
            verify_checksum(b"", "crc32")

    def test_unknown_algo(self):
        with pytest.raises(ChecksumError):
            append_checksum(b"x", "adler32")

    @pytest.mark.parametrize("codec", ["base32", "hex"])
    def test_checksummed_name_roundtrip(self, codec):
        name = checksummed_encode(b"payload-42", ZONE, codec)
        assert checksummed_decode(name, ZONE, codec) == b"payload-42"

    def test_checksummed_name_tamper(self):
        name = checksummed_encode(b"payload-42", ZONE, "base32")
        labels = name.split(".")
        # flip one character of the first payload label deterministically
        label = list(labels[0])
        label[0] = "A" if label[0] != "A" else "B"
        labels[0] = "".join(label)
        with pytest.raises(ChecksumError):
            checksummed_decode(".".join(labels), ZONE, "base32")


class TestCaseRandomization:
    def test_case_insensitive_codec_survives(self):
        rng = random.Random(7)
        labels = slice_labels(Base32Codec().encode(b"case randomization test" * 5))
        shuffled = randomize_label_case(labels, "base32", rng)
        assert shuffled != labels  # with 100+ letters, guaranteed to differ
        assert join_labels([l.upper() for l in shuffled]) == join_labels(
            [l.upper() for l in labels])
        assert Base32Codec().decode(join_labels(shuffled)) == b"case randomization test" * 5

    def test_case_sensitive_codec_untouched(self):
        labels = ["AbC", "xYz"]
        assert randomize_label_case(labels, "base64url", random.Random(1)) == labels

    def test_seeded_rng_is_deterministic(self):
        labels = ["abcdefg"] * 3
        a = randomize_label_case(labels, "base32", random.Random(99))
        b = randomize_label_case(labels, "base32", random.Random(99))
        assert a == b

    def test_non_alpha_preserved(self):
        labels = ["234567"]
        out = randomize_label_case(labels, "base32", random.Random(3))
        assert out == ["234567"]
