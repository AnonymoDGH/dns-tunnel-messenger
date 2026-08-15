"""Wire codecs for DNS tunnel payloads.

A codec turns arbitrary bytes into DNS-safe ASCII text and back. Three
codecs ship with the toolkit:

===========  =======================================  ============  ===============
Codec        Alphabet                                 Bits / char   Case sensitive
===========  =======================================  ============  ===============
base32       RFC 4648 base32, padding stripped        5             no
base64url    RFC 4648 section 5, padding stripped     6             yes
hex          lowercase hexadecimal                    4             no
===========  =======================================  ============  ===============

On top of the raw codecs this module provides the DNS-specific plumbing:
slicing encoded text into 63-octet labels, computing how many payload bytes
fit inside a single 253-character DNS name under a given zone, and
checksummed frames that detect bit rot on the wire.

Everything here is pure standard library and side-effect free.
"""

from __future__ import annotations

import base64
import binascii
import random
import zlib
from abc import ABC, abstractmethod

__all__ = [
    "MAX_LABEL", "MAX_NAME", "DEFAULT_CODEC",
    "CodecError", "ChecksumError", "Codec",
    "Base32Codec", "Base64UrlCodec", "HexCodec",
    "CODECS", "get_codec", "clean_zone",
    "slice_labels", "join_labels", "name_length", "fits_in_name",
    "capacity_for_name", "encode_to_name", "decode_from_name",
    "crc16_ccitt", "crc32", "CHECKSUMS",
    "append_checksum", "split_checksum", "verify_checksum",
    "checksummed_encode", "checksummed_decode",
    "randomize_label_case",
]

#: Maximum octets in a single DNS label (RFC 1035 section 2.3.4).
MAX_LABEL = 63
#: Maximum octets in a textual DNS name (RFC 1035 section 2.3.4).
MAX_NAME = 253
#: Codec used when callers do not pick one explicitly.
DEFAULT_CODEC = "base32"


class CodecError(ValueError):
    """Raised when text or bytes cannot pass through a codec or a name."""


class ChecksumError(CodecError):
    """Raised when a checksummed frame fails verification."""


def clean_zone(zone: str) -> str:
    """Normalize a zone: trim whitespace, lowercase, strip the root dot.

    >>> clean_zone("  T.Example.COM. ")
    't.example.com'
    """
    cleaned = zone.strip().lower().rstrip(".")
    if not cleaned:
        raise CodecError("zone must not be empty")
    return cleaned


class Codec(ABC):
    """A reversible bytes <-> DNS-safe-text transform."""

    #: Registry name, e.g. "base32".
    name: str = "abstract"
    #: How many payload bits one encoded character carries.
    bits_per_char: int = 0
    #: Whether decoding distinguishes upper/lower case.
    case_sensitive: bool = True

    @abstractmethod
    def encode(self, data: bytes) -> str:
        """Encode bytes into DNS-safe ASCII text (no padding)."""

    @abstractmethod
    def decode(self, text: str) -> bytes:
        """Decode text produced by encode() back into bytes."""

    def encoded_length(self, nbytes: int) -> int:
        """Number of text characters needed to encode nbytes bytes."""
        if self.bits_per_char <= 0:
            raise CodecError(f"codec {self.name!r} has no bit rate")
        if nbytes < 0:
            raise CodecError("byte count must not be negative")
        return -(-nbytes * 8 // self.bits_per_char)  # ceil division

    def decoded_length(self, nchars: int) -> int:
        """Maximum number of whole bytes nchars characters can carry."""
        if self.bits_per_char <= 0:
            raise CodecError(f"codec {self.name!r} has no bit rate")
        if nchars < 0:
            raise CodecError("character count must not be negative")
        return nchars * self.bits_per_char // 8

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Codec {self.name} {self.bits_per_char}b/char>"


_BASE32_ALPHABET = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")
_BASE64URL_ALPHABET = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
)


def _validate_alphabet(text: str, alphabet: frozenset, codec_name: str) -> None:
    """Reject text containing characters outside the codec alphabet.

    The stdlib decoders silently skip foreign characters, which would let a
    corrupted name decode to the wrong payload instead of failing loudly.
    """
    for ch in text:
        if ch not in alphabet:
            raise CodecError(
                f"invalid {codec_name} text: character {ch!r} outside alphabet"
            )


class Base32Codec(Codec):
    """RFC 4648 base32 with the '=' padding stripped.

    Padding is re-derived on decode, so encoded text splits cleanly across
    label boundaries. Case is folded to upper before decoding, which makes
    the codec robust against DNS case-folding resolvers. Characters outside
    the base32 alphabet are rejected up front.
    """

    name = "base32"
    bits_per_char = 5
    case_sensitive = False

    def encode(self, data: bytes) -> str:
        return base64.b32encode(bytes(data)).decode("ascii").rstrip("=")

    def decode(self, text: str) -> bytes:
        folded = text.upper()
        _validate_alphabet(folded, _BASE32_ALPHABET, self.name)
        folded += "=" * ((8 - len(folded) % 8) % 8)
        try:
            return base64.b32decode(folded)
        except (binascii.Error, ValueError) as exc:
            raise CodecError(f"invalid base32 text: {exc}") from exc


class Base64UrlCodec(Codec):
    """RFC 4648 section 5 URL-safe base64 with padding stripped.

    Densest of the three codecs (6 bits/char) but case-sensitive, so the
    query name must survive the path to the listener without case folding.
    """

    name = "base64url"
    bits_per_char = 6
    case_sensitive = True

    def encode(self, data: bytes) -> str:
        return base64.urlsafe_b64encode(bytes(data)).decode("ascii").rstrip("=")

    def decode(self, text: str) -> bytes:
        _validate_alphabet(text, _BASE64URL_ALPHABET, self.name)
        padded = text + "=" * ((4 - len(text) % 4) % 4)
        try:
            return base64.urlsafe_b64decode(padded)
        except (binascii.Error, ValueError) as exc:
            raise CodecError(f"invalid base64url text: {exc}") from exc


class HexCodec(Codec):
    """Lowercase hexadecimal. Half the density of base32 but trivially
    debuggable by eye, which makes it handy for lab work."""

    name = "hex"
    bits_per_char = 4
    case_sensitive = False

    def encode(self, data: bytes) -> str:
        return bytes(data).hex()

    def decode(self, text: str) -> bytes:
        try:
            return bytes.fromhex(text)
        except ValueError as exc:
            raise CodecError(f"invalid hex text: {exc}") from exc


#: Registry of every codec shipped with the toolkit.
CODECS: dict[str, Codec] = {
    codec.name: codec for codec in (Base32Codec(), Base64UrlCodec(), HexCodec())
}


def get_codec(name: str | Codec) -> Codec:
    """Look up a codec by registry name (or pass a Codec through)."""
    if isinstance(name, Codec):
        return name
    try:
        return CODECS[name.strip().lower()]
    except (KeyError, AttributeError):
        known = ", ".join(sorted(CODECS))
        raise CodecError(f"unknown codec {name!r}; choose from: {known}") from None


def slice_labels(text: str, max_label: int = MAX_LABEL) -> list[str]:
    """Slice encoded text into labels of at most max_label characters.

    The slice points are purely positional: codecs used here are decoded on
    the concatenated text, so chunk boundaries may fall mid-quantum.
    """
    if not text:
        raise CodecError("cannot slice empty payload text into labels")
    if not 1 <= max_label <= MAX_LABEL:
        raise CodecError(f"max_label must be in 1..{MAX_LABEL}, got {max_label}")
    return [text[i:i + max_label] for i in range(0, len(text), max_label)]


def join_labels(labels: list[str]) -> str:
    """Concatenate labels back into one encoded text blob."""
    return "".join(labels)


def name_length(labels: list[str], zone: str) -> int:
    """Textual length of the dotted name labels produce under zone.

    Counts every label character plus one dot per label (including the dot
    separating the last payload label from the zone).
    """
    return sum(len(label) for label in labels) + len(labels) + len(clean_zone(zone))


def fits_in_name(labels: list[str], zone: str) -> bool:
    """True if labels form a legal DNS name under zone.

    Checks the 63-octet label limit, the 253-octet name limit, and that no
    label is empty.
    """
    if not labels:
        return False
    if any(len(label) < 1 or len(label) > MAX_LABEL for label in labels):
        return False
    return name_length(labels, zone) <= MAX_NAME


def capacity_for_name(zone: str, codec: str | Codec = DEFAULT_CODEC) -> int:
    """Maximum payload bytes that fit into one DNS name under zone.

    The budget is the 253-character name limit minus the zone text and one
    separator dot per label. Because the label count itself depends on the
    payload size, the answer is found by a small fixed-point iteration that
    converges within a handful of rounds.
    """
    codec = get_codec(codec)
    zone_len = len(clean_zone(zone))
    labels = 1
    for _ in range(32):
        char_budget = MAX_NAME - zone_len - labels
        if char_budget <= 0:
            return 0
        nbytes = codec.decoded_length(char_budget)
        text_len = codec.encoded_length(nbytes)
        needed = -(-text_len // MAX_LABEL)
        if needed <= labels:
            # The label count is stable; reclaim any spare characters.
            while True:
                nbytes += 1
                grown = codec.encoded_length(nbytes)
                if grown > char_budget or -(-grown // MAX_LABEL) > labels:
                    return nbytes - 1
        labels = needed
    raise CodecError("capacity iteration did not converge")


def encode_to_name(data: bytes, zone: str, codec: str | Codec = DEFAULT_CODEC) -> str:
    """Encode data and wrap it into a dotted name under zone.

    Raises CodecError if the payload does not fit into a single DNS name;
    callers with larger payloads must chunk first (see framing module).
    """
    codec = get_codec(codec)
    zone = clean_zone(zone)
    text = codec.encode(bytes(data))
    labels = slice_labels(text)
    if not fits_in_name(labels, zone):
        raise CodecError(
            f"payload of {len(data)} bytes exceeds the "
            f"{capacity_for_name(zone, codec)}-byte capacity of zone {zone!r}"
        )
    return ".".join(labels) + "." + zone


def decode_from_name(name: str, zone: str | None = None,
                     codec: str | Codec = DEFAULT_CODEC) -> bytes:
    """Extract and decode the payload labels of a dotted tunnel name.

    When zone is given the name must end with that zone (compared
    case-insensitively); the zone labels are stripped before decoding and a
    foreign name raises CodecError.
    """
    codec = get_codec(codec)
    labels = name.strip().rstrip(".").split(".")
    labels = [label for label in labels if label]
    if zone is not None:
        zone_labels = clean_zone(zone).split(".")
        lowered = [label.lower() for label in labels]
        if len(lowered) <= len(zone_labels) or lowered[-len(zone_labels):] != zone_labels:
            raise CodecError(f"name {name!r} does not belong to zone {zone!r}")
        labels = labels[:-len(zone_labels)]
    if not labels:
        raise CodecError(f"name {name!r} carries no payload labels")
    return codec.decode(join_labels(labels))


# ---------------------------------------------------------------------------
# Checksummed frames
# ---------------------------------------------------------------------------

def crc16_ccitt(data: bytes, init: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE: poly 0x1021, msb-first, no final xor.

    Reference vector: crc16_ccitt(b"123456789") == 0x29B1.
    """
    crc = init & 0xFFFF
    for byte in bytes(data):
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def crc32(data: bytes) -> int:
    """CRC-32 (IEEE 802.3) as an unsigned integer."""
    return zlib.crc32(bytes(data)) & 0xFFFFFFFF


#: Checksum registry: name -> (digest width in bytes, digest function).
CHECKSUMS: dict[str, tuple[int, object]] = {
    "crc16": (2, crc16_ccitt),
    "crc32": (4, crc32),
}


def _get_checksum(algo: str) -> tuple[int, object]:
    try:
        return CHECKSUMS[algo.lower()]
    except (KeyError, AttributeError):
        known = ", ".join(sorted(CHECKSUMS))
        raise ChecksumError(f"unknown checksum {algo!r}; choose from: {known}") from None


def append_checksum(payload: bytes, algo: str = "crc16") -> bytes:
    """Return payload with a big-endian checksum suffix appended."""
    width, fn = _get_checksum(algo)
    digest = fn(bytes(payload))
    return bytes(payload) + int(digest).to_bytes(width, "big")


def split_checksum(frame: bytes, algo: str = "crc16") -> tuple[bytes, int]:
    """Split a checksummed frame into (payload, transmitted digest)."""
    width, _ = _get_checksum(algo)
    frame = bytes(frame)
    if len(frame) <= width:
        raise ChecksumError("frame is shorter than its checksum")
    return frame[:-width], int.from_bytes(frame[-width:], "big")


def verify_checksum(frame: bytes, algo: str = "crc16") -> bytes:
    """Verify a checksummed frame and return its payload.

    Raises ChecksumError when the transmitted digest does not match the
    recomputed one.
    """
    payload, transmitted = split_checksum(frame, algo)
    _, fn = _get_checksum(algo)
    computed = int(fn(payload))
    if computed != transmitted:
        raise ChecksumError(
            f"checksum mismatch: computed {computed:#06x}, transmitted {transmitted:#06x}"
        )
    return payload


def checksummed_encode(data: bytes, zone: str, codec: str | Codec = DEFAULT_CODEC,
                       algo: str = "crc16") -> str:
    """Encode data with a checksum suffix into a dotted name."""
    return encode_to_name(append_checksum(data, algo), zone, codec)


def checksummed_decode(name: str, zone: str | None = None,
                       codec: str | Codec = DEFAULT_CODEC,
                       algo: str = "crc16") -> bytes:
    """Decode a checksummed name and verify its digest."""
    return verify_checksum(decode_from_name(name, zone, codec), algo)


def randomize_label_case(labels: list[str], codec: str | Codec,
                         rng: random.Random | None = None) -> list[str]:
    """Randomize ASCII letter case in labels where the codec allows it.

    Case-insensitive codecs (base32, hex) survive arbitrary case folding, so
    each letter is independently upper- or lower-cased with a seeded RNG.
    For case-sensitive codecs the labels are returned unchanged. Randomizing
    case breaks naive signature detection that matches on exact strings.
    """
    codec = get_codec(codec)
    if codec.case_sensitive:
        return list(labels)
    rng = rng if rng is not None else random.Random()
    randomized = []
    for label in labels:
        randomized.append("".join(
            rng.choice((ch.lower(), ch.upper())) if ch.isalpha() else ch
            for ch in label
        ))
    return randomized
