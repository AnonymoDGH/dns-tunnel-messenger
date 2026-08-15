"""Frame authentication and obfuscation for the tunnel.

Two layers, both pure standard library:

1. XOR stream cipher. A keystream is derived by chaining SHA-256 over
   (key, nonce, counter). It is NOT a vetted cipher — it exists to keep
   payloads from being plaintext-readable on the wire in lab demos and to
   exercise the same encrypt/decrypt code paths a real deployment would
   use with a proper AEAD. The same function encrypts and decrypts.

2. HMAC-SHA256 frame authentication. Every protected frame carries a
   16-byte truncated HMAC tag computed over (nonce || ciphertext). The
   receiver recomputes the tag with hmac.compare_digest and rejects
   tampered or forged frames with AuthError.

Protected frame layout:

    +--------+----------------+-------------------+
    | nonce  | tag (16)       | ciphertext ...    |
    +--------+----------------+-------------------+

The nonce defaults to NONCE_SIZE random bytes per frame; callers may pin
it for deterministic tests. A zero-length nonce is legal and switches the
layout to tag || ciphertext.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Optional, Tuple

__all__ = [
    "TAG_SIZE", "NONCE_SIZE", "KEY_SIZE",
    "CryptoError", "AuthError",
    "derive_key", "keystream", "xor_bytes", "xor_cipher",
    "hmac_tag", "verify_tag",
    "protect_frame", "open_frame",
]

#: Truncated HMAC-SHA256 tag width in bytes (128 bits).
TAG_SIZE = 16
#: Default per-frame nonce width in bytes.
NONCE_SIZE = 8
#: Suggested shared-key width in bytes.
KEY_SIZE = 32


class CryptoError(ValueError):
    """Raised for malformed crypto material (bad sizes, short frames)."""


class AuthError(CryptoError):
    """Raised when a frame fails HMAC verification (tamper detected)."""


def derive_key(secret: str | bytes, salt: bytes = b"dns-tunnel-messenger",
               iterations: int = 4096) -> bytes:
    """Derive a 32-byte key from a passphrase with PBKDF2-HMAC-SHA256.

    The salt and iteration count are fixed protocol constants so both ends
    of the tunnel derive identical keys from the same passphrase.
    """
    if iterations < 1:
        raise CryptoError("iterations must be >= 1")
    if isinstance(secret, str):
        secret = secret.encode("utf-8")
    if not secret:
        raise CryptoError("secret must not be empty")
    return hashlib.pbkdf2_hmac("sha256", secret, salt, iterations, dklen=KEY_SIZE)


def keystream(key: bytes, nonce: bytes, nbytes: int) -> bytes:
    """Produce nbytes of keystream for (key, nonce).

    Blocks are SHA256(key || nonce || counter) chained by feeding the
    previous digest back in, which decorrelates blocks beyond the counter
    alone. Counter is a 4-byte big-endian integer starting at zero.
    """
    key = bytes(key)
    nonce = bytes(nonce)
    if not key:
        raise CryptoError("key must not be empty")
    if nbytes < 0:
        raise CryptoError("keystream length must not be negative")
    out = bytearray()
    counter = 0
    previous = b""
    while len(out) < nbytes:
        block = hashlib.sha256(
            key + nonce + previous + counter.to_bytes(4, "big")
        ).digest()
        out.extend(block)
        previous = block
        counter += 1
    return bytes(out[:nbytes])


def xor_bytes(a: bytes, b: bytes) -> bytes:
    """XOR two equal-length byte strings."""
    if len(a) != len(b):
        raise CryptoError(f"xor length mismatch: {len(a)} vs {len(b)}")
    return bytes(x ^ y for x, y in zip(a, b))


def xor_cipher(data: bytes, key: bytes, nonce: bytes = b"") -> bytes:
    """Encrypt or decrypt data with the XOR keystream cipher."""
    return xor_bytes(bytes(data), keystream(key, bytes(nonce), len(data)))


def hmac_tag(key: bytes, message: bytes) -> bytes:
    """Truncated HMAC-SHA256 tag (TAG_SIZE bytes) over message."""
    if not key:
        raise CryptoError("key must not be empty")
    return hmac.new(bytes(key), bytes(message), hashlib.sha256).digest()[:TAG_SIZE]


def verify_tag(key: bytes, message: bytes, tag: bytes) -> bool:
    """Constant-time check of a truncated HMAC tag."""
    expected = hmac_tag(key, message)
    return hmac.compare_digest(expected, bytes(tag))


def protect_frame(payload: bytes, key: bytes,
                  nonce: Optional[bytes] = None) -> bytes:
    """Encrypt and authenticate one frame payload.

    Returns nonce || tag || ciphertext. Pass nonce=b"" to omit the nonce
    field entirely (deterministic output for a fixed key and payload).
    """
    key = bytes(key)
    if not key:
        raise CryptoError("key must not be empty")
    if nonce is None:
        nonce = os.urandom(NONCE_SIZE)
    nonce = bytes(nonce)
    ciphertext = xor_cipher(payload, key, nonce)
    tag = hmac_tag(key, nonce + ciphertext)
    return nonce + tag + ciphertext


def open_frame(frame: bytes, key: bytes,
               nonce_size: int = NONCE_SIZE) -> Tuple[bytes, bytes]:
    """Verify and decrypt a protected frame.

    Returns (nonce, payload). Raises AuthError when the tag does not match
    (tampering, wrong key, or truncation) and CryptoError when the frame is
    too short to contain a tag.
    """
    key = bytes(key)
    if not key:
        raise CryptoError("key must not be empty")
    if nonce_size < 0:
        raise CryptoError("nonce_size must not be negative")
    frame = bytes(frame)
    if len(frame) < nonce_size + TAG_SIZE:
        raise CryptoError(
            f"protected frame too short: {len(frame)} < {nonce_size + TAG_SIZE}"
        )
    nonce = frame[:nonce_size]
    tag = frame[nonce_size:nonce_size + TAG_SIZE]
    ciphertext = frame[nonce_size + TAG_SIZE:]
    if not verify_tag(key, nonce + ciphertext, tag):
        raise AuthError("frame authentication failed: tag mismatch (tampered?)")
    return nonce, xor_cipher(ciphertext, key, nonce)


def tamper(frame: bytes, position: int = -1) -> bytes:
    """Flip one bit in a frame (test helper for tamper detection)."""
    frame = bytearray(bytes(frame))
    if not frame:
        raise CryptoError("cannot tamper with an empty frame")
    frame[position] ^= 0x01
    return bytes(frame)
