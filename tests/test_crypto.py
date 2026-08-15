"""Tests for the crypto module: keystream, XOR cipher, HMAC auth."""

import pytest

from dns_tunnel_messenger.crypto import (
    AuthError, CryptoError, KEY_SIZE, NONCE_SIZE, TAG_SIZE,
    derive_key, hmac_tag, keystream, open_frame, protect_frame,
    tamper, verify_tag, xor_bytes, xor_cipher,
)


class TestDeriveKey:
    def test_deterministic(self):
        assert derive_key("hunter2") == derive_key("hunter2")

    def test_different_secrets_differ(self):
        assert derive_key("alpha") != derive_key("beta")

    def test_length(self):
        assert len(derive_key("secret")) == KEY_SIZE == 32

    def test_bytes_secret(self):
        assert derive_key(b"raw") == derive_key("raw")

    def test_empty_secret_rejected(self):
        with pytest.raises(CryptoError):
            derive_key("")
        with pytest.raises(CryptoError):
            derive_key(b"")

    def test_bad_iterations(self):
        with pytest.raises(CryptoError):
            derive_key("x", iterations=0)


class TestKeystream:
    def test_length(self):
        key = derive_key("k")
        for n in (0, 1, 31, 32, 33, 100, 1000):
            assert len(keystream(key, b"nonce", n)) == n

    def test_deterministic(self):
        key = derive_key("k")
        assert keystream(key, b"n", 64) == keystream(key, b"n", 64)

    def test_nonce_changes_stream(self):
        key = derive_key("k")
        assert keystream(key, b"a", 32) != keystream(key, b"b", 32)

    def test_key_changes_stream(self):
        assert keystream(derive_key("k1"), b"n", 32) != \
            keystream(derive_key("k2"), b"n", 32)

    def test_prefix_property(self):
        """A longer stream extends a shorter one (counter chaining)."""
        key = derive_key("k")
        short = keystream(key, b"n", 40)
        long = keystream(key, b"n", 80)
        assert long[:40] == short

    def test_empty_key_rejected(self):
        with pytest.raises(CryptoError):
            keystream(b"", b"n", 8)

    def test_negative_length_rejected(self):
        with pytest.raises(CryptoError):
            keystream(derive_key("k"), b"n", -1)


class TestXor:
    def test_xor_bytes(self):
        assert xor_bytes(b"\x0f\xf0", b"\xff\x0f") == b"\xf0\xff"

    def test_xor_length_mismatch(self):
        with pytest.raises(CryptoError):
            xor_bytes(b"abc", b"ab")

    def test_cipher_is_involution(self):
        key = derive_key("involution")
        data = b"attack at dawn" * 10
        ct = xor_cipher(data, key, b"nonce")
        assert ct != data
        assert xor_cipher(ct, key, b"nonce") == data

    def test_wrong_nonce_wrong_plaintext(self):
        key = derive_key("k")
        ct = xor_cipher(b"secret", key, b"n1")
        assert xor_cipher(ct, key, b"n2") != b"secret"


class TestHmac:
    def test_tag_length(self):
        assert len(hmac_tag(derive_key("k"), b"msg")) == TAG_SIZE == 16

    def test_verify_good(self):
        key = derive_key("k")
        tag = hmac_tag(key, b"payload")
        assert verify_tag(key, b"payload", tag)

    def test_verify_bad_message(self):
        key = derive_key("k")
        tag = hmac_tag(key, b"payload")
        assert not verify_tag(key, b"payloaD", tag)

    def test_verify_bad_key(self):
        tag = hmac_tag(derive_key("k1"), b"payload")
        assert not verify_tag(derive_key("k2"), b"payload", tag)

    def test_empty_key_rejected(self):
        with pytest.raises(CryptoError):
            hmac_tag(b"", b"msg")
        with pytest.raises(CryptoError):
            verify_tag(b"", b"msg", b"\x00" * TAG_SIZE)


class TestProtectOpen:
    KEY = derive_key("shared-secret")

    def test_roundtrip(self):
        payload = b"the eagle has landed"
        protected = protect_frame(payload, self.KEY)
        nonce, recovered = open_frame(protected, self.KEY)
        assert recovered == payload
        assert len(nonce) == NONCE_SIZE

    def test_layout(self):
        protected = protect_frame(b"abc", self.KEY, nonce=b"\x01" * NONCE_SIZE)
        assert protected[:NONCE_SIZE] == b"\x01" * NONCE_SIZE
        assert len(protected) == NONCE_SIZE + TAG_SIZE + 3

    def test_empty_nonce_layout(self):
        protected = protect_frame(b"abc", self.KEY, nonce=b"")
        assert len(protected) == TAG_SIZE + 3
        nonce, recovered = open_frame(protected, self.KEY, nonce_size=0)
        assert nonce == b"" and recovered == b"abc"

    def test_random_nonce_differs(self):
        a = protect_frame(b"same", self.KEY)
        b = protect_frame(b"same", self.KEY)
        assert a != b  # fresh random nonce each call

    def test_fixed_nonce_deterministic(self):
        a = protect_frame(b"same", self.KEY, nonce=b"fixed!")
        b = protect_frame(b"same", self.KEY, nonce=b"fixed!")
        assert a == b

    def test_tamper_ciphertext_detected(self):
        protected = protect_frame(b"do not touch", self.KEY)
        with pytest.raises(AuthError):
            open_frame(tamper(protected, -1), self.KEY)

    def test_tamper_tag_detected(self):
        protected = bytearray(protect_frame(b"x", self.KEY))
        protected[NONCE_SIZE] ^= 0x80  # flip a tag bit
        with pytest.raises(AuthError):
            open_frame(bytes(protected), self.KEY)

    def test_tamper_nonce_detected(self):
        protected = bytearray(protect_frame(b"x", self.KEY))
        protected[0] ^= 0x01
        with pytest.raises(AuthError):
            open_frame(bytes(protected), self.KEY)

    def test_wrong_key_detected(self):
        protected = protect_frame(b"x", self.KEY)
        with pytest.raises(AuthError):
            open_frame(protected, derive_key("other-secret"))

    def test_truncated_frame(self):
        with pytest.raises(CryptoError):
            open_frame(b"\x00" * (NONCE_SIZE + TAG_SIZE - 1), self.KEY)

    def test_empty_key_rejected(self):
        with pytest.raises(CryptoError):
            protect_frame(b"x", b"")
        with pytest.raises(CryptoError):
            open_frame(b"\x00" * 40, b"")

    def test_negative_nonce_size(self):
        with pytest.raises(CryptoError):
            open_frame(b"\x00" * 40, self.KEY, nonce_size=-1)

    def test_empty_payload_roundtrip(self):
        protected = protect_frame(b"", self.KEY)
        _, recovered = open_frame(protected, self.KEY)
        assert recovered == b""

    def test_large_payload_roundtrip(self):
        payload = bytes(range(256)) * 20
        protected = protect_frame(payload, self.KEY)
        _, recovered = open_frame(protected, self.KEY)
        assert recovered == payload


class TestTamper:
    def test_flips_one_bit(self):
        original = b"\x00\x00\x00"
        tampered = tamper(original, -1)
        assert tampered == b"\x00\x00\x01"

    def test_empty_rejected(self):
        with pytest.raises(CryptoError):
            tamper(b"")
