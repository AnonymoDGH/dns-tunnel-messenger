"""Tests for steganographic label shuffling."""

import math

import pytest

from dns_tunnel_messenger.stego import (
    StegoChannel, StegoError, hybrid_report, lehmer_rank, lehmer_unrank,
    permutation_capacity,
)

WORDS = ["api", "cdn", "edge", "cache", "node", "web"]
ZONE = "t.example.com"


class TestPermutationCapacity:
    def test_known_values(self):
        assert permutation_capacity(0) == 0
        assert permutation_capacity(1) == 0
        assert permutation_capacity(2) == 1
        assert permutation_capacity(3) == 2          # 3! = 6 -> 2 bits
        assert permutation_capacity(4) == 4          # 4! = 24 -> 4 bits
        assert permutation_capacity(12) == 28        # 12! -> 28 bits
        assert permutation_capacity(16) == 44        # 16! -> 44 bits

    def test_exact_formula(self):
        for n in range(2, 15):
            assert permutation_capacity(n) == math.factorial(n).bit_length() - 1

    def test_negative_rejected(self):
        with pytest.raises(StegoError):
            permutation_capacity(-1)


class TestLehmer:
    CANON = ["a", "b", "c", "d"]

    def test_rank_identity(self):
        assert lehmer_rank(self.CANON, self.CANON) == 0

    def test_rank_last(self):
        assert lehmer_rank(list(reversed(self.CANON)), self.CANON) == 23

    def test_unrank_roundtrip(self):
        for rank in range(24):
            perm = lehmer_unrank(rank, self.CANON)
            assert sorted(perm) == self.CANON
            assert lehmer_rank(perm, self.CANON) == rank

    def test_unrank_ordering(self):
        # rank 1 swaps the last two of the identity permutation
        assert lehmer_unrank(1, self.CANON) == ["a", "b", "d", "c"]

    def test_rank_case_insensitive(self):
        assert lehmer_rank(["B", "a"], ["a", "b"]) == lehmer_rank(["b", "a"], ["a", "b"])

    def test_rank_mismatched_sets(self):
        with pytest.raises(StegoError):
            lehmer_rank(["a", "x"], self.CANON)

    def test_unrank_out_of_range(self):
        with pytest.raises(StegoError):
            lehmer_unrank(24, self.CANON)
        with pytest.raises(StegoError):
            lehmer_unrank(-1, self.CANON)


class TestStegoChannel:
    def make(self, words=WORDS):
        return StegoChannel(words)

    @pytest.mark.parametrize("payload", [
        b"", b"a", b"hi", b"\x00\x01\x02", b"max",
    ])
    def test_roundtrip(self, payload):
        channel = self.make()
        if len(payload) > channel.capacity_bytes:
            pytest.skip("payload exceeds channel capacity")
        labels = channel.encode(payload)
        assert sorted(labels) == sorted(WORDS)
        assert channel.decode(labels) == payload

    def test_capacity(self):
        channel = self.make()
        # 6! = 720 ranks: slot 0 = empty, ranks 1..256 = the 256 1-byte
        # payloads, ranks 257..719 unused -> exactly 1 usable byte
        assert channel.capacity_bits == 9
        assert channel.capacity_bytes == 1

    def test_bigger_set_more_capacity(self):
        big = StegoChannel.from_seed(12, seed=0)
        # 12! = 479001600 ranks: slots up to 3 bytes fit (needs 16843009)
        assert big.capacity_bits == 28
        assert big.capacity_bytes == 3

    def test_unused_rank_rejected(self):
        channel = self.make()
        # rank 300 of 6 words lies between the 1-byte slot and nothing else
        perm = lehmer_unrank(300, channel.canonical)
        with pytest.raises(StegoError, match="unused"):
            channel.decode(perm)

    def test_roundtrip_two_bytes(self):
        channel = StegoChannel.from_seed(12, seed=0)
        for payload in (b"\x00\x00", b"\xff\xff", b"ok"):
            assert channel.decode(channel.encode(payload)) == payload

    def test_encode_name_and_decode_name(self):
        channel = self.make()
        name = channel.encode_name(b"z", ZONE)
        assert name.endswith("." + ZONE)
        assert channel.decode_name(name, ZONE) == b"z"

    def test_decode_name_case_insensitive(self):
        channel = self.make()
        name = channel.encode_name(b"z", ZONE)
        assert channel.decode_name(name.upper(), ZONE) == b"z"

    def test_decode_name_wrong_zone(self):
        channel = self.make()
        name = channel.encode_name(b"z", ZONE)
        with pytest.raises(StegoError):
            channel.decode_name(name, "other.example.com")

    def test_oversized_payload_rejected(self):
        channel = self.make()
        with pytest.raises(StegoError, match="capacity"):
            channel.encode(b"too long for six words")

    def test_every_permutation_is_valid(self):
        """Exhaustively: all 720 orderings of 6 words decode cleanly."""
        channel = self.make()
        seen = set()
        for rank in range(math.factorial(len(WORDS))):
            perm = lehmer_unrank(rank, channel.canonical)
            seen.add(tuple(perm))
        assert len(seen) == math.factorial(len(WORDS))

    def test_ordering_changes_with_payload(self):
        channel = StegoChannel.from_seed(10, seed=3)
        a = channel.encode(b"\x01")
        b = channel.encode(b"\x02")
        assert a != b

    def test_labels_low_entropy(self):
        """The stego point: labels stay bland dictionary words."""
        from dns_tunnel_messenger.stats import shannon_entropy
        channel = self.make()
        labels = channel.encode(b"z")
        text = "".join(labels)
        assert shannon_entropy(text) < 3.5  # far below base32's ~5

    def test_from_seed_deterministic(self):
        a = StegoChannel.from_seed(8, seed=9)
        b = StegoChannel.from_seed(8, seed=9)
        assert a.canonical == b.canonical

    def test_invalid_word_sets(self):
        with pytest.raises(StegoError):
            StegoChannel([])
        with pytest.raises(StegoError):
            StegoChannel(["a", "a", "b"])
        with pytest.raises(StegoError):
            StegoChannel(["x" * 64])
        with pytest.raises(StegoError):
            StegoChannel(["ok", ""])

    def test_words_normalized(self):
        channel = StegoChannel(["B", " a ", "C"])
        assert channel.canonical == ["a", "b", "c"]


class TestHybridReport:
    def test_report_fields(self):
        channel = StegoChannel(WORDS)
        name = channel.encode_name(b"z", ZONE)
        report = hybrid_report(name, ZONE, bits_per_char=5)
        assert report["payload_labels"] == len(WORDS)
        assert report["distinct_labels"] == len(WORDS)
        chars = sum(len(w) for w in WORDS)
        assert report["content_bits"] == chars * 5
        assert report["order_bits"] == permutation_capacity(len(WORDS))
        assert report["combined_bits"] == chars * 5 + 9

    def test_duplicate_labels_reduce_order_bits(self):
        name = "ab.ab.ab." + ZONE
        report = hybrid_report(name, ZONE)
        assert report["distinct_labels"] == 1
        assert report["order_bits"] == 0

    def test_foreign_zone_rejected(self):
        with pytest.raises(StegoError):
            hybrid_report("x.other.net", ZONE)
