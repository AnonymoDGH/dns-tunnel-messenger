"""Tests for the embedded DNS corpus and camouflage generator."""

import random

import pytest

from dns_tunnel_messenger.corpus import (
    CAMOUFLAGE_WORDS, COMMON_TLDS, LABEL_CHAR_FREQUENCIES,
    LABEL_COUNT_DISTRIBUTION, LABEL_LENGTH_DISTRIBUTION,
    expected_label_length, expected_name_labels, pick_camouflage_words,
    random_realistic_label, random_realistic_name,
)


class TestDistributions:
    @pytest.mark.parametrize("dist", [
        LABEL_LENGTH_DISTRIBUTION, LABEL_CHAR_FREQUENCIES,
        LABEL_COUNT_DISTRIBUTION, COMMON_TLDS,
    ])
    def test_normalized(self, dist):
        assert abs(sum(dist.values()) - 1.0) < 1e-9
        assert all(0.0 < p <= 1.0 for p in dist.values())

    def test_label_lengths_cover_range(self):
        assert min(LABEL_LENGTH_DISTRIBUTION) == 1
        assert max(LABEL_LENGTH_DISTRIBUTION) == 63

    def test_label_length_peak_is_short(self):
        """Real labels peak around 6 chars; long labels are rare."""
        peak = max(LABEL_LENGTH_DISTRIBUTION, key=LABEL_LENGTH_DISTRIBUTION.get)
        assert 4 <= peak <= 8
        long_mass = sum(p for n, p in LABEL_LENGTH_DISTRIBUTION.items() if n > 20)
        assert long_mass < 0.02

    def test_char_frequencies_letters_dominate(self):
        letters = sum(p for c, p in LABEL_CHAR_FREQUENCIES.items() if c.isalpha())
        assert letters > 0.85
        assert "-" in LABEL_CHAR_FREQUENCIES

    def test_label_count_mostly_two_to_four(self):
        mass = sum(p for n, p in LABEL_COUNT_DISTRIBUTION.items() if 2 <= n <= 4)
        assert mass > 0.8

    def test_common_tlds(self):
        assert max(COMMON_TLDS, key=COMMON_TLDS.get) == "com"


class TestExpectations:
    def test_expected_label_length(self):
        mean = expected_label_length()
        assert 5.0 < mean < 9.0

    def test_expected_name_labels(self):
        mean = expected_name_labels()
        assert 2.0 < mean < 4.0


class TestCamouflage:
    def test_words_are_dns_safe(self):
        for word in CAMOUFLAGE_WORDS:
            assert word.isascii() and word.islower()
            assert 1 <= len(word) <= 63
            assert "." not in word

    def test_words_distinct(self):
        assert len(set(CAMOUFLAGE_WORDS)) == len(CAMOUFLAGE_WORDS)

    def test_pick_deterministic(self):
        a = pick_camouflage_words(8, seed=42)
        b = pick_camouflage_words(8, seed=42)
        assert a == b

    def test_pick_distinct(self):
        words = pick_camouflage_words(20, seed=1)
        assert len(set(words)) == 20

    def test_pick_different_seeds_differ(self):
        assert pick_camouflage_words(8, seed=1) != pick_camouflage_words(8, seed=2)

    def test_pick_bounds(self):
        assert pick_camouflage_words(0) == []
        with pytest.raises(ValueError):
            pick_camouflage_words(-1)
        with pytest.raises(ValueError):
            pick_camouflage_words(len(CAMOUFLAGE_WORDS) + 1)

    def test_pick_custom_pool(self):
        pool = ["alpha", "beta", "gamma"]
        assert sorted(pick_camouflage_words(3, seed=0, words=pool)) == sorted(pool)


class TestRealisticGeneration:
    def test_label_shape(self):
        rng = random.Random(11)
        for _ in range(50):
            label = random_realistic_label(rng)
            assert 1 <= len(label) <= 63
            assert not label.startswith(("-", "_"))
            assert not label.endswith(("-", "_"))

    def test_label_fixed_length(self):
        rng = random.Random(3)
        label = random_realistic_label(rng, length=10)
        assert len(label.rstrip("-_")) <= 10

    def test_name_shape(self):
        rng = random.Random(7)
        for _ in range(30):
            name = random_realistic_name(rng, zone="example.com")
            assert name.endswith(".example.com")
            labels = name.split(".")
            assert len(labels) >= 3
            assert all(1 <= len(l) <= 63 for l in labels)

    def test_name_seeded(self):
        a = random_realistic_name(random.Random(5), zone="z.io")
        b = random_realistic_name(random.Random(5), zone="z.io")
        assert a == b
