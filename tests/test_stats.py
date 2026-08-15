"""Tests for capacity, entropy, detectability, and timing statistics."""

import pytest

from dns_tunnel_messenger.codec import capacity_for_name, encode_to_name
from dns_tunnel_messenger.stats import (
    TimingStats, capacity_report, histogram_distance, label_entropy,
    label_length_histogram, payload_labels, score_detectability,
    shannon_entropy, throughput_bps,
)

ZONE = "t.example.com"


class TestShannonEntropy:
    def test_empty(self):
        assert shannon_entropy("") == 0.0

    def test_constant_is_zero(self):
        assert shannon_entropy("aaaaaa") == 0.0

    def test_two_symbols_one_bit(self):
        assert shannon_entropy("ab" * 50) == pytest.approx(1.0)

    def test_uniform_32_is_five_bits(self):
        alphabet = "abcdefghijklmnopqrstuvwxyz234567"  # base32 alphabet
        assert shannon_entropy(alphabet * 4) == pytest.approx(5.0)

    def test_case_matters(self):
        assert shannon_entropy("aA" * 10) == pytest.approx(1.0)


class TestPayloadLabels:
    def test_zone_stripped(self):
        name = "aaa.bbb.ccc." + ZONE
        assert payload_labels(name, ZONE) == ["aaa", "bbb", "ccc"]

    def test_foreign_zone_yields_empty(self):
        assert payload_labels("x.other.net", ZONE) == []

    def test_default_strips_two_labels(self):
        assert payload_labels("a.b.example.com") == ["a", "b"]
        assert payload_labels("example.com") == []

    def test_root_dot_tolerated(self):
        assert payload_labels("a.b." + ZONE + ".", ZONE) == ["a", "b"]


class TestLabelEntropy:
    def test_tunnel_name_is_high_entropy(self):
        name = encode_to_name(b"exfiltrate this database dump now", ZONE)
        assert label_entropy(name, ZONE) > 4.3

    def test_realistic_name_is_lower(self):
        name = "mail.corporate.example.com"
        assert label_entropy(name, "example.com") < 4.3


class TestHistograms:
    def test_histogram_normalized(self):
        hist = label_length_histogram(["ab", "abcd", "ab"])
        assert hist == {2: pytest.approx(2 / 3), 4: pytest.approx(1 / 3)}

    def test_empty(self):
        assert label_length_histogram([]) == {}

    def test_distance_identical(self):
        hist = {3: 0.5, 7: 0.5}
        assert histogram_distance(hist, hist) == 0.0

    def test_distance_disjoint(self):
        assert histogram_distance({1: 1.0}, {9: 1.0}) == pytest.approx(1.0)

    def test_distance_symmetric(self):
        a, b = {2: 0.7, 5: 0.3}, {2: 0.2, 9: 0.8}
        assert histogram_distance(a, b) == pytest.approx(histogram_distance(b, a))

    def test_distance_empty(self):
        assert histogram_distance({}, {}) == 0.0


class TestDetectability:
    def test_flagrant_tunnel_name(self):
        payload = bytes(range(120))  # fits one name, maximal byte spread
        name = encode_to_name(payload, ZONE)
        report = score_detectability(name, ZONE)
        assert report.score >= 70
        assert report.verdict == "flagrant"
        assert report.entropy > 4.5

    def test_benign_realistic_name(self):
        report = score_detectability("www.blog.example.com", "example.com")
        assert report.score < 35
        assert report.verdict == "benign"

    def test_ordering_of_suspicion(self):
        benign = score_detectability("api.staging.example.com", "example.com")
        tunnel = score_detectability(
            encode_to_name(b"secret cargo " * 8, ZONE), ZONE)
        assert benign.score < tunnel.score

    def test_report_fields(self):
        name = encode_to_name(b"hello", ZONE)
        report = score_detectability(name, ZONE)
        assert report.payload_chars > 0
        assert report.label_count >= 1
        assert 0.0 <= report.score <= 100.0
        assert report.verdict in ("benign", "suspicious", "flagrant")

    def test_as_dict_round(self):
        report = score_detectability("a.b.example.com", "example.com")
        data = report.as_dict()
        assert data["verdict"] == report.verdict
        assert isinstance(data["features"], dict)
        assert data["name"] == report.name

    def test_custom_weights(self):
        name = encode_to_name(b"payload", ZONE)
        only_entropy = score_detectability(name, ZONE, weights={
            "entropy": 1.0, "length": 0.0, "count": 0.0, "size": 0.0})
        assert only_entropy.score == pytest.approx(only_entropy.entropy_score)

    def test_zero_weights_rejected(self):
        with pytest.raises(ValueError):
            score_detectability("a.b.com", weights={
                "entropy": 0, "length": 0, "count": 0, "size": 0})

    def test_long_labels_punished(self):
        long_label = "x" * 60 + ".example.com"
        short = "abc.example.com"
        assert (score_detectability(long_label, "example.com").length_score
                > score_detectability(short, "example.com").length_score)

    def test_many_labels_punished(self):
        many = ".".join(["ab"] * 10) + ".example.com"
        few = "ab.example.com"
        assert (score_detectability(many, "example.com").count_score
                > score_detectability(few, "example.com").count_score)


class TestCapacity:
    def test_report_has_all_codecs(self):
        report = capacity_report(ZONE, queries_per_second=10)
        assert set(report) == {"base32", "base64url", "hex"}

    def test_report_numbers_consistent(self):
        report = capacity_report(ZONE, queries_per_second=10)
        for name, entry in report.items():
            assert entry["bytes_per_name"] == capacity_for_name(ZONE, name)
            expected_bps = entry["bytes_per_name"] * 8 * 10
            assert entry["bits_per_second"] == pytest.approx(expected_bps)
            assert entry["bytes_per_hour"] == int(expected_bps / 8 * 3600)

    def test_density_ordering(self):
        report = capacity_report(ZONE)
        assert (report["hex"]["bytes_per_name"]
                < report["base32"]["bytes_per_name"]
                < report["base64url"]["bytes_per_name"])

    def test_throughput_bps(self):
        assert throughput_bps(100, 10) == 8000
        assert throughput_bps(0, 10) == 0
        with pytest.raises(ValueError):
            throughput_bps(-1, 1)
        with pytest.raises(ValueError):
            throughput_bps(1, -1)

    def test_negative_rate_rejected(self):
        with pytest.raises(ValueError):
            capacity_report(ZONE, queries_per_second=-5)


class TestTimingStats:
    def test_empty_summary(self):
        stats = TimingStats()
        summary = stats.summary()
        assert summary["count"] == 0.0
        assert summary["mean_gap"] == 0.0

    def test_regular_stream_zero_jitter(self):
        stats = TimingStats()
        for i in range(10):
            stats.record(i * 0.5)
        summary = stats.summary()
        assert summary["count"] == 10.0
        assert summary["mean_gap"] == pytest.approx(0.5)
        assert summary["median_gap"] == pytest.approx(0.5)
        assert summary["jitter"] == pytest.approx(0.0)
        assert summary["span"] == pytest.approx(4.5)

    def test_irregular_stream_has_jitter(self):
        stats = TimingStats()
        for t in (0.0, 0.1, 0.9, 1.0, 3.0):
            stats.record(t)
        summary = stats.summary()
        assert summary["jitter"] > 0.2
        assert summary["min_gap"] == pytest.approx(0.1)
        assert summary["max_gap"] == pytest.approx(2.0)

    def test_median_even_count(self):
        stats = TimingStats()
        for t in (0.0, 1.0, 3.0, 6.0):
            stats.record(t)
        assert stats.summary()["median_gap"] == pytest.approx(2.0)

    def test_backwards_rejected(self):
        stats = TimingStats()
        stats.record(5.0)
        with pytest.raises(ValueError):
            stats.record(4.0)

    def test_gaps(self):
        stats = TimingStats()
        for t in (0.0, 2.0, 5.0):
            stats.record(t)
        assert stats.gaps() == [2.0, 3.0]
