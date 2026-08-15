"""Channel capacity, entropy analysis, and detectability scoring.

Three questions this module answers:

1. How much data can the tunnel move? capacity_report() computes the
   per-name payload budget for each codec and turns it into bits/second
   figures for a given query rate.

2. How random does the traffic look? shannon_entropy() measures the
   bits-per-character of a query name's payload labels. Real hostnames
   sit near 3.9 bits/char; base32 tunnel labels sit near 5.0; hex near
   4.0. The gap is exactly what NTA products key on.

3. How suspicious is this name, overall? DetectabilityReport combines
   entropy, label-length shape, label count, and total name length into a
   0..100 score with a verdict, comparing each feature against the
   embedded real-DNS corpus statistics.

TimingStats collects inter-arrival gaps on the receive side; a tunnel
   that queries at machine-gun regularity is as detectable as its
   entropy, so the jitter figure matters.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .codec import CODECS, MAX_NAME, capacity_for_name, clean_zone, get_codec
from .corpus import (
    LABEL_COUNT_DISTRIBUTION, LABEL_LENGTH_DISTRIBUTION,
    REALISTIC_LABEL_ENTROPY, REALISTIC_NAME_LENGTH, expected_label_length,
)

__all__ = [
    "shannon_entropy", "label_entropy", "payload_labels",
    "label_length_histogram", "histogram_distance",
    "DetectabilityReport", "score_detectability",
    "capacity_report", "throughput_bps",
    "TimingStats",
]


def shannon_entropy(text: str) -> float:
    """Shannon entropy of a string in bits per character.

    Empty text scores 0.0. The alphabet is whatever characters appear, so
    "aaaa" scores 0.0 and a uniform mix of 32 symbols scores 5.0.
    """
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def payload_labels(name: str, zone: Optional[str] = None) -> List[str]:
    """Split a dotted name into payload labels, stripping the zone.

    With no zone given, the last two labels are assumed to be the zone
    (the common "host.example.com" shape).
    """
    labels = [label for label in name.strip().rstrip(".").split(".") if label]
    if zone is not None:
        zone_labels = clean_zone(zone).split(".")
        lowered = [label.lower() for label in labels]
        if len(lowered) > len(zone_labels) and lowered[-len(zone_labels):] == zone_labels:
            labels = labels[:-len(zone_labels)]
        else:
            labels = []
    else:
        labels = labels[:-2] if len(labels) > 2 else []
    return labels


def label_entropy(name: str, zone: Optional[str] = None) -> float:
    """Entropy of the concatenated payload labels of a query name."""
    return shannon_entropy("".join(payload_labels(name, zone)).lower())


def label_length_histogram(labels: Sequence[str]) -> Dict[int, float]:
    """Normalized histogram of label lengths."""
    if not labels:
        return {}
    counts = Counter(len(label) for label in labels)
    total = len(labels)
    return {length: n / total for length, n in sorted(counts.items())}


def histogram_distance(observed: Dict[int, float],
                       reference: Dict[int, float]) -> float:
    """Total-variation distance between two length histograms, in [0, 1].

    0 means identical shape, 1 means disjoint support. Missing keys count
    as zero probability.
    """
    keys = set(observed) | set(reference)
    if not keys:
        return 0.0
    return 0.5 * sum(abs(observed.get(k, 0.0) - reference.get(k, 0.0)) for k in keys)


@dataclass(frozen=True)
class DetectabilityReport:
    """Verdict on how suspicious a query name looks."""

    name: str
    score: float                      # 0..100, higher = more suspicious
    verdict: str                      # "benign" | "suspicious" | "flagrant"
    entropy: float                    # bits/char of payload labels
    entropy_score: float              # 0..100 entropy component
    length_score: float               # 0..100 label-length-shape component
    count_score: float                # 0..100 label-count component
    size_score: float                 # 0..100 total-name-length component
    payload_chars: int
    label_count: int
    features: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Plain-dict view for JSON output and tests."""
        return {
            "name": self.name, "score": round(self.score, 2),
            "verdict": self.verdict,
            "entropy": round(self.entropy, 3),
            "entropy_score": round(self.entropy_score, 2),
            "length_score": round(self.length_score, 2),
            "count_score": round(self.count_score, 2),
            "size_score": round(self.size_score, 2),
            "payload_chars": self.payload_chars,
            "label_count": self.label_count,
            "features": {k: round(v, 3) for k, v in self.features.items()},
        }


def _entropy_score(entropy: float) -> float:
    """Map bits/char to 0..100. Real names ~3.9 -> low; base32 ~5 -> high."""
    baseline = REALISTIC_LABEL_ENTROPY
    ceiling = math.log2(32)  # 5.0: uniform base32 alphabet
    if entropy <= baseline:
        return max(0.0, (entropy / baseline) * 25.0)
    span = ceiling - baseline
    return min(100.0, 25.0 + (entropy - baseline) / span * 75.0)


def _length_score(labels: Sequence[str]) -> float:
    """Score the label-length shape against the corpus histogram."""
    if not labels:
        return 0.0
    observed = label_length_histogram(labels)
    distance = histogram_distance(observed, LABEL_LENGTH_DISTRIBUTION)
    # also punish any single label longer than real traffic ever produces
    longest = max(len(label) for label in labels)
    overlong = max(0.0, (longest - 24) / (63 - 24))
    return min(100.0, distance * 100.0 * 0.7 + overlong * 100.0 * 0.3)


def _count_score(label_count: int) -> float:
    """Score the label count: more labels than real names -> higher score."""
    reference = LABEL_COUNT_DISTRIBUTION.get(label_count)
    if reference is not None and reference >= 0.01:
        return max(0.0, 20.0 * (1.0 - reference / 0.42))
    return min(100.0, 40.0 + 12.0 * max(0, label_count - 6))


def _size_score(name: str) -> float:
    """Score total textual length against the real-name median."""
    length = len(name.rstrip("."))
    if length <= REALISTIC_NAME_LENGTH:
        return length / REALISTIC_NAME_LENGTH * 15.0
    span = MAX_NAME - REALISTIC_NAME_LENGTH
    return min(100.0, 15.0 + (length - REALISTIC_NAME_LENGTH) / span * 85.0)


def score_detectability(name: str, zone: Optional[str] = None,
                        weights: Optional[Dict[str, float]] = None) -> DetectabilityReport:
    """Score how detectable a tunnel name is, 0 (benign) to 100 (flagrant).

    Components (default weights in parentheses):
    - entropy (0.45): bits/char of the payload text vs. real names;
    - length (0.25): label-length histogram vs. the corpus;
    - count (0.15): number of payload labels vs. the corpus;
    - size (0.15): total name length vs. the real-name median.

    Verdicts: < 35 benign, < 70 suspicious, >= 70 flagrant.
    """
    labels = payload_labels(name, zone)
    text = "".join(labels).lower()
    entropy = shannon_entropy(text)
    components = {
        "entropy": _entropy_score(entropy),
        "length": _length_score(labels),
        "count": _count_score(len(labels)),
        "size": _size_score(name),
    }
    default_weights = {"entropy": 0.45, "length": 0.25, "count": 0.15, "size": 0.15}
    weights = {**default_weights, **(weights or {})}
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive value")
    score = sum(components[k] * weights[k] for k in components) / total_weight
    score = max(0.0, min(100.0, score))
    verdict = "benign" if score < 35 else "suspicious" if score < 70 else "flagrant"
    return DetectabilityReport(
        name=name, score=score, verdict=verdict,
        entropy=entropy,
        entropy_score=components["entropy"],
        length_score=components["length"],
        count_score=components["count"],
        size_score=components["size"],
        payload_chars=len(text),
        label_count=len(labels),
        features={
            "realistic_entropy": REALISTIC_LABEL_ENTROPY,
            "expected_label_length": expected_label_length(),
            "name_length": float(len(name.rstrip("."))),
        },
    )


def throughput_bps(bytes_per_name: int, queries_per_second: float) -> float:
    """Bits per second for a given per-name payload and query rate."""
    if bytes_per_name < 0:
        raise ValueError("bytes_per_name must not be negative")
    if queries_per_second < 0:
        raise ValueError("queries_per_second must not be negative")
    return bytes_per_name * 8 * queries_per_second


def capacity_report(zone: str, queries_per_second: float = 10.0) -> Dict[str, dict]:
    """Per-codec capacity table for a zone at a given query rate.

    Returns one entry per codec with the byte capacity of a single name,
    the resulting bits/second, and bytes/hour — the numbers a red team
    needs to plan an exfiltration and a blue team needs to bound one.
    """
    if queries_per_second < 0:
        raise ValueError("queries_per_second must not be negative")
    report: Dict[str, dict] = {}
    for name, codec in sorted(CODECS.items()):
        capacity = capacity_for_name(zone, codec)
        bps = throughput_bps(capacity, queries_per_second)
        report[name] = {
            "codec": name,
            "bits_per_char": codec.bits_per_char,
            "bytes_per_name": capacity,
            "queries_per_second": queries_per_second,
            "bits_per_second": round(bps, 1),
            "bytes_per_hour": int(bps / 8 * 3600),
        }
    return report


class TimingStats:
    """Collects event timestamps and reports gap statistics.

    Feed it arrival times (any monotonic unit); it reports count, span,
    mean/median/min/max gap, and a jitter figure (mean absolute deviation
    of the gaps). A covert channel that paces itself perfectly shows
    jitter near zero — itself a detection signal.
    """

    def __init__(self) -> None:
        self._times: List[float] = []

    def record(self, timestamp: float) -> None:
        """Record one event. Timestamps must be non-decreasing."""
        if self._times and timestamp < self._times[-1]:
            raise ValueError(
                f"timestamp {timestamp} goes backwards from {self._times[-1]}"
            )
        self._times.append(timestamp)

    def gaps(self) -> List[float]:
        """Inter-event gaps in recording order."""
        return [b - a for a, b in zip(self._times, self._times[1:])]

    @property
    def count(self) -> int:
        return len(self._times)

    def summary(self) -> Dict[str, float]:
        """Gap statistics; all zeros until at least two events exist."""
        gaps = self.gaps()
        if not gaps:
            return {"count": float(self.count), "span": 0.0, "mean_gap": 0.0,
                    "median_gap": 0.0, "min_gap": 0.0, "max_gap": 0.0,
                    "jitter": 0.0}
        mean = sum(gaps) / len(gaps)
        ordered = sorted(gaps)
        mid = len(ordered) // 2
        median = (ordered[mid] if len(ordered) % 2
                  else (ordered[mid - 1] + ordered[mid]) / 2)
        jitter = sum(abs(gap - mean) for gap in gaps) / len(gaps)
        return {
            "count": float(self.count),
            "span": self._times[-1] - self._times[0],
            "mean_gap": mean,
            "median_gap": median,
            "min_gap": min(gaps),
            "max_gap": max(gaps),
            "jitter": jitter,
        }
