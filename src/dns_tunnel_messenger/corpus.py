"""Embedded statistics of real-world DNS names.

The detectability scorer needs a baseline of "what normal looks like".
Instead of shipping a data file, the toolkit embeds compact distributions
modeled on published analyses of passive DNS and top-1M zone crawls
(Tranco/Alexa-style studies): how long labels usually are, which
characters appear in them and how often, how many labels a query name
has, and which TLDs dominate.

The module also provides a camouflage generator that produces
realistic-looking cover names, and a word list of the kind of bland
hostnames (cdn edges, api gateways, cache shards) that tunnel detectors
see thousands of times a day.

All distributions are normalized at import time and sum to 1.0.
"""

from __future__ import annotations

import random
import string
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "LABEL_LENGTH_DISTRIBUTION", "LABEL_CHAR_FREQUENCIES",
    "LABEL_COUNT_DISTRIBUTION", "COMMON_TLDS", "CAMOUFLAGE_WORDS",
    "REALISTIC_LABEL_ENTROPY", "REALISTIC_NAME_LENGTH",
    "expected_label_length", "expected_name_labels",
    "random_realistic_label", "random_realistic_name",
    "pick_camouflage_words",
]

# -- label length -----------------------------------------------------------
# Relative frequency of label lengths 1..63 in resolver traffic. Modeled on
# passive-DNS studies: the mass sits between 3 and 12 characters with a
# peak near 6; labels longer than 20 characters are rare (< 1% combined)
# and 63-character labels are essentially nonexistent in legitimate traffic.
_RAW_LABEL_LENGTHS: Dict[int, float] = {
    1: 0.020, 2: 0.050, 3: 0.090, 4: 0.110, 5: 0.120, 6: 0.125,
    7: 0.110, 8: 0.095, 9: 0.075, 10: 0.058, 11: 0.042, 12: 0.030,
    13: 0.020, 14: 0.014, 15: 0.010, 16: 0.007, 17: 0.005, 18: 0.004,
    19: 0.003, 20: 0.0025, 21: 0.0018, 22: 0.0014, 23: 0.0011,
    24: 0.0009, 25: 0.0007, 26: 0.0006, 27: 0.0005, 28: 0.0004,
    29: 0.0004, 30: 0.0003, 31: 0.0003, 32: 0.0003, 33: 0.0002,
    34: 0.0002, 35: 0.0002, 36: 0.0002, 37: 0.0002, 38: 0.0002,
    39: 0.0002, 40: 0.0002, 42: 0.0002, 44: 0.0002, 46: 0.0002,
    48: 0.0002, 50: 0.0002, 52: 0.0002, 54: 0.0002, 56: 0.0002,
    58: 0.0002, 60: 0.0002, 62: 0.0002, 63: 0.0002,
}


def _normalize(dist: Dict[object, float]) -> Dict[object, float]:
    total = sum(dist.values())
    return {key: value / total for key, value in dist.items()}


LABEL_LENGTH_DISTRIBUTION: Dict[int, float] = _normalize(_RAW_LABEL_LENGTHS)  # type: ignore[assignment]

# -- character frequencies ---------------------------------------------------
# Character mix inside real labels (lowercased). Letters dominate; digits
# appear mostly as version/shard markers; the hyphen is the only special
# character of note. Frequencies approximate aggregated second-level and
# subdomain label corpora.
_RAW_CHAR_FREQ: Dict[str, float] = {
    "a": 9.0, "b": 2.2, "c": 4.5, "d": 3.8, "e": 11.0, "f": 2.0,
    "g": 2.8, "h": 3.2, "i": 7.5, "j": 0.4, "k": 1.5, "l": 5.5,
    "m": 3.4, "n": 7.0, "o": 7.2, "p": 3.2, "q": 0.3, "r": 6.5,
    "s": 7.0, "t": 8.0, "u": 3.4, "v": 1.2, "w": 2.4, "x": 0.8,
    "y": 1.8, "z": 0.4,
    "0": 1.6, "1": 1.4, "2": 1.0, "3": 0.9, "4": 0.8, "5": 0.7,
    "6": 0.6, "7": 0.6, "8": 0.6, "9": 0.7,
    "-": 2.5, "_": 0.3,
}

LABEL_CHAR_FREQUENCIES: Dict[str, float] = _normalize(_RAW_CHAR_FREQ)  # type: ignore[assignment]

# -- labels per name ---------------------------------------------------------
# How many labels ordinary query names carry (excluding the root). Most
# queries are 2-4 labels; names beyond 6 labels are uncommon.
_RAW_LABEL_COUNTS: Dict[int, float] = {
    1: 0.02, 2: 0.30, 3: 0.42, 4: 0.17, 5: 0.06, 6: 0.02, 7: 0.007, 8: 0.003,
}
LABEL_COUNT_DISTRIBUTION: Dict[int, float] = _normalize(_RAW_LABEL_COUNTS)  # type: ignore[assignment]

# -- TLDs ----------------------------------------------------------------------
COMMON_TLDS: Dict[str, float] = _normalize({  # type: ignore[assignment]
    "com": 0.42, "org": 0.09, "net": 0.06, "io": 0.05, "de": 0.04,
    "co.uk": 0.03, "ru": 0.03, "cn": 0.03, "nl": 0.02, "br": 0.02,
    "fr": 0.02, "au": 0.02, "info": 0.02, "edu": 0.02, "gov": 0.01,
    "xyz": 0.01, "dev": 0.01, "app": 0.01,
})

# -- summary constants ---------------------------------------------------------
#: Shannon entropy (bits/char) typical of real label text.
REALISTIC_LABEL_ENTROPY = 3.9
#: Median textual length of a real query name.
REALISTIC_NAME_LENGTH = 22


def expected_label_length() -> float:
    """Mean label length under the embedded distribution."""
    return float(sum(length * p for length, p in LABEL_LENGTH_DISTRIBUTION.items()))


def expected_name_labels() -> float:
    """Mean label count under the embedded distribution."""
    return float(sum(count * p for count, p in LABEL_COUNT_DISTRIBUTION.items()))


# -- camouflage ----------------------------------------------------------------
#: Bland hostname words typical of CDN, cloud, and API infrastructure.
#: Used both by the cover-traffic generator and by the steganographic
#: label shuffler, which hides bits in the ORDER of such words.
CAMOUFLAGE_WORDS: Tuple[str, ...] = (
    "api", "app", "assets", "auth", "aws", "backend", "cache", "cdn",
    "client", "cloud", "cms", "core", "data", "db", "delivery", "dev",
    "dl", "edge", "eu", "files", "gateway", "img", "internal", "lb",
    "mail", "media", "metrics", "node", "origin", "portal", "proxy",
    "rest", "s3", "service", "shop", "site", "static", "store", "sync",
    "us", "web", "www", "acc", "adm", "ads", "alpha", "apac", "atlas",
    "beta", "billing", "blog", "books", "build", "bus", "cart", "chat",
    "ci", "click", "club", "code", "corp", "crm", "dash", "demo",
    "desk", "dns", "docs", "drive", "east", "email", "emea", "eng",
    "events", "feed", "forum", "game", "geo", "git", "global", "go",
    "help", "home", "host", "hub", "id", "index", "jobs", "lab",
    "link", "live", "log", "login", "m", "map", "meet", "member",
    "mobile", "msg", "music", "my", "news", "office", "ops", "order",
    "page", "pay", "photo", "ping", "play", "pod", "prod", "qa",
    "queue", "report", "s", "sales", "scan", "search", "secure",
    "server", "sms", "speed", "sport", "stage", "status", "support",
    "t", "team", "test", "ticket", "time", "tool", "track", "train",
    "tv", "update", "upload", "video", "vip", "voice", "vote", "wiki",
    "work", "zone",
)


def pick_camouflage_words(count: int, seed: int = 0,
                          words: Optional[Sequence[str]] = None) -> List[str]:
    """Deterministically pick distinct camouflage words.

    The same seed always yields the same selection and order, which lets
    two parties agree on a cover-word set without exchanging it.
    """
    pool = list(words if words is not None else CAMOUFLAGE_WORDS)
    if count < 0:
        raise ValueError("count must not be negative")
    if count > len(pool):
        raise ValueError(f"need {count} distinct words, pool has {len(pool)}")
    rng = random.Random(seed)
    return rng.sample(pool, count)


def random_realistic_label(rng: random.Random,
                           length: Optional[int] = None) -> str:
    """Draw one plausible-looking label from the embedded distributions."""
    if length is None:
        lengths = sorted(LABEL_LENGTH_DISTRIBUTION)
        weights = [LABEL_LENGTH_DISTRIBUTION[n] for n in lengths]
        length = rng.choices(lengths, weights=weights, k=1)[0]
    chars = sorted(LABEL_CHAR_FREQUENCIES)
    weights = [LABEL_CHAR_FREQUENCIES[c] for c in chars]
    label = "".join(rng.choices(chars, weights=weights, k=length))
    # real labels cannot start or end with a hyphen/underscore
    return label.strip("-_") or "a"


def random_realistic_name(rng: random.Random, zone: str = "example.com",
                          label_count: Optional[int] = None) -> str:
    """Draw a full plausible query name under zone (cover traffic)."""
    if label_count is None:
        counts = sorted(LABEL_COUNT_DISTRIBUTION)
        weights = [LABEL_COUNT_DISTRIBUTION[n] for n in counts]
        label_count = rng.choices(counts, weights=weights, k=1)[0]
        label_count = max(1, label_count - len(zone.split(".")) + 1)
    labels = [random_realistic_label(rng) for _ in range(label_count)]
    return ".".join(labels + [zone.strip(".").lower()])
