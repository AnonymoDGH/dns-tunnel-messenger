"""Steganographic label shuffling: hide bits in the ORDER of labels.

Classic DNS tunneling writes bits into label CONTENT, which raises the
entropy of every label and trips detectors. A second, orthogonal channel
exists: given a set of N distinct labels that both parties already know,
the permutation in which they appear can carry floor(log2(N!)) bits while
every individual label stays a bland, low-entropy word like "cdn" or
"api".

    12 cover words  ->  floor(log2(12!)) = 28 bits per query
    16 cover words  ->  floor(log2(16!)) = 44 bits per query

The mapping uses the factorial number system (Lehmer codes): a payload
integer is converted to a permutation rank, and the rank is unranked into
an ordering of the canonical (sorted) word list. Decoding ranks the
observed ordering and converts back. Because the words themselves never
change, a name built this way keeps the label entropy of ordinary
hostnames; only the ordering is unusual.

Both parties derive the same cover-word set from a shared seed via
corpus.pick_camouflage_words(), so nothing has to be transmitted.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from .codec import MAX_LABEL, clean_zone
from .corpus import pick_camouflage_words

__all__ = [
    "StegoError", "permutation_capacity", "lehmer_rank", "lehmer_unrank",
    "StegoChannel", "hybrid_report",
]


class StegoError(ValueError):
    """Raised when a steganographic encode/decode cannot proceed."""


def permutation_capacity(n_words: int) -> int:
    """Bits that can be hidden in the ordering of n_words distinct labels.

    floor(log2(n!)); computed exactly on the integer factorial so large
    sets do not lose precision to floats.
    """
    if n_words < 0:
        raise StegoError("word count must not be negative")
    if n_words <= 1:
        return 0
    return math.factorial(n_words).bit_length() - 1


def lehmer_rank(permutation: Sequence[str], canonical: Sequence[str]) -> int:
    """Rank a permutation of canonical items in lexicographic order.

    Both sequences must contain the same distinct items (compared
    case-insensitively). The rank lies in 0 .. n!-1.
    """
    remaining = [item.lower() for item in canonical]
    if sorted(item.lower() for item in permutation) != sorted(remaining):
        raise StegoError("permutation and canonical sets differ")
    rank = 0
    n = len(remaining)
    for position, item in enumerate(item.lower() for item in permutation):
        index = remaining.index(item)
        rank += index * math.factorial(n - position - 1)
        remaining.pop(index)
    return rank


def lehmer_unrank(rank: int, canonical: Sequence[str]) -> List[str]:
    """Recover the permutation with the given lexicographic rank."""
    if rank < 0:
        raise StegoError("rank must not be negative")
    items = list(canonical)
    n = len(items)
    if rank >= math.factorial(n):
        raise StegoError(f"rank {rank} out of range for {n} items")
    out: List[str] = []
    for position in range(n):
        block = math.factorial(n - position - 1)
        index, rank = divmod(rank, block)
        out.append(items.pop(index))
    return out


class StegoChannel:
    """A label-order steganography channel over a fixed cover-word set.

    The permutation rank space 0 .. n!-1 is partitioned into message
    slots so payloads are self-delimiting with zero wasted alignment:

    - rank 0 encodes the empty message;
    - for length L >= 1, ranks bases[L] .. bases[L] + 256**L - 1 encode
      the L-byte payloads in big-endian order, where
      bases[L] = 1 + 256 + 256**2 + ... + 256**(L-1).

    capacity_bytes is the largest L whose whole slot fits below n!, so
    every permutation rank either decodes to a message or is flagged as
    unused space (which is how tampering or a wrong word set surfaces).
    """

    def __init__(self, words: Sequence[str]):
        if not words:
            raise StegoError("cover-word set must not be empty")
        lowered = [word.strip().lower() for word in words]
        if any(not word for word in lowered):
            raise StegoError("cover words must not be empty")
        if any(len(word) > MAX_LABEL for word in lowered):
            raise StegoError("cover words must fit in one DNS label")
        if len(set(lowered)) != len(lowered):
            raise StegoError("cover words must be distinct")
        #: Canonical (sorted) order both parties agree on.
        self.canonical: List[str] = sorted(lowered)
        #: Bits hideable per query name (informational upper bound).
        self.capacity_bits = permutation_capacity(len(self.canonical))
        permutations = math.factorial(len(self.canonical))
        #: Rank offset of each payload length: bases[L] starts the L-byte slot.
        self._bases: List[int] = [0]
        offset = 1
        length = 1
        while offset + 256 ** length <= permutations:
            self._bases.append(offset)
            offset += 256 ** length
            length += 1
        #: Usable payload bytes per query name.
        self.capacity_bytes = len(self._bases) - 1

    @classmethod
    def from_seed(cls, count: int, seed: int = 0) -> "StegoChannel":
        """Build a channel from the shared camouflage-word pool.

        Two parties using the same (count, seed) get identical word sets
        without exchanging them.
        """
        return cls(pick_camouflage_words(count, seed=seed))

    # -- encode ------------------------------------------------------------

    def encode(self, data: bytes) -> List[str]:
        """Order the cover words to hide data. Returns the label list."""
        data = bytes(data)
        if len(data) > self.capacity_bytes:
            raise StegoError(
                f"payload of {len(data)} bytes exceeds channel capacity "
                f"of {self.capacity_bytes} bytes per query"
            )
        if not data:
            rank = 0
        else:
            rank = self._bases[len(data)] + int.from_bytes(data, "big")
        return lehmer_unrank(rank, self.canonical)

    def encode_name(self, data: bytes, zone: str) -> str:
        """Encode data and join the ordered labels under zone."""
        zone = clean_zone(zone)
        return ".".join(self.encode(data)) + "." + zone

    # -- decode ------------------------------------------------------------

    def decode(self, labels: Sequence[str]) -> bytes:
        """Recover the payload hidden in an ordering of the cover words.

        Raises StegoError when the observed rank falls in the unused part
        of the permutation space — that happens for random orderings,
        wrong cover sets, or labels swapped in transit.
        """
        rank = lehmer_rank(list(labels), self.canonical)
        if rank == 0:
            return b""
        for length in range(self.capacity_bytes, 0, -1):
            base = self._bases[length]
            if rank >= base:
                value = rank - base
                if value >= 256 ** length:
                    raise StegoError(
                        f"rank {rank} falls in unused permutation space"
                    )
                return value.to_bytes(length, "big")
        raise StegoError(f"rank {rank} falls in unused permutation space")

    def decode_name(self, name: str, zone: str) -> bytes:
        """Strip zone from a dotted name and decode the label ordering."""
        zone_labels = clean_zone(zone).split(".")
        labels = [label for label in name.strip().rstrip(".").split(".") if label]
        lowered = [label.lower() for label in labels]
        if len(lowered) <= len(zone_labels) or lowered[-len(zone_labels):] != zone_labels:
            raise StegoError(f"name {name!r} is not under zone {zone!r}")
        return self.decode(labels[:-len(zone_labels)])


def hybrid_report(name: str, zone: str, bits_per_char: int = 5) -> Dict[str, object]:
    """Capacity split of a name: content bits vs. ordering bits.

    Given a tunnel name, reports how many bits ride in label content
    (at the given bits/char rate) and how many COULD additionally ride in
    the label ordering if the labels came from a shared cover set. This
    is the figure of merit for combined content+order schemes.
    """
    zone_labels = clean_zone(zone).split(".")
    labels = [label for label in name.strip().rstrip(".").split(".") if label]
    lowered = [label.lower() for label in labels]
    if len(lowered) <= len(zone_labels):
        raise StegoError(f"name {name!r} has no payload labels under {zone!r}")
    payload = lowered[:-len(zone_labels)]
    content_chars = sum(len(label) for label in payload)
    distinct = len(set(payload))
    return {
        "payload_labels": len(payload),
        "distinct_labels": distinct,
        "content_bits": content_chars * bits_per_char,
        "order_bits": permutation_capacity(distinct),
        "combined_bits": content_chars * bits_per_char + permutation_capacity(distinct),
    }
