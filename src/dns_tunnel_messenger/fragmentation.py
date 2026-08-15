"""Fragmentation strategies: how a message becomes a sequence of frames.

The framing module's MessageChunker always slices a payload into equal,
max-size pieces. That is fine for bulk transfer, but other situations
call for other chunking:

- FixedStrategy: equal-size chunks (the classic behaviour).
- LabelBudgetStrategy: sizes chunks so each frame's encoded name uses at
  most a given fraction of the 253-octet name budget, which keeps every
  query comfortably below resolver limits and leaves headroom for
  camouflage prefixes.
- PriorityStrategy: interleaves several payloads by priority — control
  frames (ACKs, handshakes) first, then high-priority data, then bulk —
  so latency-sensitive traffic never queues behind a large file.

Strategies register themselves in a module-level registry so callers (and
the CLI) can pick one by name. Every strategy yields Fragment objects:
(payload bytes, priority, kind tag). Fragmenter applies a strategy,
assigns message ids, and emits ready-to-encode frame bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .codec import (
    DEFAULT_CODEC, CodecError, MAX_LABEL, MAX_NAME, clean_zone, get_codec,
)
from .framing import (
    FRAME_HEADER, FrameError, build_frame, chunk_count, new_message_id,
)

__all__ = [
    "FragmentationError", "Fragment", "FragmentStrategy",
    "FixedStrategy", "LabelBudgetStrategy", "PriorityStrategy",
    "STRATEGIES", "register_strategy", "get_strategy", "strategy_names",
    "Fragmenter", "frame_for_fragment",
]

#: Priority levels used by PriorityStrategy; lower value = sent sooner.
PRIO_CONTROL = 0
PRIO_HIGH = 10
PRIO_NORMAL = 20
PRIO_BULK = 30

#: Fragment kind tags.
KIND_CONTROL = "control"
KIND_DATA = "data"


class FragmentationError(ValueError):
    """Raised when a payload cannot be fragmented with a strategy."""


@dataclass(frozen=True)
class Fragment:
    """One chunk produced by a strategy.

    payload  the chunk bytes (frame payload, before the frame header)
    priority lower value ships sooner
    kind     "control" or "data"
    index    position of the chunk inside its source payload
    """
    payload: bytes
    priority: int
    kind: str
    index: int


class FragmentStrategy:
    """Base class: turns one payload into Fragment objects."""

    name: str = "abstract"

    def fragment(self, payload: bytes) -> List[Fragment]:
        raise NotImplementedError

    def chunk_size(self, zone: str, codec: str = DEFAULT_CODEC,
                   overhead: int = 0) -> int:
        """Payload bytes per chunk under this strategy (for planning)."""
        raise NotImplementedError

    def describe(self) -> Dict[str, object]:
        return {"strategy": self.name}


class FixedStrategy(FragmentStrategy):
    """Equal-size chunks, sized to fill one DNS name per frame.

    This reproduces MessageChunker's sizing: the per-name payload capacity
    of the zone/codec pair minus the frame header and any crypto overhead.
    """

    name = "fixed"

    def __init__(self, zone: str, codec: str = DEFAULT_CODEC, overhead: int = 0):
        from .framing import chunk_payload_size

        self.zone = clean_zone(zone)
        self.codec = get_codec(codec)
        self.overhead = max(0, overhead)
        self._size = chunk_payload_size(self.zone, self.codec, self.overhead)

    def chunk_size(self, zone: str, codec: str = DEFAULT_CODEC,
                   overhead: int = 0) -> int:
        return self._size

    def fragment(self, payload: bytes) -> List[Fragment]:
        payload = bytes(payload)
        if not payload:
            return [Fragment(b"", PRIO_NORMAL, KIND_DATA, 0)]
        return [
            Fragment(payload[i:i + self._size], PRIO_NORMAL, KIND_DATA, k)
            for k, i in enumerate(range(0, len(payload), self._size))
        ]

    def describe(self) -> Dict[str, object]:
        return {"strategy": self.name, "chunk_size": self._size,
                "zone": self.zone, "codec": self.codec.name}


class LabelBudgetStrategy(FragmentStrategy):
    """Chunks sized to stay under a fraction of the DNS name budget.

    `budget` (0 < budget <= 1) is the share of the 253-octet textual name
    limit each frame may occupy, zone included. The strategy computes how
    many encoded characters that leaves, converts to payload bytes via the
    codec's bit rate, and subtracts the frame header. The result is always
    at least 1 byte and never larger than FixedStrategy's size.

    A budget of 0.75, for example, leaves ~63 characters of headroom per
    query for resolver-added prefixes, EDNS padding, or camouflage labels.
    """

    name = "label-budget"

    def __init__(self, zone: str, codec: str = DEFAULT_CODEC,
                 overhead: int = 0, budget: float = 0.8):
        if not 0.0 < budget <= 1.0:
            raise FragmentationError("budget must be in (0, 1]")
        self.zone = clean_zone(zone)
        self.codec = get_codec(codec)
        self.overhead = max(0, overhead)
        self.budget = float(budget)
        self._size = self._compute_size()

    def _compute_size(self) -> int:
        zone_len = len(self.zone)
        name_budget = int(MAX_NAME * self.budget)
        # Iterate on the label count exactly like codec.capacity_for_name.
        labels = 1
        for _ in range(32):
            char_budget = name_budget - zone_len - labels
            if char_budget <= 0:
                raise FragmentationError(
                    f"budget {self.budget} too small for zone {self.zone!r}"
                )
            nbytes = self.codec.decoded_length(char_budget)
            text_len = self.codec.encoded_length(nbytes)
            needed = -(-text_len // MAX_LABEL)
            if needed <= labels:
                size = nbytes - FRAME_HEADER - self.overhead
                if size < 1:
                    raise FragmentationError(
                        f"budget {self.budget} leaves no room for a frame header"
                    )
                return size
            labels = needed
        raise FragmentationError("label-budget iteration did not converge")

    def chunk_size(self, zone: str, codec: str = DEFAULT_CODEC,
                   overhead: int = 0) -> int:
        return self._size

    def fragment(self, payload: bytes) -> List[Fragment]:
        payload = bytes(payload)
        if not payload:
            return [Fragment(b"", PRIO_NORMAL, KIND_DATA, 0)]
        return [
            Fragment(payload[i:i + self._size], PRIO_NORMAL, KIND_DATA, k)
            for k, i in enumerate(range(0, len(payload), self._size))
        ]

    def describe(self) -> Dict[str, object]:
        return {"strategy": self.name, "chunk_size": self._size,
                "budget": self.budget, "zone": self.zone,
                "codec": self.codec.name}


class PriorityStrategy(FragmentStrategy):
    """Wraps another strategy and assigns priority by payload class.

    The strategy is constructed with up to four payloads at once via
    fragment_many(): control bytes (ACKs/handshakes), high-priority data,
    normal data, and bulk data. Each is chunked with the wrapped strategy,
    tagged with its priority, and the combined list is returned sorted so
    control frames come first, then high, normal, bulk. Within one class
    the original chunk order is preserved (stable sort).
    """

    name = "priority"

    def __init__(self, inner: FragmentStrategy):
        self.inner = inner

    def chunk_size(self, zone: str, codec: str = DEFAULT_CODEC,
                   overhead: int = 0) -> int:
        return self.inner.chunk_size(zone, codec, overhead)

    def fragment(self, payload: bytes) -> List[Fragment]:
        """Single-payload path: everything is normal-priority data."""
        return self.inner.fragment(payload)

    def fragment_many(self, control: bytes = b"", high: bytes = b"",
                      normal: bytes = b"", bulk: bytes = b"") -> List[Fragment]:
        """Chunk up to four payload classes and merge them by priority."""
        merged: List[Fragment] = []
        for payload, prio, kind in (
            (control, PRIO_CONTROL, KIND_CONTROL),
            (high, PRIO_HIGH, KIND_DATA),
            (normal, PRIO_NORMAL, KIND_DATA),
            (bulk, PRIO_BULK, KIND_DATA),
        ):
            if not payload:
                continue
            for frag in self.inner.fragment(payload):
                merged.append(Fragment(frag.payload, prio, kind, frag.index))
        merged.sort(key=lambda f: f.priority)
        return merged

    def describe(self) -> Dict[str, object]:
        inner = self.inner.describe()
        inner["strategy"] = self.name
        return inner


# ---------------------------------------------------------------------------
# Strategy registry
# ---------------------------------------------------------------------------

StrategyFactory = Callable[..., FragmentStrategy]

STRATEGIES: Dict[str, StrategyFactory] = {}


def register_strategy(name: str, factory: StrategyFactory) -> None:
    """Register a strategy factory under a name (case-insensitive)."""
    key = name.strip().lower()
    if not key:
        raise FragmentationError("strategy name must not be empty")
    STRATEGIES[key] = factory


def strategy_names() -> List[str]:
    """Sorted list of registered strategy names."""
    return sorted(STRATEGIES)


def get_strategy(name: str, *args: object, **kwargs: object) -> FragmentStrategy:
    """Instantiate a registered strategy by name.

    Built-ins: "fixed" and "label-budget" take (zone, codec=..., overhead=...)
    plus budget= for label-budget; "priority" takes an inner strategy
    instance via inner=.
    """
    key = name.strip().lower()
    if key not in STRATEGIES:
        known = ", ".join(strategy_names())
        raise FragmentationError(
            f"unknown strategy {name!r}; choose from: {known}"
        )
    return STRATEGIES[key](*args, **kwargs)


register_strategy("fixed", FixedStrategy)
register_strategy("label-budget", LabelBudgetStrategy)
register_strategy("priority", PriorityStrategy)


# ---------------------------------------------------------------------------
# Fragmenter: fragments -> wire frames
# ---------------------------------------------------------------------------

def frame_for_fragment(fragment: Fragment, msg_id: int, total: int,
                       fin: bool, solo: bool) -> bytes:
    """Serialize one fragment into a frame (header + payload)."""
    seq = fragment.index
    if total == 1:
        return build_frame(msg_id, 0, 1, fragment.payload, solo=True)
    return build_frame(msg_id, seq, total, fragment.payload, fin=fin)


class Fragmenter:
    """Applies a strategy to payloads and emits wire-ready frames.

    Each source payload gets its own message id and its own seq space;
    fragments of different payloads are interleaved by priority but never
    mixed inside one message. frames_for() returns (msg_id, frame_bytes)
    pairs in send order.
    """

    def __init__(self, strategy: FragmentStrategy,
                 rng: Optional[object] = None):
        self.strategy = strategy
        self.rng = rng

    def frames_for(self, payload: bytes) -> List[Tuple[int, bytes]]:
        """Fragment one payload and emit its frames in send order."""
        frags = self.strategy.fragment(payload)
        msg_id = new_message_id(self.rng)
        total = len(frags)
        out: List[Tuple[int, bytes]] = []
        for i, frag in enumerate(frags):
            fin = i == total - 1
            solo = total == 1
            frame = frame_for_fragment(frag, msg_id, total, fin=fin, solo=solo)
            out.append((msg_id, frame))
        return out

    def frames_prioritized(self, control: bytes = b"", high: bytes = b"",
                           normal: bytes = b"",
                           bulk: bytes = b"") -> List[Tuple[int, bytes]]:
        """Fragment up to four priority classes and emit merged frames.

        Requires a PriorityStrategy. Each non-empty class becomes one
        message; frames are emitted in the merged priority order, so a
        control frame always precedes bulk data even when the bulk payload
        was submitted first.
        """
        if not isinstance(self.strategy, PriorityStrategy):
            raise FragmentationError(
                "frames_prioritized() needs a PriorityStrategy"
            )
        merged = self.strategy.fragment_many(control=control, high=high,
                                             normal=normal, bulk=bulk)
        if not merged:
            return []
        # Group by (priority, kind) preserving merged order: each group is
        # one message with contiguous seq numbers.
        groups: List[List[Fragment]] = []
        for frag in merged:
            if groups and groups[-1][0].priority == frag.priority:
                groups[-1].append(frag)
            else:
                groups.append([frag])
        out: List[Tuple[int, bytes]] = []
        for group in groups:
            msg_id = new_message_id(self.rng)
            total = len(group)
            for i, frag in enumerate(group):
                reindexed = Fragment(frag.payload, frag.priority, frag.kind, i)
                fin = i == total - 1
                solo = total == 1
                out.append((msg_id, frame_for_fragment(
                    reindexed, msg_id, total, fin=fin, solo=solo)))
        return out

    def plan(self, payload_len: int) -> Dict[str, object]:
        """Predict frame count and per-frame sizes for a payload length.

        Uses a probe fragment (cheap: pure slicing, no encoding), so the
        answer is exact for the strategy's current configuration.
        """
        if payload_len < 0:
            raise FragmentationError("payload_len must not be negative")
        probe = (self.strategy.fragment(bytes(payload_len)) if payload_len
                 else [Fragment(b"", PRIO_NORMAL, KIND_DATA, 0)])
        return {
            "strategy": self.strategy.name,
            "payload_len": payload_len,
            "frames": len(probe),
            "chunk_sizes": [len(f.payload) for f in probe],
        }
