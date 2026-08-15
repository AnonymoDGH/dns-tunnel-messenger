"""Tests for the fragmentation module: strategies, registry, Fragmenter."""

from __future__ import annotations

import random

import pytest

from dns_tunnel_messenger.codec import capacity_for_name, encode_to_name, get_codec
from dns_tunnel_messenger.framing import FRAME_HEADER, parse_frame
from dns_tunnel_messenger.fragmentation import (
    Fragment, FragmentationError, Fragmenter, FixedStrategy,
    KIND_CONTROL, KIND_DATA, LabelBudgetStrategy, PRIO_BULK, PRIO_CONTROL,
    PRIO_HIGH, PRIO_NORMAL, PriorityStrategy, STRATEGIES, get_strategy,
    register_strategy, strategy_names,
)

ZONE = "t.example.com"


# ---------------------------------------------------------------------------
# FixedStrategy
# ---------------------------------------------------------------------------

class TestFixedStrategy:
    def test_chunk_size_matches_capacity(self):
        s = FixedStrategy(ZONE, "base32")
        expected = capacity_for_name(ZONE, "base32") - FRAME_HEADER
        assert s.chunk_size(ZONE) == expected

    def test_fragment_slices_evenly(self):
        s = FixedStrategy(ZONE, "base32")
        size = s.chunk_size(ZONE)
        payload = bytes(range(256)) * 3  # 768 bytes
        frags = s.fragment(payload)
        assert len(frags) == -(-len(payload) // size)
        assert b"".join(f.payload for f in frags) == payload
        assert [f.index for f in frags] == list(range(len(frags)))
        assert all(f.priority == PRIO_NORMAL for f in frags)
        assert all(f.kind == KIND_DATA for f in frags)

    def test_empty_payload_single_fragment(self):
        frags = FixedStrategy(ZONE).fragment(b"")
        assert len(frags) == 1
        assert frags[0].payload == b""

    def test_overhead_shrinks_chunks(self):
        plain = FixedStrategy(ZONE).chunk_size(ZONE)
        padded = FixedStrategy(ZONE, overhead=24).chunk_size(ZONE)
        assert padded == plain - 24

    def test_describe(self):
        d = FixedStrategy(ZONE, "hex").describe()
        assert d["strategy"] == "fixed"
        assert d["codec"] == "hex"
        assert d["chunk_size"] >= 1


# ---------------------------------------------------------------------------
# LabelBudgetStrategy
# ---------------------------------------------------------------------------

class TestLabelBudgetStrategy:
    def test_names_stay_within_budget(self):
        from dns_tunnel_messenger.framing import build_frame
        s = LabelBudgetStrategy(ZONE, "base32", budget=0.75)
        payload = bytes(range(256)) * 4
        frags = s.fragment(payload)
        for i, frag in enumerate(frags):
            frame = build_frame(1, i, len(frags), frag.payload,
                                fin=(i == len(frags) - 1))
            name = encode_to_name(frame, ZONE, "base32")
            assert len(name) <= int(253 * 0.75)

    def test_budget_one_matches_fixed(self):
        lb = LabelBudgetStrategy(ZONE, "base32", budget=1.0)
        fx = FixedStrategy(ZONE, "base32")
        # budget 1.0 may equal or slightly trail fixed due to int truncation
        assert 0 < lb.chunk_size(ZONE) <= fx.chunk_size(ZONE)
        assert lb.chunk_size(ZONE) >= fx.chunk_size(ZONE) - 2

    def test_smaller_budget_smaller_chunks(self):
        big = LabelBudgetStrategy(ZONE, budget=0.9).chunk_size(ZONE)
        small = LabelBudgetStrategy(ZONE, budget=0.5).chunk_size(ZONE)
        assert small < big

    def test_roundtrip_integrity(self):
        s = LabelBudgetStrategy(ZONE, "base64url", budget=0.6)
        payload = bytes(range(256)) * 5
        frags = s.fragment(payload)
        assert b"".join(f.payload for f in frags) == payload

    def test_invalid_budget(self):
        with pytest.raises(FragmentationError, match="budget"):
            LabelBudgetStrategy(ZONE, budget=0.0)
        with pytest.raises(FragmentationError, match="budget"):
            LabelBudgetStrategy(ZONE, budget=1.5)

    def test_budget_too_small_for_zone(self):
        with pytest.raises(FragmentationError):
            LabelBudgetStrategy("a.very.long.zone.name.example.com",
                                budget=0.05)

    def test_describe(self):
        d = LabelBudgetStrategy(ZONE, budget=0.8).describe()
        assert d["strategy"] == "label-budget"
        assert d["budget"] == 0.8


# ---------------------------------------------------------------------------
# PriorityStrategy
# ---------------------------------------------------------------------------

class TestPriorityStrategy:
    def test_fragment_many_orders_by_priority(self):
        inner = FixedStrategy(ZONE)
        s = PriorityStrategy(inner)
        frags = s.fragment_many(control=b"ACK", bulk=b"B" * 500,
                                high=b"H" * 100, normal=b"N" * 100)
        prios = [f.priority for f in frags]
        assert prios == sorted(prios)
        assert frags[0].kind == KIND_CONTROL
        assert frags[0].priority == PRIO_CONTROL
        # bulk fragments come last
        bulk_frags = [f for f in frags if f.priority == PRIO_BULK]
        assert frags[-len(bulk_frags):] == bulk_frags
        assert b"".join(f.payload for f in bulk_frags) == b"B" * 500

    def test_within_class_order_preserved(self):
        inner = FixedStrategy(ZONE)
        s = PriorityStrategy(inner)
        bulk = bytes(range(256)) * 3
        frags = s.fragment_many(bulk=bulk)
        assert b"".join(f.payload for f in frags) == bulk

    def test_empty_classes_skipped(self):
        s = PriorityStrategy(FixedStrategy(ZONE))
        assert s.fragment_many() == []
        frags = s.fragment_many(control=b"x")
        assert len(frags) == 1 and frags[0].kind == KIND_CONTROL

    def test_single_payload_path_is_normal(self):
        s = PriorityStrategy(FixedStrategy(ZONE))
        frags = s.fragment(b"hello")
        assert len(frags) == 1
        assert frags[0].priority == PRIO_NORMAL

    def test_describe_wraps_inner(self):
        d = PriorityStrategy(LabelBudgetStrategy(ZONE, budget=0.7)).describe()
        assert d["strategy"] == "priority"
        assert d["budget"] == 0.7


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_builtin_names(self):
        assert set(strategy_names()) >= {"fixed", "label-budget", "priority"}

    def test_get_fixed(self):
        s = get_strategy("fixed", ZONE, codec="base32")
        assert isinstance(s, FixedStrategy)

    def test_get_label_budget(self):
        s = get_strategy("label-budget", ZONE, budget=0.5)
        assert isinstance(s, LabelBudgetStrategy)

    def test_get_priority(self):
        inner = FixedStrategy(ZONE)
        s = get_strategy("priority", inner)
        assert isinstance(s, PriorityStrategy)

    def test_unknown_strategy(self):
        with pytest.raises(FragmentationError, match="unknown strategy"):
            get_strategy("quantum", ZONE)

    def test_register_custom(self):
        class DoubleStrategy(FixedStrategy):
            name = "double"

        register_strategy("double", DoubleStrategy)
        try:
            s = get_strategy("DOUBLE", ZONE)  # case-insensitive
            assert isinstance(s, DoubleStrategy)
        finally:
            del STRATEGIES["double"]

    def test_register_empty_name(self):
        with pytest.raises(FragmentationError):
            register_strategy("  ", FixedStrategy)


# ---------------------------------------------------------------------------
# Fragmenter
# ---------------------------------------------------------------------------

class TestFragmenter:
    def test_frames_for_roundtrip(self):
        frag = Fragmenter(FixedStrategy(ZONE, "base32"))
        payload = bytes(range(256)) * 4
        pairs = frag.frames_for(payload)
        msg_ids = {mid for mid, _ in pairs}
        assert len(msg_ids) == 1
        frames = [parse_frame(frame) for _, frame in pairs]
        assert frames[0].msg_id == frames[-1].msg_id
        assert [f.seq for f in frames] == list(range(len(frames)))
        assert frames[-1].fin and not frames[0].fin
        assert b"".join(f.payload for f in frames) == payload

    def test_frames_for_solo(self):
        frag = Fragmenter(FixedStrategy(ZONE))
        pairs = frag.frames_for(b"tiny")
        assert len(pairs) == 1
        frame = parse_frame(pairs[0][1])
        assert frame.solo and frame.fin and frame.total == 1

    def test_frames_for_empty(self):
        frag = Fragmenter(FixedStrategy(ZONE))
        pairs = frag.frames_for(b"")
        assert len(pairs) == 1
        frame = parse_frame(pairs[0][1])
        assert frame.solo and frame.payload == b""

    def test_frames_prioritized_control_first(self):
        inner = FixedStrategy(ZONE)
        frag = Fragmenter(PriorityStrategy(inner), rng=random.Random(4))
        pairs = frag.frames_prioritized(control=b"CTRL", bulk=b"B" * 800)
        frames = [parse_frame(frame) for _, frame in pairs]
        # control message (1 frame) precedes bulk message
        ctrl = [f for f in frames if f.payload == b"CTRL"]
        assert len(ctrl) == 1
        assert frames[0] is ctrl[0] or frames[0].payload == b"CTRL"
        msg_ids = {mid for mid, _ in pairs}
        assert len(msg_ids) == 2  # separate messages

    def test_frames_prioritized_needs_priority_strategy(self):
        frag = Fragmenter(FixedStrategy(ZONE))
        with pytest.raises(FragmentationError, match="PriorityStrategy"):
            frag.frames_prioritized(control=b"x")

    def test_frames_prioritized_empty(self):
        frag = Fragmenter(PriorityStrategy(FixedStrategy(ZONE)))
        assert frag.frames_prioritized() == []

    def test_frames_prioritized_same_priority_one_message(self):
        inner = FixedStrategy(ZONE)
        frag = Fragmenter(PriorityStrategy(inner), rng=random.Random(2))
        pairs = frag.frames_prioritized(normal=b"A" * 600)
        msg_ids = {mid for mid, _ in pairs}
        assert len(msg_ids) == 1

    def test_plan(self):
        frag = Fragmenter(FixedStrategy(ZONE))
        p = frag.plan(1000)
        assert p["strategy"] == "fixed"
        assert p["payload_len"] == 1000
        assert p["frames"] >= 2
        assert sum(p["chunk_sizes"]) == 1000

    def test_plan_zero(self):
        p = Fragmenter(FixedStrategy(ZONE)).plan(0)
        assert p["frames"] == 1
        assert p["chunk_sizes"] == [0]

    def test_plan_negative(self):
        with pytest.raises(FragmentationError):
            Fragmenter(FixedStrategy(ZONE)).plan(-1)

    def test_rng_seeds_message_ids(self):
        a = Fragmenter(FixedStrategy(ZONE), rng=random.Random(99))
        b = Fragmenter(FixedStrategy(ZONE), rng=random.Random(99))
        assert a.frames_for(b"x")[0][0] == b.frames_for(b"x")[0][0]
