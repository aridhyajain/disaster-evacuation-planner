"""Tests for env/hazard.py: HazardType, HazardParams and the HazardModel spread rules."""

from __future__ import annotations

import dataclasses
from collections import deque
from typing import Any

import numpy as np
import pytest

from env.graph import (
    EdgeKey,
    InvalidValueError,
    NodeType,
    RoadGraph,
    UnknownEdgeError,
    edge_key,
    map_to_dict,
)
from env.hazard import HazardModel, HazardParams, HazardType
from env.map_generator import generate_grid_map


def params(**overrides: Any) -> HazardParams:
    """HazardParams with deterministic defaults (always spreads, slow growth)."""
    values: dict[str, Any] = dict(
        spread_prob=1.0, ignition_level=0.2, growth_rate=0.1, block_threshold=0.7
    )
    values.update(overrides)
    return HazardParams(**values)


def path_graph(roads: int = 5) -> RoadGraph:
    """A straight line n0 - n1 - ... - n{roads}; the last node is the shelter."""
    g = RoadGraph("path")
    for i in range(roads + 1):
        if i == roads:
            g.add_node(f"n{i}", float(i), 0.0, NodeType.SHELTER, 10)
        else:
            g.add_node(f"n{i}", float(i), 0.0)
    for i in range(roads):
        g.add_edge(f"n{i}", f"n{i + 1}", capacity=2)
    return g


def path_edge(i: int) -> EdgeKey:
    """Key of the i-th road of ``path_graph``."""
    return edge_key(f"n{i}", f"n{i + 1}")


def grid(seed: int = 0) -> RoadGraph:
    """A 6x6 grid (60 roads)."""
    return generate_grid_map(6, 6, 2, seed)


def reordered(graph: RoadGraph) -> RoadGraph:
    """The same map with nodes and roads inserted in reverse order and u/v swapped."""
    clone = RoadGraph(graph.name)
    for node in reversed(graph.nodes()):
        x, y = graph.position(node)
        node_type = graph.node_type(node)
        capacity = graph.shelter_capacity(node) if node_type is NodeType.SHELTER else None
        clone.add_node(node, x, y, node_type, capacity)
    for u, v in reversed(graph.edges()):
        clone.add_edge(v, u, graph.capacity(u, v), graph.length(u, v), graph.hazard(u, v))
    return clone


def levels(graph: RoadGraph) -> dict[EdgeKey, float]:
    """Hazard level of every road, keyed by edge_key."""
    return {key: graph.hazard(*key) for key in graph.edges()}


def hazardous(graph: RoadGraph) -> set[EdgeKey]:
    """Keys of the roads with hazard > 0."""
    return {key for key, level in levels(graph).items() if level > 0.0}


def adjacent_edges(graph: RoadGraph, key: EdgeKey) -> set[EdgeKey]:
    """Roads sharing a node with ``key`` (excluding ``key`` itself)."""
    found = {edge_key(node, other) for node in key for other in graph.neighbors(node)}
    return found - {key}


def edge_rings(graph: RoadGraph, sources: list[EdgeKey]) -> dict[EdgeKey, int]:
    """Number of road-to-road hops from the nearest source road, for every road."""
    distance = {key: 0 for key in sources}
    queue = deque(sources)
    while queue:
        key = queue.popleft()
        for other in adjacent_edges(graph, key):
            if other not in distance:
                distance[other] = distance[key] + 1
                queue.append(other)
    return distance


def history(graph: RoadGraph, model: HazardModel, seed: int, steps: int) -> list[dict[EdgeKey, float]]:
    """Ignite one random road, run ``steps`` steps and return the levels after each step."""
    rng = np.random.default_rng(seed)
    model.ignite_random(graph, 1, rng)
    result = [levels(graph)]
    for _ in range(steps):
        model.step(graph, rng)
        result.append(levels(graph))
    return result


# ---------------------------------------------------------------------- HazardParams


def test_hazard_type_members() -> None:
    assert {t.name for t in HazardType} == {"FIRE", "FLOOD", "EARTHQUAKE"}


@pytest.mark.parametrize(
    "overrides",
    [
        dict(spread_prob=0.0),
        dict(spread_prob=1.0),
        dict(ignition_level=1.0),
        dict(ignition_level=1e-6),
        dict(growth_rate=0.0),
        dict(growth_rate=1.0),
        dict(block_threshold=1.0),
        dict(spread_prob=0, ignition_level=1, growth_rate=1, block_threshold=1),  # ints are fine
    ],
)
def test_params_accept_the_ends_of_each_range(overrides: dict[str, Any]) -> None:
    built = params(**overrides)
    for name, value in overrides.items():
        assert getattr(built, name) == value


@pytest.mark.parametrize(
    "overrides",
    [
        dict(spread_prob=-0.1),
        dict(spread_prob=1.1),
        dict(spread_prob=float("nan")),
        dict(spread_prob="0.5"),
        dict(spread_prob=True),
        dict(ignition_level=0.0),
        dict(ignition_level=-0.2),
        dict(ignition_level=1.5),
        dict(growth_rate=-0.01),
        dict(growth_rate=2),
        dict(growth_rate=float("inf")),
        dict(growth_rate=None),
        dict(block_threshold=0.0),
        dict(block_threshold=1.01),
    ],
)
def test_params_reject_out_of_range_values(overrides: dict[str, Any]) -> None:
    (name,) = overrides
    with pytest.raises(InvalidValueError, match=name):
        params(**overrides)


def test_params_are_frozen() -> None:
    p = params()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.spread_prob = 0.5  # type: ignore[misc]


@pytest.mark.parametrize("hazard_type", list(HazardType))
def test_presets_are_within_valid_ranges(hazard_type: HazardType) -> None:
    p = HazardParams.for_type(hazard_type)
    assert 0.0 <= p.spread_prob <= 1.0
    assert 0.0 < p.ignition_level <= 1.0
    assert 0.0 <= p.growth_rate <= 1.0
    assert 0.0 < p.block_threshold <= 1.0
    assert HazardParams.for_type(hazard_type) == p  # same preset every call


def test_presets_match_the_intended_character() -> None:
    fire = HazardParams.for_type(HazardType.FIRE)
    flood = HazardParams.for_type(HazardType.FLOOD)
    quake = HazardParams.for_type(HazardType.EARTHQUAKE)
    # Fire and flood start below the block threshold and reach it by growing.
    for p in (fire, flood):
        assert 0.0 < p.spread_prob < 1.0
        assert p.ignition_level < p.block_threshold
        assert p.growth_rate > 0.0
    assert flood.spread_prob < fire.spread_prob
    assert flood.ignition_level < fire.ignition_level
    assert flood.growth_rate < fire.growth_rate
    # An earthquake blocks a road instantly and never spreads.
    assert quake.spread_prob == 0.0
    assert quake.ignition_level == 1.0


@pytest.mark.parametrize("bad", ["fire", None, 1])
def test_for_type_rejects_non_hazard_types(bad: Any) -> None:
    with pytest.raises(InvalidValueError, match="hazard_type"):
        HazardParams.for_type(bad)


def test_model_requires_hazard_params() -> None:
    with pytest.raises(InvalidValueError, match="params"):
        HazardModel({"spread_prob": 0.1})  # type: ignore[arg-type]
    p = params()
    assert HazardModel(p).params is p


# ---------------------------------------------------------------------- growth


def test_growth_rises_by_growth_rate_and_is_clipped_at_one() -> None:
    g = path_graph()
    model = HazardModel(params(spread_prob=0.0, ignition_level=0.3, growth_rate=0.4))
    rng = np.random.default_rng(0)
    model.ignite(g, [("n0", "n1")])
    seen = []
    for _ in range(4):
        model.step(g, rng)
        seen.append(g.hazard("n0", "n1"))
    assert seen == pytest.approx([0.7, 1.0, 1.0, 1.0])
    assert seen[1] == 1.0 and seen[3] == 1.0  # exactly 1.0, never above


def test_growth_rate_zero_keeps_levels_constant() -> None:
    g = path_graph()
    model = HazardModel(params(spread_prob=0.0, growth_rate=0.0))
    model.ignite(g, [("n0", "n1")], level=0.123456789123)
    for _ in range(5):
        model.step(g, np.random.default_rng(0))
    assert g.hazard("n0", "n1") == 0.123456789123


def test_edges_hazardous_in_the_map_file_grow_and_spread() -> None:
    g = RoadGraph("preset")
    g.add_node("a", 0.0, 0.0)
    g.add_node("b", 1.0, 0.0)
    g.add_node("s", 2.0, 0.0, NodeType.SHELTER, 5)
    g.add_edge("a", "b", capacity=1, hazard=0.25)
    g.add_edge("b", "s", capacity=1)
    model = HazardModel(params(growth_rate=0.5, ignition_level=0.2))
    assert model.step(g, np.random.default_rng(0)) == [("b", "s")]
    assert g.hazard("a", "b") == pytest.approx(0.75)
    assert g.hazard("b", "s") == 0.2


def test_growth_does_not_accumulate_float_error() -> None:
    # 0.7 + 0.1 == 0.7999999999999999 in floating point, which is below 0.8.
    assert 0.7 + 0.1 < 0.8
    g = path_graph()
    model = HazardModel(
        params(spread_prob=0.0, ignition_level=0.7, growth_rate=0.1, block_threshold=0.8)
    )
    model.ignite(g, [("n0", "n1")])
    assert not model.is_blocked(g, "n0", "n1")
    model.step(g, np.random.default_rng(0))
    assert g.hazard("n0", "n1") == 0.8
    assert model.is_blocked(g, "n0", "n1")


def test_hazard_never_decreases_without_clear() -> None:
    g = grid()
    model = HazardModel(HazardParams.for_type(HazardType.FIRE))
    rng = np.random.default_rng(3)
    model.ignite_random(g, 2, rng)
    previous = levels(g)
    for _ in range(40):
        model.step(g, rng)
        current = levels(g)
        assert all(current[key] >= previous[key] for key in current)
        assert all(0.0 <= level <= 1.0 for level in current.values())
        previous = current
    assert len(hazardous(g)) > 2  # the fire did spread


# ---------------------------------------------------------------------- spread


def test_spread_prob_zero_never_spreads() -> None:
    g = grid()
    model = HazardModel(params(spread_prob=0.0))
    rng = np.random.default_rng(1)
    start = model.ignite_random(g, 3, rng)
    for _ in range(20):
        assert model.step(g, rng) == []
    assert hazardous(g) == set(start)


def test_spread_prob_one_advances_exactly_one_ring_per_step_on_a_path() -> None:
    g = path_graph(6)
    model = HazardModel(params(spread_prob=1.0, growth_rate=0.0))
    rng = np.random.default_rng(0)
    model.ignite(g, [("n0", "n1")])
    for step in range(1, 6):
        assert model.step(g, rng) == [path_edge(step)]
        assert hazardous(g) == {path_edge(i) for i in range(step + 1)}


def test_spread_prob_one_advances_exactly_one_ring_per_step_on_a_grid() -> None:
    g = grid()
    model = HazardModel(params(spread_prob=1.0))
    rng = np.random.default_rng(0)
    sources = model.ignite_random(g, 2, rng)
    rings = edge_rings(g, sources)
    assert max(rings.values()) >= 4
    for step in range(1, max(rings.values()) + 1):
        ignited = model.step(g, rng)
        assert set(ignited) == {key for key, ring in rings.items() if ring == step}
        assert hazardous(g) == {key for key, ring in rings.items() if ring <= step}
    assert model.step(g, rng) == []  # everything is hazardous now


def test_spread_only_reaches_edges_sharing_a_node_with_a_hazardous_edge() -> None:
    g = grid()
    model = HazardModel(params(spread_prob=0.3))
    rng = np.random.default_rng(7)
    model.ignite_random(g, 1, rng)
    total = 0
    for _ in range(30):
        before = hazardous(g)
        ignited = model.step(g, rng)
        total += len(ignited)
        for key in ignited:
            assert key not in before
            assert adjacent_edges(g, key) & before, f"{key} ignited with no hazardous neighbour"
        assert hazardous(g) == before | set(ignited)
    assert total > 0


def test_step_returns_sorted_canonical_keys() -> None:
    g = grid()
    model = HazardModel(params(spread_prob=0.5))
    rng = np.random.default_rng(2)
    model.ignite_random(g, 3, rng)
    seen = 0
    for _ in range(6):
        ignited = model.step(g, rng)
        assert ignited == sorted(ignited)
        assert all(key == edge_key(*key) for key in ignited)
        seen += len(ignited)
    assert seen > 3


def test_newly_ignited_edges_do_not_grow_in_the_same_step() -> None:
    g = path_graph()
    model = HazardModel(params(spread_prob=1.0, ignition_level=0.2, growth_rate=0.3))
    rng = np.random.default_rng(0)
    model.ignite(g, [("n0", "n1")])
    model.step(g, rng)
    assert g.hazard("n1", "n2") == 0.2  # ignited this step: exactly ignition_level
    assert g.hazard("n0", "n1") == pytest.approx(0.5)  # the old one grew
    model.step(g, rng)
    assert g.hazard("n1", "n2") == pytest.approx(0.5)  # grows from the next step on
    assert g.hazard("n2", "n3") == 0.2


def test_ignition_probability_uses_the_number_of_hazardous_neighbours() -> None:
    def star() -> RoadGraph:
        g = RoadGraph("star")
        for node, (x, y) in {
            "h": (0, 0), "a": (1, 0), "b": (0, 1), "c": (-1, 0), "d": (0, -1), "x": (2, 0),
            "t": (0, -2),
        }.items():
            g.add_node(node, x, y)
        g.add_node("s", 1, 1, NodeType.SHELTER, 5)
        for u, v in [("h", "a"), ("h", "b"), ("h", "c"), ("h", "d"), ("h", "s"), ("a", "x"),
                     ("d", "t")]:
            g.add_edge(u, v, capacity=1)
        return g

    model = HazardModel(params(spread_prob=0.5))
    # Hazardous: a-h and b-h. Candidates in sorted order with their neighbour count k:
    candidates = [(("a", "x"), 1), (("c", "h"), 2), (("d", "h"), 2), (("h", "s"), 2)]
    outcomes = set()
    for seed in range(60):
        g = star()
        model.ignite(g, [("h", "a"), ("h", "b")])
        rng = np.random.default_rng(seed)
        reference = np.random.default_rng(seed)
        draws = reference.random(len(candidates))
        expected = [key for (key, k), draw in zip(candidates, draws) if draw < 1 - 0.5**k]
        assert model.step(g, rng) == expected
        assert g.hazard("d", "t") == 0.0  # no hazardous neighbour at the start of the step
        # Exactly one vectorised draw of len(candidates) numbers was consumed.
        assert rng.bit_generator.state == reference.bit_generator.state
        outcomes.add(tuple(expected))
    assert len(outcomes) > 4  # the draws really decide the outcome


def test_update_is_synchronous_and_independent_of_edge_order() -> None:
    model = HazardModel(params(spread_prob=0.35))
    original = grid(4)
    shuffled = reordered(original)
    assert original.edges() != shuffled.edges()
    assert sorted(original.edges()) == sorted(shuffled.edges())
    assert history(original, model, seed=11, steps=25) == history(shuffled, model, seed=11, steps=25)


def test_one_step_never_chains_through_edges_ignited_in_that_step() -> None:
    # Roads were added in path order, so an in-place sweep would burn the whole path at once.
    for g in (path_graph(6), reordered(path_graph(6))):
        model = HazardModel(params(spread_prob=1.0))
        model.ignite(g, [("n0", "n1")])
        assert model.step(g, np.random.default_rng(0)) == [path_edge(1)]
        assert hazardous(g) == {path_edge(0), path_edge(1)}


# ---------------------------------------------------------------------- reproducibility


def test_same_seed_gives_identical_hazard_history() -> None:
    model = HazardModel(HazardParams.for_type(HazardType.FIRE))
    first = history(grid(), model, seed=5, steps=30)
    second = history(grid(), model, seed=5, steps=30)
    assert first == second
    assert len({tuple(sorted(step.items())) for step in first}) > 10  # it is not static


def test_different_seeds_give_different_hazard_histories() -> None:
    model = HazardModel(HazardParams.for_type(HazardType.FIRE))
    assert history(grid(), model, seed=5, steps=30) != history(grid(), model, seed=6, steps=30)


def test_model_holds_no_per_graph_state() -> None:
    model = HazardModel(params(spread_prob=0.4))
    p = model.params
    alone = history(grid(), model, seed=9, steps=15)
    # Interleave two graphs through the same model: neither run disturbs the other.
    g1, g2 = grid(), grid()
    rng1, rng2 = np.random.default_rng(9), np.random.default_rng(9)
    model.ignite_random(g1, 1, rng1)
    model.ignite_random(g2, 1, rng2)
    for _ in range(15):
        model.step(g1, rng1)
        model.step(g2, rng2)
    assert levels(g1) == levels(g2) == alone[-1]
    assert model.params is p and vars(model) == {"_params": p}


@pytest.mark.parametrize("bad_rng", [None, 42, np.random.RandomState(0)])
def test_step_and_ignite_random_require_a_generator(bad_rng: Any) -> None:
    g = path_graph()
    model = HazardModel(params())
    with pytest.raises(InvalidValueError, match="numpy.random.Generator"):
        model.step(g, bad_rng)
    with pytest.raises(InvalidValueError, match="numpy.random.Generator"):
        model.ignite_random(g, 1, bad_rng)


# ---------------------------------------------------------------------- ignite / clear


def test_ignite_uses_ignition_level_by_default_and_never_lowers() -> None:
    g = path_graph()
    model = HazardModel(params(ignition_level=0.3))
    model.ignite(g, [("n0", "n1"), ("n2", "n1")])  # either node order
    assert g.hazard("n0", "n1") == 0.3 and g.hazard("n1", "n2") == 0.3
    model.ignite(g, [("n0", "n1")], level=0.9)
    assert g.hazard("n0", "n1") == 0.9
    model.ignite(g, [("n0", "n1")])  # max(current, level): stays at 0.9
    model.ignite(g, [("n0", "n1")], level=0.5)
    assert g.hazard("n0", "n1") == 0.9
    model.ignite(g, [])  # nothing to do
    assert hazardous(g) == {path_edge(0), path_edge(1)}


@pytest.mark.parametrize("level", [0.0, -0.1, 1.5, float("nan"), "high"])
def test_ignite_rejects_invalid_levels(level: Any) -> None:
    g = path_graph()
    with pytest.raises(InvalidValueError, match="level"):
        HazardModel(params()).ignite(g, [("n0", "n1")], level=level)
    assert hazardous(g) == set()


def test_ignite_with_an_unknown_edge_changes_nothing() -> None:
    g = path_graph()
    with pytest.raises(UnknownEdgeError):
        HazardModel(params()).ignite(g, [("n0", "n1"), ("n0", "n3")])
    assert hazardous(g) == set()


def test_ignite_random_picks_distinct_hazard_free_edges() -> None:
    g = grid()
    model = HazardModel(params(ignition_level=0.4))
    already = [("r0c0", "r0c1"), ("r0c0", "r1c0")]
    model.ignite(g, already, level=0.9)
    chosen = model.ignite_random(g, 10, np.random.default_rng(1))
    assert len(chosen) == len(set(chosen)) == 10
    assert chosen == sorted(chosen)
    assert not set(chosen) & {edge_key(*e) for e in already}
    assert all(g.hazard(*key) == 0.4 for key in chosen)
    assert g.hazard("r0c0", "r0c1") == 0.9  # untouched
    assert len(hazardous(g)) == 12


def test_ignite_random_is_reproducible_and_seed_dependent() -> None:
    model = HazardModel(params())
    picks = [model.ignite_random(grid(), 4, np.random.default_rng(seed)) for seed in (1, 1, 2)]
    assert picks[0] == picks[1]
    assert picks[0] != picks[2]


def test_ignite_random_validation() -> None:
    g = path_graph(5)
    model = HazardModel(params())
    rng = np.random.default_rng(0)
    with pytest.raises(InvalidValueError, match="only 5 hazard-free"):
        model.ignite_random(g, 6, rng)
    for bad in (-1, 1.5, True, "2"):
        with pytest.raises(InvalidValueError, match="n must be"):
            model.ignite_random(g, bad, rng)  # type: ignore[arg-type]
    assert hazardous(g) == set()

    assert model.ignite_random(g, 0, rng) == []
    assert len(model.ignite_random(g, 3, rng)) == 3
    with pytest.raises(InvalidValueError, match="only 2 hazard-free"):
        model.ignite_random(g, 3, rng)  # hazardous roads are not available
    assert len(model.ignite_random(g, 2, rng)) == 2  # exactly the remaining ones
    assert len(hazardous(g)) == 5


def test_clear_resets_hazard_and_the_edge_can_reignite() -> None:
    g = path_graph()
    model = HazardModel(params(spread_prob=1.0, ignition_level=0.2))
    rng = np.random.default_rng(0)
    model.ignite(g, [("n0", "n1"), ("n1", "n2")], level=1.0)
    model.clear(g, "n2", "n1")
    assert g.hazard("n1", "n2") == 0.0
    assert not model.is_blocked(g, "n1", "n2")
    assert model.step(g, rng) == [path_edge(1)]  # re-ignited by n0-n1
    assert g.hazard("n1", "n2") == 0.2
    with pytest.raises(UnknownEdgeError):
        model.clear(g, "n0", "n4")


# ---------------------------------------------------------------------- blocking


def test_block_threshold() -> None:
    g = path_graph()
    model = HazardModel(params(block_threshold=0.6))
    for (u, v), level in {
        ("n0", "n1"): 0.59, ("n1", "n2"): 0.6, ("n3", "n2"): 0.61, ("n3", "n4"): 1.0,
    }.items():
        g.set_hazard(u, v, level)
    assert not model.is_blocked(g, "n0", "n1")
    assert model.is_blocked(g, "n1", "n2")  # exactly at the threshold counts as blocked
    assert model.is_blocked(g, "n2", "n3") and model.is_blocked(g, "n3", "n2")
    assert model.is_blocked(g, "n3", "n4")
    assert not model.is_blocked(g, "n4", "n5")  # hazard 0
    assert model.blocked_edges(g) == [("n1", "n2"), ("n2", "n3"), ("n3", "n4")]
    assert HazardModel(params(block_threshold=1.0)).blocked_edges(g) == [("n3", "n4")]
    with pytest.raises(UnknownEdgeError):
        model.is_blocked(g, "n0", "n2")


def test_edge_becomes_blocked_once_growth_reaches_the_threshold() -> None:
    g = path_graph()
    model = HazardModel(params(spread_prob=0.0, ignition_level=0.3, growth_rate=0.1))
    rng = np.random.default_rng(0)
    model.ignite(g, [("n0", "n1")])
    blocked_after = []
    for _ in range(6):
        model.step(g, rng)
        blocked_after.append(model.is_blocked(g, "n0", "n1"))
    # 0.3 -> 0.4 -> 0.5 -> 0.6 -> 0.7 (blocked from the 4th step on)
    assert blocked_after == [False, False, False, True, True, True]


def test_earthquake_blocks_instantly_and_does_not_spread() -> None:
    g = grid()
    model = HazardModel(HazardParams.for_type(HazardType.EARTHQUAKE))
    rng = np.random.default_rng(4)
    hit = model.ignite_random(g, 8, rng)
    assert model.blocked_edges(g) == hit
    before = map_to_dict(g)
    for _ in range(10):
        assert model.step(g, rng) == []
    assert map_to_dict(g) == before
