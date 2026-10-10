"""Tests for search/cost.py: CostParams, edge_cost, path_cost and path_length."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from env.environment import Environment
from env.graph import (
    InvalidValueError,
    NodeType,
    RoadGraph,
    UnknownEdgeError,
    UnknownNodeError,
    edge_key,
)
from env.hazard import HazardModel, HazardParams, HazardType
from env.map_generator import generate_grid_map
from search.cost import CostParams, edge_cost, path_cost, path_length
from search.world_view import TrueWorldView

FIRE = HazardParams.for_type(HazardType.FIRE)
DEFAULT = CostParams()  # alpha 1.0, beta 2.0


class StubView:
    """WorldView with fixed values, optionally overridden per road. Ignores the graph."""

    def __init__(
        self,
        risk: Any = 0.0,
        congestion: Any = 0.0,
        risks: dict[tuple[str, str], Any] | None = None,
        congestions: dict[tuple[str, str], Any] | None = None,
    ) -> None:
        """Default risk and congestion, with optional per-road overrides."""
        self._risk = risk
        self._congestion = congestion
        self._risks = {edge_key(*road): value for road, value in (risks or {}).items()}
        self._congestions = {edge_key(*road): value for road, value in (congestions or {}).items()}

    def risk(self, u: str, v: str) -> Any:
        """The override of the road if there is one, else the default risk."""
        return self._risks.get(edge_key(u, v), self._risk)

    def congestion(self, u: str, v: str) -> Any:
        """The override of the road if there is one, else the default congestion."""
        return self._congestions.get(edge_key(u, v), self._congestion)

    def is_blocked(self, u: str, v: str) -> bool:
        """No road is blocked."""
        return False


def small_graph() -> RoadGraph:
    """a - b - c - s in a line, with road lengths 1, 2 and 10 and capacities 2, 1 and 4."""
    g = RoadGraph("small")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 3.0, 0.0)
    g.add_node("s", 3.0, 10.0, NodeType.SHELTER, 10)
    g.add_edge("a", "b", capacity=2)
    g.add_edge("b", "c", capacity=1)
    g.add_edge("c", "s", capacity=4)
    return g


def make_env(graph: RoadGraph) -> Environment:
    """A FIRE environment on ``graph`` with a Generator seeded with 0."""
    return Environment(graph, HazardModel(FIRE), np.random.default_rng(0))


# ---------------------------------------------------------------------- CostParams


def test_default_weights() -> None:
    assert (DEFAULT.alpha, DEFAULT.beta) == (1.0, 2.0)


def test_params_are_frozen_and_compared_by_value() -> None:
    params = CostParams(alpha=0.5, beta=3)
    assert params == CostParams(0.5, 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.alpha = 2.0  # type: ignore[misc]


def test_zero_weights_are_allowed() -> None:
    assert CostParams(alpha=0, beta=0) == CostParams(0.0, 0.0)


@pytest.mark.parametrize("bad", [-0.1, -1, float("nan"), float("inf"), True, "1", None])
def test_invalid_weights(bad: Any) -> None:
    with pytest.raises(InvalidValueError, match="alpha"):
        CostParams(alpha=bad)
    with pytest.raises(InvalidValueError, match="beta"):
        CostParams(beta=bad)


# ---------------------------------------------------------------------- edge_cost


def test_free_road_costs_its_length() -> None:
    g = small_graph()
    assert edge_cost(g, "a", "b", StubView(), DEFAULT) == 1.0
    assert edge_cost(g, "b", "c", StubView(), DEFAULT) == 2.0
    assert edge_cost(g, "c", "s", StubView(), DEFAULT) == 10.0


@pytest.mark.parametrize(
    ("congestion", "risk", "alpha", "beta", "expected"),
    [
        (0.5, 0.0, 1.0, 2.0, 3.0),  # 2 * 1.5 * 1
        (0.0, 0.25, 1.0, 2.0, 3.0),  # 2 * 1 * 1.5
        (0.5, 0.25, 1.0, 2.0, 4.5),  # 2 * 1.5 * 1.5
        (1.0, 1.0, 1.0, 2.0, 12.0),  # 2 * 2 * 3
        (1.0, 1.0, 0.0, 0.0, 2.0),  # weights off: the plain length
        (0.5, 0.5, 4.0, 0.0, 6.0),  # 2 * 3 * 1
        (0.5, 0.5, 0.0, 4.0, 6.0),  # 2 * 1 * 3
        (0.25, 0.75, 2.0, 4.0, 12.0),  # 2 * 1.5 * 4
    ],
)
def test_formula_on_hand_computed_cases(
    congestion: float, risk: float, alpha: float, beta: float, expected: float
) -> None:
    g = small_graph()  # road b - c has length 2
    view = StubView(risk=risk, congestion=congestion)
    assert edge_cost(g, "b", "c", view, CostParams(alpha, beta)) == pytest.approx(expected)


def test_cost_is_the_same_in_both_directions() -> None:
    g = small_graph()
    view = StubView(risk=0.3, congestion=0.7)
    assert edge_cost(g, "b", "c", view, DEFAULT) == edge_cost(g, "c", "b", view, DEFAULT)


def test_with_the_true_world_view() -> None:
    env = make_env(small_graph())
    view = TrueWorldView(env)
    env.enter_edge("a", "b")  # 1 of capacity 2 -> congestion 0.5
    env.graph.set_hazard("a", "b", 0.25)
    assert edge_cost(env.graph, "a", "b", view, DEFAULT) == pytest.approx(1.0 * 1.5 * 1.5)
    env.graph.set_hazard("c", "s", 0.9)  # blocked roads still have a finite cost
    assert edge_cost(env.graph, "c", "s", view, DEFAULT) == pytest.approx(10.0 * 2.8)


def test_the_view_wins_over_the_graph_state() -> None:
    # The graph says "hazard 0.9, completely full"; the view says "nothing there".
    g = small_graph()
    g.set_hazard("b", "c", 0.9)
    g.set_occupancy("b", "c", 1)
    assert edge_cost(g, "b", "c", StubView(), DEFAULT) == 2.0
    # ... and the other way round.
    clean = small_graph()
    assert edge_cost(clean, "b", "c", StubView(risk=1.0, congestion=1.0), DEFAULT) == 12.0


@pytest.mark.parametrize("bad", [1.0000001, 1.5, -0.0001, -1, float("nan"), float("inf"), True, "0.5", None])
def test_out_of_range_view_values_raise(bad: Any) -> None:
    g = small_graph()
    with pytest.raises(InvalidValueError, match="congestion"):
        edge_cost(g, "a", "b", StubView(congestion=bad), DEFAULT)
    with pytest.raises(InvalidValueError, match="risk"):
        edge_cost(g, "a", "b", StubView(risk=bad), DEFAULT)


def test_out_of_range_values_raise_even_when_their_weight_is_zero() -> None:
    g = small_graph()
    with pytest.raises(InvalidValueError):
        edge_cost(g, "a", "b", StubView(congestion=2.0), CostParams(alpha=0.0))
    with pytest.raises(InvalidValueError):
        edge_cost(g, "a", "b", StubView(risk=2.0), CostParams(beta=0.0))


def test_boundary_and_numpy_values_are_accepted() -> None:
    g = small_graph()
    assert edge_cost(g, "a", "b", StubView(risk=0, congestion=1), DEFAULT) == 2.0
    view = StubView(risk=np.float64(0.5), congestion=np.float64(0.5))
    cost = edge_cost(g, "a", "b", view, DEFAULT)
    assert cost == pytest.approx(3.0)
    assert type(cost) is float


def test_edge_cost_unknown_road() -> None:
    g = small_graph()
    with pytest.raises(UnknownEdgeError):
        edge_cost(g, "a", "s", StubView(), DEFAULT)
    with pytest.raises(UnknownNodeError):
        edge_cost(g, "a", "nowhere", StubView(), DEFAULT)


def test_cost_is_never_below_the_length_for_random_states() -> None:
    rng = np.random.default_rng(2026)
    checked = 0
    for seed in range(12):
        env = make_env(generate_grid_map(5, 6, 2, seed, low_capacity_roads=6))
        view = TrueWorldView(env)
        for u, v in env.graph.edges():
            env.graph.set_hazard(u, v, float(rng.random()))
            env.graph.set_occupancy(u, v, int(rng.integers(0, 2 * env.graph.capacity(u, v))))
        params = CostParams(alpha=float(rng.uniform(0, 5)), beta=float(rng.uniform(0, 5)))
        for u, v in env.graph.edges():
            cost = edge_cost(env.graph, u, v, view, params)
            length = env.graph.length(u, v)
            assert cost >= length  # exact, no tolerance: this is what keeps h admissible
            assert cost <= length * (1 + params.alpha) * (1 + params.beta) + 1e-12
            assert math.isfinite(cost)
            checked += 1
    assert checked == 12 * 49


# ---------------------------------------------------------------------- path_cost / path_length


def test_path_length_and_cost_on_a_free_map() -> None:
    g = small_graph()
    assert path_length(g, ["a", "b", "c", "s"]) == 13.0
    assert path_cost(g, ["a", "b", "c", "s"], StubView(), DEFAULT) == 13.0
    assert path_length(g, ["s", "c", "b"]) == 12.0  # any direction


def test_path_cost_is_the_sum_of_the_edge_costs() -> None:
    g = small_graph()
    view = StubView(risks={("b", "c"): 0.5}, congestions={("a", "b"): 1.0, ("b", "c"): 0.5})
    # a-b: 1 * 2 * 1 = 2;  b-c: 2 * 1.5 * 2 = 6;  c-s: 10
    assert path_cost(g, ["a", "b", "c", "s"], view, DEFAULT) == pytest.approx(18.0)
    assert path_length(g, ["a", "b", "c", "s"]) == 13.0  # length ignores the view


def test_one_node_path_is_free() -> None:
    g = small_graph()
    assert path_cost(g, ["b"], StubView(), DEFAULT) == 0.0
    assert path_length(g, ["b"]) == 0.0


def test_paths_may_be_any_iterable() -> None:
    g = small_graph()
    assert path_length(g, ("a", "b", "c")) == 3.0
    assert path_cost(g, iter(["a", "b", "c"]), StubView(), DEFAULT) == 3.0


def test_path_may_revisit_a_road() -> None:
    g = small_graph()
    assert path_length(g, ["a", "b", "a", "b"]) == 3.0


@pytest.mark.parametrize("path", [[], (), "ab", ""])
def test_empty_or_string_paths_raise(path: Any) -> None:
    g = small_graph()
    with pytest.raises(InvalidValueError, match="path"):
        path_length(g, path)
    with pytest.raises(InvalidValueError, match="path"):
        path_cost(g, path, StubView(), DEFAULT)


def test_paths_with_unknown_nodes_or_missing_roads_raise() -> None:
    g = small_graph()
    for path, error in (
        (["nowhere"], UnknownNodeError),
        (["a", "nowhere"], UnknownNodeError),
        (["a", "c"], UnknownEdgeError),
        (["a", "b", "s"], UnknownEdgeError),
    ):
        with pytest.raises(error):
            path_length(g, path)
        with pytest.raises(error):
            path_cost(g, path, StubView(), DEFAULT)


def test_path_cost_propagates_out_of_range_view_values() -> None:
    g = small_graph()
    with pytest.raises(InvalidValueError, match="risk"):
        path_cost(g, ["a", "b", "c"], StubView(risks={("b", "c"): 1.2}), DEFAULT)


def test_path_cost_does_not_reject_blocked_roads() -> None:
    env = make_env(small_graph())
    env.graph.set_hazard("b", "c", 1.0)
    view = TrueWorldView(env)
    assert view.is_blocked("b", "c")
    assert path_cost(env.graph, ["a", "b", "c"], view, DEFAULT) == pytest.approx(1.0 + 2.0 * 3.0)
