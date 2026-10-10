"""Tests for search/algorithms.py: bfs, ucs, astar, SearchResult and the heuristic."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pytest

from env.environment import Environment
from env.graph import (
    InvalidValueError,
    NodeType,
    RoadGraph,
    UnknownNodeError,
    edge_key,
    load_map,
    map_to_dict,
)
from env.hazard import HazardModel, HazardParams, HazardType
from env.map_generator import generate_grid_map
from search.algorithms import SearchResult, astar, bfs, straight_line_heuristic, ucs
from search.cost import CostParams, edge_cost, path_cost, path_length
from search.world_view import TrueWorldView, WorldView

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
SAMPLE_MAPS = ("tiny", "campus", "city_grid")

FIRE = HazardParams.for_type(HazardType.FIRE)  # block_threshold 0.7
DEFAULT = CostParams()  # alpha 1.0, beta 2.0
ALGORITHMS = (bfs, ucs, astar)
RANDOM_CASES = 80
TOLERANCE = 1e-9


class StubView:
    """WorldView with fixed values, optionally overridden per road. Ignores the graph."""

    def __init__(
        self,
        risk: Any = 0.0,
        congestion: Any = 0.0,
        risks: dict[tuple[str, str], Any] | None = None,
        congestions: dict[tuple[str, str], Any] | None = None,
        blocked: Iterable[tuple[str, str]] = (),
    ) -> None:
        """Default risk and congestion, per-road overrides and the blocked roads."""
        self._risk = risk
        self._congestion = congestion
        self._risks = {edge_key(*road): value for road, value in (risks or {}).items()}
        self._congestions = {edge_key(*road): value for road, value in (congestions or {}).items()}
        self._blocked = {edge_key(*road) for road in blocked}

    def risk(self, u: str, v: str) -> Any:
        """The override of the road if there is one, else the default risk."""
        return self._risks.get(edge_key(u, v), self._risk)

    def congestion(self, u: str, v: str) -> Any:
        """The override of the road if there is one, else the default congestion."""
        return self._congestions.get(edge_key(u, v), self._congestion)

    def is_blocked(self, u: str, v: str) -> bool:
        """True for the roads given as ``blocked``."""
        return edge_key(u, v) in self._blocked


class NoPeekGraph(RoadGraph):
    """RoadGraph that fails the test if anything reads its dynamic state."""

    def hazard(self, u: str, v: str) -> float:
        """Reading the hazard from the graph fails the test."""
        raise AssertionError("search code read hazard from the graph")

    def occupancy(self, u: str, v: str) -> int:
        """Reading the occupancy from the graph fails the test."""
        raise AssertionError("search code read occupancy from the graph")

    def congestion(self, u: str, v: str) -> float:
        """Reading the congestion from the graph fails the test."""
        raise AssertionError("search code read congestion from the graph")

    def capacity(self, u: str, v: str) -> int:
        """Reading the capacity from the graph fails the test."""
        raise AssertionError("search code read capacity from the graph")


def two_routes(graph: RoadGraph | None = None) -> RoadGraph:
    """Two routes from S to the shelter G.

    Top:    S - A - G        2 roads, lengths 3 + 3 = 6
    Bottom: S - B - C - G    3 roads, lengths 1 + 2 + 1 = 4
    Every road has capacity 2. S - A is the first road of S, so BFS reaches A before B.
    """
    g = RoadGraph("two_routes") if graph is None else graph
    g.add_node("S", 0.0, 0.0, NodeType.EXIT)
    g.add_node("A", 2.0, 2.0)
    g.add_node("B", 1.0, 0.0)
    g.add_node("C", 3.0, 0.0)
    g.add_node("G", 4.0, 0.0, NodeType.SHELTER, 10)
    g.add_edge("S", "A", capacity=2, length=3.0)
    g.add_edge("A", "G", capacity=2, length=3.0)
    g.add_edge("S", "B", capacity=2)
    g.add_edge("B", "C", capacity=2)
    g.add_edge("C", "G", capacity=2)
    return g


def two_shelters() -> RoadGraph:
    """G1 -3- S -1- X -1- G2: shelter G1 is 1 road away (cost 3), G2 is 2 roads away (cost 2)."""
    g = RoadGraph("two_shelters")
    g.add_node("G1", -3.0, 0.0, NodeType.SHELTER, 10)
    g.add_node("S", 0.0, 0.0)
    g.add_node("X", 1.0, 0.0)
    g.add_node("G2", 2.0, 0.0, NodeType.SHELTER, 10)
    g.add_edge("G1", "S", capacity=2)
    g.add_edge("S", "X", capacity=2)
    g.add_edge("X", "G2", capacity=2)
    return g


def detour() -> RoadGraph:
    """S-A 1, S-B 5, A-B 1, B-G 10: B is first queued at cost 5, then improved to 2 via A."""
    g = RoadGraph("detour")
    g.add_node("S", 0.0, 0.0)
    g.add_node("A", 1.0, 0.0)
    g.add_node("B", 1.0, 1.0)
    g.add_node("G", 1.0, 11.0, NodeType.SHELTER, 10)
    g.add_edge("S", "A", capacity=2)
    g.add_edge("S", "B", capacity=2, length=5.0)
    g.add_edge("A", "B", capacity=2)
    g.add_edge("B", "G", capacity=2)
    return g


def diamond(first: str) -> RoadGraph:
    """S - A - G and S - B - G with identical costs; the road to ``first`` is added first."""
    second = "B" if first == "A" else "A"
    g = RoadGraph("diamond")
    g.add_node("S", 0.0, 0.0)
    g.add_node("A", 1.0, 1.0)
    g.add_node("B", 1.0, -1.0)
    g.add_node("G", 2.0, 0.0, NodeType.SHELTER, 10)
    g.add_edge("S", first, capacity=2)
    g.add_edge("S", second, capacity=2)
    g.add_edge("A", "G", capacity=2)
    g.add_edge("B", "G", capacity=2)
    return g


def make_env(graph: RoadGraph, seed: int = 0) -> Environment:
    """A FIRE environment on ``graph`` whose Generator is seeded with ``seed``."""
    return Environment(graph, HazardModel(FIRE), np.random.default_rng(seed))


def fill(env: Environment, u: str, v: str) -> None:
    """Fill road ``u — v`` to capacity (congestion 1.0)."""
    env.graph.set_occupancy(u, v, env.graph.capacity(u, v))


# ---------------------------------------------------------------------- hand-built graphs


def test_bfs_finds_the_fewest_hops_even_when_not_the_cheapest() -> None:
    g = two_routes()
    result = bfs(g, "S", None, StubView(), DEFAULT)
    assert result == SearchResult(path=["S", "A", "G"], cost=6.0, nodes_expanded=3, goal="G")


def test_ucs_finds_the_cheapest_path() -> None:
    g = two_routes()
    result = ucs(g, "S", None, StubView(), DEFAULT)
    assert result == SearchResult(path=["S", "B", "C", "G"], cost=4.0, nodes_expanded=4, goal="G")


def test_astar_finds_the_cheapest_path_with_fewer_expansions() -> None:
    g = two_routes()
    result = astar(g, "S", None, StubView(), DEFAULT)
    assert result == SearchResult(path=["S", "B", "C", "G"], cost=4.0, nodes_expanded=3, goal="G")


def test_light_congestion_raises_the_cost_but_keeps_the_route() -> None:
    env = make_env(two_routes())
    env.enter_edge("B", "C")  # congestion 0.5 -> 2 * 1.5 = 3; bottom = 5 < top = 6
    for search in (ucs, astar):
        result = search(env.graph, "S", None, TrueWorldView(env), DEFAULT)
        assert result.path == ["S", "B", "C", "G"]
        assert result.cost == pytest.approx(5.0)


def test_congestion_changes_the_chosen_route() -> None:
    env = make_env(two_routes())
    for road in (("S", "B"), ("B", "C"), ("C", "G")):
        fill(env, *road)  # bottom = 2 + 4 + 2 = 8 > top = 6
    view = TrueWorldView(env)
    for search in (ucs, astar):
        result = search(env.graph, "S", None, view, DEFAULT)
        assert result.path == ["S", "A", "G"]
        assert result.cost == pytest.approx(6.0)
    # With alpha = 0 congestion is ignored and the short route wins again.
    for search in (ucs, astar):
        result = search(env.graph, "S", None, view, CostParams(alpha=0.0))
        assert result.path == ["S", "B", "C", "G"]
        assert result.cost == pytest.approx(4.0)


def test_hazard_changes_the_chosen_route() -> None:
    env = make_env(two_routes())
    view = TrueWorldView(env)
    env.graph.set_hazard("B", "C", 0.25)  # 2 * 1.5 = 3; bottom = 5 < 6
    for search in (ucs, astar):
        result = search(env.graph, "S", None, view, DEFAULT)
        assert result.path == ["S", "B", "C", "G"]
        assert result.cost == pytest.approx(5.0)
    env.graph.set_hazard("B", "C", 0.6)  # passable; 2 * 2.2 = 4.4; bottom = 6.4 > 6
    assert not view.is_blocked("B", "C")
    for search in (ucs, astar):
        result = search(env.graph, "S", None, view, DEFAULT)
        assert result.path == ["S", "A", "G"]
        assert result.cost == pytest.approx(6.0)
    # With beta = 0 risk is ignored and the short route wins again.
    for search in (ucs, astar):
        assert search(env.graph, "S", None, view, CostParams(beta=0.0)).path == ["S", "B", "C", "G"]


def test_bfs_ignores_congestion_and_hazard_but_reports_their_cost() -> None:
    env = make_env(two_routes())
    fill(env, "S", "A")  # 3 * 2 = 6
    env.graph.set_hazard("A", "G", 0.5)  # 3 * 2 = 6
    result = bfs(env.graph, "S", None, TrueWorldView(env), DEFAULT)
    assert result.path == ["S", "A", "G"]
    assert result.cost == pytest.approx(12.0)
    assert ucs(env.graph, "S", None, TrueWorldView(env), DEFAULT).cost == pytest.approx(4.0)


def test_blocked_roads_are_avoided() -> None:
    env = make_env(two_routes())
    view = TrueWorldView(env)
    env.graph.set_hazard("S", "A", 0.7)  # blocked: even BFS must take the 3-road route
    for search in ALGORITHMS:
        result = search(env.graph, "S", None, view, DEFAULT)
        assert result.path == ["S", "B", "C", "G"]
        assert result.cost == pytest.approx(4.0)
    env.hazard_model.clear(env.graph, "S", "A")
    env.graph.set_hazard("B", "C", 0.9)
    for search in ALGORITHMS:
        result = search(env.graph, "S", None, view, DEFAULT)
        assert result.path == ["S", "A", "G"]
        assert result.cost == pytest.approx(6.0)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_unreachable_goal_gives_no_path(search: Any) -> None:
    env = make_env(two_routes())
    env.graph.set_hazard("S", "A", 1.0)
    env.graph.set_hazard("B", "C", 1.0)
    result = search(env.graph, "S", None, TrueWorldView(env), DEFAULT)
    # S and B are expanded; A, C and G are never reached.
    assert result == SearchResult(path=None, cost=math.inf, nodes_expanded=2, goal=None)
    assert not result.found


@pytest.mark.parametrize("search", ALGORITHMS)
def test_start_with_all_roads_blocked(search: Any) -> None:
    g = two_routes()
    view = StubView(blocked=[("S", "A"), ("S", "B")])
    assert search(g, "S", None, view, DEFAULT) == SearchResult(None, math.inf, 1, None)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_start_is_a_goal(search: Any) -> None:
    g = two_routes()
    expected = SearchResult(path=["G"], cost=0.0, nodes_expanded=0, goal="G")
    assert search(g, "G", None, StubView(), DEFAULT) == expected
    assert search(g, "B", ["C", "B"], StubView(), DEFAULT) == SearchResult(["B"], 0.0, 0, "B")
    # ... even when the start is completely cut off.
    cut_off = StubView(blocked=[("A", "G"), ("C", "G")])
    assert search(g, "G", None, cut_off, DEFAULT) == expected


def test_multiple_goals_bfs_takes_the_nearest_in_hops() -> None:
    result = bfs(two_shelters(), "S", None, StubView(), DEFAULT)
    assert result == SearchResult(path=["S", "G1"], cost=3.0, nodes_expanded=1, goal="G1")


@pytest.mark.parametrize("search", [ucs, astar])
def test_multiple_goals_pick_the_cheapest(search: Any) -> None:
    g = two_shelters()
    result = search(g, "S", None, StubView(), DEFAULT)
    assert result.path == ["S", "X", "G2"]
    assert (result.cost, result.goal) == (2.0, "G2")
    # Risk on the way to G2 (1 * 2.2 = 2.2, total 3.2) makes G1 (3.0) the cheapest goal.
    risky = StubView(risks={("X", "G2"): 0.6})
    result = search(g, "S", None, risky, DEFAULT)
    assert result.path == ["S", "G1"]
    assert (result.cost, result.goal) == (3.0, "G1")


@pytest.mark.parametrize("search", ALGORITHMS)
def test_explicit_goals_replace_the_shelters(search: Any) -> None:
    g = two_shelters()
    only_g1 = search(g, "S", ["G1"], StubView(), DEFAULT)
    assert (only_g1.path, only_g1.cost, only_g1.goal) == (["S", "G1"], 3.0, "G1")
    only_g2 = search(g, "S", ["G2"], StubView(), DEFAULT)
    assert (only_g2.path, only_g2.cost, only_g2.goal) == (["S", "X", "G2"], 2.0, "G2")
    not_a_shelter = search(g, "G1", ["X"], StubView(), DEFAULT)
    assert (not_a_shelter.path, not_a_shelter.cost) == (["G1", "S", "X"], 4.0)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_goal_order_duplicates_and_container_do_not_matter(search: Any) -> None:
    g = two_shelters()
    expected = search(g, "S", None, StubView(), DEFAULT)
    for goals in (["G1", "G2"], ["G2", "G1"], ("G2", "G1", "G2"), {"G1", "G2"}, iter(["G1", "G2"])):
        assert search(g, "S", goals, StubView(), DEFAULT) == expected


def test_stale_heap_entries_are_not_counted() -> None:
    g = detour()
    # UCS: expand S, A, B. The old entry (B, cost 5) is popped before G (cost 12) and skipped.
    result = ucs(g, "S", None, StubView(), DEFAULT)
    assert result == SearchResult(path=["S", "A", "B", "G"], cost=12.0, nodes_expanded=3, goal="G")
    assert astar(g, "S", None, StubView(), DEFAULT) == result
    # BFS reaches B directly (fewest roads) and pays for it.
    assert bfs(g, "S", None, StubView(), DEFAULT) == SearchResult(["S", "B", "G"], 15.0, 3, "G")


@pytest.mark.parametrize("search", ALGORITHMS)
@pytest.mark.parametrize("first", ["A", "B"])
def test_ties_are_broken_by_graph_order(search: Any, first: str) -> None:
    result = search(diamond(first), "S", None, StubView(), DEFAULT)
    assert result.path == ["S", first, "G"]
    assert result.cost == pytest.approx(2 * math.sqrt(2))


def test_zero_weights_give_the_shortest_path_by_length() -> None:
    env = make_env(two_routes())
    fill(env, "B", "C")
    env.graph.set_hazard("C", "G", 0.6)
    for search in (ucs, astar):
        result = search(env.graph, "S", None, TrueWorldView(env), CostParams(0.0, 0.0))
        assert result.path == ["S", "B", "C", "G"]
        assert result.cost == path_length(env.graph, result.path) == 4.0


# ---------------------------------------------------------------------- arguments and errors


@pytest.mark.parametrize("search", ALGORITHMS)
def test_unknown_start_or_goal(search: Any) -> None:
    g = two_routes()
    with pytest.raises(UnknownNodeError, match="start"):
        search(g, "nowhere", None, StubView(), DEFAULT)
    with pytest.raises(UnknownNodeError, match="goal"):
        search(g, "S", ["G", "nowhere"], StubView(), DEFAULT)
    with pytest.raises(UnknownNodeError, match="goal"):
        search(g, "G", ["G", "nowhere"], StubView(), DEFAULT)  # even if the start is a goal


@pytest.mark.parametrize("search", ALGORITHMS)
@pytest.mark.parametrize("goals", [[], (), set(), iter([])])
def test_empty_goals(search: Any, goals: Any) -> None:
    with pytest.raises(InvalidValueError, match="no goals"):
        search(two_routes(), "S", goals, StubView(), DEFAULT)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_default_goals_need_a_shelter(search: Any) -> None:
    g = RoadGraph("no_shelter")
    g.add_node("a", 0.0, 0.0)
    g.add_node("b", 1.0, 0.0)
    g.add_edge("a", "b", capacity=1)
    with pytest.raises(InvalidValueError, match="no shelters"):
        search(g, "a", None, StubView(), DEFAULT)
    assert search(g, "a", ["b"], StubView(), DEFAULT).path == ["a", "b"]


@pytest.mark.parametrize("search", ALGORITHMS)
def test_a_string_is_not_a_goal_list(search: Any) -> None:
    with pytest.raises(InvalidValueError, match="goals"):
        search(two_routes(), "S", "G", StubView(), DEFAULT)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_argument_types_are_checked(search: Any) -> None:
    g = two_routes()
    env = make_env(two_routes())
    with pytest.raises(InvalidValueError, match="graph"):
        search(env, "S", None, StubView(), DEFAULT)
    with pytest.raises(InvalidValueError, match="view"):
        search(g, "S", None, env, DEFAULT)  # the Environment itself is not a WorldView
    with pytest.raises(InvalidValueError, match="view"):
        search(g, "S", None, g, DEFAULT)
    with pytest.raises(InvalidValueError, match="params"):
        search(g, "S", None, StubView(), (1.0, 2.0))


def test_search_result_is_frozen() -> None:
    result = ucs(two_routes(), "S", None, StubView(), DEFAULT)
    assert result.found
    assert isinstance(result.nodes_expanded, int) and isinstance(result.cost, float)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.cost = 0.0  # type: ignore[misc]


# ---------------------------------------------------------------------- any WorldView works


def test_stub_view_is_a_world_view() -> None:
    assert isinstance(StubView(), WorldView)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_search_never_reads_dynamic_state_from_the_graph(search: Any) -> None:
    g = two_routes(NoPeekGraph("no_peek"))
    view = StubView(risk=0.2, congestion=0.4, blocked=[("S", "A")])
    result = search(g, "S", None, view, DEFAULT)
    assert result.path == ["S", "B", "C", "G"]
    assert result.cost == pytest.approx(4.0 * 1.4 * 1.4)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_the_no_peek_graph_really_catches_reads(search: Any) -> None:
    # Control for the test above: a view that does read the graph trips the trap.
    env = make_env(two_routes(NoPeekGraph("no_peek")))
    with pytest.raises(AssertionError, match="from the graph"):
        search(env.graph, "S", None, TrueWorldView(env), DEFAULT)


@pytest.mark.parametrize("search", ALGORITHMS)
def test_the_view_wins_when_it_says_a_truly_blocked_road_is_open(search: Any) -> None:
    g = two_routes()
    for u, v in g.edges():  # in the graph every road is blocked and completely full
        g.set_hazard(u, v, 1.0)
        g.set_occupancy(u, v, 2)
    result = search(g, "S", None, StubView(), DEFAULT)  # the view knows nothing about it
    expected_path = ["S", "A", "G"] if search is bfs else ["S", "B", "C", "G"]
    assert result.path == expected_path
    assert result.cost == path_length(g, expected_path)  # no congestion, no risk in the cost


@pytest.mark.parametrize("search", ALGORITHMS)
def test_the_view_wins_when_it_says_a_truly_open_road_is_blocked(search: Any) -> None:
    g = two_routes()  # the graph is completely clean
    view = StubView(blocked=[("B", "C")], risks={("S", "A"): 1.0}, congestions={("A", "G"): 1.0})
    result = search(g, "S", None, view, DEFAULT)
    assert result.path == ["S", "A", "G"]
    assert result.cost == pytest.approx(3.0 * 3.0 + 3.0 * 2.0)
    everything_blocked = StubView(blocked=g.edges())
    assert search(g, "S", None, everything_blocked, DEFAULT).path is None


@pytest.mark.parametrize("search", [ucs, astar])
def test_view_risk_and_congestion_steer_the_route(search: Any) -> None:
    g = two_routes()
    assert search(g, "S", None, StubView(risks={("B", "C"): 0.6}), DEFAULT).path == ["S", "A", "G"]
    crowded = StubView(congestions={("S", "B"): 1.0, ("B", "C"): 1.0, ("C", "G"): 1.0})
    assert search(g, "S", None, crowded, DEFAULT).path == ["S", "A", "G"]
    uniform = StubView(risk=0.5, congestion=0.5)  # everything 3x: the route does not change
    result = search(g, "S", None, uniform, DEFAULT)
    assert result.path == ["S", "B", "C", "G"]
    assert result.cost == pytest.approx(12.0)


def test_out_of_range_view_values_raise_in_every_search() -> None:
    g = two_routes()
    for search in ALGORITHMS:
        with pytest.raises(InvalidValueError, match="risk"):
            search(g, "S", None, StubView(risk=1.5), DEFAULT)
        with pytest.raises(InvalidValueError, match="congestion"):
            search(g, "S", None, StubView(congestion=-0.5), DEFAULT)
    # BFS only costs the path it found, so a bad value elsewhere goes unnoticed by BFS.
    bad_bottom = StubView(risks={("B", "C"): 7.0})
    assert bfs(g, "S", None, bad_bottom, DEFAULT).path == ["S", "A", "G"]
    for search in (ucs, astar):
        with pytest.raises(InvalidValueError, match="risk"):
            search(g, "S", None, bad_bottom, DEFAULT)


# ---------------------------------------------------------------------- heuristic


def test_straight_line_heuristic_values() -> None:
    g = two_routes()
    assert straight_line_heuristic(g, "S", ["G"]) == 4.0
    assert straight_line_heuristic(g, "A", ["G"]) == pytest.approx(math.sqrt(8))
    assert straight_line_heuristic(g, "G", ["G"]) == 0.0
    assert straight_line_heuristic(g, "S", ["G", "B", "C"]) == 1.0  # the closest goal
    with pytest.raises(InvalidValueError, match="no goals"):
        straight_line_heuristic(g, "S", [])
    with pytest.raises(UnknownNodeError):
        straight_line_heuristic(g, "S", ["nowhere"])


def test_heuristic_uses_the_given_goals_not_all_shelters() -> None:
    g = two_shelters()
    assert g.nearest_shelter_distance("X") == 1.0  # G2
    assert straight_line_heuristic(g, "X", ["G1"]) == 4.0  # G2 is closed: tighter bound
    assert straight_line_heuristic(g, "X", g.shelters()) == g.nearest_shelter_distance("X")


# ---------------------------------------------------------------------- random cases


@dataclasses.dataclass(frozen=True)
class Case:
    """One seeded random search problem."""

    seed: int
    env: Environment
    start: str
    goals: tuple[str, ...] | None
    params: CostParams

    @property
    def goal_nodes(self) -> tuple[str, ...]:
        """The goals of the case as nodes: all shelters when ``goals`` is None."""
        return tuple(self.env.graph.shelters()) if self.goals is None else self.goals

    def run(self, search: Any) -> SearchResult:
        """Run ``search`` on the case with a ``TrueWorldView`` of its environment."""
        return search(self.env.graph, self.start, self.goals, TrueWorldView(self.env), self.params)


def random_case(seed: int) -> Case:
    """Random grid, hazards (some roads blocked), occupancy, start, goals and cost weights."""
    rng = np.random.default_rng(seed)  # the test's own Generator, never the environment's
    rows, cols = int(rng.integers(4, 9)), int(rng.integers(4, 9))
    graph = generate_grid_map(
        rows,
        cols,
        int(rng.integers(1, 4)),
        int(rng.integers(0, 2**31)),
        low_capacity_roads=int(rng.integers(0, 6)),
    )
    env = make_env(graph, seed)
    blocked_share = float(rng.choice([0.05, 0.15, 0.3, 0.45]))  # light damage .. cut to pieces
    for u, v in graph.edges():
        roll = rng.random()
        if roll < blocked_share:
            graph.set_hazard(u, v, float(rng.uniform(0.7, 1.0)))  # blocked
        elif roll < blocked_share + 0.4:
            graph.set_hazard(u, v, float(rng.uniform(0.0, 0.69)))  # risky but passable
        if rng.random() < 0.5:
            graph.set_occupancy(u, v, int(rng.integers(0, graph.capacity(u, v) + 1)))

    candidates = [n for n in graph.nodes() if graph.node_type(n) is not NodeType.SHELTER]
    start = candidates[int(rng.integers(len(candidates)))]
    goals: tuple[str, ...] | None
    if seed % 3 == 0:
        goals = None  # all shelters
    elif seed % 3 == 1:
        shelters = graph.shelters()  # some shelters are "closed"
        keep = int(rng.integers(1, len(shelters) + 1))
        goals = tuple(shelters[int(i)] for i in rng.permutation(len(shelters))[:keep])
    else:
        others = [n for n in graph.nodes() if n != start]  # arbitrary nodes as goals
        goals = tuple(others[int(i)] for i in rng.permutation(len(others))[:2])
    params = (
        DEFAULT
        if seed % 4 == 0
        else CostParams(alpha=float(rng.uniform(0, 3)), beta=float(rng.uniform(0, 5)))
    )
    return Case(seed, env, start, goals, params)


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    """The ``RANDOM_CASES`` random cases, built once per module."""
    return [random_case(seed) for seed in range(RANDOM_CASES)]


@pytest.fixture(scope="module")
def results(cases: list[Case]) -> list[dict[str, SearchResult]]:
    """For every case, the ``SearchResult`` of each algorithm by function name."""
    return [{search.__name__: case.run(search) for search in ALGORITHMS} for case in cases]


def oracle(case: Case) -> tuple[float, float]:
    """(cheapest cost, fewest roads) to any goal, computed independently with networkx."""
    graph, view = case.env.graph, TrueWorldView(case.env)
    open_roads = nx.Graph()
    open_roads.add_nodes_from(graph.nodes())
    for u, v in graph.edges():
        if not view.is_blocked(u, v):
            open_roads.add_edge(u, v, cost=edge_cost(graph, u, v, view, case.params))
    costs = nx.multi_source_dijkstra_path_length(open_roads, set(case.goal_nodes), weight="cost")
    hops = nx.multi_source_dijkstra_path_length(open_roads, set(case.goal_nodes), weight=None)
    return costs.get(case.start, math.inf), hops.get(case.start, math.inf)


def test_random_cases_cover_reachable_and_unreachable_starts(
    results: list[dict[str, SearchResult]],
) -> None:
    found = sum(result["ucs"].found for result in results)
    assert 0 < found < RANDOM_CASES
    assert found >= RANDOM_CASES // 2  # most cases are real searches


def test_all_three_agree_on_reachability(results: list[dict[str, SearchResult]]) -> None:
    for result in results:
        assert result["bfs"].found == result["ucs"].found == result["astar"].found


def test_astar_cost_equals_ucs_cost(results: list[dict[str, SearchResult]]) -> None:
    for result in results:
        assert result["astar"].cost == pytest.approx(result["ucs"].cost, rel=TOLERANCE)


def test_ucs_cost_is_at_most_bfs_cost(results: list[dict[str, SearchResult]]) -> None:
    strictly_cheaper = 0
    for result in results:
        if result["ucs"].found:
            assert result["ucs"].cost <= result["bfs"].cost + TOLERANCE
            strictly_cheaper += result["ucs"].cost < result["bfs"].cost - TOLERANCE
            assert len(result["bfs"].path) <= len(result["ucs"].path)  # type: ignore[arg-type]
    assert strictly_cheaper > 0  # the comparison is not vacuous


def test_astar_expands_fewer_nodes_than_ucs_in_total(
    results: list[dict[str, SearchResult]],
) -> None:
    astar_total = sum(result["astar"].nodes_expanded for result in results)
    ucs_total = sum(result["ucs"].nodes_expanded for result in results)
    assert astar_total < ucs_total
    # With a consistent heuristic A* never expands a node that UCS would not expand.
    for result in results:
        assert result["astar"].nodes_expanded <= result["ucs"].nodes_expanded


def test_results_match_an_independent_oracle(
    cases: list[Case], results: list[dict[str, SearchResult]]
) -> None:
    for case, result in zip(cases, results):
        best_cost, fewest_roads = oracle(case)
        assert result["ucs"].cost == pytest.approx(best_cost, rel=TOLERANCE)
        assert result["astar"].cost == pytest.approx(best_cost, rel=TOLERANCE)
        if result["bfs"].found:
            assert len(result["bfs"].path) - 1 == fewest_roads  # type: ignore[arg-type]
        else:
            assert fewest_roads == math.inf


def test_returned_paths_are_valid(cases: list[Case], results: list[dict[str, SearchResult]]) -> None:
    for case, result in zip(cases, results):
        graph, view = case.env.graph, TrueWorldView(case.env)
        for found in result.values():
            if found.path is None:
                assert (found.cost, found.goal) == (math.inf, None)
                continue
            assert found.path[0] == case.start
            assert found.path[-1] == found.goal
            assert found.goal in case.goal_nodes
            assert len(set(found.path)) == len(found.path)  # no node twice
            assert not any(g in case.goal_nodes for g in found.path[:-1])  # stops at the first goal
            for u, v in zip(found.path, found.path[1:]):
                assert graph.has_edge(u, v)
                assert not view.is_blocked(u, v)
            # Exactly the cost function applied to the path, for all three algorithms.
            assert found.cost == path_cost(graph, found.path, view, case.params)
            assert found.cost >= path_length(graph, found.path)


def test_nodes_expanded_is_bounded_by_the_reachable_nodes(
    cases: list[Case], results: list[dict[str, SearchResult]]
) -> None:
    for case, result in zip(cases, results):
        graph, view = case.env.graph, TrueWorldView(case.env)
        open_roads = nx.Graph()
        open_roads.add_nodes_from(graph.nodes())
        open_roads.add_edges_from((u, v) for u, v in graph.edges() if not view.is_blocked(u, v))
        reachable = len(nx.node_connected_component(open_roads, case.start))
        for found in result.values():
            if found.found:
                assert 0 <= found.nodes_expanded < reachable  # the goal itself is not counted
            else:
                assert found.nodes_expanded == reachable  # everything reachable was expanded


def test_heuristic_is_consistent_on_every_edge(cases: list[Case]) -> None:
    checked = 0
    for case in cases:
        graph, view = case.env.graph, TrueWorldView(case.env)
        h = {n: straight_line_heuristic(graph, n, case.goal_nodes) for n in graph.nodes()}
        for goal in case.goal_nodes:
            assert h[goal] == 0.0
        for u, v in graph.edges():  # blocked roads included: consistency holds for them too
            cost = edge_cost(graph, u, v, view, case.params)
            assert h[u] <= cost + h[v] + TOLERANCE
            assert h[v] <= cost + h[u] + TOLERANCE
            checked += 2
    assert checked > 5000


def test_heuristic_is_admissible(cases: list[Case], results: list[dict[str, SearchResult]]) -> None:
    for case, result in zip(cases, results):
        h_start = straight_line_heuristic(case.env.graph, case.start, case.goal_nodes)
        assert h_start <= result["ucs"].cost + TOLERANCE  # also true when the cost is inf


def test_results_are_deterministic(cases: list[Case], results: list[dict[str, SearchResult]]) -> None:
    for case, result in zip(cases, results):
        rebuilt = random_case(case.seed)  # the same problem, built again from the seed
        for search in ALGORITHMS:
            assert case.run(search) == result[search.__name__]  # repeated call
            assert rebuilt.run(search) == result[search.__name__]


def test_search_does_not_change_the_environment(cases: list[Case]) -> None:
    for case in cases[:20]:
        graph = case.env.graph
        before = (
            map_to_dict(graph),
            [graph.occupancy(u, v) for u, v in graph.edges()],
            case.env.rng.bit_generator.state,
            case.env.time,
        )
        for search in ALGORITHMS:
            case.run(search)
        after = (
            map_to_dict(graph),
            [graph.occupancy(u, v) for u, v in graph.edges()],
            case.env.rng.bit_generator.state,
            case.env.time,
        )
        assert after == before


# ---------------------------------------------------------------------- sample maps


@pytest.mark.parametrize("map_name", SAMPLE_MAPS)
def test_sample_maps_after_a_fire(map_name: str) -> None:
    env = make_env(load_map(MAPS_DIR / f"{map_name}.json"), seed=11)
    env.hazard_model.ignite_random(env.graph, 1, env.rng)
    for _ in range(10):
        env.step()
    graph, view = env.graph, TrueWorldView(env)
    starts = [n for n in graph.nodes() if graph.node_type(n) is not NodeType.SHELTER]
    for start in starts:
        by_bfs, by_ucs, by_astar = (search(graph, start, None, view, DEFAULT) for search in ALGORITHMS)
        assert by_astar.cost == pytest.approx(by_ucs.cost, rel=TOLERANCE)
        assert by_ucs.cost <= by_bfs.cost + TOLERANCE
        assert by_astar.nodes_expanded <= by_ucs.nodes_expanded
        assert by_bfs.found == by_ucs.found == by_astar.found


@pytest.mark.parametrize("map_name", SAMPLE_MAPS)
def test_sample_maps_without_hazard_reach_a_shelter_from_everywhere(map_name: str) -> None:
    env = make_env(load_map(MAPS_DIR / f"{map_name}.json"))
    graph, view = env.graph, TrueWorldView(env)
    for start in graph.nodes():
        for search in ALGORITHMS:
            result = search(graph, start, None, view, DEFAULT)
            assert result.found
            assert result.goal in graph.shelters()
        # No congestion, no risk: the cheapest cost is the shortest distance by road.
        best = ucs(graph, start, None, view, DEFAULT)
        assert best.cost == pytest.approx(path_length(graph, best.path))  # type: ignore[arg-type]
