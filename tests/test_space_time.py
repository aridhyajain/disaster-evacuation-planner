"""Tests for search/space_time.py: space-time A* over (node, timestep) with reservations."""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np
import pytest

from coordination.reservation import ReservationTable
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph, UnknownEdgeError, UnknownNodeError, load_map
from env.hazard import HazardModel, HazardParams
from search.algorithms import SearchResult, astar
from search.cost import CostParams, path_cost
from search.space_time import SpaceTimeResult, TraversalTimes, space_time_astar
from search.world_view import TrueWorldView

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
STILL = HazardParams(spread_prob=0.0, ignition_level=0.3, growth_rate=0.0, block_threshold=0.7)


class FreeView:
    """A world with no risk, no congestion and no blocked road."""

    def risk(self, u: str, v: str) -> float:
        """No risk anywhere."""
        return 0.0

    def congestion(self, u: str, v: str) -> float:
        """No congestion anywhere."""
        return 0.0

    def is_blocked(self, u: str, v: str) -> bool:
        """Nothing is blocked."""
        return False


class BlockedView(FreeView):
    """FreeView in which the given roads are blocked."""

    def __init__(self, blocked: set[frozenset[str]]) -> None:
        """Block the roads in ``blocked`` (each a frozenset of its two end nodes)."""
        self.blocked = blocked

    def is_blocked(self, u: str, v: str) -> bool:
        """True for the roads given at construction."""
        return frozenset((u, v)) in self.blocked


class NoPeekGraph(RoadGraph):
    """RoadGraph that fails the test if the search reads its dynamic state or capacity."""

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


def bottleneck(graph: RoadGraph | None = None) -> RoadGraph:
    """a - s: one capacity-1 road of length 2; detour a - d - s of length 3 + 3, capacity 5."""
    g = RoadGraph("bottleneck") if graph is None else graph
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("d", 1.0, 2.0)
    g.add_node("s", 2.0, 0.0, NodeType.SHELTER, 50)
    g.add_edge("a", "s", capacity=1)
    g.add_edge("a", "d", capacity=5, length=3.0)
    g.add_edge("d", "s", capacity=5, length=3.0)
    return g


def unit_times(graph: RoadGraph) -> TraversalTimes:
    """Traversal time = road length rounded up (speed 1)."""
    return TraversalTimes({key: max(1, math.ceil(graph.length(*key))) for key in graph.edges()})


def search(graph: RoadGraph, start: str, table: ReservationTable, **kwargs: object) -> SpaceTimeResult:
    """space_time_astar with a free view, default weights, speed-1 timing and wait cost 1."""
    options: dict[object, object] = dict(
        view=FreeView(), params=CostParams(), goals=None, start_time=0, wait_cost=1.0,
        traversal_time=unit_times(graph),
    )
    options.update(kwargs)
    return space_time_astar(
        graph, start, options["goals"], options["view"], options["params"],  # type: ignore[arg-type]
        reservations=table, traversal_time=options["traversal_time"],  # type: ignore[arg-type]
        start_time=options["start_time"], wait_cost=options["wait_cost"],  # type: ignore[arg-type]
    )


def oracle(
    graph: RoadGraph, start: str, goals: set[str], view: object, params: CostParams,
    table: ReservationTable, times: TraversalTimes, start_time: int, wait_cost: float,
    horizon: int,
) -> float:
    """Independent reference: Dijkstra on the explicit time-expanded graph up to ``horizon``.

    Waiting is allowed at every node at every clock below the horizon. Returns the cheapest
    ``edge costs + wait_cost * waits`` to any goal, ``math.inf`` if none is reached.
    """
    from search.cost import edge_cost

    best = {(start, start_time): 0.0}
    heap = [(0.0, start, start_time)]
    while heap:
        g, node, t = heapq.heappop(heap)
        if g > best.get((node, t), math.inf):
            continue
        if node in goals:
            return g
        moves = []
        if t < horizon:
            moves.append((node, t + 1, wait_cost))
        for nb in graph.neighbors(node):
            if view.is_blocked(node, nb):  # type: ignore[attr-defined]
                continue
            T = times(node, nb)
            if t + T <= horizon and table.can_cross(node, nb, t, T):
                moves.append((nb, t + T, edge_cost(graph, node, nb, view, params)))  # type: ignore[arg-type]
        for nxt, nt, step in moves:
            if g + step < best.get((nxt, nt), math.inf):
                best[(nxt, nt)] = g + step
                heapq.heappush(heap, (g + step, nxt, nt))
    return math.inf


# ---------------------------------------------------------------------- the result type


def test_result_is_a_search_result_with_timing() -> None:
    table = ReservationTable(bottleneck())
    result = search(bottleneck(), "a", table)
    assert isinstance(result, SearchResult) and isinstance(result, SpaceTimeResult)
    assert result.found and result.path == ["a", "s"] and result.goal == "s"
    assert result.arrivals == (0, 2) and result.departures == (0,)
    assert result.arrival_time == 2 and result.wait_steps == 0
    assert result.cost == pytest.approx(2.0) and result.search_cost == pytest.approx(2.0)
    assert result.crossings() == [("a", "s", 0, 2)]
    with pytest.raises(AttributeError):
        result.cost = 0.0  # type: ignore[misc]


def test_empty_table_gives_the_astar_route_and_effort() -> None:
    for name in ("tiny", "campus", "city_grid"):
        graph = load_map(MAPS_DIR / f"{name}.json")
        env = Environment(graph, HazardModel(STILL), np.random.default_rng(0))
        env.hazard_model.ignite_random(graph, 3, env.rng)
        view = TrueWorldView(env)
        times = TraversalTimes.from_environment(env)
        table = ReservationTable(graph)
        for start in graph.nodes():
            plain = astar(graph, start, None, view, CostParams())
            timed = space_time_astar(graph, start, None, view, CostParams(), reservations=table,
                                     traversal_time=times, start_time=0, wait_cost=env.speed)
            assert timed.path == plain.path, (name, start)
            assert timed.nodes_expanded == plain.nodes_expanded, (name, start)
            assert timed.cost == pytest.approx(plain.cost, rel=1e-9)
            if timed.path is not None:
                expected = [0]
                for u, v in zip(timed.path, timed.path[1:]):
                    expected.append(expected[-1] + times(u, v))
                assert list(timed.arrivals) == expected
                assert timed.departures == timed.arrivals[:-1]
                assert timed.wait_steps == 0


def test_start_time_shifts_the_whole_schedule() -> None:
    table = ReservationTable(bottleneck())
    result = search(bottleneck(), "a", table, start_time=7)
    assert result.start_time == 7
    assert result.arrivals == (7, 9) and result.departures == (7,)


def test_start_is_a_goal() -> None:
    result = search(bottleneck(), "s", ReservationTable(bottleneck()), start_time=3)
    assert result.path == ["s"] and result.nodes_expanded == 0
    assert result.arrivals == (3,) and result.departures == () and result.cost == 0.0
    assert result.crossings() == []


# ---------------------------------------------------------------------- reservations


def test_waits_for_a_reserved_bottleneck_when_waiting_is_cheaper() -> None:
    graph = bottleneck()
    table = ReservationTable(graph)
    table.reserve_crossing(0, "a", "s", 0, 2)  # someone else crosses a - s at 0 and 1
    result = search(graph, "a", table, wait_cost=1.0)
    # Waiting 2 steps (cost 2) + the road (2) = 4 beats the detour (6).
    assert result.path == ["a", "s"]
    assert result.arrivals == (0, 4) and result.departures == (2,)
    assert result.wait_steps == 2
    assert result.cost == pytest.approx(2.0)  # edge costs only (DD-011)
    assert result.search_cost == pytest.approx(4.0)


def test_takes_the_detour_when_waiting_is_dearer() -> None:
    graph = bottleneck()
    table = ReservationTable(graph)
    table.reserve_crossing(0, "a", "s", 0, 2)
    result = search(graph, "a", table, wait_cost=2.5)  # waiting: 5 + 2 = 7 > detour 6
    assert result.path == ["a", "d", "s"]
    assert result.arrivals == (0, 3, 6) and result.wait_steps == 0
    assert result.search_cost == pytest.approx(6.0)


def test_a_slot_freed_at_t_plus_T_is_usable_at_t_plus_T() -> None:
    graph = bottleneck()
    table = ReservationTable(graph)
    table.reserve_crossing(0, "a", "s", 0, 2)  # occupies 0 and 1 only
    result = search(graph, "a", table, wait_cost=0.0)
    assert result.departures == (2,)  # not 3


def test_reservations_in_the_middle_of_the_route() -> None:
    graph = load_map(MAPS_DIR / "tiny.json")
    times = unit_times(graph)
    table = ReservationTable(graph)
    free = search(graph, "a", table, traversal_time=times)
    for (u, v, start, duration) in free.crossings()[1:2]:  # take the second road away
        for agent in range(graph.capacity(u, v)):
            table.reserve_crossing(100 + agent, u, v, start, duration)
    blocked = search(graph, "a", table, traversal_time=times)
    assert blocked.found
    for u, v, start, duration in blocked.crossings():
        assert table.can_cross(u, v, start, duration)
    assert blocked.search_cost >= free.search_cost


def test_the_plan_can_always_be_reserved() -> None:
    rng = np.random.default_rng(3)
    graph = load_map(MAPS_DIR / "city_grid.json")
    times = unit_times(graph)
    table = ReservationTable(graph)
    nodes = [n for n in graph.nodes() if n not in graph.shelters()]
    for agent in range(150):  # every agent plans against what the previous ones reserved
        start = nodes[int(rng.integers(len(nodes)))]
        result = search(graph, start, table, traversal_time=times, start_time=int(rng.integers(4)))
        assert result.found
        for u, v, t, duration in result.crossings():
            table.reserve_crossing(agent, u, v, t, duration)  # never raises
            assert duration == times(u, v)
    for key in graph.edges():
        for t in range(table.end_time()):
            assert table.count(*key, t) <= graph.capacity(*key)


def test_matches_an_independent_time_expanded_dijkstra() -> None:
    rng = np.random.default_rng(11)
    graph = load_map(MAPS_DIR / "tiny.json")
    times = unit_times(graph)
    roads = graph.edges()
    shelters = set(graph.shelters())
    seen_waits = seen_no_path = seen_detour = 0
    for case in range(60):
        table = ReservationTable(graph)
        for agent in range(int(rng.integers(0, 25))):
            u, v = roads[int(rng.integers(len(roads)))]
            start = int(rng.integers(0, 8))
            if table.can_cross(u, v, start, times(u, v)):
                table.reserve_crossing(agent, u, v, start, times(u, v))
        blocked = {frozenset(roads[int(i)]) for i in rng.choice(len(roads), size=int(rng.integers(0, 3)), replace=False)}
        view = BlockedView(blocked)
        wait_cost = float(rng.choice([0.0, 0.5, 1.0, 3.0]))
        start_time = int(rng.integers(0, 4))
        for start in graph.nodes():
            result = search(graph, start, table, view=view, wait_cost=wait_cost,
                            start_time=start_time, traversal_time=times)
            horizon = max(start_time, table.end_time()) + 40
            expected = oracle(graph, start, shelters, view, CostParams(), table, times,
                              start_time, wait_cost, horizon)
            if expected == math.inf:
                assert not result.found, (case, start)
                seen_no_path += 1
            else:
                seen_waits += result.wait_steps > 0
                free = search(graph, start, ReservationTable(graph), view=view,
                              start_time=start_time, traversal_time=times)
                seen_detour += free.path != result.path
                assert result.search_cost == pytest.approx(expected, abs=1e-9), (case, start)
                assert result.cost == pytest.approx(path_cost(graph, result.path, view, CostParams()))
                assert result.search_cost == pytest.approx(
                    result.cost + wait_cost * result.wait_steps
                )
                for u, v, t, duration in result.crossings():
                    assert not view.is_blocked(u, v)
                    assert table.can_cross(u, v, t, duration)
                assert result.arrivals[0] == start_time
                assert all(d >= a for d, a in zip(result.departures, result.arrivals))
    # The random cases really exercise waiting, detours and unreachable goals.
    assert seen_waits > 0 and seen_detour > 0 and seen_no_path > 0


# ---------------------------------------------------------------------- blocked roads, no path


def test_blocked_roads_are_never_used() -> None:
    graph = bottleneck()
    view = BlockedView({frozenset(("a", "s"))})
    result = search(graph, "a", ReservationTable(graph), view=view)
    assert result.path == ["a", "d", "s"]


def test_no_path_terminates_and_counts_the_reachable_states() -> None:
    graph = bottleneck()
    view = BlockedView({frozenset(("a", "s")), frozenset(("d", "s"))})
    table = ReservationTable(graph)
    table.reserve_crossing(0, "a", "d", 0, 3)  # something reserved, so waiting is generated
    result = search(graph, "a", table, view=view)
    assert not result.found and result.path is None and result.goal is None
    assert result.cost == math.inf and result.search_cost == math.inf
    assert result.arrivals == () and result.departures == () and result.crossings() == []
    # States (a, 0..3) and (d, 3) are reachable: horizon L = 3.
    assert result.nodes_expanded == 5


def test_a_long_reservation_delays_but_does_not_prevent() -> None:
    graph = bottleneck()
    view = BlockedView({frozenset(("a", "d"))})  # only the bottleneck is left
    table = ReservationTable(graph)
    table.reserve_crossing(0, "a", "s", 0, 30)
    result = search(graph, "a", table, view=view, wait_cost=0.1)
    assert result.found and result.departures == (30,)


def test_goals_restrict_the_search() -> None:
    graph = bottleneck()
    result = search(graph, "a", ReservationTable(graph), goals=["d"])
    assert result.path == ["a", "d"] and result.goal == "d"


# ---------------------------------------------------------------------- reading the world


def test_search_never_reads_dynamic_state_or_capacity_from_the_graph() -> None:
    graph = bottleneck(NoPeekGraph("no_peek"))
    table = ReservationTable(bottleneck())  # the table owns the capacities
    table.reserve_crossing(0, "a", "s", 0, 2)
    result = search(graph, "a", table, traversal_time=unit_times(bottleneck()))
    assert result.found


def test_out_of_range_view_values_raise() -> None:
    class Bad(FreeView):
        def risk(self, u: str, v: str) -> float:
            """An invalid risk."""
            return 1.5

    with pytest.raises(InvalidValueError, match="risk"):
        search(bottleneck(), "a", ReservationTable(bottleneck()), view=Bad())


def test_results_are_deterministic() -> None:
    graph = load_map(MAPS_DIR / "campus.json")
    table = ReservationTable(graph)
    table.reserve_crossing(0, "admin", "auditorium", 0, 3)
    first = search(graph, "hostel_a", table)
    assert search(graph, "hostel_a", table) == first


# ---------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"start_time": -1}, InvalidValueError, "start_time"),
        ({"start_time": 1.0}, InvalidValueError, "start_time"),
        ({"start_time": True}, InvalidValueError, "start_time"),
        ({"wait_cost": -0.5}, InvalidValueError, "wait_cost"),
        ({"wait_cost": math.inf}, InvalidValueError, "wait_cost"),
        ({"wait_cost": True}, InvalidValueError, "wait_cost"),
        ({"traversal_time": 3}, InvalidValueError, "traversal_time"),
        ({"traversal_time": lambda u, v: 0}, InvalidValueError, "traversal_time"),
        ({"traversal_time": lambda u, v: 1.5}, InvalidValueError, "traversal_time"),
        ({"goals": []}, InvalidValueError, "no goals"),
        ({"goals": "s"}, InvalidValueError, "string"),
        ({"goals": ["nowhere"]}, UnknownNodeError, "nowhere"),
        ({"view": object()}, InvalidValueError, "WorldView"),
        ({"params": (1, 2)}, InvalidValueError, "CostParams"),
    ],
)
def test_invalid_arguments(kwargs: dict[str, object], error: type, message: str) -> None:
    with pytest.raises(error, match=message):
        search(bottleneck(), "a", ReservationTable(bottleneck()), **kwargs)


def test_invalid_reservations_and_start() -> None:
    graph = bottleneck()
    with pytest.raises(InvalidValueError, match="ReservationTable"):
        space_time_astar(graph, "a", None, FreeView(), CostParams(), reservations={},  # type: ignore[arg-type]
                         traversal_time=unit_times(graph), start_time=0, wait_cost=1.0)
    with pytest.raises(UnknownNodeError):
        search(graph, "zzz", ReservationTable(graph))


# ---------------------------------------------------------------------- TraversalTimes


def test_traversal_times_copy_the_environment() -> None:
    graph = load_map(MAPS_DIR / "tiny.json")
    env = Environment(graph, HazardModel(STILL), np.random.default_rng(0))
    times = TraversalTimes.from_environment(env)
    for u, v in graph.edges():
        assert times(u, v) == times(v, u) == env.traversal_time(u, v)
    assert "TraversalTimes" in repr(times)
    with pytest.raises(UnknownEdgeError):
        times("a", "shelter")
    with pytest.raises(InvalidValueError, match="Environment"):
        TraversalTimes.from_environment(graph)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_traversal_times_reject_bad_values(value: object) -> None:
    with pytest.raises(InvalidValueError, match="traversal time"):
        TraversalTimes({("a", "b"): value})  # type: ignore[dict-item]
