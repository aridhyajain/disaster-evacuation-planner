"""Space-time A* over ``(node, timestep)`` states with a reservation table (Phase 2).

Cooperative A* (methodology section 4): an agent searches a time-expanded state space in which
a state is ``(node, t)`` and waiting is a legal action. A move from ``(u, t)`` to
``(v, t + T)``, with ``T = traversal_time(u, v)``, is allowed only if the reservation table
has room on road ``u — v`` for every timestep ``t .. t + T - 1`` (DD-012). Roads the
``WorldView`` calls blocked are skipped (DD-008), moves are costed with ``edge_cost``
(DD-007), and the heuristic is ``straight_line_heuristic`` to the goals of the search
(DD-009), which stays admissible and consistent because a wait costs ``wait_cost >= 0``.

This is a SEPARATE function, not a ``reservations`` parameter of ``bfs`` / ``ucs`` / ``astar``
(DD-011). It returns a ``SpaceTimeResult``, a ``SearchResult`` that also carries the timing
of the plan (DD-025):

    path        the nodes visited, in order (no node repeated to express waiting)
    arrivals    arrivals[i] = clock at which the agent stands at path[i]
    departures  departures[i] = clock at which it enters the road path[i] -> path[i + 1]
    cost        edge_cost summed over the roads of the path (as for the Phase 1 planners)

Waiting at ``path[i]`` lasts ``departures[i] - arrivals[i]`` timesteps.

Full reference documentation: ``search/space_time.txt``.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Integral, Real

from coordination.reservation import ReservationTable
from env.environment import Environment
from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph, UnknownEdgeError, edge_key
from search.algorithms import SearchResult, _prepare, straight_line_heuristic
from search.cost import CostParams, edge_cost
from search.world_view import WorldView

# A time-expanded search state: (node, canonical timestep), see ``space_time_astar``.
State = tuple[NodeId, int]


@dataclass(frozen=True)
class SpaceTimeResult(SearchResult):
    """A ``SearchResult`` with the timing of the plan.

    Attributes (in addition to ``path``, ``cost``, ``nodes_expanded`` and ``goal``):
        start_time: The clock at which the search started (the agent stands at ``path[0]``).
        arrivals: ``arrivals[i]`` is the clock at which the agent stands at ``path[i]``;
            ``arrivals[0] == start_time``. Empty if no path was found.
        departures: ``departures[i]`` is the clock at which the agent enters the road from
            ``path[i]`` to ``path[i + 1]`` (one entry fewer than ``path``). Empty if no path.
        wait_steps: Planned waiting in timesteps, ``sum(departures[i] - arrivals[i])``.
        search_cost: The objective the search minimised: ``cost + wait_cost * wait_steps``;
            ``math.inf`` if no path.

    ``cost`` keeps the meaning of DD-011: ``edge_cost`` summed over the roads of ``path``.
    """

    start_time: int
    arrivals: tuple[int, ...]
    departures: tuple[int, ...]
    wait_steps: int
    search_cost: float

    @property
    def arrival_time(self) -> int | None:
        """The clock at which the goal is reached, or ``None`` if no path was found."""
        return self.arrivals[-1] if self.arrivals else None

    def crossings(self) -> list[tuple[NodeId, NodeId, int, int]]:
        """``(u, v, start, duration)`` of every road crossing of the plan, in order.

        ``start`` is the departure clock and ``duration`` the traversal time, so the crossing
        occupies the road in the timesteps ``start .. start + duration - 1``.
        """
        if self.path is None:
            return []
        return [
            (self.path[i], self.path[i + 1], self.departures[i],
             self.arrivals[i + 1] - self.departures[i])
            for i in range(len(self.path) - 1)
        ]


class TraversalTimes:
    """The traversal time of every road, as a callable ``(u, v) -> int``.

    Built once from an ``Environment`` (``from_environment``) so that agents and searches get
    the static timing of the roads without holding the environment itself (DD-016).
    """

    def __init__(self, times: dict[EdgeKey, int]) -> None:
        """Wrap a mapping ``edge_key -> traversal time`` (each an int >= 1).

        Raises:
            InvalidValueError: If a time is not an int >= 1.
        """
        for key, value in times.items():
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise InvalidValueError(
                    f"traversal time of road {key!r} must be an int >= 1, got {value!r}"
                )
        self._times: dict[EdgeKey, int] = {key: int(value) for key, value in times.items()}

    @classmethod
    def from_environment(cls, env: Environment) -> TraversalTimes:
        """Copy ``env.traversal_time`` for every road of ``env.graph``."""
        if not isinstance(env, Environment):
            raise InvalidValueError(f"env must be an Environment, got {env!r}")
        return cls({key: env.traversal_time(*key) for key in env.graph.edges()})

    def __repr__(self) -> str:
        return f"TraversalTimes(roads={len(self._times)})"

    def __call__(self, u: NodeId, v: NodeId) -> int:
        """Timesteps needed to cross road ``u — v``.

        Raises:
            UnknownEdgeError: If the road is not known.
        """
        try:
            return self._times[edge_key(u, v)]
        except KeyError:
            raise UnknownEdgeError(f"no traversal time for road ({u!r}, {v!r})") from None


def _check_time(value: object) -> int:
    """Return a traversal time as an int, or raise ``InvalidValueError`` unless it is >= 1."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise InvalidValueError(f"traversal_time must return an int >= 1, got {value!r}")
    return int(value)


def space_time_astar(
    graph: RoadGraph,
    start: NodeId,
    goals: Iterable[NodeId] | None,
    view: WorldView,
    params: CostParams,
    *,
    reservations: ReservationTable,
    traversal_time: Callable[[NodeId, NodeId], int],
    start_time: int,
    wait_cost: float,
) -> SpaceTimeResult:
    """Cheapest time-expanded route from ``(start, start_time)`` to any goal.

    The search minimises ``sum(edge_cost) + wait_cost * (timesteps spent waiting)``. A road
    is usable at clock ``t`` if the view does not call it blocked and
    ``reservations.can_cross(u, v, t, traversal_time(u, v))``. A goal is reached when a
    state whose node is a goal leaves the frontier (as in the Phase 1 searches).

    FINITE STATE SPACE: let ``L = max(start_time, reservations.end_time())``. From clock
    ``L`` on nothing is reserved and the view does not change during the call, so every
    clock ``>= L`` offers the same moves; all such states are merged into the canonical
    state ``(node, L)`` (keeping the real clock of the cheapest way found to it), and waiting
    is only generated before ``L``. The search therefore always terminates, and "no path"
    means that no goal can be reached at any time, not that a horizon was too short.

    ``nodes_expanded`` counts the ``(node, timestep)`` states taken off the frontier and
    expanded, each at most once; the goal state that ends the search is not counted (DD-010).

    Args:
        graph: The road graph, for topology, road lengths and positions only.
        start: Node the agent stands at.
        goals: Node ids to reach; ``None`` means ``graph.shelters()``.
        view: The agent's view of the world (risk, congestion, blocked roads).
        params: Weights of the cost function.
        reservations: The shared reservation table (read only; nothing is reserved here).
        traversal_time: ``(u, v) -> int >= 1``, e.g. ``TraversalTimes.from_environment(env)``.
        start_time: The current clock (int >= 0).
        wait_cost: Cost of waiting one timestep (finite number >= 0), in the length units of
            ``edge_cost``.

    Returns:
        A ``SpaceTimeResult``; ``path`` is ``None`` (``cost`` and ``search_cost`` infinite) if
        no goal can be reached.

    Raises:
        InvalidValueError: For an argument of the wrong type or out of range, empty
            ``goals``, a traversal time that is not an int >= 1, or a view value outside
            [0, 1].
        UnknownNodeError: If ``start`` or a goal is not in the graph.
    """
    goal_nodes = _prepare(graph, start, goals, view, params)
    if not isinstance(reservations, ReservationTable):
        raise InvalidValueError(f"reservations must be a ReservationTable, got {reservations!r}")
    if not callable(traversal_time):
        raise InvalidValueError(f"traversal_time must be callable, got {traversal_time!r}")
    if isinstance(start_time, bool) or not isinstance(start_time, Integral) or start_time < 0:
        raise InvalidValueError(f"start_time must be an int >= 0, got {start_time!r}")
    if (
        isinstance(wait_cost, bool)
        or not isinstance(wait_cost, Real)
        or not math.isfinite(wait_cost)
        or wait_cost < 0
    ):
        raise InvalidValueError(f"wait_cost must be a finite number >= 0, got {wait_cost!r}")
    start_time = int(start_time)
    wait_cost = float(wait_cost)
    goal_set = frozenset(goal_nodes)
    horizon = max(start_time, reservations.end_time())

    h_cache: dict[NodeId, float] = {}

    def heuristic(node: NodeId) -> float:
        value = h_cache.get(node)
        if value is None:
            value = straight_line_heuristic(graph, node, goal_nodes)
            h_cache[node] = value
        return value

    def canonical(node: NodeId, t: int) -> State:
        return (node, min(t, horizon))

    start_state = canonical(start, start_time)
    best_g: dict[State, float] = {start_state: 0.0}
    edge_g: dict[State, float] = {start_state: 0.0}
    clock: dict[State, int] = {start_state: start_time}
    parents: dict[State, State | None] = {start_state: None}
    closed: set[State] = set()
    counter = 0  # insertion order: FIFO tie-break in f, so states are never compared
    frontier: list[tuple[float, int, State]] = [(heuristic(start), counter, start_state)]
    expanded = 0

    def relax(state: State, parent: State, g: float, cost_of_edges: float, t: int) -> None:
        nonlocal counter
        if state in closed or g >= best_g.get(state, math.inf):
            return
        best_g[state] = g
        edge_g[state] = cost_of_edges
        clock[state] = t
        parents[state] = parent
        counter += 1
        heapq.heappush(frontier, (g + heuristic(state[0]), counter, state))

    while frontier:
        _, _, state = heapq.heappop(frontier)
        if state in closed:
            continue  # stale entry: this state was already expanded through a cheaper one
        node = state[0]
        if node in goal_set:
            return _result(state, parents, clock, edge_g, best_g, expanded, start_time)
        closed.add(state)
        expanded += 1
        g = best_g[state]
        g_edges = edge_g[state]
        t = clock[state]
        if t < horizon:  # waiting can only help while something is still reserved
            relax(canonical(node, t + 1), state, g + wait_cost, g_edges, t + 1)
        for neighbour in graph.neighbors(node):
            if view.is_blocked(node, neighbour):
                continue
            duration = _check_time(traversal_time(node, neighbour))
            if not reservations.can_cross(node, neighbour, t, duration):
                continue
            step = edge_cost(graph, node, neighbour, view, params)
            arrival = t + duration
            relax(canonical(neighbour, arrival), state, g + step, g_edges + step, arrival)
    return SpaceTimeResult(
        path=None, cost=math.inf, nodes_expanded=expanded, goal=None, start_time=start_time,
        arrivals=(), departures=(), wait_steps=0, search_cost=math.inf,
    )


def _result(
    goal_state: State,
    parents: dict[State, State | None],
    clock: dict[State, int],
    edge_g: dict[State, float],
    best_g: dict[State, float],
    expanded: int,
    start_time: int,
) -> SpaceTimeResult:
    """Turn the parent chain ending at ``goal_state`` into a ``SpaceTimeResult``."""
    chain: list[State] = []
    state: State | None = goal_state
    while state is not None:
        chain.append(state)
        state = parents[state]
    chain.reverse()

    path = [chain[0][0]]
    arrivals = [clock[chain[0]]]
    departures: list[int] = []
    for previous, current in zip(chain, chain[1:]):
        if current[0] == previous[0]:
            continue  # a wait: the agent stays where it is
        departures.append(clock[previous])
        path.append(current[0])
        arrivals.append(clock[current])
    waits = sum(d - a for d, a in zip(departures, arrivals))
    return SpaceTimeResult(
        path=path,
        cost=edge_g[goal_state],
        nodes_expanded=expanded,
        goal=goal_state[0],
        start_time=start_time,
        arrivals=tuple(arrivals),
        departures=tuple(departures),
        wait_steps=waits,
        search_cost=best_g[goal_state],
    )
