"""Route search: BFS, UCS and A* with one shared signature (Phase 1, step 3).

    fn(graph, start, goals, view, params) -> SearchResult

All three read the world only through the ``WorldView`` (never hazard or occupancy from the
graph), treat a road as unusable when ``view.is_blocked`` says so, and report the cost of the
path they found under ``search.cost.edge_cost``, so their results are directly comparable.

``nodes_expanded`` means the same thing for all three: the number of nodes taken off the
frontier and expanded (their neighbours generated). Stale or duplicate heap entries are not
counted, and neither is the goal node that ends the search (it is taken off the frontier but
not expanded).

Full reference documentation: ``search/algorithms.txt``.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from env.graph import InvalidValueError, NodeId, RoadGraph, UnknownNodeError
from search.cost import CostParams, edge_cost, path_cost
from search.world_view import WorldView


@dataclass(frozen=True)
class SearchResult:
    """Outcome of one search.

    Attributes:
        path: Node ids from the start to the reached goal (both included), or ``None`` if no
            goal can be reached.
        cost: Cost of ``path`` under ``edge_cost`` (for BFS too); ``math.inf`` if no path.
        nodes_expanded: Number of nodes taken off the frontier and expanded (see the module
            docstring).
        goal: The goal that was reached (the last node of ``path``), or ``None``.
    """

    path: list[NodeId] | None
    cost: float
    nodes_expanded: int
    goal: NodeId | None

    @property
    def found(self) -> bool:
        """True if a path to a goal was found."""
        return self.path is not None


# The shared signature of bfs, ucs and astar (and of any planner that replaces them).
SearchFunction = Callable[
    [RoadGraph, NodeId, Iterable[NodeId] | None, WorldView, CostParams], SearchResult
]


def _prepare(
    graph: RoadGraph,
    start: NodeId,
    goals: Iterable[NodeId] | None,
    view: WorldView,
    params: CostParams,
) -> tuple[NodeId, ...]:
    """Validate the arguments of a search and return the goals, de-duplicated, in order."""
    if not isinstance(graph, RoadGraph):
        raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
    if not isinstance(view, WorldView):
        raise InvalidValueError(
            f"view must be a WorldView (risk, congestion and is_blocked methods), got {view!r}"
        )
    if not isinstance(params, CostParams):
        raise InvalidValueError(f"params must be a CostParams, got {params!r}")
    if not graph.has_node(start):
        raise UnknownNodeError(f"unknown start node {start!r} in map {graph.name!r}")

    if goals is None:
        goal_nodes = graph.shelters()
    elif isinstance(goals, str):
        raise InvalidValueError(
            f"goals must be an iterable of node ids, not the string {goals!r}; "
            f"use [{goals!r}] for a single goal"
        )
    else:
        goal_nodes = list(goals)
    if not goal_nodes:
        raise InvalidValueError(
            "no goals to search for"
            + (f": map {graph.name!r} has no shelters" if goals is None else "")
        )
    for goal in goal_nodes:
        if not graph.has_node(goal):
            raise UnknownNodeError(f"unknown goal node {goal!r} in map {graph.name!r}")
    return tuple(dict.fromkeys(goal_nodes))


def _reconstruct(parents: dict[NodeId, NodeId | None], node: NodeId) -> list[NodeId]:
    """Follow ``parents`` back from ``node`` and return the path from the start to ``node``."""
    path = [node]
    parent = parents[node]
    while parent is not None:
        path.append(parent)
        parent = parents[parent]
    path.reverse()
    return path


def straight_line_heuristic(graph: RoadGraph, node: NodeId, goals: Iterable[NodeId]) -> float:
    """A* heuristic: straight-line distance from ``node`` to the closest of ``goals``.

    Admissible and consistent for ``edge_cost``: it comes from a metric, and every edge cost
    is >= the road length, which is >= the straight-line distance between its endpoints.

    Raises:
        InvalidValueError: If ``goals`` is empty.
        UnknownNodeError: If ``node`` or a goal is not in the graph.
    """
    distances = [graph.euclidean(node, goal) for goal in goals]
    if not distances:
        raise InvalidValueError("no goals to measure the distance to")
    return min(distances)


def _best_first(
    graph: RoadGraph,
    start: NodeId,
    goal_set: frozenset[NodeId],
    view: WorldView,
    params: CostParams,
    heuristic: Callable[[NodeId], float],
) -> SearchResult:
    """Best-first search on ``f = g + heuristic`` with a closed set (UCS when heuristic is 0)."""
    best_g: dict[NodeId, float] = {start: 0.0}
    parents: dict[NodeId, NodeId | None] = {start: None}
    closed: set[NodeId] = set()
    counter = 0  # insertion order: breaks ties in f, so the heap never compares node ids
    frontier: list[tuple[float, int, NodeId]] = [(heuristic(start), counter, start)]
    expanded = 0

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node in closed:
            continue  # stale entry: this node was already expanded through a cheaper one
        if node in goal_set:
            return SearchResult(_reconstruct(parents, node), best_g[node], expanded, node)
        closed.add(node)
        expanded += 1
        g = best_g[node]
        for neighbour in graph.neighbors(node):
            if neighbour in closed or view.is_blocked(node, neighbour):
                continue
            new_g = g + edge_cost(graph, node, neighbour, view, params)
            if new_g < best_g.get(neighbour, math.inf):
                best_g[neighbour] = new_g
                parents[neighbour] = node
                counter += 1
                heapq.heappush(frontier, (new_g + heuristic(neighbour), counter, neighbour))
    return SearchResult(None, math.inf, expanded, None)


def bfs(
    graph: RoadGraph,
    start: NodeId,
    goals: Iterable[NodeId] | None,
    view: WorldView,
    params: CostParams,
) -> SearchResult:
    """Breadth-first search: the path with the fewest roads to any goal.

    Cost is ignored while searching (only ``view.is_blocked`` is consulted); the cost of the
    path that was found is reported so the result is comparable with ``ucs`` and ``astar``.

    Args:
        graph: The road graph (used for topology and lengths only).
        start: Node to start from.
        goals: Node ids to reach; ``None`` means ``graph.shelters()``.
        view: The planner's view of the world.
        params: Cost weights, used only to cost the path that was found.

    Returns:
        A ``SearchResult``; ``path`` is ``None`` if no goal can be reached.

    Raises:
        InvalidValueError: If ``goals`` is empty (or ``None`` on a map without shelters) or a
            string, an argument has the wrong type, or the view returns a congestion or risk
            outside [0, 1] for a road of the path that was found.
        UnknownNodeError: If ``start`` or a goal is not in the graph.
    """
    goal_set = frozenset(_prepare(graph, start, goals, view, params))
    parents: dict[NodeId, NodeId | None] = {start: None}
    frontier: deque[NodeId] = deque([start])
    expanded = 0

    while frontier:
        node = frontier.popleft()
        if node in goal_set:
            path = _reconstruct(parents, node)
            return SearchResult(path, path_cost(graph, path, view, params), expanded, node)
        expanded += 1
        for neighbour in graph.neighbors(node):
            if neighbour in parents or view.is_blocked(node, neighbour):
                continue
            parents[neighbour] = node
            frontier.append(neighbour)
    return SearchResult(None, math.inf, expanded, None)


def ucs(
    graph: RoadGraph,
    start: NodeId,
    goals: Iterable[NodeId] | None,
    view: WorldView,
    params: CostParams,
) -> SearchResult:
    """Uniform-cost search (Dijkstra on ``edge_cost``): the cheapest path to any goal.

    Arguments and errors are those of ``bfs``, except that the view's congestion and risk
    are checked for every road the search looks at, not only for the roads of the result.

    Returns:
        A ``SearchResult`` for the cheapest reachable goal; ``path`` is ``None`` if no goal
        can be reached.
    """
    goal_set = frozenset(_prepare(graph, start, goals, view, params))
    return _best_first(graph, start, goal_set, view, params, lambda node: 0.0)


def astar(
    graph: RoadGraph,
    start: NodeId,
    goals: Iterable[NodeId] | None,
    view: WorldView,
    params: CostParams,
) -> SearchResult:
    """A* search on ``edge_cost`` with the straight-line heuristic to the GIVEN goals.

    ``h(n)`` is the smallest ``graph.euclidean(n, goal)`` over ``goals`` (not over all
    shelters, which keeps it tight when some shelters are closed). The heuristic is
    consistent, so a node's cost is final the first time it leaves the frontier and the
    closed set never has to reopen a node. Arguments and errors are those of ``ucs``.

    Returns:
        A ``SearchResult`` with the same cost as ``ucs`` (the cheapest reachable goal);
        ``path`` is ``None`` if no goal can be reached.
    """
    goal_nodes = _prepare(graph, start, goals, view, params)
    h_cache: dict[NodeId, float] = {}

    def heuristic(node: NodeId) -> float:
        value = h_cache.get(node)
        if value is None:
            value = straight_line_heuristic(graph, node, goal_nodes)
            h_cache[node] = value
        return value

    return _best_first(graph, start, frozenset(goal_nodes), view, params, heuristic)
