"""Priority ordering of the agents (Phase 2).

Methodology section 4: "Agents are ordered by priority (proximity to hazard, then mobility
class, with vulnerable agents given precedence)." The order is applied through the engine's
``Simulation(order_key=...)`` hook: a sort key evaluated once per timestep after the arrivals,
ties broken by the lower ``agent_id`` (DD-012). Because every agent decides in that order, it
is also the order in which coordinated agents plan and claim the reservation table.

* ``vulnerable_first(agent)``: mobility class only (vulnerable = 1 first).
* ``PriorityOrder(graph, view, clock)``: proximity to the hazard first, then mobility class.

Proximity is the straight-line distance from the agent's node to the nearest end node of a
road that the given ``WorldView`` reports as hazardous (``risk > 0``); ``math.inf`` while no
road is hazardous. Hazard is read through the view only (DD-006); the graph is used for its
roads and positions.

Full reference documentation: ``coordination/priority.txt``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from agents.base import Agent
from env.graph import InvalidValueError, NodeId, RoadGraph
from search.world_view import WorldView


def vulnerable_first(agent: Agent) -> int:
    """Sort key that puts vulnerable agents (``mobility_class`` 1) before the others."""
    return -agent.mobility_class


class PriorityOrder:
    """Sort key ``agent -> (distance to the hazard, -mobility_class)``: nearest first.

    The set of hazardous nodes is read from the view once per clock value (``clock()``), and
    the distance of each node is cached for that clock value, so the key is cheap to evaluate
    for every agent of a timestep.
    """

    def __init__(self, graph: RoadGraph, view: WorldView, clock: Callable[[], int]) -> None:
        """Create the key.

        Args:
            graph: The road graph (its roads and node positions are used).
            view: Where the hazard is read from (for example ``TrueWorldView(env)``).
            clock: Returns the current simulation clock (for example ``lambda: env.time``);
                the hazard is re-read whenever its value changes.

        Raises:
            InvalidValueError: If an argument has the wrong type.
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if not isinstance(view, WorldView):
            raise InvalidValueError(f"view must be a WorldView, got {view!r}")
        if not callable(clock):
            raise InvalidValueError(f"clock must be callable, got {clock!r}")
        self._graph = graph
        self._view = view
        self._clock = clock
        self._cached_at: int | None = None
        self._hazard_nodes: tuple[NodeId, ...] = ()
        self._distance: dict[NodeId, float] = {}

    def __repr__(self) -> str:
        return f"PriorityOrder(map={self._graph.name!r})"

    def _refresh(self) -> None:
        """Re-read the hazardous roads from the view if the clock has moved."""
        now = self._clock()
        if now == self._cached_at:
            return
        nodes: dict[NodeId, None] = {}
        for u, v in self._graph.edges():
            if self._view.risk(u, v) > 0.0:
                nodes[u] = None
                nodes[v] = None
        self._hazard_nodes = tuple(nodes)
        self._distance = {}
        self._cached_at = now

    def hazard_distance(self, node: NodeId) -> float:
        """Straight-line distance from ``node`` to the nearest end of a hazardous road.

        ``math.inf`` if no road is hazardous; 0.0 at the end of a hazardous road.
        """
        self._refresh()
        value = self._distance.get(node)
        if value is None:
            value = min(
                (self._graph.euclidean(node, h) for h in self._hazard_nodes), default=math.inf
            )
            self._distance[node] = value
        return value

    def __call__(self, agent: Agent) -> tuple[float, int]:
        """The sort key of ``agent``: ``(hazard_distance(agent.node), -agent.mobility_class)``."""
        return (self.hazard_distance(agent.node), -agent.mobility_class)
