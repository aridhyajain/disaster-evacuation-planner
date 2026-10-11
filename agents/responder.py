"""Emergency responder agent for hazard clearing and patrol (Phase 3).

Responders navigate the road network, identify blockages from beliefs or
received reports, move to affected road endpoints, clear hazards via
the ``ClearRoad`` action, and broadcast clearance reports.

Full reference documentation: ``agents/responder.txt``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from agents.base import Action, Agent, AgentStatus, Broadcast, ClearRoad, Move, Observation, Wait, _is_int
from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph, UnknownNodeError, edge_key
from search.algorithms import SearchFunction, astar
from search.cost import CostParams
from search.world_view import WorldView
from uncertainty.bayes_net import ResponderReport


class ResponderAgent(Agent):
    """An emergency responder agent that inspects and clears hazardous roads.

    Attributes:
        graph: The road network (topology and lengths).
        cleared_count: Number of successful ClearRoad actions executed.
        targets: List of road keys known or reported to need clearing.

    A responder is not an evacuee (``counts_as_evacuee`` is False, DD-038): the engine never
    marks it ARRIVED, a run ends without it and the ``RunResult`` does not count it.
    """

    counts_as_evacuee = False

    def __init__(
        self,
        agent_id: int,
        start_node: NodeId,
        graph: RoadGraph,
        view: WorldView,
        planner: SearchFunction = astar,
        params: CostParams = CostParams(),
        targets: Iterable[EdgeKey] | None = None,
        can_broadcast: bool = True,
    ) -> None:
        """Initialize responder agent.

        Args:
            agent_id: Unique int >= 0.
            start_node: Node of graph where the agent begins.
            graph: Road network topology.
            view: WorldView for navigation risk and blockage queries.
            planner: Search function (defaults to astar).
            params: Cost function weights.
            targets: Optional initial road keys queued for clearing.
            can_broadcast: Whether to broadcast ResponderReports after clearing.
        """
        super().__init__(agent_id, start_node, view, mobility_class=0)
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if not graph.has_node(start_node):
            raise UnknownNodeError(f"unknown start node {start_node!r} in map {graph.name!r}")
        if not callable(planner):
            raise InvalidValueError(f"planner must be a search function, got {planner!r}")
        if not isinstance(params, CostParams):
            raise InvalidValueError(f"params must be a CostParams, got {params!r}")

        self._graph = graph
        self._planner = planner
        self._params = params
        self._can_broadcast = bool(can_broadcast)
        self._targets: list[EdgeKey] = [edge_key(*k) for k in targets] if targets else []
        self._time = 0
        self._plan: list[NodeId] | None = None
        self._pending_broadcast: Any | None = None
        self.cleared_count: int = 0
        self.cleared_edges: list[EdgeKey] = []

    @property
    def graph(self) -> RoadGraph:
        return self._graph

    @property
    def targets(self) -> tuple[EdgeKey, ...]:
        return tuple(self._targets)

    def add_target(self, u: NodeId, v: NodeId) -> None:
        """Queue a road to be inspected and cleared."""
        key = edge_key(u, v)
        if key not in self._targets:
            self._targets.append(key)

    def perceive(self, obs: Observation) -> None:
        """Sensor phase: take in clock, position, and received reports."""
        self._time = obs.time
        self.node = obs.node

        # Scan incoming messages for blockage reports or sensor alerts
        for msg in obs.messages:
            payload = getattr(msg, "payload", msg)
            if isinstance(payload, dict):
                edge = payload.get("blocked_edge") or payload.get("edge")
                if edge and isinstance(edge, tuple) and len(edge) == 2:
                    self.add_target(*edge)

        # Ingest sensor reports
        for s in obs.sensor_reports:
            if getattr(s, "blocked", False):
                self.add_target(*s.edge)

    def decide(self) -> None:
        """Decision phase: select target and compute path."""
        if self.status not in (AgentStatus.AT_NODE, AgentStatus.STRANDED):
            return

        # If adjacent to a target edge that is believed blocked, ready to clear
        for nbr in self._graph.neighbors(self.node):
            k = edge_key(self.node, nbr)
            if k in self._targets:
                # Target is immediately reachable
                self._plan = None
                return

        # Otherwise find a route to an endpoint of one of our targets
        valid_goals: set[NodeId] = set()
        for u, v in self._targets:
            valid_goals.add(u)
            valid_goals.add(v)

        if not valid_goals:
            self._plan = None
            return

        # Search path to the nearest target endpoint
        result = self._planner(
            self._graph, self.node, valid_goals, self.view, self._params
        )
        self.plan_calls += 1
        self.nodes_expanded_total += result.nodes_expanded

        if result.path is not None and len(result.path) > 1:
            self._plan = list(result.path)
            self.status = AgentStatus.AT_NODE
        else:
            self._plan = None

    def act(self) -> Action:
        """Actuator phase: clear, broadcast, move, or wait."""
        if self.status is not AgentStatus.AT_NODE:
            return Wait()

        # If we have a pending broadcast from a recent clear, send it
        if self._pending_broadcast is not None and self._can_broadcast:
            msg = self._pending_broadcast
            self._pending_broadcast = None
            return Broadcast(message=msg)

        # Check if adjacent to a target road that can be cleared
        for nbr in self._graph.neighbors(self.node):
            k = edge_key(self.node, nbr)
            if k in self._targets:
                self._targets.remove(k)
                self.cleared_count += 1
                self.cleared_edges.append(k)
                if self._can_broadcast:
                    self._pending_broadcast = ResponderReport(edge=k, blocked=False, cleared=True)
                return ClearRoad(target=nbr)

        # Otherwise follow plan if available
        if self._plan and len(self._plan) > 1 and self._plan[0] == self.node:
            next_node = self._plan[1]
            if not self.view.is_blocked(self.node, next_node):
                self._plan.pop(0)
                return Move(target=next_node)

        return Wait()

