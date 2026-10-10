"""Run metrics: the collector fed by the simulation engine and the ``RunResult`` (Phase 1, step 4).

``MetricsCollector`` is told about arrivals, exposure and the state of every timestep by
``sim.engine.Simulation``; ``RunResult`` is the immutable, JSON-friendly summary of one run.
Metrics are not planning, so the collector reads the TRUE road graph directly (occupancy,
capacity), not a ``WorldView``.

The exact definition of every number is in ``eval/metrics.txt``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from agents.base import Agent, AgentStatus
from env.graph import InvalidValueError, NodeId, RoadGraph


@dataclass(frozen=True)
class RunResult:
    """Summary of one simulation run. Compared by value; ``to_dict`` is JSON-friendly.

    Attributes:
        n_agents: Number of agents in the run.
        n_arrived: Agents that reached a shelter.
        n_stranded: Agents whose status is ``STRANDED`` at the end of the run.
        pct_evacuated: ``100 * n_arrived / n_agents`` (0.0 without agents).
        pct_evacuated_before_cutoff: Percentage of agents with evacuation time <= ``cutoff``.
        mean_evacuation_time: Mean evacuation time of the arrived agents, in timesteps;
            ``None`` if nobody arrived.
        worst_evacuation_time: Largest evacuation time of the arrived agents; ``None`` if
            nobody arrived.
        peak_congestion: Max over roads and timesteps of ``min(1, occupancy / capacity)``.
        mean_congestion: Mean of the same quantity over the road-timesteps that had at least
            one agent on the road (0.0 if there were none).
        total_wait_steps: Agent-timesteps in which an AT_NODE agent did not get onto a road
            (its Move was refused because the road was full or blocked, or it returned Wait).
        max_waiting_agents: Largest number of agents waiting in the same timestep.
        shelter_loads: Shelter id -> number of agents that arrived there (every shelter of
            the map is listed).
        shelter_capacity_violations: Agents beyond capacity, summed over the shelters.
        total_plan_calls: Planner calls, summed over the agents.
        total_replan_events: Planner calls other than each agent's first one.
        replans_by_reason: ``total_replan_events`` split by trigger.
        total_nodes_expanded: ``nodes_expanded`` summed over all planner calls.
        mean_nodes_expanded_per_search: ``total_nodes_expanded / total_plan_calls``; ``None``
            if the planner was never called.
        mean_exposure: Mean over ALL agents of the cumulative hazard exposure.
        steps_run: Number of timesteps that were simulated.
        cutoff: The cutoff (in timesteps) used for ``pct_evacuated_before_cutoff``.
        seed: The scenario seed, if known.
        planner: The planner name, if known.
    """

    n_agents: int
    n_arrived: int
    n_stranded: int
    pct_evacuated: float
    pct_evacuated_before_cutoff: float
    mean_evacuation_time: float | None
    worst_evacuation_time: int | None
    peak_congestion: float
    mean_congestion: float
    total_wait_steps: int
    max_waiting_agents: int
    shelter_loads: dict[NodeId, int]
    shelter_capacity_violations: int
    total_plan_calls: int
    total_replan_events: int
    replans_by_reason: dict[str, int]
    total_nodes_expanded: int
    mean_nodes_expanded_per_search: float | None
    mean_exposure: float
    steps_run: int
    cutoff: int
    seed: int | None = None
    planner: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a plain dictionary that ``json.dumps`` accepts.

        The dictionaries inside are copies, so changing the returned value never changes
        the result.
        """
        return dataclasses.asdict(self)


class MetricsCollector:
    """Accumulates the raw numbers of one run. Fed by the simulation engine.

    The engine calls ``record_arrival`` when an agent reaches a shelter, ``record_exposure``
    for every agent on a road, and ``record_step`` once per timestep after the agents have
    moved. ``result`` turns what was collected into a ``RunResult``.
    """

    def __init__(
        self,
        graph: RoadGraph,
        agent_ids: Iterable[int],
        cutoff: int,
        seed: int | None = None,
        planner: str | None = None,
    ) -> None:
        """Create an empty collector.

        Args:
            graph: The TRUE road graph of the run (kept by reference; occupancy is read from
                it in ``record_step``).
            agent_ids: The ids of all agents of the run.
            cutoff: Timesteps; an agent with evacuation time <= cutoff counts as evacuated
                before the cutoff (int >= 0).
            seed: Scenario seed, copied into the result.
            planner: Planner name, copied into the result.

        Raises:
            InvalidValueError: For a wrong graph type, duplicate agent ids or a cutoff that
                is not an int >= 0.
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 0:
            raise InvalidValueError(f"cutoff must be an int >= 0, got {cutoff!r}")
        ids = list(agent_ids)
        if len(set(ids)) != len(ids):
            raise InvalidValueError("agent ids must be unique")
        self._graph = graph
        self._edges = graph.edges()  # topology is static, so list the roads once
        self._cutoff = cutoff
        self._seed = seed
        self._planner = planner
        self._exposure: dict[int, float] = {agent_id: 0.0 for agent_id in ids}
        self._arrivals: dict[int, tuple[int, NodeId]] = {}
        self._congestion_sum = 0.0
        self._congested_road_steps = 0
        self._peak_congestion = 0.0
        self._total_wait_steps = 0
        self._max_waiting = 0
        self._steps = 0

    # ------------------------------------------------------------------ fed by the engine

    def record_arrival(self, agent_id: int, time: int, shelter: NodeId) -> None:
        """Record that ``agent_id`` reached ``shelter`` with evacuation time ``time``.

        Raises:
            InvalidValueError: If the agent is unknown or has already arrived.
        """
        if agent_id not in self._exposure:
            raise InvalidValueError(f"unknown agent id {agent_id!r}")
        if agent_id in self._arrivals:
            raise InvalidValueError(f"agent {agent_id} has already arrived")
        self._arrivals[agent_id] = (time, shelter)

    def record_exposure(self, agent_id: int, hazard: float) -> None:
        """Add ``hazard`` (the level of the road the agent is on) to its cumulative exposure.

        Raises:
            InvalidValueError: If the agent is unknown.
        """
        if agent_id not in self._exposure:
            raise InvalidValueError(f"unknown agent id {agent_id!r}")
        self._exposure[agent_id] += hazard

    def record_step(self, waiting: Sequence[int]) -> None:
        """Record one timestep: road congestion (read from the graph now) and waiting agents.

        Args:
            waiting: Ids of the agents with a wait step in this timestep (AT_NODE agents that
                did not get onto a road: Move refused, or they returned Wait).
        """
        graph = self._graph
        for u, v in self._edges:
            occupancy = graph.occupancy(u, v)
            if occupancy > 0:
                congestion = min(1.0, occupancy / graph.capacity(u, v))
                self._congestion_sum += congestion
                self._congested_road_steps += 1
                if congestion > self._peak_congestion:
                    self._peak_congestion = congestion
        self._total_wait_steps += len(waiting)
        self._max_waiting = max(self._max_waiting, len(waiting))
        self._steps += 1

    # ------------------------------------------------------------------ reading

    @property
    def cutoff(self) -> int:
        """The cutoff in timesteps."""
        return self._cutoff

    @property
    def steps_recorded(self) -> int:
        """Number of ``record_step`` calls so far."""
        return self._steps

    def arrivals(self) -> dict[int, tuple[int, NodeId]]:
        """Agent id -> (evacuation time, shelter) for every agent that has arrived (a copy)."""
        return dict(self._arrivals)

    def exposure(self) -> dict[int, float]:
        """Agent id -> cumulative hazard exposure so far, for every agent (a copy)."""
        return dict(self._exposure)

    def result(self, agents: Iterable[Agent]) -> RunResult:
        """Build the ``RunResult`` from what was collected and the agents' own counters.

        Args:
            agents: The agents of the run (status and planning counters are read).

        Raises:
            InvalidValueError: If ``agents`` are not exactly the agents given at construction.
        """
        agent_list = sorted(agents, key=lambda agent: agent.agent_id)
        if [agent.agent_id for agent in agent_list] != sorted(self._exposure):
            raise InvalidValueError("agents do not match the agent ids of this collector")
        n_agents = len(agent_list)
        times = [time for time, _ in self._arrivals.values()]
        n_arrived = len(times)

        loads = {shelter: 0 for shelter in self._graph.shelters()}
        for _, shelter in self._arrivals.values():
            loads[shelter] = loads.get(shelter, 0) + 1
        violations = sum(
            max(0, load - self._graph.shelter_capacity(shelter)) for shelter, load in loads.items()
        )

        replans_by_reason: dict[str, int] = {}
        for agent in agent_list:
            for reason, count in agent.replans_by_reason.items():
                replans_by_reason[reason] = replans_by_reason.get(reason, 0) + count
        plan_calls = sum(agent.plan_calls for agent in agent_list)
        nodes_expanded = sum(agent.nodes_expanded_total for agent in agent_list)

        def percent(count: int) -> float:
            return 100.0 * count / n_agents if n_agents else 0.0

        return RunResult(
            n_agents=n_agents,
            n_arrived=n_arrived,
            n_stranded=sum(agent.status is AgentStatus.STRANDED for agent in agent_list),
            pct_evacuated=percent(n_arrived),
            pct_evacuated_before_cutoff=percent(sum(time <= self._cutoff for time in times)),
            mean_evacuation_time=sum(times) / n_arrived if n_arrived else None,
            worst_evacuation_time=max(times) if n_arrived else None,
            peak_congestion=self._peak_congestion,
            mean_congestion=(
                self._congestion_sum / self._congested_road_steps
                if self._congested_road_steps
                else 0.0
            ),
            total_wait_steps=self._total_wait_steps,
            max_waiting_agents=self._max_waiting,
            shelter_loads=loads,
            shelter_capacity_violations=violations,
            total_plan_calls=plan_calls,
            total_replan_events=sum(agent.replan_events for agent in agent_list),
            replans_by_reason=dict(sorted(replans_by_reason.items())),
            total_nodes_expanded=nodes_expanded,
            mean_nodes_expanded_per_search=nodes_expanded / plan_calls if plan_calls else None,
            mean_exposure=(
                sum(self._exposure[agent.agent_id] for agent in agent_list) / n_agents
                if n_agents
                else 0.0
            ),
            steps_run=self._steps,
            cutoff=self._cutoff,
            seed=self._seed,
            planner=self._planner,
        )
