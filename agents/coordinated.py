"""The coordinated evacuee: space-time plans, reservations and shelter places (Phase 2).

``CoordinatedAgent`` implements cooperative A* (methodology section 4) inside the Phase 1
agent cycle:

* ``decide()`` is where planning happens. When a replan is needed the agent first gives back
  everything it holds (its future road slots and its shelter place), asks the shelter registry
  which shelters are open, runs ``space_time_astar`` against the shared ``ReservationTable``
  and then reserves the road slots of every crossing of the new plan and a place at its goal
  shelter. Agents decide in acting order (``Simulation(order_key=...)``), so the acting order
  is the priority order in which plans claim the network.
* ``act()`` follows the plan's TIMING: it returns a deliberate ``Wait`` until the planned
  departure clock and then ``Move`` to the next node of the plan.

The position on the plan is a step index that advances when the agent arrives where its last
Move was going, not ``plan.index(node)`` (a space-time plan may visit a node twice).

Replan triggers (methodology section 7), each reported as its own reason string:

    "no_plan"         no plan yet, or the last attempt found none (periodic retry when
                      stranded, as in Phase 1, DD-017 / DD-020)
    "off_plan"        the agent is not where its plan says (should not happen)
    "road_blocked"    ANY remaining road of the plan is blocked in the agent's view
    "shelter_closed"  the agent no longer holds a place at the goal of its plan
    "off_schedule"    the planned departure clock has passed (entry was refused)

Reservations are first come, first served and are never taken away by another agent (DD-028),
so "a higher-priority agent invalidates its reservation" cannot happen and has no trigger.

WHERE THE AGENT READS THE WORLD: as for ``EvacueeAgent``, hazard, congestion and blocked roads
come only from the ``WorldView``; the ``RoadGraph`` is for topology, lengths and positions.

Full reference documentation: ``agents/coordinated.txt``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from numbers import Real

from agents.base import Action, Agent, AgentStatus, Move, Observation, Wait, _is_int
from agents.evacuee import REASON_NO_PLAN, REASON_OFF_PLAN, REASON_ROAD_BLOCKED, ReplanRecord
from agents.shelter import ShelterRegistry
from coordination.reservation import ReservationTable
from env.graph import InvalidValueError, NodeId, RoadGraph, UnknownNodeError
from search.cost import CostParams
from search.space_time import SpaceTimeResult, space_time_astar
from search.world_view import WorldView

REASON_SHELTER_CLOSED = "shelter_closed"
REASON_OFF_SCHEDULE = "off_schedule"


class CoordinatedAgent(Agent):
    """An evacuee that plans in space and time and reserves what it will use.

    Attributes (in addition to those of ``Agent``):
        failed_plan_calls: Planner calls that found no route.
        no_shelter_attempts: Planning attempts that found every allowed shelter full; the
            planner is not called then, so they are not planner calls (DD-028).
        replan_log: One ``ReplanRecord`` per replan event, oldest first.
    """

    supports_shelter_admission = True

    def __init__(
        self,
        agent_id: int,
        start_node: NodeId,
        graph: RoadGraph,
        view: WorldView,
        reservations: ReservationTable,
        shelters: ShelterRegistry,
        traversal_time: Callable[[NodeId, NodeId], int],
        wait_cost: float,
        params: CostParams = CostParams(),
        goals: Iterable[NodeId] | None = None,
        mobility_class: int = 0,
        retry_interval: int = 5,
    ) -> None:
        """Create a coordinated evacuee standing at ``start_node``.

        Args:
            agent_id: Unique int >= 0.
            start_node: The node of ``graph`` the agent starts at.
            graph: The road graph, for topology, lengths and positions ONLY.
            view: The agent's ``WorldView``.
            reservations: The ``ReservationTable`` shared by all coordinated agents.
            shelters: The ``ShelterRegistry`` shared by all coordinated agents (the same one
                must be passed to ``Simulation(shelters=...)``).
            traversal_time: ``(u, v) -> int >= 1``, e.g. ``TraversalTimes.from_environment``.
            wait_cost: Cost of waiting one timestep (finite number >= 0); see DD-026.
            params: Weights of the cost function.
            goals: The shelters the agent may use; ``None`` means all of them.
            mobility_class: 0 = normal, 1 = vulnerable.
            retry_interval: A stranded agent tries again every this many timesteps (>= 1).

        Raises:
            InvalidValueError: For an argument of the wrong type or out of range, empty
                ``goals`` or a goal that is not a shelter of the registry.
            UnknownNodeError: If ``start_node`` is not in ``graph``.
        """
        super().__init__(agent_id, start_node, view, mobility_class)
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if not graph.has_node(start_node):
            raise UnknownNodeError(f"unknown start node {start_node!r} in map {graph.name!r}")
        if not isinstance(reservations, ReservationTable):
            raise InvalidValueError(f"reservations must be a ReservationTable, got {reservations!r}")
        if not isinstance(shelters, ShelterRegistry):
            raise InvalidValueError(f"shelters must be a ShelterRegistry, got {shelters!r}")
        if not callable(traversal_time):
            raise InvalidValueError(f"traversal_time must be callable, got {traversal_time!r}")
        if (
            isinstance(wait_cost, bool)
            or not isinstance(wait_cost, Real)
            or not math.isfinite(wait_cost)
            or wait_cost < 0
        ):
            raise InvalidValueError(f"wait_cost must be a finite number >= 0, got {wait_cost!r}")
        if not isinstance(params, CostParams):
            raise InvalidValueError(f"params must be a CostParams, got {params!r}")
        if not _is_int(retry_interval) or retry_interval < 1:
            raise InvalidValueError(f"retry_interval must be an int >= 1, got {retry_interval!r}")
        if goals is None:
            goal_nodes = None
        elif isinstance(goals, str):
            raise InvalidValueError(
                f"goals must be an iterable of shelter ids, not the string {goals!r}; "
                f"use [{goals!r}] for a single goal"
            )
        else:
            goal_nodes = tuple(dict.fromkeys(goals))
            if not goal_nodes:
                raise InvalidValueError("goals is empty; use None for all shelters")
            for goal in goal_nodes:
                if not shelters.is_shelter(goal):
                    raise InvalidValueError(f"goal {goal!r} is not a shelter of the registry")

        self._graph = graph
        self._reservations = reservations
        self._shelters = shelters
        self._traversal_time = traversal_time
        self._wait_cost = float(wait_cost)
        self._params = params
        self._goals: tuple[NodeId, ...] | None = goal_nodes
        self._retry_interval = int(retry_interval)
        self._plan: SpaceTimeResult | None = None
        self._step = 0  # index into the plan's path of the node the agent stands at
        self._pending: int | None = None  # path index the last Move was heading for
        self._time = 0  # the clock of the latest observation
        self._retry_at = 0
        self.failed_plan_calls: int = 0
        self.no_shelter_attempts: int = 0
        self.replan_log: list[ReplanRecord] = []

    # ------------------------------------------------------------------ read-only state

    @property
    def graph(self) -> RoadGraph:
        """The road graph (topology, lengths and positions only)."""
        return self._graph

    @property
    def reservations(self) -> ReservationTable:
        """The shared reservation table."""
        return self._reservations

    @property
    def shelters(self) -> ShelterRegistry:
        """The shared shelter registry."""
        return self._shelters

    @property
    def params(self) -> CostParams:
        """The weights of the cost function."""
        return self._params

    @property
    def wait_cost(self) -> float:
        """Cost of waiting one timestep."""
        return self._wait_cost

    @property
    def goals(self) -> tuple[NodeId, ...] | None:
        """The shelters the agent may use; ``None`` means all."""
        return self._goals

    @property
    def retry_interval(self) -> int:
        """Timesteps between two planning attempts of a stranded agent."""
        return self._retry_interval

    @property
    def time(self) -> int:
        """The clock of the latest observation (0 before the first one)."""
        return self._time

    @property
    def plan(self) -> SpaceTimeResult | None:
        """The current space-time plan (path and timing), or ``None``."""
        return self._plan

    @property
    def step_index(self) -> int:
        """Index into ``plan.path`` of the node the agent stands at (0 without a plan)."""
        return self._step

    @property
    def next_node(self) -> NodeId | None:
        """The next node of the plan, or ``None`` without a plan or at its end."""
        if self._plan is None or self._plan.path is None:
            return None
        index = self._step + 1
        return self._plan.path[index] if index < len(self._plan.path) else None

    @property
    def next_departure(self) -> int | None:
        """The planned clock of the next Move, or ``None`` without a plan or at its end."""
        if self._plan is None or self._step >= len(self._plan.departures):
            return None
        return self._plan.departures[self._step]

    # ------------------------------------------------------------------ sensor / decision / actuator

    def perceive(self, obs: Observation) -> None:
        """Take in the clock and the position; advance the plan if the last Move succeeded."""
        self._time = obs.time
        self.node = obs.node
        if self._pending is not None:
            if self._plan is not None and self._plan.path is not None:
                if obs.node == self._plan.path[self._pending]:
                    self._step = self._pending
            self._pending = None

    def needs_replan(self) -> str | None:
        """Return why the agent should plan now, or ``None`` (pure: changes nothing).

        Checked in this order: ``"no_plan"``, ``"off_plan"``, ``"road_blocked"`` (any road
        from the current position to the goal is blocked in the view), ``"shelter_closed"``
        (the agent holds no place at the plan's goal), ``"off_schedule"`` (the planned
        departure clock has passed).
        """
        plan = self._plan
        if plan is None or plan.path is None:
            return REASON_NO_PLAN
        path = plan.path
        if path[self._step] != self.node:
            return REASON_OFF_PLAN
        for u, v in zip(path[self._step:], path[self._step + 1:]):
            if self.view.is_blocked(u, v):
                return REASON_ROAD_BLOCKED
        if self._shelters.reservation_of(self.agent_id) != plan.goal:
            return REASON_SHELTER_CLOSED
        departure = self.next_departure
        if departure is not None and self._time > departure:
            return REASON_OFF_SCHEDULE
        return None

    def decide(self) -> None:
        """Plan (release, search, reserve) if ``needs_replan`` gives a reason.

        Does nothing unless the agent is ``AT_NODE`` or ``STRANDED``. A stranded agent tries
        again every ``retry_interval`` timesteps.
        """
        if self.status not in (AgentStatus.AT_NODE, AgentStatus.STRANDED):
            return
        reason = self.needs_replan()
        if reason is None:
            return
        if self.status is AgentStatus.STRANDED and self._time < self._retry_at:
            return
        self._replan(reason)

    def act(self) -> Action:
        """``Move`` to the next node at the planned departure clock, otherwise ``Wait``."""
        if self.status is not AgentStatus.AT_NODE:
            return Wait()
        target = self.next_node
        departure = self.next_departure
        if target is None or departure is None or self._time != departure:
            return Wait()
        if self.view.is_blocked(self.node, target):
            return Wait()
        self._pending = self._step + 1
        return Move(target)

    # ------------------------------------------------------------------ internals

    def _release_all(self) -> None:
        """Give back the future road slots and the shelter place of this agent."""
        self._reservations.release(self.agent_id, from_time=self._time)
        self._shelters.release(self.agent_id)

    def _replan(self, reason: str) -> None:
        """Release, search from (node, now), reserve; update status and counters."""
        old_plan = self._plan
        self._release_all()
        goals = self._shelters.open_shelters(self._goals)
        self._pending = None
        self._step = 0
        if not goals:
            # Every allowed shelter is full: there is nothing to search for, so the planner
            # is NOT called and none of the planner counters change (DD-028).
            self._plan = None
            self.status = AgentStatus.STRANDED
            self.no_shelter_attempts += 1
            self._retry_at = self._time + self._retry_interval
            return
        result = space_time_astar(
            self._graph, self.node, goals, self.view, self._params,
            reservations=self._reservations, traversal_time=self._traversal_time,
            start_time=self._time, wait_cost=self._wait_cost,
        )
        self.plan_calls += 1
        self.nodes_expanded_total += result.nodes_expanded
        if result.path is None:
            self._plan = None
            self.status = AgentStatus.STRANDED
            self.failed_plan_calls += 1
            self._retry_at = self._time + self._retry_interval
        else:
            for u, v, start, duration in result.crossings():
                self._reservations.reserve_crossing(self.agent_id, u, v, start, duration)
            self._shelters.reserve(self.agent_id, result.goal)  # type: ignore[arg-type]
            self._plan = result
            self.status = AgentStatus.AT_NODE
        if self.plan_calls > 1:  # the agent's first planner call is not a replan
            self.replan_events += 1
            self.replans_by_reason[reason] = self.replans_by_reason.get(reason, 0) + 1
            self.replan_log.append(
                ReplanRecord(
                    time=self._time,
                    node=self.node,
                    reason=reason,
                    old_path=(
                        None if old_plan is None or old_plan.path is None
                        else tuple(old_plan.path)
                    ),
                    new_path=(
                        None if self._plan is None or self._plan.path is None
                        else tuple(self._plan.path)
                    ),
                )
            )
