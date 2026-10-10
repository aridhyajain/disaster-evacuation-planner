"""The evacuee agent: plans a route to a shelter and follows it (Phase 1, step 4).

``EvacueeAgent`` is a goal-based agent. At a node it plans a route to the cheapest goal with
the planner it was given (``astar`` by default; ``bfs`` and ``ucs`` share the signature) and
then walks that route one road at a time. With ``replan=True`` it replans when its route is
no longer usable; with ``replan=False`` it keeps its first route for ever, which is the
static-route baseline.

WHERE THE AGENT READS THE WORLD: hazard, congestion and blocked roads come ONLY from the
agent's ``WorldView``. The ``RoadGraph`` reference is for static topology and road lengths
only; reading ``graph.hazard`` / ``occupancy`` / ``congestion`` here would be a bug, because
in Phase 3 the agent no longer knows the true state.

The agent is deterministic and never uses a random number generator.

Full reference documentation: ``agents/evacuee.txt``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from agents.base import Action, Agent, AgentStatus, Move, Observation, Wait, _is_int
from env.graph import InvalidValueError, NodeId, RoadGraph, UnknownNodeError
from search.algorithms import SearchFunction, astar
from search.cost import CostParams
from search.world_view import WorldView

# The replan triggers of Phase 1 (the values returned by ``EvacueeAgent.needs_replan``).
REASON_NO_PLAN = "no_plan"
REASON_OFF_PLAN = "off_plan"
REASON_ROAD_BLOCKED = "road_blocked"


@dataclass(frozen=True)
class ReplanRecord:
    """One replan event of an agent (a planner call other than its first).

    Attributes:
        time: The simulation clock when the planner was called.
        node: The node the agent was at.
        reason: The trigger: ``"no_plan"``, ``"off_plan"`` or ``"road_blocked"``.
        old_path: The complete plan that was dropped (from the node where it was made), or
            ``None`` if the agent had no plan.
        new_path: The new plan, starting at ``node``, or ``None`` if no route was found.
    """

    time: int
    node: NodeId
    reason: str
    old_path: tuple[NodeId, ...] | None
    new_path: tuple[NodeId, ...] | None


class EvacueeAgent(Agent):
    """An evacuee that plans a route to a shelter and follows it.

    Attributes (in addition to those of ``Agent``):
        failed_plan_calls: Number of planner calls that found no route.
        replan_log: One ``ReplanRecord`` per replan event, oldest first.
    """

    def __init__(
        self,
        agent_id: int,
        start_node: NodeId,
        graph: RoadGraph,
        view: WorldView,
        planner: SearchFunction = astar,
        params: CostParams = CostParams(),
        goals: Iterable[NodeId] | None = None,
        replan: bool = True,
        mobility_class: int = 0,
        retry_interval: int = 5,
    ) -> None:
        """Create an evacuee standing at ``start_node``.

        Args:
            agent_id: Unique int >= 0.
            start_node: The node of ``graph`` the agent starts at.
            graph: The road graph, for static topology and road lengths ONLY. Hazard,
                congestion and blocked roads are read through ``view``.
            view: The agent's ``WorldView``.
            planner: Any function with the shared search signature.
            params: Weights of the cost function.
            goals: The nodes the agent may evacuate to; ``None`` means all shelters.
            replan: ``True``: replan when ``needs_replan`` gives a reason. ``False``: keep
                the first route that was found and never change it (static-route baseline).
            mobility_class: 0 = normal, 1 = vulnerable (used by Phase 2).
            retry_interval: A stranded agent calls the planner again every this many
                timesteps (int >= 1).

        Raises:
            InvalidValueError: For an argument of the wrong type or out of range, or empty
                ``goals``.
            UnknownNodeError: If ``start_node`` or a goal is not in ``graph``.
        """
        super().__init__(agent_id, start_node, view, mobility_class)
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if not graph.has_node(start_node):
            raise UnknownNodeError(f"unknown start node {start_node!r} in map {graph.name!r}")
        if not callable(planner):
            raise InvalidValueError(f"planner must be a search function, got {planner!r}")
        if not isinstance(params, CostParams):
            raise InvalidValueError(f"params must be a CostParams, got {params!r}")
        if not isinstance(replan, bool):
            raise InvalidValueError(f"replan must be a bool, got {replan!r}")
        if not _is_int(retry_interval) or retry_interval < 1:
            raise InvalidValueError(f"retry_interval must be an int >= 1, got {retry_interval!r}")
        if goals is None:
            goal_nodes = None
        elif isinstance(goals, str):
            raise InvalidValueError(
                f"goals must be an iterable of node ids, not the string {goals!r}; "
                f"use [{goals!r}] for a single goal"
            )
        else:
            goal_nodes = tuple(dict.fromkeys(goals))
            if not goal_nodes:
                raise InvalidValueError("goals is empty; use None for all shelters")
            for goal in goal_nodes:
                if not graph.has_node(goal):
                    raise UnknownNodeError(f"unknown goal node {goal!r} in map {graph.name!r}")

        self._graph = graph
        self._planner = planner
        self._params = params
        self._goals: tuple[NodeId, ...] | None = goal_nodes
        self._replan = replan
        self._retry_interval = int(retry_interval)
        self._plan: list[NodeId] | None = None
        self._time = 0  # the clock of the latest observation
        self._retry_at = 0  # a stranded agent does not call the planner before this time
        self.failed_plan_calls: int = 0
        self.replan_log: list[ReplanRecord] = []

    # ------------------------------------------------------------------ read-only state

    @property
    def graph(self) -> RoadGraph:
        """The road graph (static topology and road lengths only)."""
        return self._graph

    @property
    def planner(self) -> SearchFunction:
        """The search function this agent plans with."""
        return self._planner

    @property
    def params(self) -> CostParams:
        """The weights of the cost function."""
        return self._params

    @property
    def goals(self) -> tuple[NodeId, ...] | None:
        """The nodes the agent may evacuate to; ``None`` means all shelters."""
        return self._goals

    @property
    def replan(self) -> bool:
        """False for the static-route baseline (the first route is never changed)."""
        return self._replan

    @property
    def retry_interval(self) -> int:
        """Timesteps between two planner calls of a stranded agent."""
        return self._retry_interval

    @property
    def time(self) -> int:
        """The simulation clock of the latest observation (0 before the first one)."""
        return self._time

    @property
    def plan(self) -> tuple[NodeId, ...] | None:
        """The current plan, from the node where it was made to its goal, or ``None``."""
        return None if self._plan is None else tuple(self._plan)

    @property
    def next_node(self) -> NodeId | None:
        """The node after the current one on the plan; ``None`` without a plan, off the plan
        or at its end."""
        if self._plan is None:
            return None
        try:
            index = self._plan.index(self.node)
        except ValueError:
            return None
        return self._plan[index + 1] if index + 1 < len(self._plan) else None

    # ------------------------------------------------------------------ sensor / decision / actuator

    def perceive(self, obs: Observation) -> None:
        """Take in the clock and the agent's position.

        Phase 3 extends this (observed roads, received messages) to update the beliefs
        behind the agent's view.
        """
        self._time = obs.time
        self.node = obs.node

    def needs_replan(self) -> str | None:
        """Return why the agent should call the planner now, or ``None``.

        * ``"no_plan"``: the agent has no plan (never planned, or the last search failed).
        * ``"off_plan"``: its current node is not on the plan.
        * ``"road_blocked"``: the next road of the plan is blocked according to the view.

        With ``replan=False`` only ``"no_plan"`` is ever returned: once the static agent
        holds a route it never changes it. Pure: reads the view, changes nothing.
        """
        if self._plan is None:
            return REASON_NO_PLAN
        if not self._replan:
            return None
        if self.node not in self._plan:
            return REASON_OFF_PLAN
        target = self.next_node
        if target is not None and self.view.is_blocked(self.node, target):
            return REASON_ROAD_BLOCKED
        return None

    def decide(self) -> None:
        """Call the planner if ``needs_replan`` gives a reason.

        Does nothing unless the agent is ``AT_NODE`` or ``STRANDED``. A search that finds no
        route makes the agent ``STRANDED``; it then tries again every ``retry_interval``
        timesteps and becomes ``AT_NODE`` as soon as a route exists.
        """
        if self.status not in (AgentStatus.AT_NODE, AgentStatus.STRANDED):
            return
        reason = self.needs_replan()
        if reason is None:
            return
        if self.status is AgentStatus.STRANDED and self._time < self._retry_at:
            return
        self._search(reason)

    def act(self) -> Action:
        """Return ``Move`` to the next node of the plan, or ``Wait``.

        ``Wait`` is returned when the agent is not ``AT_NODE``, has no plan, is off its plan
        or at its end, or when the view says the next road is blocked (only the static agent
        gets that far: a replanning agent has already replanned in ``decide``).
        """
        if self.status is not AgentStatus.AT_NODE:
            return Wait()
        target = self.next_node
        if target is None or self.view.is_blocked(self.node, target):
            return Wait()
        return Move(target)

    # ------------------------------------------------------------------ internals

    def _search(self, reason: str) -> None:
        """Run the planner from the current node and update plan, status and counters."""
        old_plan = self._plan
        result = self._planner(self._graph, self.node, self._goals, self.view, self._params)
        self.plan_calls += 1
        self.nodes_expanded_total += result.nodes_expanded
        if result.path is None:
            self._plan = None
            self.status = AgentStatus.STRANDED
            self.failed_plan_calls += 1
            self._retry_at = self._time + self._retry_interval
        else:
            self._plan = list(result.path)
            self.status = AgentStatus.AT_NODE
        if self.plan_calls > 1:  # the agent's first planner call is not a replan
            self.replan_events += 1
            self.replans_by_reason[reason] = self.replans_by_reason.get(reason, 0) + 1
            self.replan_log.append(
                ReplanRecord(
                    time=self._time,
                    node=self.node,
                    reason=reason,
                    old_path=None if old_plan is None else tuple(old_plan),
                    new_path=None if self._plan is None else tuple(self._plan),
                )
            )
