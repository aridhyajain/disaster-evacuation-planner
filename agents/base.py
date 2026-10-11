"""Agent base class, observations and actions (Phase 1, step 4).

Every agent runs the classic sensor -> decision -> actuator cycle once per timestep, driven
by the simulation engine (``sim/engine.py``):

    perceive(observation)   sensor:   take in what the engine lets the agent see
    decide()                decision: update the internal plan
    act() -> Action         actuator: the one action for this timestep

Phase 2 extends ``decide`` / ``act`` (space-time plans, reservations, waiting on purpose) and
Phase 3 extends ``perceive`` (observed roads, received messages, beliefs). Both do so by
subclassing ``Agent``; the engine only ever talks to this interface.

Full reference documentation: ``agents/base.txt``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from numbers import Integral
from typing import Any, ClassVar

from env.graph import InvalidValueError, NodeId
from search.world_view import WorldView


class AgentStatus(Enum):
    """Where an agent is in its journey."""

    AT_NODE = "at_node"
    ON_EDGE = "on_edge"
    ARRIVED = "arrived"
    STRANDED = "stranded"


@dataclass(frozen=True)
class Observation:
    """What the simulation engine tells an agent at the start of its turn.

    Phase 3 adds fields with defaults (observed roads, sensor reports, responder
    reports, received messages) to support partial observability and comms.

    Attributes:
        time: The simulation clock of the current timestep (>= 0).
        node: The node the agent is at.
        observed_edges: Roads directly observed in local radius.
        sensor_reports: Noisy sensor reports received.
        responder_reports: Responder reports received.
        messages: Broadcast communication messages received.
    """

    time: int
    node: NodeId
    observed_edges: tuple[Any, ...] = ()
    sensor_reports: tuple[Any, ...] = ()
    responder_reports: tuple[Any, ...] = ()
    messages: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Action:
    """Base class of everything an agent can do in one timestep.

    Phase 1 has ``Wait`` and ``Move``. Phase 3 adds ``Broadcast`` and ``ClearRoad``.
    """


@dataclass(frozen=True)
class Wait(Action):
    """Stay at the current node for this timestep."""


@dataclass(frozen=True)
class Move(Action):
    """Try to enter the road from the current node to ``target``.

    Attributes:
        target: A node joined to the agent's current node by a road.
    """

    target: NodeId


@dataclass(frozen=True)
class Broadcast(Action):
    """Broadcast a communication message to nearby agents.

    Attributes:
        message: The message payload to broadcast.
    """

    message: Any


@dataclass(frozen=True)
class ClearRoad(Action):
    """Clear hazard from the road between current node and target.

    Attributes:
        target: Adjacent node of the road to clear.
    """

    target: NodeId


def _is_int(value: object) -> bool:
    """True for an integer that is not a bool."""
    return isinstance(value, Integral) and not isinstance(value, bool)


class Agent(ABC):
    """Abstract base class of every agent in the simulation.

    Attributes:
        agent_id: Unique int >= 0. The default acting order is ascending ``agent_id``.
        node: The node the agent is at. While the agent is ``ON_EDGE`` this is the node it
            LEFT; the engine moves it to the far node when the crossing is finished.
        status: The agent's ``AgentStatus``.
        mobility_class: 0 = normal, 1 = vulnerable. Not used in Phase 1 (all agents move at
            the same speed); Phase 2 uses it for priority ordering.
        view: The agent's ``WorldView``: its only source of risk, congestion and blocked
            roads.
        plan_calls: Number of planner calls made so far.
        replan_events: Planner calls other than the agent's first one.
        replans_by_reason: ``replan_events`` split by trigger, e.g. ``{"road_blocked": 2}``.
        nodes_expanded_total: Sum of ``SearchResult.nodes_expanded`` over all planner calls.

    Who writes what: the simulation engine writes ``node`` and switches ``status`` between
    ``AT_NODE``, ``ON_EDGE`` and ``ARRIVED``. The agent itself may only switch between
    ``AT_NODE`` and ``STRANDED`` (in ``decide``), and it maintains the four counters, which
    the metrics read.

    Class attribute ``supports_shelter_admission`` (Phase 2, DD-027): False here. A subclass
    sets it to True if it copes with a shelter that refuses it (it must replan rather than
    wait at the shelter for ever). ``Simulation(shelters=...)`` accepts only such agents.

    Class attribute ``counts_as_evacuee`` (Phase 3 addendum, DD-038): True here. An agent
    class whose job is not to reach a shelter (the responder) sets it to False; the engine
    then never marks it ARRIVED, does not wait for it to end the run and leaves it out of the
    ``RunResult``.
    """

    supports_shelter_admission: ClassVar[bool] = False
    counts_as_evacuee: ClassVar[bool] = True

    def __init__(
        self, agent_id: int, node: NodeId, view: WorldView, mobility_class: int = 0
    ) -> None:
        """Create an agent standing at ``node`` with status ``AT_NODE``.

        Raises:
            InvalidValueError: If ``agent_id`` is not an int >= 0, ``node`` is not a
                non-empty string, ``view`` is not a ``WorldView`` or ``mobility_class`` is
                not 0 or 1.
        """
        if not _is_int(agent_id) or agent_id < 0:
            raise InvalidValueError(f"agent_id must be an int >= 0, got {agent_id!r}")
        if not isinstance(node, str) or not node:
            raise InvalidValueError(f"node must be a non-empty node id, got {node!r}")
        if not isinstance(view, WorldView):
            raise InvalidValueError(
                f"view must be a WorldView (risk, congestion and is_blocked methods), got {view!r}"
            )
        if not _is_int(mobility_class) or mobility_class not in (0, 1):
            raise InvalidValueError(
                f"mobility_class must be 0 (normal) or 1 (vulnerable), got {mobility_class!r}"
            )
        self.agent_id: int = int(agent_id)
        self.node: NodeId = node
        self.status: AgentStatus = AgentStatus.AT_NODE
        self.mobility_class: int = int(mobility_class)
        self.view: WorldView = view
        self.plan_calls: int = 0
        self.replan_events: int = 0
        self.replans_by_reason: dict[str, int] = {}
        self.nodes_expanded_total: int = 0

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(agent_id={self.agent_id}, node={self.node!r}, "
            f"status={self.status.name})"
        )

    @abstractmethod
    def perceive(self, obs: Observation) -> None:
        """Sensor: take in the observation of this timestep. Must not act on the world."""

    @abstractmethod
    def decide(self) -> None:
        """Decision: update the internal plan from what the agent knows now."""

    @abstractmethod
    def act(self) -> Action:
        """Actuator: return the action for this timestep (the engine carries it out)."""
