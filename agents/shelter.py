"""Shelter agents: admission control and capacity bookkeeping (Phase 2).

The methodology's "Shelter / Coordinator" agent (section 2): its performance measure is
occupancy within capacity, its sensors are the current occupancy and the inbound
reservations, and its actuators are "accept or refuse admission" and "publish capacity".

* ``ShelterAgent`` is one shelter node: its capacity, the agents that hold a reservation
  (inbound) and the agents it has admitted (occupancy). It never exceeds
  ``reserved + admitted <= capacity``.
* ``ShelterRegistry`` is the set of all shelter agents of a map. Coordinated agents ask it
  which shelters are open (``open_shelters``: publish capacity) and reserve a place when they
  plan; the simulation engine asks it whether an agent standing at a shelter node is admitted
  (``admits`` / ``admit``: accept or refuse).

A shelter CLOSES ON RESERVATIONS (DD-027): once every place is reserved or taken it is no
longer offered as a goal, so later agents route to the next-best shelter (methodology
section 4).

Shelter agents are not mobile agents: they are not ``agents.base.Agent`` subclasses and must
not be put in a ``Simulation``'s agent list (the metrics would count them as evacuees). The
engine consults the registry passed as ``Simulation(shelters=...)``.

Full reference documentation: ``agents/shelter.txt``.
"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Integral

from env.graph import InvalidValueError, NodeId, RoadGraph, UnknownNodeError


class ShelterFullError(InvalidValueError):
    """A place was requested at a shelter that has none left for that agent."""


def _require_agent_id(agent_id: object) -> int:
    """Return ``agent_id`` as an int, or raise ``InvalidValueError`` unless it is an int >= 0."""
    if isinstance(agent_id, bool) or not isinstance(agent_id, Integral) or agent_id < 0:
        raise InvalidValueError(f"agent_id must be an int >= 0, got {agent_id!r}")
    return int(agent_id)


class ShelterAgent:
    """One shelter: capacity, inbound reservations and admitted agents.

    Invariant: ``len(reserved) + len(admitted) <= capacity``. An agent is in at most one of
    the two sets. Admitted agents stay for the rest of the run.
    """

    def __init__(self, node: NodeId, capacity: int) -> None:
        """Create the agent of shelter ``node`` with ``capacity`` places and nobody inside.

        Raises:
            InvalidValueError: If ``node`` is not a non-empty string or ``capacity`` is not
                an int >= 1.
        """
        if not isinstance(node, str) or not node:
            raise InvalidValueError(f"node must be a non-empty node id, got {node!r}")
        if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 1:
            raise InvalidValueError(f"capacity must be an int >= 1, got {capacity!r}")
        self._node = node
        self._capacity = int(capacity)
        self._reserved: set[int] = set()
        self._admitted: list[int] = []

    def __repr__(self) -> str:
        return (
            f"ShelterAgent(node={self._node!r}, capacity={self._capacity}, "
            f"reserved={len(self._reserved)}, admitted={len(self._admitted)})"
        )

    @property
    def node(self) -> NodeId:
        """The shelter node."""
        return self._node

    @property
    def capacity(self) -> int:
        """Number of places."""
        return self._capacity

    @property
    def reserved(self) -> frozenset[int]:
        """Ids of the agents that hold a reservation here (inbound)."""
        return frozenset(self._reserved)

    @property
    def admitted(self) -> tuple[int, ...]:
        """Ids of the admitted agents, in the order of admission (occupancy)."""
        return tuple(self._admitted)

    @property
    def free_places(self) -> int:
        """Places that are neither reserved nor taken (>= 0)."""
        return self._capacity - len(self._reserved) - len(self._admitted)

    @property
    def is_open(self) -> bool:
        """True while at least one place is free (a shelter closes on reservations)."""
        return self.free_places > 0

    def holds(self, agent_id: int) -> bool:
        """True if ``agent_id`` holds a reservation here."""
        return _require_agent_id(agent_id) in self._reserved

    def reserve(self, agent_id: int) -> None:
        """Reserve a place for ``agent_id``.

        Raises:
            ShelterFullError: If no place is free.
            InvalidValueError: If the agent already holds a reservation here or is admitted.
        """
        agent_id = _require_agent_id(agent_id)
        if agent_id in self._reserved or agent_id in self._admitted:
            raise InvalidValueError(
                f"agent {agent_id} already has a place at shelter {self._node!r}"
            )
        if not self.is_open:
            raise ShelterFullError(f"shelter {self._node!r} has no free place")
        self._reserved.add(agent_id)

    def release(self, agent_id: int) -> bool:
        """Cancel the reservation of ``agent_id``; returns True if it held one."""
        agent_id = _require_agent_id(agent_id)
        if agent_id in self._reserved:
            self._reserved.remove(agent_id)
            return True
        return False

    def admits(self, agent_id: int) -> bool:
        """Accept-or-refuse: True if ``agent_id`` holds a reservation here."""
        return self.holds(agent_id)

    def admit(self, agent_id: int, walk_in: bool = False) -> None:
        """Admit ``agent_id``: its reservation becomes a taken place.

        With ``walk_in=True`` an agent without a reservation is admitted into a free place.

        Raises:
            ShelterFullError: For a walk-in when no place is free.
            InvalidValueError: If the agent is already admitted, or holds no reservation and
                ``walk_in`` is False.
        """
        agent_id = _require_agent_id(agent_id)
        if agent_id in self._admitted:
            raise InvalidValueError(f"agent {agent_id} is already admitted at {self._node!r}")
        if agent_id in self._reserved:
            self._reserved.remove(agent_id)
        elif not walk_in:
            raise InvalidValueError(
                f"agent {agent_id} holds no reservation at shelter {self._node!r}"
            )
        elif not self.is_open:
            raise ShelterFullError(f"shelter {self._node!r} has no free place")
        self._admitted.append(agent_id)


class ShelterRegistry:
    """All shelter agents of a map, and each evacuee's reservation.

    Every agent holds at most one reservation at a time, in at most one shelter.
    """

    def __init__(self, shelters: Iterable[ShelterAgent]) -> None:
        """Create a registry from shelter agents (their order is the order of ``nodes()``).

        Raises:
            InvalidValueError: If an item is not a ``ShelterAgent``, two share a node, or
                there are none.
        """
        agents: dict[NodeId, ShelterAgent] = {}
        for shelter in shelters:
            if not isinstance(shelter, ShelterAgent):
                raise InvalidValueError(f"shelters must be ShelterAgent objects, got {shelter!r}")
            if shelter.node in agents:
                raise InvalidValueError(f"two shelter agents for node {shelter.node!r}")
            agents[shelter.node] = shelter
        if not agents:
            raise InvalidValueError("a ShelterRegistry needs at least one shelter")
        self._shelters = agents
        self._reservation: dict[int, NodeId] = {}

    @classmethod
    def from_graph(cls, graph: RoadGraph) -> ShelterRegistry:
        """One ``ShelterAgent`` per shelter node of ``graph``, with the map's capacities."""
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        return cls(ShelterAgent(node, graph.shelter_capacity(node)) for node in graph.shelters())

    def __repr__(self) -> str:
        return f"ShelterRegistry({list(self._shelters.values())!r})"

    def nodes(self) -> list[NodeId]:
        """The shelter nodes, in registry order."""
        return list(self._shelters)

    def shelter(self, node: NodeId) -> ShelterAgent:
        """The agent of shelter ``node``.

        Raises:
            UnknownNodeError: If ``node`` is not a shelter of the registry.
        """
        try:
            return self._shelters[node]
        except (KeyError, TypeError):
            raise UnknownNodeError(f"{node!r} is not a shelter of this registry") from None

    def is_shelter(self, node: NodeId) -> bool:
        """True if ``node`` is a shelter of the registry."""
        return node in self._shelters

    def open_shelters(self, allowed: Iterable[NodeId] | None = None) -> tuple[NodeId, ...]:
        """The shelters with a free place, in registry order (publish capacity).

        Args:
            allowed: Only consider these shelters; ``None`` means all.

        Raises:
            UnknownNodeError: If an allowed node is not a shelter of the registry.
        """
        if allowed is None:
            candidates = set(self._shelters)
        else:
            candidates = set()
            for node in allowed:
                self.shelter(node)
                candidates.add(node)
        return tuple(n for n, s in self._shelters.items() if n in candidates and s.is_open)

    def reservation_of(self, agent_id: int) -> NodeId | None:
        """The shelter where ``agent_id`` holds a reservation, or ``None``."""
        return self._reservation.get(_require_agent_id(agent_id))

    def reserve(self, agent_id: int, node: NodeId) -> None:
        """Reserve a place for ``agent_id`` at shelter ``node``.

        Raises:
            InvalidValueError: If the agent already holds a reservation somewhere.
            ShelterFullError: If the shelter has no free place.
            UnknownNodeError: If ``node`` is not a shelter.
        """
        agent_id = _require_agent_id(agent_id)
        if agent_id in self._reservation:
            raise InvalidValueError(
                f"agent {agent_id} already holds a reservation at "
                f"{self._reservation[agent_id]!r}; release it first"
            )
        self.shelter(node).reserve(agent_id)
        self._reservation[agent_id] = node

    def release(self, agent_id: int) -> NodeId | None:
        """Cancel the reservation of ``agent_id``; returns its shelter, or ``None``."""
        agent_id = _require_agent_id(agent_id)
        node = self._reservation.pop(agent_id, None)
        if node is not None:
            self._shelters[node].release(agent_id)
        return node

    def admits(self, agent_id: int, node: NodeId) -> bool:
        """Whether shelter ``node`` admits ``agent_id`` now.

        True if the agent holds its reservation there, or if it holds no reservation anywhere
        and the shelter has a free place (a walk-in). An agent that holds a reservation at
        ANOTHER shelter is not admitted: it is passing through.
        """
        agent_id = _require_agent_id(agent_id)
        shelter = self.shelter(node)
        held = self._reservation.get(agent_id)
        if held is not None:
            return held == node
        return shelter.is_open

    def admit(self, agent_id: int, node: NodeId) -> None:
        """Admit ``agent_id`` at shelter ``node`` (the reservation becomes a taken place).

        Raises:
            InvalidValueError: If ``admits(agent_id, node)`` is False.
        """
        if not self.admits(agent_id, node):
            raise InvalidValueError(f"shelter {node!r} does not admit agent {agent_id}")
        agent_id = _require_agent_id(agent_id)
        walk_in = self._reservation.get(agent_id) is None
        self.shelter(node).admit(agent_id, walk_in=walk_in)
        self._reservation.pop(agent_id, None)

    def loads(self) -> dict[NodeId, int]:
        """Shelter node -> number of admitted agents, in registry order."""
        return {node: len(s.admitted) for node, s in self._shelters.items()}
