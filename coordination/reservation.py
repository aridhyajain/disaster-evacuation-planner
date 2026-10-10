"""The shared reservation table of the coordinated planner (Phase 2).

Coordinated agents plan one after another and claim the ``(road, timestep)`` slots of their
crossings here; later agents treat a slot that is already claimed ``capacity`` times as
blocked (methodology section 4). The timesteps a crossing claims are exactly the timesteps in
which the simulation engine counts the agent on the road (DD-012):

    a crossing of road ``e`` that starts at clock ``t`` and takes ``T`` timesteps claims
    ``(e, t), (e, t + 1), ..., (e, t + T - 1)``; the slot ``(e, t + T)`` is free again.

Roads are keyed by ``edge_key`` (DD-001), so both directions of travel draw on the same
capacity. Nodes are not reserved: nodes have no capacity limit (DD-004). The capacities are
read once from the map when the table is created, so a search that asks the table never has
to read the graph's capacity itself.

Full reference documentation: ``coordination/reservation.txt``.
"""

from __future__ import annotations

from numbers import Integral

from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph, UnknownEdgeError, edge_key


class ReservationConflictError(InvalidValueError):
    """A crossing was reserved although one of its slots is already full."""


def _require_int(name: str, value: object, minimum: int) -> int:
    """Return ``value`` as an int, or raise ``InvalidValueError`` unless it is an int >= minimum."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise InvalidValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return int(value)


class ReservationTable:
    """Counts of reserved ``(road, timestep)`` slots, limited by the road capacities.

    Every slot belongs to the agent that reserved it, so an agent can give back its own slots
    (``release``) when it replans. The table never changes the world: it is bookkeeping that
    the coordinated agents share.
    """

    def __init__(self, graph: RoadGraph) -> None:
        """Create an empty table for the roads of ``graph``.

        The capacity of every road is copied now (topology is static); the table keeps no
        reference to the graph.

        Raises:
            InvalidValueError: If ``graph`` is not a ``RoadGraph``.
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        self._capacity: dict[EdgeKey, int] = {key: graph.capacity(*key) for key in graph.edges()}
        self._counts: dict[tuple[EdgeKey, int], int] = {}
        self._per_time: dict[int, int] = {}
        self._held: dict[int, list[tuple[EdgeKey, int]]] = {}

    def __repr__(self) -> str:
        return f"ReservationTable(roads={len(self._capacity)}, reservations={len(self)})"

    def __len__(self) -> int:
        """Total number of reserved slots."""
        return sum(self._counts.values())

    # ------------------------------------------------------------------ reading

    def _key(self, u: NodeId, v: NodeId) -> EdgeKey:
        """Canonical key of road ``u — v``, or ``UnknownEdgeError`` if there is no such road."""
        key = edge_key(u, v)
        if key not in self._capacity:
            raise UnknownEdgeError(f"no road between {u!r} and {v!r} in the reservation table")
        return key

    def capacity(self, u: NodeId, v: NodeId) -> int:
        """Capacity of road ``u — v``: the most reservations any one of its slots can hold."""
        return self._capacity[self._key(u, v)]

    def count(self, u: NodeId, v: NodeId, t: int) -> int:
        """Number of reservations of road ``u — v`` for timestep ``t``."""
        key = self._key(u, v)
        return self._counts.get((key, _require_int("t", t, 0)), 0)

    def is_free(self, u: NodeId, v: NodeId, t: int) -> bool:
        """True if road ``u — v`` has room for one more reservation at timestep ``t``."""
        return self.count(u, v, t) < self.capacity(u, v)

    def can_cross(self, u: NodeId, v: NodeId, start: int, duration: int) -> bool:
        """True if a crossing of ``u — v`` from clock ``start`` lasting ``duration`` fits.

        That is, every slot ``start .. start + duration - 1`` of the road is free.

        Raises:
            InvalidValueError: If ``start`` is not an int >= 0 or ``duration`` an int >= 1.
            UnknownEdgeError: If there is no road ``u — v``.
        """
        key = self._key(u, v)
        start = _require_int("start", start, 0)
        duration = _require_int("duration", duration, 1)
        capacity = self._capacity[key]
        counts = self._counts
        return all(counts.get((key, t), 0) < capacity for t in range(start, start + duration))

    def end_time(self) -> int:
        """One more than the latest reserved timestep; 0 when the table is empty.

        From this clock on nothing is reserved, so every road is free at every later
        timestep.
        """
        return max(self._per_time) + 1 if self._per_time else 0

    def held_by(self, agent_id: int) -> tuple[tuple[EdgeKey, int], ...]:
        """The ``(edge_key, timestep)`` slots that ``agent_id`` holds, sorted by time then road."""
        agent_id = _require_int("agent_id", agent_id, 0)
        return tuple(sorted(self._held.get(agent_id, ()), key=lambda slot: (slot[1], slot[0])))

    # ------------------------------------------------------------------ writing

    def reserve_crossing(
        self, agent_id: int, u: NodeId, v: NodeId, start: int, duration: int
    ) -> None:
        """Reserve the slots ``start .. start + duration - 1`` of road ``u — v`` for ``agent_id``.

        All or nothing: if any slot is full, nothing is reserved.

        Raises:
            ReservationConflictError: If one of the slots is already full.
            InvalidValueError: If an argument is out of range.
            UnknownEdgeError: If there is no road ``u — v``.
        """
        agent_id = _require_int("agent_id", agent_id, 0)
        if not self.can_cross(u, v, start, duration):
            raise ReservationConflictError(
                f"road ({u!r}, {v!r}) is fully reserved at some timestep in "
                f"{start} .. {start + duration - 1}"
            )
        key = self._key(u, v)
        held = self._held.setdefault(agent_id, [])
        for t in range(int(start), int(start) + int(duration)):
            self._counts[(key, t)] = self._counts.get((key, t), 0) + 1
            self._per_time[t] = self._per_time.get(t, 0) + 1
            held.append((key, t))

    def release(self, agent_id: int, from_time: int = 0) -> int:
        """Give back the slots of ``agent_id`` whose timestep is ``>= from_time``.

        Slots before ``from_time`` (the past) are kept, so ``count`` stays a faithful record
        of who was entitled to a road. Returns the number of slots released.

        Raises:
            InvalidValueError: If ``agent_id`` or ``from_time`` is not an int >= 0.
        """
        agent_id = _require_int("agent_id", agent_id, 0)
        from_time = _require_int("from_time", from_time, 0)
        held = self._held.get(agent_id)
        if not held:
            return 0
        keep: list[tuple[EdgeKey, int]] = []
        released = 0
        for key, t in held:
            if t < from_time:
                keep.append((key, t))
                continue
            released += 1
            remaining = self._counts[(key, t)] - 1
            if remaining:
                self._counts[(key, t)] = remaining
            else:
                del self._counts[(key, t)]
            per_time = self._per_time[t] - 1
            if per_time:
                self._per_time[t] = per_time
            else:
                del self._per_time[t]
        if keep:
            self._held[agent_id] = keep
        else:
            del self._held[agent_id]
        return released
