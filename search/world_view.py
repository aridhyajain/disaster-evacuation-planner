"""The world-view hook between planning and the world (Phase 1, step 3).

THIS IS THE SINGLE PLACE WHERE PLANNING READS THE WORLD. The cost function and every search
algorithm learn about risk, congestion and blocked roads only through a ``WorldView``. Search
code must never read hazard or occupancy from the ``RoadGraph`` directly; from the graph it
may use topology and geometry only (neighbours, road length, straight-line distance).

In Phase 1 the view is ``TrueWorldView`` (ground truth). In Phase 3 Tarun will provide a
``BeliefWorldView`` (risk = posterior P(blocked), is_blocked = posterior above a threshold)
WITHOUT changing any search code: he only passes a different view.

Full reference documentation: ``search/world_view.txt``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from env.environment import Environment
from env.graph import InvalidValueError, NodeId


@runtime_checkable
class WorldView(Protocol):
    """What a planner is allowed to know about the roads.

    Any object with these three methods is a ``WorldView`` (structural typing; no base class
    is needed). Each method takes the two end nodes of a road, in either order.
    """

    def risk(self, u: NodeId, v: NodeId) -> float:
        """Risk of road ``u — v`` in [0, 1]; this is ``risk(e)`` in the cost function."""
        ...

    def congestion(self, u: NodeId, v: NodeId) -> float:
        """Congestion of road ``u — v`` in [0, 1]; this is ``congestion(e)`` in the cost function."""
        ...

    def is_blocked(self, u: NodeId, v: NodeId) -> bool:
        """True if road ``u — v`` must be treated as unusable by the planner."""
        ...


class TrueWorldView:
    """Ground-truth ``WorldView``: reads the true state of an ``Environment``.

    The view is live, not a snapshot: every call reads the environment as it is at that
    moment, so one view stays valid for the whole run. It never changes the environment and
    never draws from the environment's random Generator.
    """

    def __init__(self, env: Environment) -> None:
        """Create a view of ``env`` (kept by reference, not copied).

        Raises:
            InvalidValueError: If ``env`` is not an ``Environment``.
        """
        if not isinstance(env, Environment):
            raise InvalidValueError(f"env must be an Environment, got {env!r}")
        self._env = env

    def __repr__(self) -> str:
        return f"TrueWorldView({self._env!r})"

    def risk(self, u: NodeId, v: NodeId) -> float:
        """True hazard level of road ``u — v``, in [0, 1]."""
        return self._env.graph.hazard(u, v)

    def congestion(self, u: NodeId, v: NodeId) -> float:
        """True congestion (occupancy over capacity, clipped to 1) of road ``u — v``."""
        return self._env.graph.congestion(u, v)

    def is_blocked(self, u: NodeId, v: NodeId) -> bool:
        """True if road ``u — v`` is really blocked (hazard >= the block threshold)."""
        return self._env.is_blocked(u, v)
