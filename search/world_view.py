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
from env.graph import EdgeKey, InvalidValueError, NodeId, edge_key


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


def _check_unit_interval(name: str, value: float, *, zero_allowed: bool = True) -> float:
    """Validate that value is a finite number in [0, 1] (or (0, 1])."""
    import math
    from numbers import Real

    valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    if not valid or value > 1.0 or value < 0.0 or (value == 0.0 and not zero_allowed):
        interval = "[0, 1]" if zero_allowed else "(0, 1]"
        raise InvalidValueError(f"{name} must be a number in {interval}, got {value!r}")
    return float(value)


class BeliefWorldView:
    """Belief-based ``WorldView`` (Phase 3): reads posterior blockage probabilities.

    Does not peek at true hazard or occupancy from the environment.
    All road queries are canonicalized with ``edge_key(u, v)`` and symmetric.
    """

    def __init__(
        self,
        beliefs: dict[EdgeKey, float] | None = None,
        congestions: dict[EdgeKey, float] | None = None,
        block_threshold: float = 0.5,
        default_risk: float = 0.05,
        default_congestion: float = 0.0,
    ) -> None:
        """Initialize belief-based world view.

        Args:
            beliefs: EdgeKey -> posterior P(Blocked) mapping.
            congestions: EdgeKey -> believed congestion mapping.
            block_threshold: Threshold above which a road is considered blocked.
            default_risk: Risk assumed for unobserved edges.
            default_congestion: Congestion assumed for unobserved edges.
        """
        self._block_threshold = _check_unit_interval("block_threshold", block_threshold, zero_allowed=False)
        self._default_risk = _check_unit_interval("default_risk", default_risk, zero_allowed=True)
        self._default_congestion = _check_unit_interval(
            "default_congestion", default_congestion, zero_allowed=True
        )

        self._beliefs: dict[EdgeKey, float] = {}
        if beliefs is not None:
            for key, val in beliefs.items():
                self._beliefs[edge_key(*key)] = _check_unit_interval(f"belief for {key!r}", val)

        self._congestions: dict[EdgeKey, float] = {}
        if congestions is not None:
            for key, val in congestions.items():
                self._congestions[edge_key(*key)] = _check_unit_interval(f"congestion for {key!r}", val)

    def __repr__(self) -> str:
        return (
            f"BeliefWorldView(beliefs={len(self._beliefs)}, "
            f"congestions={len(self._congestions)}, "
            f"block_threshold={self._block_threshold:.2f})"
        )

    @property
    def block_threshold(self) -> float:
        """The probability threshold for considering a road blocked."""
        return self._block_threshold

    def risk(self, u: NodeId, v: NodeId) -> float:
        """Posterior probability that road ``u — v`` is blocked, in [0, 1]."""
        return self._beliefs.get(edge_key(u, v), self._default_risk)

    def congestion(self, u: NodeId, v: NodeId) -> float:
        """Estimated congestion of road ``u — v``, in [0, 1]."""
        return self._congestions.get(edge_key(u, v), self._default_congestion)

    def is_blocked(self, u: NodeId, v: NodeId) -> bool:
        """True if believed risk >= block_threshold."""
        return self.risk(u, v) >= self._block_threshold

    def set_risk(self, u: NodeId, v: NodeId, risk_val: float) -> None:
        """Update believed risk for road ``u — v``."""
        self._beliefs[edge_key(u, v)] = _check_unit_interval("risk", risk_val)

    def set_congestion(self, u: NodeId, v: NodeId, cong_val: float) -> None:
        """Update believed congestion for road ``u — v``."""
        self._congestions[edge_key(u, v)] = _check_unit_interval("congestion", cong_val)

    def observe_blocked(self, u: NodeId, v: NodeId) -> None:
        """Collapse belief: road is observed directly to be blocked."""
        self.set_risk(u, v, 1.0)

    def observe_cleared(self, u: NodeId, v: NodeId) -> None:
        """Collapse belief: road is observed directly to be clear / safe."""
        self.set_risk(u, v, 0.0)

    def all_beliefs(self) -> dict[EdgeKey, float]:
        """Copy of all current edge beliefs."""
        return dict(self._beliefs)

