"""The true world state: road graph, hazard dynamics, clock and movement rules (Phase 1, step 2).

``Environment`` owns the TRUE ``RoadGraph``, the ``HazardModel``, the simulation clock and a
random ``Generator`` of its own.

RNG ISOLATION: that Generator is used ONLY for hazard dynamics. Agents, planners and the
simulation engine must never draw from it. This is what guarantees that every method being
compared (A*, BFS, UCS, the baselines) sees exactly the same hazard evolution for the same
seed, no matter how many random numbers the agents themselves consume.

Full reference documentation, including the movement and time rules: ``env/environment.txt``.
"""

from __future__ import annotations

import copy
import math
import statistics
from dataclasses import dataclass
from numbers import Real

import numpy as np

from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph, RoadGraphError
from env.hazard import HazardModel

# length / speed is rounded to this many decimals before taking the ceiling, so that a
# quotient such as 3.0000000000000004 does not become 4 timesteps.
TRAVERSAL_DECIMALS = 9


class EdgeUnavailableError(RoadGraphError):
    """An agent tried to enter a road that is blocked or already at capacity."""


@dataclass(frozen=True)
class StepReport:
    """What changed during one ``Environment.step`` call.

    Attributes:
        time: The clock AFTER the step.
        newly_ignited: Roads whose hazard went from 0 to ``ignition_level`` in this step,
            sorted.
        newly_blocked: Roads that were not blocked before this step and are blocked after
            it, sorted.
    """

    time: int
    newly_ignited: tuple[EdgeKey, ...]
    newly_blocked: tuple[EdgeKey, ...]


class Environment:
    """True state of the disaster area and the rules for moving through it.

    Time is discrete and starts at 0. All agents move at the same ``speed`` (length units per
    timestep). Road capacity is hard: ``enter_edge`` refuses a road that is full or blocked.
    The random Generator belongs to the environment and drives hazard dynamics only (see the
    module docstring).
    """

    def __init__(
        self,
        graph: RoadGraph,
        hazard_model: HazardModel,
        rng: np.random.Generator,
        speed: float | None = None,
    ) -> None:
        """Create an environment at time 0.

        Args:
            graph: The true road graph. The environment takes ownership of it (no copy).
            hazard_model: The hazard dynamics applied to ``graph`` by ``step``.
            rng: Seeded Generator for hazard dynamics ONLY. The environment takes ownership;
                do not draw from it anywhere else.
            speed: Length units travelled per timestep (> 0). ``None`` means the median
                road length of ``graph``, so that a typical road takes one timestep.

        Raises:
            InvalidValueError: For an argument of the wrong type, a ``speed`` that is not a
                finite number > 0, or ``speed=None`` on a graph without roads.
        """
        if not isinstance(graph, RoadGraph):
            raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")
        if not isinstance(hazard_model, HazardModel):
            raise InvalidValueError(f"hazard_model must be a HazardModel, got {hazard_model!r}")
        if not isinstance(rng, np.random.Generator):
            raise InvalidValueError(
                f"rng must be a numpy.random.Generator (e.g. numpy.random.default_rng(seed)), "
                f"got {rng!r}"
            )
        if speed is None:
            lengths = [graph.length(u, v) for u, v in graph.edges()]
            if not lengths:
                raise InvalidValueError(
                    f"map {graph.name!r} has no roads, so there is no default speed; "
                    f"give an explicit speed > 0"
                )
            speed = statistics.median(lengths)
        elif (
            not isinstance(speed, Real)
            or isinstance(speed, bool)
            or not math.isfinite(speed)
            or speed <= 0
        ):
            raise InvalidValueError(f"speed must be a finite number > 0, got {speed!r}")

        self._graph = graph
        self._hazard_model = hazard_model
        self._rng = rng
        self._speed = float(speed)
        self._time = 0

    def __repr__(self) -> str:
        return (
            f"Environment(map={self._graph.name!r}, time={self._time}, speed={self._speed}, "
            f"{self._hazard_model!r})"
        )

    # ------------------------------------------------------------------ state

    @property
    def graph(self) -> RoadGraph:
        """The true road graph (hazard and occupancy included)."""
        return self._graph

    @property
    def hazard_model(self) -> HazardModel:
        """The hazard model that ``step`` applies to the graph."""
        return self._hazard_model

    @property
    def rng(self) -> np.random.Generator:
        """The environment's own Generator. For hazard dynamics ONLY; agents must not use it."""
        return self._rng

    @property
    def time(self) -> int:
        """Current timestep; 0 until the first ``step``."""
        return self._time

    @property
    def speed(self) -> float:
        """Length units every agent travels per timestep (> 0)."""
        return self._speed

    # ------------------------------------------------------------------ dynamics

    def step(self) -> StepReport:
        """Advance the hazards by one timestep, then the clock, and report what changed.

        This is the only method that draws from the environment's Generator. It does not
        move agents or touch occupancy.
        """
        blocked_before = set(self._hazard_model.blocked_edges(self._graph))
        ignited = self._hazard_model.step(self._graph, self._rng)
        self._time += 1
        newly_blocked = tuple(
            key
            for key in self._hazard_model.blocked_edges(self._graph)
            if key not in blocked_before
        )
        return StepReport(time=self._time, newly_ignited=tuple(ignited), newly_blocked=newly_blocked)

    # ------------------------------------------------------------------ movement rules

    def traversal_time(self, u: NodeId, v: NodeId) -> int:
        """Timesteps needed to cross road ``u — v``: ``max(1, ceil(length / speed))``."""
        ratio = round(self._graph.length(u, v) / self._speed, TRAVERSAL_DECIMALS)
        return max(1, math.ceil(ratio))

    def is_blocked(self, u: NodeId, v: NodeId) -> bool:
        """True if road ``u — v`` is blocked (hazard >= the model's ``block_threshold``)."""
        return self._hazard_model.is_blocked(self._graph, u, v)

    def can_enter(self, u: NodeId, v: NodeId) -> bool:
        """True if an agent may enter road ``u — v`` now: not blocked and not full."""
        return not self.is_blocked(u, v) and (
            self._graph.occupancy(u, v) < self._graph.capacity(u, v)
        )

    def enter_edge(self, u: NodeId, v: NodeId) -> None:
        """Put one agent on road ``u — v`` (occupancy + 1).

        Raises:
            EdgeUnavailableError: If the road is blocked or already at capacity; the
                occupancy is left unchanged.
        """
        if self.is_blocked(u, v):
            raise EdgeUnavailableError(
                f"road ({u!r}, {v!r}) is blocked (hazard {self._graph.hazard(u, v)} >= "
                f"block threshold {self._hazard_model.params.block_threshold})"
            )
        occupancy = self._graph.occupancy(u, v)
        capacity = self._graph.capacity(u, v)
        if occupancy >= capacity:
            raise EdgeUnavailableError(
                f"road ({u!r}, {v!r}) is full (occupancy {occupancy}, capacity {capacity})"
            )
        self._graph.set_occupancy(u, v, occupancy + 1)

    def leave_edge(self, u: NodeId, v: NodeId) -> None:
        """Take one agent off road ``u — v`` (occupancy - 1). Allowed on a blocked road.

        Raises:
            InvalidValueError: If the road is already empty.
        """
        occupancy = self._graph.occupancy(u, v)
        if occupancy == 0:
            raise InvalidValueError(f"road ({u!r}, {v!r}) is empty; no agent can leave it")
        self._graph.set_occupancy(u, v, occupancy - 1)

    def reset_occupancy(self) -> None:
        """Set the occupancy of every road to 0."""
        for u, v in self._graph.edges():
            self._graph.set_occupancy(u, v, 0)

    # ------------------------------------------------------------------ copying

    def copy(self) -> Environment:
        """Independent deep copy that will replay exactly the same hazard evolution.

        The graph (hazard and occupancy included), hazard parameters, clock, speed and the
        state of the Generator are all copied; neither environment affects the other
        afterwards. Stepping both the same number of times gives identical hazards, which is
        how every baseline is run on an identical scenario.
        """
        clone = Environment(
            self._graph.copy(),
            HazardModel(self._hazard_model.params),
            copy.deepcopy(self._rng),
            self._speed,
        )
        clone._time = self._time
        return clone
