"""Hazard spread model for the evacuation planner (Phase 1, step 2).

"At each step, hazards spread to adjacent edges with a defined transition probability"
(methodology section 1). ``HazardModel`` implements that rule as a synchronous update of
the per-edge hazard level stored in a ``RoadGraph``. The model itself holds no per-graph
state: the hazard level lives only in the graph, which is the single source of truth.

Full reference documentation: ``env/hazard.txt``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from numbers import Integral, Real
from typing import Any

import numpy as np

from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph

# Hazard levels are rounded to this many decimals after growth, so that repeated additions
# (0.1 + 0.1 + 0.1 = 0.30000000000000004) cross ``block_threshold`` on the intended timestep.
HAZARD_DECIMALS = 9


class HazardType(Enum):
    """Kind of disaster. Selects a parameter preset via ``HazardParams.for_type``."""

    FIRE = "fire"
    FLOOD = "flood"
    EARTHQUAKE = "earthquake"


def _require_fraction(name: str, value: Any, *, zero_allowed: bool) -> None:
    """Raise ``InvalidValueError`` unless ``value`` is a number in [0, 1] (or (0, 1])."""
    interval = "[0, 1]" if zero_allowed else "(0, 1]"
    valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    if not valid or value > 1 or value < 0 or (value == 0 and not zero_allowed):
        raise InvalidValueError(f"{name} must be a number in {interval}, got {value!r}")


def _require_generator(rng: Any) -> None:
    """Raise ``InvalidValueError`` unless ``rng`` is a ``numpy.random.Generator``."""
    if not isinstance(rng, np.random.Generator):
        raise InvalidValueError(
            f"rng must be a numpy.random.Generator (e.g. numpy.random.default_rng(seed)), "
            f"got {rng!r}"
        )


@dataclass(frozen=True)
class HazardParams:
    """Parameters of the hazard spread model (immutable).

    Attributes:
        spread_prob: Probability in [0, 1] that ONE hazardous neighbouring road ignites a
            hazard-free road in one timestep.
        ignition_level: Hazard level in (0, 1] given to a road when it ignites.
        growth_rate: Amount in [0, 1] by which a hazardous road's level rises each timestep.
        block_threshold: A road is blocked when its hazard level is >= this value, in (0, 1].

    Raises:
        InvalidValueError: If a value is outside its range.
    """

    spread_prob: float
    ignition_level: float
    growth_rate: float
    block_threshold: float

    def __post_init__(self) -> None:
        _require_fraction("spread_prob", self.spread_prob, zero_allowed=True)
        _require_fraction("ignition_level", self.ignition_level, zero_allowed=False)
        _require_fraction("growth_rate", self.growth_rate, zero_allowed=True)
        _require_fraction("block_threshold", self.block_threshold, zero_allowed=False)

    @classmethod
    def for_type(cls, hazard_type: HazardType) -> HazardParams:
        """Return the tuned preset for ``hazard_type``.

        FIRE spreads and grows fast; FLOOD spreads more slowly, starts shallower and rises
        slowly; EARTHQUAKE blocks a road the moment it is hit and never spreads. The numbers
        and the reasoning behind them are in ``env/hazard.txt``.

        Raises:
            InvalidValueError: If ``hazard_type`` is not a ``HazardType``.
        """
        if hazard_type is HazardType.FIRE:
            return cls(spread_prob=0.10, ignition_level=0.3, growth_rate=0.10, block_threshold=0.7)
        if hazard_type is HazardType.FLOOD:
            return cls(spread_prob=0.05, ignition_level=0.1, growth_rate=0.05, block_threshold=0.6)
        if hazard_type is HazardType.EARTHQUAKE:
            return cls(spread_prob=0.0, ignition_level=1.0, growth_rate=0.0, block_threshold=0.7)
        raise InvalidValueError(f"hazard_type must be a HazardType, got {hazard_type!r}")


class HazardModel:
    """Stochastic hazard dynamics acting on the hazard levels of a ``RoadGraph``.

    The model is stateless apart from its immutable ``params``: every method takes the graph
    it acts on, so one model can drive any number of graphs. Hazard never decreases except
    through ``clear``.
    """

    def __init__(self, params: HazardParams) -> None:
        """Create a model with the given parameters."""
        if not isinstance(params, HazardParams):
            raise InvalidValueError(f"params must be a HazardParams, got {params!r}")
        self._params = params

    def __repr__(self) -> str:
        return f"HazardModel({self._params!r})"

    @property
    def params(self) -> HazardParams:
        """The (immutable) parameters of this model."""
        return self._params

    def step(self, graph: RoadGraph, rng: np.random.Generator) -> list[EdgeKey]:
        """Advance the hazard on ``graph`` by one timestep and return the newly ignited roads.

        The update is synchronous: everything is computed from the hazard levels at the start
        of the step, so the result does not depend on the order in which roads are stored.

        1. Growth: every road whose hazard is in (0, 1) rises by ``growth_rate``, clipped to 1.
        2. Ignition: every road with hazard 0 that shares a node with ``k >= 1`` hazardous
           roads ignites with probability ``1 - (1 - spread_prob) ** k`` and its hazard
           becomes ``ignition_level``.

        A road ignited in this step neither grows nor spreads in this step, so the hazard
        advances by at most one ring of roads per timestep. The candidate roads are processed
        in sorted ``edge_key`` order with a single ``rng.random(n)`` draw.

        Returns:
            The keys of the roads ignited in this step, sorted.

        Raises:
            InvalidValueError: If ``rng`` is not a ``numpy.random.Generator``.
        """
        _require_generator(rng)
        params = self._params
        snapshot = {key: graph.hazard(*key) for key in sorted(graph.edges())}

        hazardous_at: dict[NodeId, int] = {}
        for (u, v), level in snapshot.items():
            if level > 0.0:
                hazardous_at[u] = hazardous_at.get(u, 0) + 1
                hazardous_at[v] = hazardous_at.get(v, 0) + 1

        candidates: list[EdgeKey] = []
        hazardous_neighbours: list[int] = []
        for (u, v), level in snapshot.items():
            if 0.0 < level < 1.0:
                grown = min(1.0, round(level + params.growth_rate, HAZARD_DECIMALS))
                graph.set_hazard(u, v, max(level, grown))
            elif level == 0.0:
                # Two different roads share at most one node, so this counts each hazardous
                # neighbouring road exactly once.
                k = hazardous_at.get(u, 0) + hazardous_at.get(v, 0)
                if k:
                    candidates.append((u, v))
                    hazardous_neighbours.append(k)

        draws = rng.random(len(candidates))
        probabilities = 1.0 - (1.0 - params.spread_prob) ** np.asarray(
            hazardous_neighbours, dtype=float
        )
        ignited = [key for key, hit in zip(candidates, draws < probabilities) if hit]
        for u, v in ignited:
            graph.set_hazard(u, v, params.ignition_level)
        return ignited

    def ignite(
        self,
        graph: RoadGraph,
        edges: Iterable[tuple[NodeId, NodeId]],
        level: float | None = None,
    ) -> None:
        """Set the hazard of each road in ``edges`` to ``max(current, level)``.

        ``level`` defaults to ``ignition_level``. A road that is already more hazardous is
        left unchanged. Nothing is changed if any road is unknown.

        Raises:
            InvalidValueError: If ``level`` is not a number in (0, 1].
            UnknownNodeError, UnknownEdgeError: If a road does not exist.
        """
        if level is None:
            level = self._params.ignition_level
        else:
            _require_fraction("level", level, zero_allowed=False)
        current = [(u, v, graph.hazard(u, v)) for u, v in edges]
        for u, v, old in current:
            graph.set_hazard(u, v, max(old, level))

    def ignite_random(self, graph: RoadGraph, n: int, rng: np.random.Generator) -> list[EdgeKey]:
        """Ignite ``n`` distinct hazard-free roads chosen uniformly at random.

        The roads are drawn with ``rng`` from the sorted list of roads whose hazard is 0 and
        are set to ``ignition_level``.

        Returns:
            The keys of the ignited roads, sorted.

        Raises:
            InvalidValueError: If ``n`` is not an int >= 0, if fewer than ``n`` hazard-free
                roads are available, or if ``rng`` is not a ``numpy.random.Generator``.
        """
        _require_generator(rng)
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
            raise InvalidValueError(f"n must be an int >= 0, got {n!r}")
        available = [key for key in sorted(graph.edges()) if graph.hazard(*key) == 0.0]
        if n > len(available):
            raise InvalidValueError(
                f"cannot ignite {n} road(s): only {len(available)} hazard-free road(s) "
                f"in map {graph.name!r}"
            )
        if n == 0:
            return []
        picked = sorted(int(i) for i in rng.choice(len(available), size=int(n), replace=False))
        chosen = [available[i] for i in picked]
        for u, v in chosen:
            graph.set_hazard(u, v, self._params.ignition_level)
        return chosen

    def clear(self, graph: RoadGraph, u: NodeId, v: NodeId) -> None:
        """Set the hazard of road ``u — v`` to 0 (a responder cleared it).

        The road may re-ignite from hazardous neighbours in a later step.
        """
        graph.set_hazard(u, v, 0.0)

    def is_blocked(self, graph: RoadGraph, u: NodeId, v: NodeId) -> bool:
        """True if the hazard of road ``u — v`` is >= ``block_threshold``."""
        return graph.hazard(u, v) >= self._params.block_threshold

    def blocked_edges(self, graph: RoadGraph) -> list[EdgeKey]:
        """Keys of all blocked roads of ``graph``, sorted."""
        threshold = self._params.block_threshold
        return [key for key in sorted(graph.edges()) if graph.hazard(*key) >= threshold]
