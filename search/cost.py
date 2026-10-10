"""Edge and path cost for route planning (Phase 1, step 3).

``cost(e) = d(e) * (1 + alpha * congestion(e)) * (1 + beta * risk(e))`` (methodology
section 3). Congestion and risk come from a ``WorldView``, never from the graph, so the same
cost function works on ground truth (Phase 1) and on beliefs (Phase 3).

Because ``alpha, beta >= 0`` and both factors are in [0, 1], ``cost(e) >= d(e)``. That is
what keeps the straight-line A* heuristic admissible and consistent.

Full reference documentation: ``search/cost.txt``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Any

from env.graph import InvalidValueError, NodeId, RoadGraph
from search.world_view import WorldView


def _require_weight(name: str, value: Any) -> None:
    """Raise ``InvalidValueError`` unless ``value`` is a finite number >= 0 (not a bool)."""
    valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    if not valid or value < 0:
        raise InvalidValueError(f"{name} must be a finite number >= 0, got {value!r}")


@dataclass(frozen=True)
class CostParams:
    """Weights of the cost function (immutable). Both are tunable experiment parameters.

    Attributes:
        alpha: Weight of congestion, >= 0. A completely full road costs ``1 + alpha`` times
            its length. Default 1.0.
        beta: Weight of risk, >= 0. A road with risk 1 costs ``1 + beta`` times its length.
            Default 2.0 (risk matters more than crowding).

    Raises:
        InvalidValueError: If a weight is negative or not a finite number.
    """

    alpha: float = 1.0
    beta: float = 2.0

    def __post_init__(self) -> None:
        _require_weight("alpha", self.alpha)
        _require_weight("beta", self.beta)


def _fraction(name: str, value: Any, u: NodeId, v: NodeId) -> float:
    """Return ``value`` as a float, or raise ``InvalidValueError`` if it is not in [0, 1]."""
    if not isinstance(value, Real) or isinstance(value, bool) or not 0.0 <= value <= 1.0:
        raise InvalidValueError(
            f"the world view returned {name} {value!r} for road ({u!r}, {v!r}); "
            f"it must be a number in [0, 1]"
        )
    return float(value)


def edge_cost(
    graph: RoadGraph, u: NodeId, v: NodeId, view: WorldView, params: CostParams
) -> float:
    """Cost of crossing road ``u — v``: ``length * (1 + alpha*congestion) * (1 + beta*risk)``.

    Congestion and risk are read from ``view``; only the length is read from ``graph``. The
    result is always >= the length of the road. A blocked road still has a finite cost here:
    whether a road may be used at all is ``view.is_blocked``, which the searches check.

    Raises:
        InvalidValueError: If ``view`` returns a congestion or risk outside [0, 1]. The value
            is not clamped, because an out-of-range value means the view is broken.
        UnknownNodeError, UnknownEdgeError: If the road does not exist.
    """
    length = graph.length(u, v)
    congestion = _fraction("congestion", view.congestion(u, v), u, v)
    risk = _fraction("risk", view.risk(u, v), u, v)
    return length * (1.0 + params.alpha * congestion) * (1.0 + params.beta * risk)


def _path_nodes(graph: RoadGraph, path: Iterable[NodeId]) -> list[NodeId]:
    """Return ``path`` as a non-empty list whose first node is known to exist."""
    if isinstance(path, str):
        raise InvalidValueError(f"path must be a sequence of node ids, not the string {path!r}")
    nodes = list(path)
    if not nodes:
        raise InvalidValueError("path is empty; a path has at least one node")
    graph.node_type(nodes[0])  # UnknownNodeError for a one-node path with an unknown node
    return nodes


def path_cost(
    graph: RoadGraph, path: Iterable[NodeId], view: WorldView, params: CostParams
) -> float:
    """Sum of ``edge_cost`` over the consecutive roads of ``path``, added from the start.

    A one-node path costs 0.0. Blocked roads are not rejected; they are costed like any other.

    Raises:
        InvalidValueError: If ``path`` is empty or a string, or the view returns a value
            outside [0, 1].
        UnknownNodeError, UnknownEdgeError: If a node is unknown or two consecutive nodes are
            not joined by a road.
    """
    nodes = _path_nodes(graph, path)
    total = 0.0
    for u, v in zip(nodes, nodes[1:]):
        total += edge_cost(graph, u, v, view, params)
    return total


def path_length(graph: RoadGraph, path: Iterable[NodeId]) -> float:
    """Physical length of ``path``: the sum of the lengths of its consecutive roads.

    A one-node path has length 0.0.

    Raises:
        InvalidValueError: If ``path`` is empty or a string.
        UnknownNodeError, UnknownEdgeError: If a node is unknown or two consecutive nodes are
            not joined by a road.
    """
    nodes = _path_nodes(graph, path)
    total = 0.0
    for u, v in zip(nodes, nodes[1:]):
        total += graph.length(u, v)
    return total
