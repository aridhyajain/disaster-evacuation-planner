"""Road graph and JSON map format for the evacuation planner (Phase 1, step 1).

The disaster area is a weighted graph G = (V, E) (methodology section 1). Nodes are
intersections, building exits and shelters; edges are road segments carrying a length, a
capacity, a hazard level and the current occupancy.

Capacity is the maximum number of agents that can be on the road at the same time. This is
how the methodology's "capacity (persons per timestep)" is interpreted: at every timestep a
road holds at most ``capacity`` persons.

``RoadGraph`` wraps an undirected ``networkx.Graph`` and is the only way the rest of the code
reads or writes node and edge attributes. Full reference documentation: ``env/graph.txt``.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import networkx as nx

NodeId = str
EdgeKey = tuple[str, str]

# An edge may be this much shorter than the straight-line distance between its endpoints
# before it is rejected (absorbs floating-point rounding in hand-written map files).
HEURISTIC_TOLERANCE = 1e-9


class RoadGraphError(Exception):
    """Base class for every error raised by this module."""


class UnknownNodeError(RoadGraphError, KeyError):
    """A node id that is not in the graph was used."""

    def __str__(self) -> str:
        # KeyError.__str__ would wrap the message in quotes.
        return str(self.args[0]) if self.args else ""


class UnknownEdgeError(RoadGraphError, KeyError):
    """Two nodes that are not joined by a road were used as an edge."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class InvalidValueError(RoadGraphError, ValueError):
    """A node or edge attribute value is outside its valid range."""


class MapFormatError(RoadGraphError, ValueError):
    """A map file (or map dictionary) is malformed or fails validation."""


class NodeType(Enum):
    """Kind of vertex in the road graph. The values are the strings used in map files."""

    INTERSECTION = "intersection"
    EXIT = "exit"
    SHELTER = "shelter"


def edge_key(u: NodeId, v: NodeId) -> EdgeKey:
    """Return the canonical key of the road between ``u`` and ``v``.

    The key is the two node ids in sorted order, so ``edge_key(u, v) == edge_key(v, u)``.
    This is a pure function: it does not check that the road exists.
    """
    return (u, v) if u <= v else (v, u)


def _is_real(value: Any) -> bool:
    """True for a finite int/float that is not a bool."""
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: Any) -> bool:
    """True for an integer that is not a bool."""
    return isinstance(value, Integral) and not isinstance(value, bool)


class RoadGraph:
    """Undirected road network with per-edge length, capacity, hazard and occupancy.

    Roads are bidirectional, so each road is stored once in an undirected ``networkx.Graph``.
    Consequences: ``(u, v)`` and ``(v, u)`` are the same road, capacity and occupancy are
    shared by both directions of travel, and ``edge_key`` is an unordered (sorted) pair.

    Invariants guaranteed for every edge: ``length > 0``, ``length`` is at least the
    straight-line distance between the endpoints (within ``HEURISTIC_TOLERANCE``),
    ``capacity >= 1``, ``0 <= hazard <= 1`` and ``occupancy >= 0``.

    ``capacity`` is the maximum number of agents that can be on the road at the same time
    (both directions combined). The graph only stores it; the limit is enforced by
    ``Environment.enter_edge`` (``env/environment.py``), not by ``set_occupancy``.
    """

    def __init__(self, name: str = "unnamed") -> None:
        """Create an empty road graph called ``name``."""
        self._name = name
        self._g: nx.Graph = nx.Graph()
        self._shelters: list[NodeId] = []
        self._exits: list[NodeId] = []

    def __repr__(self) -> str:
        return (
            f"RoadGraph(name={self._name!r}, nodes={self._g.number_of_nodes()}, "
            f"edges={self._g.number_of_edges()}, shelters={len(self._shelters)})"
        )

    @property
    def name(self) -> str:
        """Human-readable map name."""
        return self._name

    # ------------------------------------------------------------------ construction

    def add_node(
        self,
        node_id: NodeId,
        x: float,
        y: float,
        node_type: NodeType = NodeType.INTERSECTION,
        shelter_capacity: int | None = None,
    ) -> None:
        """Add a node at planar position ``(x, y)``.

        ``shelter_capacity`` (int >= 1) is required for SHELTER nodes and must be omitted for
        every other node type. Raises ``InvalidValueError`` for a duplicate id or bad values.
        """
        if not isinstance(node_id, str) or not node_id:
            raise InvalidValueError(f"node id must be a non-empty string, got {node_id!r}")
        if node_id in self._g:
            raise InvalidValueError(f"duplicate node id {node_id!r}")
        if not (_is_real(x) and _is_real(y)):
            raise InvalidValueError(
                f"node {node_id!r}: x and y must be finite numbers, got x={x!r}, y={y!r}"
            )
        if not isinstance(node_type, NodeType):
            raise InvalidValueError(
                f"node {node_id!r}: node_type must be a NodeType, got {node_type!r}"
            )
        if node_type is NodeType.SHELTER:
            if not _is_int(shelter_capacity) or shelter_capacity < 1:
                raise InvalidValueError(
                    f"shelter node {node_id!r} needs a capacity (int >= 1), "
                    f"got {shelter_capacity!r}"
                )
            shelter_capacity = int(shelter_capacity)
        elif shelter_capacity is not None:
            raise InvalidValueError(
                f"node {node_id!r}: only shelter nodes may have a capacity "
                f"(node type is {node_type.value})"
            )

        self._g.add_node(
            node_id, x=float(x), y=float(y), node_type=node_type, shelter_capacity=shelter_capacity
        )
        if node_type is NodeType.SHELTER:
            self._shelters.append(node_id)
        elif node_type is NodeType.EXIT:
            self._exits.append(node_id)

    def add_edge(
        self,
        u: NodeId,
        v: NodeId,
        capacity: int,
        length: float | None = None,
        hazard: float = 0.0,
    ) -> None:
        """Add the bidirectional road ``u — v`` with occupancy 0.

        ``capacity`` is the maximum number of agents that can be on the road at the same time.
        ``length`` defaults to the Euclidean distance between the endpoints. An explicit
        length shorter than that distance is rejected, because it would make the Euclidean
        A* heuristic inadmissible. Raises ``UnknownNodeError`` for an unknown endpoint and
        ``InvalidValueError`` for a self-loop, a duplicate road or bad values.
        """
        label = f"edge ({u!r}, {v!r})"
        for node in (u, v):
            if node not in self._g:
                raise UnknownNodeError(f"{label} references unknown node {node!r}")
        if u == v:
            raise InvalidValueError(f"{label} is a self-loop; a road must join two different nodes")
        if self._g.has_edge(u, v):
            raise InvalidValueError(
                f"duplicate {label}; roads are undirected, so ({v!r}, {u!r}) counts as the same road"
            )
        if not _is_int(capacity) or capacity < 1:
            raise InvalidValueError(f"{label}: capacity must be an int >= 1, got {capacity!r}")

        straight = self.euclidean(u, v)
        if length is None:
            if straight <= 0.0:
                raise InvalidValueError(
                    f"{label}: both endpoints are at the same position, so the default length "
                    f"would be 0; give an explicit length > 0"
                )
            length = straight
        elif not _is_real(length) or length <= 0:
            raise InvalidValueError(f"{label}: length must be a finite number > 0, got {length!r}")
        if length < straight - HEURISTIC_TOLERANCE:
            raise InvalidValueError(
                f"{label}: length {length} is shorter than the straight-line distance {straight} "
                f"between its endpoints, which would make the Euclidean A* heuristic inadmissible"
            )
        if not _is_real(hazard) or not 0.0 <= hazard <= 1.0:
            raise InvalidValueError(f"{label}: hazard must be a number in [0, 1], got {hazard!r}")

        self._g.add_edge(
            u, v, length=float(length), capacity=int(capacity), hazard=float(hazard), occupancy=0
        )

    def validate(self) -> None:
        """Check the whole-graph rules: at least one shelter, and every node can reach one.

        Raises ``InvalidValueError`` naming the offending nodes otherwise.
        """
        if not self._shelters:
            raise InvalidValueError("map has no shelter nodes; at least one is required")
        reached: set[NodeId] = set()
        for shelter in self._shelters:
            if shelter not in reached:
                reached |= nx.node_connected_component(self._g, shelter)
        stranded = [node for node in self._g.nodes if node not in reached]
        if stranded:
            shown = ", ".join(repr(node) for node in stranded[:10])
            more = "" if len(stranded) <= 10 else f" (and {len(stranded) - 10} more)"
            raise InvalidValueError(
                f"{len(stranded)} node(s) cannot reach any shelter: {shown}{more}"
            )

    # ------------------------------------------------------------------ internal lookups

    def _node(self, node: NodeId) -> dict[str, Any]:
        """Attribute dictionary of ``node`` or ``UnknownNodeError``."""
        try:
            return self._g.nodes[node]
        except (KeyError, TypeError):
            raise UnknownNodeError(f"unknown node {node!r} in map {self._name!r}") from None

    def _edge(self, u: NodeId, v: NodeId) -> dict[str, Any]:
        """Attribute dictionary of road ``u — v`` or ``UnknownNodeError`` / ``UnknownEdgeError``."""
        try:
            data = self._g.get_edge_data(u, v)
        except TypeError:
            data = None
        if data is None:
            self._node(u)
            self._node(v)
            raise UnknownEdgeError(f"no road between {u!r} and {v!r} in map {self._name!r}")
        return data

    # ------------------------------------------------------------------ topology and nodes

    def nodes(self) -> list[NodeId]:
        """All node ids, in insertion order."""
        return list(self._g.nodes)

    def edges(self) -> list[EdgeKey]:
        """Canonical key (see ``edge_key``) of every road, in a fixed, deterministic order.

        The roads are grouped by their first endpoint in ``nodes()`` order, and each group is
        in that node's ``neighbors`` order. For a map written by ``save_map`` or built by the
        grid generator this is the order in which the roads were added; for a hand-written
        map file it need not be.
        """
        return [edge_key(u, v) for u, v in self._g.edges]

    def has_node(self, node: NodeId) -> bool:
        """True if ``node`` is in the graph."""
        return node in self._g

    def has_edge(self, u: NodeId, v: NodeId) -> bool:
        """True if a road joins ``u`` and ``v`` (in either order)."""
        return self._g.has_edge(u, v)

    def neighbors(self, node: NodeId) -> list[NodeId]:
        """Nodes joined to ``node`` by a road, in the order the roads were added."""
        self._node(node)
        return list(self._g.adj[node])

    def node_type(self, node: NodeId) -> NodeType:
        """Kind of ``node`` (intersection, exit or shelter)."""
        return self._node(node)["node_type"]

    def position(self, node: NodeId) -> tuple[float, float]:
        """Planar coordinates ``(x, y)`` of ``node``."""
        data = self._node(node)
        return (data["x"], data["y"])

    def shelters(self) -> list[NodeId]:
        """Ids of all SHELTER nodes, in insertion order."""
        return list(self._shelters)

    def exits(self) -> list[NodeId]:
        """Ids of all EXIT nodes, in insertion order."""
        return list(self._exits)

    def shelter_capacity(self, node: NodeId) -> int:
        """Number of people shelter ``node`` can hold. ``InvalidValueError`` if not a shelter."""
        data = self._node(node)
        if data["node_type"] is not NodeType.SHELTER:
            raise InvalidValueError(
                f"node {node!r} is a {data['node_type'].value}, not a shelter; it has no capacity"
            )
        return data["shelter_capacity"]

    # ------------------------------------------------------------------ edge attributes

    @staticmethod
    def edge_key(u: NodeId, v: NodeId) -> EdgeKey:
        """Canonical hashable key of road ``u — v``; ``edge_key(u, v) == edge_key(v, u)``.

        The key is the two node ids in sorted order. It does not check that the road exists.
        Use it for reservation tables and belief dictionaries.
        """
        return edge_key(u, v)

    def length(self, u: NodeId, v: NodeId) -> float:
        """Physical length d(e) of road ``u — v`` (> 0)."""
        return self._edge(u, v)["length"]

    def capacity(self, u: NodeId, v: NodeId) -> int:
        """Capacity of road ``u — v``: the most agents that can be on it at the same time (>= 1)."""
        return self._edge(u, v)["capacity"]

    def hazard(self, u: NodeId, v: NodeId) -> float:
        """Current hazard level of road ``u — v``, in [0, 1]."""
        return self._edge(u, v)["hazard"]

    def occupancy(self, u: NodeId, v: NodeId) -> int:
        """Number of agents currently on road ``u — v`` (>= 0, both directions combined)."""
        return self._edge(u, v)["occupancy"]

    def congestion(self, u: NodeId, v: NodeId) -> float:
        """Occupancy over capacity of road ``u — v``, clipped to [0, 1]."""
        data = self._edge(u, v)
        return min(1.0, data["occupancy"] / data["capacity"])

    def set_hazard(self, u: NodeId, v: NodeId, value: float) -> None:
        """Set the hazard level of road ``u — v``; ``value`` must be in [0, 1]."""
        data = self._edge(u, v)
        if not _is_real(value) or not 0.0 <= value <= 1.0:
            raise InvalidValueError(
                f"hazard of edge ({u!r}, {v!r}) must be a number in [0, 1], got {value!r}"
            )
        data["hazard"] = float(value)

    def set_occupancy(self, u: NodeId, v: NodeId, value: int) -> None:
        """Set the occupancy of road ``u — v``; ``value`` must be an int >= 0.

        Occupancy may exceed capacity (overcrowding); ``congestion`` then saturates at 1.
        This low-level setter does not enforce capacity: the simulation moves agents through
        ``Environment.enter_edge`` / ``leave_edge``, which treat capacity as a hard limit.
        """
        data = self._edge(u, v)
        if not _is_int(value) or value < 0:
            raise InvalidValueError(
                f"occupancy of edge ({u!r}, {v!r}) must be an int >= 0, got {value!r}"
            )
        data["occupancy"] = int(value)

    # ------------------------------------------------------------------ geometry

    def euclidean(self, u: NodeId, v: NodeId) -> float:
        """Straight-line distance between nodes ``u`` and ``v`` (they need not be adjacent)."""
        a = self._node(u)
        b = self._node(v)
        return math.hypot(a["x"] - b["x"], a["y"] - b["y"])

    def nearest_shelter_distance(self, node: NodeId) -> float:
        """Straight-line distance from ``node`` to the closest shelter (the A* heuristic).

        Raises ``InvalidValueError`` if the graph has no shelters.
        """
        data = self._node(node)
        if not self._shelters:
            raise InvalidValueError(f"map {self._name!r} has no shelters")
        nodes = self._g.nodes
        x, y = data["x"], data["y"]
        return min(math.hypot(x - nodes[s]["x"], y - nodes[s]["y"]) for s in self._shelters)

    # ------------------------------------------------------------------ copying

    def copy(self) -> RoadGraph:
        """Independent deep copy that keeps every order of this graph exactly.

        ``nodes()``, ``edges()``, ``shelters()``, ``exits()`` and ``neighbors(n)`` for every
        node return the same lists, in the same order, on the copy as on the original (and on
        a copy of a copy). The searches break ties between equal-cost routes by neighbour
        order, so a run on a copy is the same run as on the original. Hazard and occupancy
        are copied too. Changing the copy never affects this graph, or vice versa.
        """
        clone = RoadGraph(self._name)
        # deepcopy, NOT nx.Graph.copy(): the latter re-inserts the roads in edges() order,
        # which lists some nodes' neighbours in a different order (OI-003). deepcopy copies
        # the adjacency dictionaries as they are; the attribute values are all immutable
        # (float, int, NodeType), so nothing is shared.
        clone._g = deepcopy(self._g)
        clone._shelters = list(self._shelters)
        clone._exits = list(self._exits)
        return clone


# ---------------------------------------------------------------------- map (de)serialisation

_TOP_KEYS = frozenset({"name", "nodes", "edges"})
_NODE_REQUIRED = frozenset({"id", "x", "y", "type"})
_NODE_KEYS = _NODE_REQUIRED | {"capacity"}
_EDGE_REQUIRED = frozenset({"u", "v", "capacity"})
_EDGE_KEYS = _EDGE_REQUIRED | {"length", "hazard"}


def _check_object(entry: Any, where: str, required: frozenset[str], allowed: frozenset[str]) -> None:
    """Raise ``MapFormatError`` unless ``entry`` is a dict with the right keys."""
    if not isinstance(entry, dict):
        raise MapFormatError(f"{where} must be a JSON object, got {type(entry).__name__}")
    missing = sorted(required - entry.keys())
    if missing:
        raise MapFormatError(f"{where} is missing required key(s): {', '.join(missing)}")
    unknown = sorted(str(key) for key in entry.keys() - allowed)
    if unknown:
        raise MapFormatError(
            f"{where} has unknown key(s): {', '.join(unknown)} "
            f"(allowed: {', '.join(sorted(allowed))})"
        )


def _build_graph(data: Any) -> RoadGraph:
    """Build and validate a ``RoadGraph`` from a parsed map dictionary."""
    _check_object(data, "map", _TOP_KEYS, _TOP_KEYS)
    if not isinstance(data["name"], str):
        raise MapFormatError(f'"name" must be a string, got {data["name"]!r}')
    for key in ("nodes", "edges"):
        if not isinstance(data[key], list):
            raise MapFormatError(f'"{key}" must be a list, got {type(data[key]).__name__}')

    graph = RoadGraph(data["name"])
    for index, entry in enumerate(data["nodes"]):
        where = f"nodes[{index}]"
        _check_object(entry, where, _NODE_REQUIRED, _NODE_KEYS)
        try:
            node_type = NodeType(entry["type"])
        except ValueError:
            valid = ", ".join(repr(t.value) for t in NodeType)
            raise MapFormatError(
                f"{where}: unknown node type {entry['type']!r}; expected one of {valid}"
            ) from None
        try:
            graph.add_node(entry["id"], entry["x"], entry["y"], node_type, entry.get("capacity"))
        except RoadGraphError as exc:
            raise MapFormatError(f"{where}: {exc}") from exc

    for index, entry in enumerate(data["edges"]):
        where = f"edges[{index}]"
        _check_object(entry, where, _EDGE_REQUIRED, _EDGE_KEYS)
        try:
            graph.add_edge(
                entry["u"],
                entry["v"],
                capacity=entry["capacity"],
                length=entry.get("length"),
                hazard=entry.get("hazard", 0.0),
            )
        except RoadGraphError as exc:
            raise MapFormatError(f"{where}: {exc}") from exc

    try:
        graph.validate()
    except RoadGraphError as exc:
        raise MapFormatError(str(exc)) from exc
    return graph


def map_from_dict(data: dict[str, Any], source: str = "<dict>") -> RoadGraph:
    """Build a validated ``RoadGraph`` from a map dictionary (the parsed JSON format).

    ``source`` is only used to prefix error messages. Raises ``MapFormatError`` for any
    structural or validation problem.
    """
    try:
        return _build_graph(data)
    except MapFormatError as exc:
        raise MapFormatError(f"{source}: {exc}") from exc.__cause__


def map_to_dict(graph: RoadGraph) -> dict[str, Any]:
    """Convert ``graph`` to a map dictionary in the JSON format.

    Lengths and current hazards are always written out. Occupancy is runtime state and is
    not part of the format.
    """
    nodes: list[dict[str, Any]] = []
    for node in graph.nodes():
        x, y = graph.position(node)
        node_type = graph.node_type(node)
        entry: dict[str, Any] = {"id": node, "x": x, "y": y, "type": node_type.value}
        if node_type is NodeType.SHELTER:
            entry["capacity"] = graph.shelter_capacity(node)
        nodes.append(entry)
    edges = [
        {
            "u": u,
            "v": v,
            "length": graph.length(u, v),
            "capacity": graph.capacity(u, v),
            "hazard": graph.hazard(u, v),
        }
        for u, v in graph.edges()
    ]
    return {"name": graph.name, "nodes": nodes, "edges": edges}


def _format_map(data: dict[str, Any]) -> str:
    """Serialise a map dictionary as JSON with one node or edge per line."""

    def block(key: str) -> str:
        rows = ",\n".join("    " + json.dumps(entry) for entry in data[key])
        return f'  "{key}": [\n{rows}\n  ]'

    return (
        "{\n"
        f'  "name": {json.dumps(data["name"])},\n'
        f'{block("nodes")},\n'
        f'{block("edges")}\n'
        "}\n"
    )


def load_map(path: str | Path) -> RoadGraph:
    """Load and validate a JSON map file.

    Raises ``MapFormatError`` (message starts with the file path) if the file is not valid
    JSON or breaks any rule of the map format, and ``FileNotFoundError`` if it does not exist.
    """
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise MapFormatError(f"{path}: not valid JSON ({exc})") from exc
    return map_from_dict(data, source=str(path))


def save_map(graph: RoadGraph, path: str | Path) -> None:
    """Write ``graph`` to ``path`` as a JSON map file (overwrites an existing file).

    The graph is not validated first; call ``graph.validate()`` if it was built by hand.
    """
    Path(path).write_text(_format_map(map_to_dict(graph)), encoding="utf-8")
