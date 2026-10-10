"""Tests for env/graph.py: RoadGraph, the JSON map loader and the sample maps."""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Callable

import pytest

from env.graph import (
    HEURISTIC_TOLERANCE,
    InvalidValueError,
    MapFormatError,
    NodeType,
    RoadGraph,
    RoadGraphError,
    UnknownEdgeError,
    UnknownNodeError,
    edge_key,
    load_map,
    map_from_dict,
    map_to_dict,
    save_map,
)

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
SAMPLE_MAPS = ["tiny", "campus", "city_grid", "city_grid_tight", "city_grid_overfull"]


@pytest.fixture
def graph() -> RoadGraph:
    """Four nodes: exit a, intersection b, shelters s1 and s2.

        s2(-2,0) --- a(0,0) --- b(3,0)
                        \\         |
                         \\------ s1(3,4)
    """
    g = RoadGraph("small")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("b", 3.0, 0.0)
    g.add_node("s1", 3.0, 4.0, NodeType.SHELTER, 10)
    g.add_node("s2", -2.0, 0.0, NodeType.SHELTER, 5)
    g.add_edge("a", "b", capacity=4)
    g.add_edge("b", "s1", capacity=2, length=4.5, hazard=0.25)
    g.add_edge("a", "s2", capacity=3)
    g.add_edge("a", "s1", capacity=1)
    return g


def base_map() -> dict[str, Any]:
    """A small valid map dictionary that the validation tests then break."""
    return {
        "name": "inline",
        "nodes": [
            {"id": "a", "x": 0.0, "y": 0.0, "type": "exit"},
            {"id": "b", "x": 3.0, "y": 0.0, "type": "intersection"},
            {"id": "s", "x": 3.0, "y": 4.0, "type": "shelter", "capacity": 10},
        ],
        "edges": [
            {"u": "a", "v": "b", "capacity": 4},
            {"u": "b", "v": "s", "length": 4.5, "capacity": 2, "hazard": 0.25},
            {"u": "a", "v": "s", "capacity": 1},
        ],
    }


def write_map(tmp_path: Path, data: Any) -> Path:
    """Write ``data`` as JSON to a file in ``tmp_path`` and return its path."""
    path = tmp_path / "map.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def reachable(g: RoadGraph, start: str, banned: set[tuple[str, str]]) -> set[str]:
    """Nodes reachable from ``start`` without using the roads in ``banned``."""
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for nxt in g.neighbors(node):
            if nxt not in seen and g.edge_key(node, nxt) not in banned:
                seen.add(nxt)
                queue.append(nxt)
    return seen


# ---------------------------------------------------------------------- nodes and topology


def test_node_type_values() -> None:
    assert {t.value for t in NodeType} == {"intersection", "exit", "shelter"}


def test_name_and_repr(graph: RoadGraph) -> None:
    assert graph.name == "small"
    assert "small" in repr(graph)


def test_nodes_and_edges(graph: RoadGraph) -> None:
    assert graph.nodes() == ["a", "b", "s1", "s2"]
    assert graph.edges() == [("a", "b"), ("a", "s2"), ("a", "s1"), ("b", "s1")]


def test_edges_are_canonical_keys() -> None:
    g = RoadGraph()
    g.add_node("z", 0, 0)
    g.add_node("a", 1, 0, NodeType.SHELTER, 1)
    g.add_edge("z", "a", capacity=1)
    assert g.edges() == [("a", "z")]


def test_has_node_and_has_edge(graph: RoadGraph) -> None:
    assert graph.has_node("a") and not graph.has_node("zz")
    assert graph.has_edge("a", "b") and graph.has_edge("b", "a")
    assert not graph.has_edge("b", "s2")
    assert not graph.has_edge("a", "zz")


def test_neighbors(graph: RoadGraph) -> None:
    assert graph.neighbors("a") == ["b", "s2", "s1"]
    assert graph.neighbors("s2") == ["a"]


def test_node_type_and_position(graph: RoadGraph) -> None:
    assert graph.node_type("a") is NodeType.EXIT
    assert graph.node_type("b") is NodeType.INTERSECTION
    assert graph.node_type("s1") is NodeType.SHELTER
    assert graph.position("s1") == (3.0, 4.0)
    assert all(isinstance(value, float) for value in graph.position("a"))


def test_shelters_exits_and_shelter_capacity(graph: RoadGraph) -> None:
    assert graph.shelters() == ["s1", "s2"]
    assert graph.exits() == ["a"]
    assert graph.shelter_capacity("s1") == 10
    assert graph.shelter_capacity("s2") == 5


def test_shelter_capacity_of_non_shelter_raises(graph: RoadGraph) -> None:
    with pytest.raises(InvalidValueError, match="not a shelter"):
        graph.shelter_capacity("a")


def test_returned_lists_are_copies(graph: RoadGraph) -> None:
    graph.shelters().clear()
    graph.exits().clear()
    graph.nodes().clear()
    graph.neighbors("a").clear()
    assert graph.shelters() == ["s1", "s2"]
    assert graph.exits() == ["a"]
    assert len(graph.nodes()) == 4
    assert len(graph.neighbors("a")) == 3


# ---------------------------------------------------------------------- edge attributes


def test_edge_key_is_symmetric(graph: RoadGraph) -> None:
    assert graph.edge_key("a", "b") == graph.edge_key("b", "a") == ("a", "b")
    assert RoadGraph.edge_key("s1", "b") == edge_key("b", "s1") == ("b", "s1")
    assert hash(graph.edge_key("a", "b")) == hash(graph.edge_key("b", "a"))
    for u, v in graph.edges():
        assert graph.edge_key(u, v) == graph.edge_key(v, u) == (u, v)


def test_length_default_and_explicit(graph: RoadGraph) -> None:
    assert graph.length("a", "b") == pytest.approx(3.0)
    assert graph.length("a", "s1") == pytest.approx(5.0)
    assert graph.length("b", "s1") == 4.5


def test_capacity_hazard_occupancy_initial_values(graph: RoadGraph) -> None:
    assert graph.capacity("a", "b") == 4
    assert graph.hazard("a", "b") == 0.0
    assert graph.hazard("b", "s1") == 0.25
    for u, v in graph.edges():
        assert graph.occupancy(u, v) == 0
        assert graph.congestion(u, v) == 0.0


def test_edge_accessors_ignore_direction(graph: RoadGraph) -> None:
    graph.set_hazard("s1", "b", 0.5)
    graph.set_occupancy("s1", "b", 1)
    assert graph.length("b", "s1") == graph.length("s1", "b")
    assert graph.capacity("b", "s1") == graph.capacity("s1", "b") == 2
    assert graph.hazard("b", "s1") == graph.hazard("s1", "b") == 0.5
    assert graph.occupancy("b", "s1") == graph.occupancy("s1", "b") == 1
    assert graph.congestion("b", "s1") == graph.congestion("s1", "b") == 0.5


@pytest.mark.parametrize("value", [0, 0.0, 0.37, 1, 1.0])
def test_set_hazard_accepts_values_in_range(graph: RoadGraph, value: float) -> None:
    graph.set_hazard("a", "b", value)
    assert graph.hazard("a", "b") == value
    assert isinstance(graph.hazard("a", "b"), float)


@pytest.mark.parametrize("value", [-0.01, 1.01, 5, math.nan, math.inf, "0.5", None, True])
def test_set_hazard_rejects_invalid_values(graph: RoadGraph, value: Any) -> None:
    with pytest.raises(InvalidValueError, match="hazard"):
        graph.set_hazard("a", "b", value)
    assert graph.hazard("a", "b") == 0.0


@pytest.mark.parametrize("value", [0, 1, 4, 99])
def test_set_occupancy_accepts_non_negative_ints(graph: RoadGraph, value: int) -> None:
    graph.set_occupancy("a", "b", value)
    assert graph.occupancy("a", "b") == value


@pytest.mark.parametrize("value", [-1, 1.5, 2.0, "3", None, True])
def test_set_occupancy_rejects_invalid_values(graph: RoadGraph, value: Any) -> None:
    with pytest.raises(InvalidValueError, match="occupancy"):
        graph.set_occupancy("a", "b", value)
    assert graph.occupancy("a", "b") == 0


def test_congestion_is_occupancy_over_capacity_clipped(graph: RoadGraph) -> None:
    graph.set_occupancy("a", "b", 1)
    assert graph.congestion("a", "b") == pytest.approx(0.25)
    graph.set_occupancy("a", "b", 4)
    assert graph.congestion("a", "b") == 1.0
    graph.set_occupancy("a", "b", 40)
    assert graph.congestion("a", "b") == 1.0


# ---------------------------------------------------------------------- geometry


def test_euclidean(graph: RoadGraph) -> None:
    assert graph.euclidean("a", "s1") == pytest.approx(5.0)
    assert graph.euclidean("s1", "a") == pytest.approx(5.0)
    assert graph.euclidean("b", "s2") == pytest.approx(5.0)  # not adjacent
    assert graph.euclidean("a", "a") == 0.0


def test_nearest_shelter_distance(graph: RoadGraph) -> None:
    assert graph.nearest_shelter_distance("a") == pytest.approx(2.0)  # s2
    assert graph.nearest_shelter_distance("b") == pytest.approx(4.0)  # s1
    assert graph.nearest_shelter_distance("s1") == 0.0
    assert graph.nearest_shelter_distance("s2") == 0.0


def test_nearest_shelter_distance_without_shelters_raises() -> None:
    g = RoadGraph()
    g.add_node("a", 0, 0)
    with pytest.raises(InvalidValueError, match="no shelters"):
        g.nearest_shelter_distance("a")


# ---------------------------------------------------------------------- copy


def test_copy_is_equal_but_independent(graph: RoadGraph) -> None:
    graph.set_occupancy("a", "b", 2)
    clone = graph.copy()
    assert clone is not graph
    assert clone.name == graph.name
    assert map_to_dict(clone) == map_to_dict(graph)
    assert clone.occupancy("a", "b") == 2
    assert clone.neighbors("a") == graph.neighbors("a")

    clone.set_hazard("a", "b", 0.9)
    clone.set_occupancy("a", "b", 4)
    clone.add_node("new", 9.0, 9.0, NodeType.SHELTER, 3)
    clone.add_edge("new", "s1", capacity=2)
    assert graph.hazard("a", "b") == 0.0
    assert graph.occupancy("a", "b") == 2
    assert not graph.has_node("new")
    assert graph.shelters() == ["s1", "s2"]

    graph.set_hazard("a", "s2", 0.4)
    graph.set_occupancy("a", "s2", 3)
    assert clone.hazard("a", "s2") == 0.0
    assert clone.occupancy("a", "s2") == 0


def orders(g: RoadGraph) -> dict[str, Any]:
    """Every ordered list a RoadGraph exposes: nodes, roads, shelters, exits, neighbours."""
    return {
        "nodes": g.nodes(),
        "edges": g.edges(),
        "shelters": g.shelters(),
        "exits": g.exits(),
        "neighbors": {node: g.neighbors(node) for node in g.nodes()},
    }


@pytest.mark.parametrize("name", SAMPLE_MAPS)
def test_copy_preserves_node_edge_and_neighbour_order(name: str) -> None:
    g = load_map(MAPS_DIR / f"{name}.json")
    original = orders(g)
    clone = g.copy()
    assert clone.nodes() == g.nodes()
    assert clone.edges() == g.edges()
    for node in g.nodes():
        assert clone.neighbors(node) == g.neighbors(node), node
    assert orders(clone) == original
    assert orders(clone.copy()) == original  # a copy of a copy
    assert orders(clone.copy().copy()) == original
    assert orders(g) == original  # copying does not reorder the original either
    assert map_to_dict(clone) == map_to_dict(g)


def test_copy_preserves_order_when_roads_were_added_out_of_node_order() -> None:
    # The roads are added in an order that edges() does not reproduce: copying by re-inserting
    # the roads in edges() order (what networkx.Graph.copy() does) would list the neighbours of
    # "c" as ["a", "b", "d"] instead of ["b", "d", "a"].
    g = RoadGraph("scrambled")
    for index, node in enumerate("abcd"):
        g.add_node(node, float(index), 0.0, NodeType.SHELTER if node == "d" else NodeType.EXIT,
                   5 if node == "d" else None)
    g.add_edge("c", "b", capacity=1)
    g.add_edge("d", "c", capacity=1)
    g.add_edge("c", "a", capacity=1, length=2.0)
    g.add_edge("a", "b", capacity=1)
    assert g.neighbors("c") == ["b", "d", "a"]
    assert g.neighbors("a") == ["c", "b"]
    clone = g.copy()
    assert orders(clone) == orders(g)
    assert orders(clone.copy()) == orders(g)


def test_copy_keeps_hazard_and_occupancy_of_every_road() -> None:
    g = load_map(MAPS_DIR / "campus.json")
    for index, (u, v) in enumerate(g.edges()):
        g.set_hazard(u, v, (index % 5) / 4)
        g.set_occupancy(u, v, index % 3)
    clone = g.copy()
    for u, v in g.edges():
        assert clone.hazard(u, v) == g.hazard(u, v)
        assert clone.occupancy(u, v) == g.occupancy(u, v)
        assert clone.length(u, v) == g.length(u, v)
        assert clone.capacity(u, v) == g.capacity(u, v)


# ---------------------------------------------------------------------- unknown nodes / edges


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.neighbors("zz"),
        lambda g: g.node_type("zz"),
        lambda g: g.position("zz"),
        lambda g: g.shelter_capacity("zz"),
        lambda g: g.euclidean("a", "zz"),
        lambda g: g.euclidean("zz", "a"),
        lambda g: g.nearest_shelter_distance("zz"),
        lambda g: g.length("a", "zz"),
        lambda g: g.capacity("zz", "a"),
        lambda g: g.hazard("zz", "a"),
        lambda g: g.occupancy("a", "zz"),
        lambda g: g.congestion("a", "zz"),
        lambda g: g.set_hazard("a", "zz", 0.5),
        lambda g: g.set_occupancy("zz", "a", 1),
        lambda g: g.neighbors(["unhashable"]),
        lambda g: g.length(["unhashable"], "a"),
    ],
)
def test_unknown_node_raises(graph: RoadGraph, call: Callable[[RoadGraph], Any]) -> None:
    with pytest.raises(UnknownNodeError, match="unknown node") as info:
        call(graph)
    assert isinstance(info.value, KeyError)
    assert isinstance(info.value, RoadGraphError)
    assert not str(info.value).startswith(("'", '"'))  # readable, not a quoted KeyError


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.length("b", "s2"),
        lambda g: g.capacity("b", "s2"),
        lambda g: g.hazard("s2", "b"),
        lambda g: g.occupancy("b", "s2"),
        lambda g: g.congestion("b", "s2"),
        lambda g: g.set_hazard("b", "s2", 0.5),
        lambda g: g.set_occupancy("b", "s2", 1),
        lambda g: g.length("a", "a"),
    ],
)
def test_unknown_edge_raises(graph: RoadGraph, call: Callable[[RoadGraph], Any]) -> None:
    with pytest.raises(UnknownEdgeError, match="no road between") as info:
        call(graph)
    assert isinstance(info.value, KeyError)
    assert not isinstance(info.value, UnknownNodeError)


# ---------------------------------------------------------------------- add_node / add_edge


@pytest.mark.parametrize(
    "args, message",
    [
        (("a", 1.0, 1.0), "duplicate node id 'a'"),
        (("", 1.0, 1.0), "non-empty string"),
        ((7, 1.0, 1.0), "non-empty string"),
        (("n", math.nan, 1.0), "finite numbers"),
        (("n", 1.0, "2"), "finite numbers"),
        (("n", 1.0, 1.0, "shelter", 5), "NodeType"),
        (("n", 1.0, 1.0, NodeType.SHELTER), "needs a capacity"),
        (("n", 1.0, 1.0, NodeType.SHELTER, 0), "needs a capacity"),
        (("n", 1.0, 1.0, NodeType.SHELTER, 2.5), "needs a capacity"),
        (("n", 1.0, 1.0, NodeType.EXIT, 5), "only shelter nodes"),
    ],
)
def test_add_node_validation(graph: RoadGraph, args: tuple, message: str) -> None:
    with pytest.raises(InvalidValueError, match=message):
        graph.add_node(*args)
    assert graph.nodes() == ["a", "b", "s1", "s2"]


@pytest.mark.parametrize(
    "u, v, kwargs, message",
    [
        ("a", "a", {"capacity": 1}, "self-loop"),
        ("a", "b", {"capacity": 1}, "duplicate"),
        ("b", "a", {"capacity": 1}, "duplicate"),
        ("b", "s2", {"capacity": 0}, "capacity"),
        ("b", "s2", {"capacity": 1.5}, "capacity"),
        ("b", "s2", {"capacity": True}, "capacity"),
        ("b", "s2", {"capacity": 1, "length": 0}, "length"),
        ("b", "s2", {"capacity": 1, "length": -5.0}, "length"),
        ("b", "s2", {"capacity": 1, "length": math.inf}, "length"),
        ("b", "s2", {"capacity": 1, "length": 4.9}, "straight-line"),
        ("b", "s2", {"capacity": 1, "hazard": 1.5}, "hazard"),
        ("b", "s2", {"capacity": 1, "hazard": -0.5}, "hazard"),
    ],
)
def test_add_edge_validation(
    graph: RoadGraph, u: str, v: str, kwargs: dict[str, Any], message: str
) -> None:
    before = graph.edges()
    with pytest.raises(InvalidValueError, match=message):
        graph.add_edge(u, v, **kwargs)
    assert graph.edges() == before


def test_add_edge_unknown_node(graph: RoadGraph) -> None:
    with pytest.raises(UnknownNodeError, match="unknown node 'zz'"):
        graph.add_edge("a", "zz", capacity=1)


def test_add_edge_between_coincident_nodes_needs_explicit_length(graph: RoadGraph) -> None:
    graph.add_node("a2", 0.0, 0.0)
    with pytest.raises(InvalidValueError, match="same position"):
        graph.add_edge("a", "a2", capacity=1)
    graph.add_edge("a", "a2", capacity=1, length=0.5)
    assert graph.length("a", "a2") == 0.5


def test_heuristic_tolerance() -> None:
    g = RoadGraph()
    g.add_node("a", 0.0, 0.0)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 2.0, 0.0)
    g.add_edge("a", "b", capacity=1, length=1.0 - HEURISTIC_TOLERANCE / 10)  # rounding noise: ok
    with pytest.raises(InvalidValueError, match=r"edge \('b', 'c'\).*straight-line"):
        g.add_edge("b", "c", capacity=1, length=1.0 - 1e-6)


def test_validate(graph: RoadGraph) -> None:
    graph.validate()
    graph.add_node("island", 50.0, 50.0)
    with pytest.raises(InvalidValueError, match="cannot reach any shelter: 'island'"):
        graph.validate()

    empty = RoadGraph()
    empty.add_node("a", 0, 0)
    with pytest.raises(InvalidValueError, match="no shelter"):
        empty.validate()


# ---------------------------------------------------------------------- load / save


def test_load_map(tmp_path: Path) -> None:
    g = load_map(write_map(tmp_path, base_map()))
    assert g.name == "inline"
    assert g.nodes() == ["a", "b", "s"]
    assert g.edges() == [("a", "b"), ("a", "s"), ("b", "s")]
    assert g.node_type("a") is NodeType.EXIT
    assert g.shelters() == ["s"] and g.shelter_capacity("s") == 10
    assert g.length("a", "b") == pytest.approx(3.0)  # default: Euclidean
    assert g.length("a", "s") == pytest.approx(5.0)  # default: Euclidean
    assert g.length("b", "s") == 4.5  # explicit
    assert g.hazard("a", "b") == 0.0  # default
    assert g.hazard("b", "s") == 0.25  # explicit
    assert g.capacity("b", "s") == 2
    assert all(g.occupancy(u, v) == 0 for u, v in g.edges())


def test_load_map_accepts_str_path(tmp_path: Path) -> None:
    assert load_map(str(write_map(tmp_path, base_map()))).name == "inline"


def test_load_map_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_map(tmp_path / "does_not_exist.json")


def test_save_and_load_round_trip(tmp_path: Path, graph: RoadGraph) -> None:
    graph.set_hazard("a", "b", 0.6)
    graph.set_occupancy("a", "b", 3)  # runtime state: not saved
    path = tmp_path / "saved.json"
    save_map(graph, path)
    loaded = load_map(path)
    assert map_to_dict(loaded) == map_to_dict(graph)
    assert loaded.hazard("a", "b") == 0.6
    assert loaded.occupancy("a", "b") == 0
    assert loaded.neighbors("a") == graph.neighbors("a")
    assert json.loads(path.read_text(encoding="utf-8")) == map_to_dict(graph)


def test_map_dict_round_trip() -> None:
    data = map_to_dict(map_from_dict(base_map()))
    assert data["name"] == "inline"
    assert data["nodes"][2] == {"id": "s", "x": 3.0, "y": 4.0, "type": "shelter", "capacity": 10}
    assert "capacity" not in data["nodes"][0]
    assert {"u": "b", "v": "s", "length": 4.5, "capacity": 2, "hazard": 0.25} in data["edges"]
    assert map_to_dict(map_from_dict(data)) == data


def _add_node(m: dict, **node: Any) -> None:
    m["nodes"].append(node)


def _add_edge(m: dict, **edge: Any) -> None:
    m["edges"].append(edge)


def _no_shelters(m: dict) -> None:
    m["nodes"][2] = {"id": "s", "x": 3.0, "y": 4.0, "type": "intersection"}


def _shelterless_component(m: dict) -> None:
    _add_node(m, id="x", x=9.0, y=9.0, type="intersection")
    _add_node(m, id="y", x=9.0, y=8.0, type="exit")
    _add_edge(m, u="x", v="y", capacity=1)


INVALID_MAPS: list[tuple[str, Callable[[dict], Any], str]] = [
    (
        "duplicate node id",
        lambda m: _add_node(m, id="a", x=9.0, y=9.0, type="intersection"),
        r"nodes\[3\]: duplicate node id 'a'",
    ),
    (
        "edge to unknown node",
        lambda m: _add_edge(m, u="a", v="zz", capacity=1),
        r"edges\[3\]: .*unknown node 'zz'",
    ),
    ("self-loop", lambda m: _add_edge(m, u="a", v="a", capacity=1), r"edges\[3\]: .*self-loop"),
    (
        "duplicate edge",
        lambda m: _add_edge(m, u="a", v="b", capacity=1),
        r"edges\[3\]: duplicate edge \('a', 'b'\)",
    ),
    (
        "reversed duplicate edge",
        lambda m: _add_edge(m, u="b", v="a", capacity=1),
        r"edges\[3\]: duplicate edge \('b', 'a'\)",
    ),
    ("zero length", lambda m: m["edges"][0].update(length=0), r"edges\[0\]: .*length"),
    ("negative length", lambda m: m["edges"][0].update(length=-3.0), r"edges\[0\]: .*length"),
    ("zero capacity", lambda m: m["edges"][0].update(capacity=0), r"edges\[0\]: .*capacity"),
    ("negative capacity", lambda m: m["edges"][0].update(capacity=-2), r"edges\[0\]: .*capacity"),
    ("fractional capacity", lambda m: m["edges"][0].update(capacity=2.5), r"edges\[0\]: .*capacity"),
    ("missing edge capacity", lambda m: m["edges"][0].pop("capacity"), r"edges\[0\] is missing.*capacity"),
    ("hazard below 0", lambda m: m["edges"][0].update(hazard=-0.1), r"edges\[0\]: .*hazard"),
    ("hazard above 1", lambda m: m["edges"][0].update(hazard=1.5), r"edges\[0\]: .*hazard"),
    (
        "shelter without capacity",
        lambda m: m["nodes"][2].pop("capacity"),
        r"nodes\[2\]: shelter node 's' needs a capacity",
    ),
    (
        "shelter with zero capacity",
        lambda m: m["nodes"][2].update(capacity=0),
        r"nodes\[2\]: shelter node 's' needs a capacity",
    ),
    ("no shelters", _no_shelters, "no shelter"),
    (
        "isolated node",
        lambda m: _add_node(m, id="x", x=9.0, y=9.0, type="intersection"),
        "1 node.*cannot reach any shelter: 'x'",
    ),
    ("component without shelter", _shelterless_component, "2 node.*cannot reach any shelter: 'x', 'y'"),
    (
        "edge shorter than straight line",
        lambda m: m["edges"][0].update(length=2.9),
        r"edges\[0\]: edge \('a', 'b'\): length 2.9 is shorter than the straight-line distance",
    ),
    (
        "coincident endpoints without length",
        lambda m: m["nodes"][1].update(x=0.0, y=0.0),
        r"edges\[0\]: .*same position",
    ),
    ("unknown node type", lambda m: m["nodes"][1].update(type="bunker"), r"nodes\[1\]: unknown node type 'bunker'"),
    ("capacity on non-shelter", lambda m: m["nodes"][0].update(capacity=5), r"nodes\[0\]: .*only shelter"),
    ("non-finite coordinate", lambda m: m["nodes"][0].update(x=math.nan), r"nodes\[0\]: .*finite"),
    ("non-string node id", lambda m: m["nodes"][1].update(id=7), r"nodes\[1\]: .*non-empty string"),
    ("missing node key", lambda m: m["nodes"][0].pop("x"), r"nodes\[0\] is missing required key\(s\): x"),
    ("misspelt edge key", lambda m: m["edges"][0].update(lenght=3.0), r"edges\[0\] has unknown key\(s\): lenght"),
    ("node is not an object", lambda m: m["nodes"].append("a"), r"nodes\[3\] must be a JSON object"),
    ("missing name", lambda m: m.pop("name"), "missing required key.*name"),
    ("nodes is not a list", lambda m: m.update(nodes={}), '"nodes" must be a list'),
]


@pytest.mark.parametrize(
    "mutate, message",
    [pytest.param(mutate, message, id=label) for label, mutate, message in INVALID_MAPS],
)
def test_load_map_rejects_invalid_map(
    tmp_path: Path, mutate: Callable[[dict], Any], message: str
) -> None:
    data = base_map()
    mutate(data)
    path = write_map(tmp_path, data)
    with pytest.raises(MapFormatError, match=message) as info:
        load_map(path)
    assert str(info.value).startswith(str(path))  # the error says which file is broken
    assert isinstance(info.value, ValueError)


def test_load_map_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text('{"name": "broken", "nodes": [', encoding="utf-8")
    with pytest.raises(MapFormatError, match="not valid JSON"):
        load_map(path)


def test_load_map_rejects_non_object_top_level(tmp_path: Path) -> None:
    with pytest.raises(MapFormatError, match="must be a JSON object"):
        load_map(write_map(tmp_path, [1, 2, 3]))


def test_load_map_heuristic_tolerance(tmp_path: Path) -> None:
    data = base_map()
    data["edges"][0]["length"] = 3.0 - HEURISTIC_TOLERANCE / 10
    assert load_map(write_map(tmp_path, data)).length("a", "b") < 3.0
    data["edges"][0]["length"] = 3.0 - 1e-6
    with pytest.raises(MapFormatError, match=r"edge \('a', 'b'\).*inadmissible"):
        load_map(write_map(tmp_path, data))


# ---------------------------------------------------------------------- sample maps


@pytest.mark.parametrize("name", SAMPLE_MAPS)
def test_sample_map_loads_and_keeps_heuristic_admissible(name: str) -> None:
    g = load_map(MAPS_DIR / f"{name}.json")
    assert g.name == name
    g.validate()
    for u, v in g.edges():
        assert g.length(u, v) > 0
        assert g.length(u, v) >= g.euclidean(u, v) - HEURISTIC_TOLERANCE, (u, v)
        assert g.capacity(u, v) >= 1
        assert g.hazard(u, v) == 0.0
        assert g.occupancy(u, v) == 0
    for node in g.nodes():
        assert g.nearest_shelter_distance(node) >= 0.0
        assert reachable(g, node, set()) & set(g.shelters())


@pytest.mark.parametrize("name", SAMPLE_MAPS)
def test_sample_map_survives_save_and_reload(tmp_path: Path, name: str) -> None:
    g = load_map(MAPS_DIR / f"{name}.json")
    save_map(g, tmp_path / "copy.json")
    assert map_to_dict(load_map(tmp_path / "copy.json")) == map_to_dict(g)


def test_tiny_map_shape() -> None:
    g = load_map(MAPS_DIR / "tiny.json")
    assert len(g.nodes()) == 8
    assert len(g.shelters()) == 1
    assert len(g.exits()) == 1


def test_campus_map_shape() -> None:
    g = load_map(MAPS_DIR / "campus.json")
    assert len(g.nodes()) == 30
    assert len(g.shelters()) == 2
    assert len(g.exits()) == 2

    # The footbridge is the deliberate bottleneck: the lowest-capacity road on the map.
    footbridge = g.edge_key("west_junction", "east_junction")
    assert g.capacity(*footbridge) == 2
    assert min(g.capacity(u, v) for u, v in g.edges()) == 2

    # At least two alternative river crossings: both exits still reach both shelters with
    # the footbridge closed, and even with the main north bridge closed as well.
    main_bridge = g.edge_key("bridge_north_w", "bridge_north_e")
    for banned in ({footbridge}, {footbridge, main_bridge}):
        for start in g.exits():
            assert set(g.shelters()) <= reachable(g, start, banned)


def test_city_grid_map_shape() -> None:
    g = load_map(MAPS_DIR / "city_grid.json")
    assert len(g.nodes()) == 100
    assert len(g.edges()) == 180
    assert len(g.shelters()) == 3
    assert {g.length(u, v) for u, v in g.edges()} == {1.0}  # uniform road lengths
    xs = {g.position(n)[0] for n in g.nodes()}
    ys = {g.position(n)[1] for n in g.nodes()}
    assert xs == ys == {float(i) for i in range(10)}
    for shelter in g.shelters():  # shelters sit on the boundary
        x, y = g.position(shelter)
        assert x in (0.0, 9.0) or y in (0.0, 9.0)
    capacities = [g.capacity(u, v) for u, v in g.edges()]
    low = min(capacities)
    assert low < max(capacities)
    assert 1 <= capacities.count(low) <= 20  # "a few" low-capacity roads
