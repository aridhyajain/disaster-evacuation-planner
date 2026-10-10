"""Tests for env/map_generator.py: the seeded grid map generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from env.graph import InvalidValueError, load_map, map_to_dict, save_map
from env.map_generator import generate_grid_map

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"

# The exact call that produced maps/city_grid.json (also recorded in env/map_generator.txt).
CITY_GRID_ARGS: dict[str, Any] = dict(
    rows=10,
    cols=10,
    shelters=3,
    seed=42,
    exits=4,
    spacing=1.0,
    road_capacity=10,
    low_capacity_roads=10,
    low_capacity=2,
    shelter_capacity=60,
    name="city_grid",
)

# The exact call that produced maps/city_grid_tight.json: city_grid's layout with shelters of
# capacity 35, so that 100 agents fit overall (3 x 35 = 105) but not in the nearest shelters.
CITY_GRID_TIGHT_ARGS: dict[str, Any] = {
    **CITY_GRID_ARGS,
    "shelter_capacity": 35,
    "name": "city_grid_tight",
}

# The exact call that produced maps/city_grid_overfull.json: shelters of capacity 30, so that
# 100 agents can NOT all fit (3 x 30 = 90): the "every shelter fills" edge case.
CITY_GRID_OVERFULL_ARGS: dict[str, Any] = {
    **CITY_GRID_ARGS,
    "shelter_capacity": 30,
    "name": "city_grid_overfull",
}

# (file name, generator arguments, capacity of each shelter) of the two stress maps.
STRESS_MAPS = [
    ("city_grid_tight", CITY_GRID_TIGHT_ARGS, 35),
    ("city_grid_overfull", CITY_GRID_OVERFULL_ARGS, 30),
]


def make(seed: int | np.random.Generator, **overrides: Any) -> dict[str, Any]:
    """Generate a 6x7 test grid and return it as a map dictionary."""
    kwargs: dict[str, Any] = dict(exits=3, low_capacity_roads=5)
    kwargs.update(overrides)
    return map_to_dict(generate_grid_map(6, 7, 3, seed, **kwargs))


def test_same_seed_gives_same_map() -> None:
    assert make(1) == make(1)


def test_different_seed_gives_different_map() -> None:
    assert make(1) != make(2)


def test_generator_instance_matches_int_seed() -> None:
    assert make(np.random.default_rng(5)) == make(5)


def test_grid_structure() -> None:
    g = generate_grid_map(
        4, 5, 2, 0, exits=3, spacing=2.5, road_capacity=8, low_capacity_roads=6, low_capacity=1,
        shelter_capacity=30,
    )
    assert g.name == "grid_4x5"
    assert len(g.nodes()) == 20
    assert len(g.edges()) == 4 * 4 + 3 * 5  # horizontal + vertical roads
    assert g.position("r0c0") == (0.0, 0.0)
    assert g.position("r3c4") == (10.0, 7.5)  # (col * spacing, row * spacing)
    assert g.has_edge("r0c0", "r0c1") and g.has_edge("r0c0", "r1c0")
    assert not g.has_edge("r0c0", "r1c1")

    assert all(g.length(u, v) == 2.5 for u, v in g.edges())
    capacities = [g.capacity(u, v) for u, v in g.edges()]
    assert capacities.count(1) == 6
    assert capacities.count(8) == len(capacities) - 6

    corners = {"r0c0", "r0c4", "r3c0", "r3c4"}
    assert len(g.shelters()) == 2
    assert set(g.shelters()) <= corners  # corners are used first
    assert all(g.shelter_capacity(s) == 30 for s in g.shelters())
    assert len(g.exits()) == 3
    assert not set(g.exits()) & set(g.shelters())
    g.validate()


def test_more_shelters_than_corners_use_the_boundary() -> None:
    g = generate_grid_map(5, 5, 7, 3)
    assert len(g.shelters()) == 7
    assert {"r0c0", "r0c4", "r4c0", "r4c4"} <= set(g.shelters())
    for shelter in g.shelters():
        x, y = g.position(shelter)
        assert x in (0.0, 4.0) or y in (0.0, 4.0)


def test_defaults_and_single_row() -> None:
    g = generate_grid_map(1, 4, 1, 0)
    assert len(g.nodes()) == 4 and len(g.edges()) == 3
    assert g.exits() == []
    assert {g.capacity(u, v) for u, v in g.edges()} == {10}
    assert g.shelters()[0] in ("r0c0", "r0c3")


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(rows=0), "rows"),
        (dict(cols=-1), "cols"),
        (dict(rows=2.0), "rows"),
        (dict(rows=1, cols=1), "at least 2 nodes"),
        (dict(shelters=0), "shelters"),
        (dict(shelters=13), "shelters"),  # a 4x4 grid has 12 boundary nodes
        (dict(exits=-1), "exits"),
        (dict(exits=15), "exits"),  # 16 nodes - 2 shelters = 14 free nodes
        (dict(spacing=0), "spacing"),
        (dict(spacing=float("nan")), "spacing"),
        (dict(road_capacity=0), "road_capacity"),
        (dict(low_capacity=0), "low_capacity"),
        (dict(low_capacity_roads=25), "low_capacity_roads"),  # a 4x4 grid has 24 roads
        (dict(shelter_capacity=0), "shelter_capacity"),
    ],
)
def test_invalid_arguments(overrides: dict[str, Any], message: str) -> None:
    kwargs: dict[str, Any] = dict(rows=4, cols=4, shelters=2, seed=0)
    kwargs.update(overrides)
    with pytest.raises(InvalidValueError, match=message):
        generate_grid_map(**kwargs)


def test_generated_map_round_trips_through_json(tmp_path: Path) -> None:
    g = generate_grid_map(5, 6, 3, 11, exits=2, low_capacity_roads=4)
    save_map(g, tmp_path / "grid.json")
    assert map_to_dict(load_map(tmp_path / "grid.json")) == map_to_dict(g)


def test_city_grid_json_is_reproducible() -> None:
    generated = generate_grid_map(**CITY_GRID_ARGS)
    assert map_to_dict(generated) == map_to_dict(load_map(MAPS_DIR / "city_grid.json"))


@pytest.mark.parametrize("name, args, capacity", STRESS_MAPS)
def test_stress_map_json_is_reproducible(name: str, args: dict[str, Any], capacity: int) -> None:
    generated = generate_grid_map(**args)
    assert map_to_dict(generated) == map_to_dict(load_map(MAPS_DIR / f"{name}.json"))


@pytest.mark.parametrize("name, args, capacity", STRESS_MAPS)
def test_stress_map_loads_with_the_city_grid_layout(
    name: str, args: dict[str, Any], capacity: int
) -> None:
    g = load_map(MAPS_DIR / f"{name}.json")
    g.validate()
    assert g.name == name
    assert len(g.nodes()) == 100 and len(g.edges()) == 180
    assert len(g.shelters()) == 3
    assert [g.shelter_capacity(s) for s in g.shelters()] == [capacity] * 3
    assert sorted(g.capacity(u, v) for u, v in g.edges()).count(2) == 10  # bottleneck roads


@pytest.mark.parametrize("name, args, capacity", STRESS_MAPS)
def test_stress_map_differs_from_city_grid_only_in_name_and_shelter_capacity(
    name: str, args: dict[str, Any], capacity: int
) -> None:
    stress = map_to_dict(load_map(MAPS_DIR / f"{name}.json"))
    loose = map_to_dict(load_map(MAPS_DIR / "city_grid.json"))
    assert stress["edges"] == loose["edges"]

    def without_capacity(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in n.items() if k != "capacity"} for n in nodes]

    assert without_capacity(stress["nodes"]) == without_capacity(loose["nodes"])


def test_city_grid_tight_holds_100_agents_overall_but_no_two_shelters_do() -> None:
    g = load_map(MAPS_DIR / "city_grid_tight.json")
    capacities = [g.shelter_capacity(s) for s in g.shelters()]
    assert sum(capacities) == 105  # 100 agents fit, with 5 places to spare
    assert sum(capacities) - min(capacities) < 100  # ... but only if all three shelters are used


def test_city_grid_overfull_cannot_hold_100_agents() -> None:
    g = load_map(MAPS_DIR / "city_grid_overfull.json")
    assert sum(g.shelter_capacity(s) for s in g.shelters()) == 90  # at least 10 left outside
