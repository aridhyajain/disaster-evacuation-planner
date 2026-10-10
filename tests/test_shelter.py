"""Tests for agents/shelter.py: shelter agents and the shelter registry (admission control)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.base import Agent
from agents.shelter import ShelterAgent, ShelterFullError, ShelterRegistry
from env.graph import InvalidValueError, UnknownNodeError, load_map

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"


def registry() -> ShelterRegistry:
    """Two shelters: 'n' with 2 places, 'f' with 1."""
    return ShelterRegistry([ShelterAgent("n", 2), ShelterAgent("f", 1)])


# ---------------------------------------------------------------------- ShelterAgent


def test_new_shelter_is_empty_and_open() -> None:
    shelter = ShelterAgent("s", 3)
    assert shelter.node == "s" and shelter.capacity == 3
    assert shelter.reserved == frozenset() and shelter.admitted == ()
    assert shelter.free_places == 3 and shelter.is_open
    assert "ShelterAgent" in repr(shelter)
    assert not isinstance(shelter, Agent)  # not a mobile agent of the simulation


def test_reservations_and_admissions_share_the_capacity() -> None:
    shelter = ShelterAgent("s", 2)
    shelter.reserve(1)
    assert shelter.holds(1) and shelter.free_places == 1
    shelter.admit(1)  # the reservation becomes a taken place, it is not counted twice
    assert shelter.admitted == (1,) and shelter.reserved == frozenset()
    assert shelter.free_places == 1
    shelter.reserve(2)
    assert not shelter.is_open
    with pytest.raises(ShelterFullError):
        shelter.reserve(3)
    with pytest.raises(ShelterFullError):
        shelter.admit(3, walk_in=True)
    assert shelter.release(2) and not shelter.release(2)
    shelter.admit(4, walk_in=True)
    assert shelter.admitted == (1, 4) and not shelter.is_open


def test_admits_only_with_a_reservation() -> None:
    shelter = ShelterAgent("s", 5)
    assert not shelter.admits(1)
    with pytest.raises(InvalidValueError, match="no reservation"):
        shelter.admit(1)
    shelter.reserve(1)
    assert shelter.admits(1)


def test_an_agent_cannot_hold_two_places() -> None:
    shelter = ShelterAgent("s", 5)
    shelter.reserve(1)
    with pytest.raises(InvalidValueError, match="already"):
        shelter.reserve(1)
    shelter.admit(1)
    with pytest.raises(InvalidValueError, match="already"):
        shelter.reserve(1)
    with pytest.raises(InvalidValueError, match="already admitted"):
        shelter.admit(1, walk_in=True)


@pytest.mark.parametrize("node, capacity", [("", 1), (3, 1), ("s", 0), ("s", 1.5), ("s", True)])
def test_shelter_agent_validation(node: object, capacity: object) -> None:
    with pytest.raises(InvalidValueError):
        ShelterAgent(node, capacity)  # type: ignore[arg-type]


def test_agent_ids_are_validated() -> None:
    shelter = ShelterAgent("s", 2)
    for bad in (-1, 1.0, "1", True):
        with pytest.raises(InvalidValueError, match="agent_id"):
            shelter.reserve(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- ShelterRegistry


def test_registry_from_a_map() -> None:
    graph = load_map(MAPS_DIR / "campus.json")
    shelters = ShelterRegistry.from_graph(graph)
    assert shelters.nodes() == graph.shelters()
    for node in graph.shelters():
        assert shelters.shelter(node).capacity == graph.shelter_capacity(node)
        assert shelters.is_shelter(node)
    assert not shelters.is_shelter("admin")
    assert shelters.loads() == {node: 0 for node in graph.shelters()}
    assert "ShelterRegistry" in repr(shelters)


def test_open_shelters_close_on_reservations() -> None:
    shelters = registry()
    assert shelters.open_shelters() == ("n", "f")
    shelters.reserve(1, "f")
    assert shelters.open_shelters() == ("n",)
    assert shelters.open_shelters(["f"]) == ()
    assert shelters.open_shelters(["f", "n"]) == ("n",)  # registry order, not the given order
    shelters.reserve(2, "n")
    shelters.reserve(3, "n")
    assert shelters.open_shelters() == ()
    shelters.release(1)
    assert shelters.open_shelters() == ("f",)


def test_one_reservation_per_agent() -> None:
    shelters = registry()
    shelters.reserve(1, "n")
    assert shelters.reservation_of(1) == "n"
    with pytest.raises(InvalidValueError, match="release it first"):
        shelters.reserve(1, "f")
    assert shelters.release(1) == "n"
    assert shelters.reservation_of(1) is None
    assert shelters.release(1) is None
    shelters.reserve(1, "f")
    assert shelters.reservation_of(1) == "f"


def test_admission_rules() -> None:
    shelters = registry()
    shelters.reserve(1, "n")
    assert shelters.admits(1, "n")
    assert not shelters.admits(1, "f")  # holds a place elsewhere: passing through
    assert shelters.admits(2, "f")  # no reservation anywhere and a free place: walk-in
    shelters.reserve(3, "f")
    assert not shelters.admits(2, "f")  # the only place is reserved for agent 3
    assert shelters.admits(3, "f")


def test_admit_converts_the_reservation() -> None:
    shelters = registry()
    shelters.reserve(1, "n")
    shelters.admit(1, "n")
    assert shelters.reservation_of(1) is None
    assert shelters.shelter("n").admitted == (1,)
    assert shelters.loads() == {"n": 1, "f": 0}
    shelters.admit(2, "f")  # walk-in
    assert shelters.loads() == {"n": 1, "f": 1}
    with pytest.raises(InvalidValueError, match="does not admit"):
        shelters.admit(3, "f")


def test_registry_never_exceeds_capacity() -> None:
    shelters = registry()
    admitted = 0
    for agent in range(10):
        for node in shelters.open_shelters():
            shelters.reserve(agent, node)
            shelters.admit(agent, node)
            admitted += 1
            break
    assert admitted == 3
    for node in shelters.nodes():
        s = shelters.shelter(node)
        assert len(s.admitted) + len(s.reserved) <= s.capacity


def test_unknown_shelters_raise() -> None:
    shelters = registry()
    with pytest.raises(UnknownNodeError):
        shelters.shelter("x")
    with pytest.raises(UnknownNodeError):
        shelters.reserve(1, "x")
    with pytest.raises(UnknownNodeError):
        shelters.admits(1, "x")
    with pytest.raises(UnknownNodeError):
        shelters.open_shelters(["x"])


def test_reserving_at_a_full_shelter_raises_and_changes_nothing() -> None:
    full = ShelterRegistry([ShelterAgent("s", 1)])
    full.reserve(0, "s")
    with pytest.raises(ShelterFullError):
        full.reserve(1, "s")
    assert full.reservation_of(1) is None


def test_registry_validation() -> None:
    with pytest.raises(InvalidValueError, match="at least one"):
        ShelterRegistry([])
    with pytest.raises(InvalidValueError, match="two shelter agents"):
        ShelterRegistry([ShelterAgent("s", 1), ShelterAgent("s", 2)])
    with pytest.raises(InvalidValueError, match="ShelterAgent"):
        ShelterRegistry(["s"])  # type: ignore[list-item]
    with pytest.raises(InvalidValueError, match="RoadGraph"):
        ShelterRegistry.from_graph("campus")  # type: ignore[arg-type]
