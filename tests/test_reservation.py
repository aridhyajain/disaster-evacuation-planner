"""Tests for coordination/reservation.py: the shared (road, timestep) reservation table."""

from __future__ import annotations

import pytest

from coordination.reservation import ReservationConflictError, ReservationTable
from env.graph import InvalidValueError, NodeType, RoadGraph, UnknownEdgeError


def line() -> RoadGraph:
    """a - b - c with capacities 1 and 3."""
    g = RoadGraph("line")
    g.add_node("a", 0.0, 0.0)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 2.0, 0.0, NodeType.SHELTER, 5)
    g.add_edge("a", "b", capacity=1)
    g.add_edge("b", "c", capacity=3)
    return g


def test_empty_table() -> None:
    table = ReservationTable(line())
    assert len(table) == 0
    assert table.end_time() == 0
    assert table.count("a", "b", 0) == 0
    assert table.is_free("a", "b", 7)
    assert table.can_cross("b", "c", 0, 10)
    assert table.held_by(0) == ()
    assert "ReservationTable" in repr(table)


def test_capacities_are_copied_from_the_map() -> None:
    graph = line()
    table = ReservationTable(graph)
    assert table.capacity("a", "b") == 1
    assert table.capacity("c", "b") == 3  # either direction
    graph._g.edges["a", "b"]["capacity"] = 9  # the table keeps its own copy
    assert table.capacity("a", "b") == 1


def test_a_crossing_reserves_exactly_its_timesteps() -> None:
    table = ReservationTable(line())
    table.reserve_crossing(4, "b", "c", 2, 3)  # occupies 2, 3, 4 (DD-012)
    assert [table.count("b", "c", t) for t in range(7)] == [0, 0, 1, 1, 1, 0, 0]
    assert table.held_by(4) == ((("b", "c"), 2), (("b", "c"), 3), (("b", "c"), 4))
    assert table.end_time() == 5
    assert len(table) == 3


def test_both_directions_share_one_capacity() -> None:
    table = ReservationTable(line())
    table.reserve_crossing(0, "a", "b", 0, 1)
    assert table.count("b", "a", 0) == 1
    assert not table.is_free("b", "a", 0)
    with pytest.raises(ReservationConflictError):
        table.reserve_crossing(1, "b", "a", 0, 1)


def test_capacity_limits_reservations_per_slot() -> None:
    table = ReservationTable(line())
    for agent in range(3):
        assert table.can_cross("b", "c", 0, 2)
        table.reserve_crossing(agent, "b", "c", 0, 2)
    assert not table.can_cross("b", "c", 0, 1)
    assert not table.can_cross("b", "c", 1, 1)
    assert table.can_cross("b", "c", 2, 1)  # the slot freed at t + T is free (DD-012)
    with pytest.raises(ReservationConflictError, match="fully reserved"):
        table.reserve_crossing(3, "b", "c", 1, 2)


def test_reserving_is_all_or_nothing() -> None:
    table = ReservationTable(line())
    table.reserve_crossing(0, "a", "b", 3, 1)
    with pytest.raises(ReservationConflictError):
        table.reserve_crossing(1, "a", "b", 1, 4)  # slots 1, 2 are free but 3 is full
    assert [table.count("a", "b", t) for t in range(6)] == [0, 0, 0, 1, 0, 0]
    assert table.held_by(1) == ()


def test_release_from_a_time_keeps_the_past() -> None:
    table = ReservationTable(line())
    table.reserve_crossing(7, "a", "b", 0, 1)
    table.reserve_crossing(7, "b", "c", 1, 2)
    table.reserve_crossing(8, "b", "c", 1, 1)
    assert table.release(7, from_time=2) == 1
    assert table.held_by(7) == ((("a", "b"), 0), (("b", "c"), 1))
    assert table.count("b", "c", 1) == 2
    assert table.count("b", "c", 2) == 0
    assert table.end_time() == 2
    assert table.release(7) == 2
    assert table.held_by(7) == ()
    assert table.count("b", "c", 1) == 1  # agent 8 keeps its slot
    assert table.release(7) == 0
    assert table.release(99) == 0
    assert table.release(8) == 1
    assert len(table) == 0 and table.end_time() == 0


def test_unknown_roads_raise() -> None:
    table = ReservationTable(line())
    with pytest.raises(UnknownEdgeError):
        table.count("a", "c", 0)
    with pytest.raises(UnknownEdgeError):
        table.can_cross("a", "zzz", 0, 1)
    with pytest.raises(UnknownEdgeError):
        table.reserve_crossing(0, "a", "c", 0, 1)
    with pytest.raises(UnknownEdgeError):
        table.capacity("a", "c")


@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.count("a", "b", -1),
        lambda t: t.count("a", "b", 1.5),
        lambda t: t.can_cross("a", "b", 0, 0),
        lambda t: t.can_cross("a", "b", -1, 1),
        lambda t: t.can_cross("a", "b", True, 1),
        lambda t: t.reserve_crossing(-1, "a", "b", 0, 1),
        lambda t: t.reserve_crossing(0, "a", "b", 0, 0),
        lambda t: t.release(-2),
        lambda t: t.release(0, from_time=-1),
        lambda t: t.held_by("x"),
    ],
)
def test_invalid_arguments(call) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InvalidValueError):
        call(ReservationTable(line()))


def test_constructor_needs_a_graph() -> None:
    with pytest.raises(InvalidValueError, match="RoadGraph"):
        ReservationTable("line")  # type: ignore[arg-type]


def test_conflict_error_is_an_invalid_value_error() -> None:
    assert issubclass(ReservationConflictError, InvalidValueError)
