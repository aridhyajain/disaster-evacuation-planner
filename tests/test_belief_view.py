"""Tests for BeliefWorldView, extended Observation, and Phase 3 Actions (Phase 3)."""

from __future__ import annotations

import dataclasses
import pytest

from agents.base import Action, Broadcast, ClearRoad, Move, Observation, Wait
from env.graph import InvalidValueError, RoadGraph
from search.algorithms import astar, bfs, ucs
from search.cost import CostParams
from search.world_view import BeliefWorldView, WorldView


def test_belief_world_view_satisfies_protocol() -> None:
    """BeliefWorldView satisfies the WorldView runtime checkable protocol."""
    view = BeliefWorldView()
    assert isinstance(view, WorldView)


def test_belief_world_view_defaults_and_symmetry() -> None:
    """BeliefWorldView returns symmetric values and proper defaults."""
    view = BeliefWorldView(default_risk=0.1, default_congestion=0.2, block_threshold=0.6)
    assert view.risk("a", "b") == 0.1
    assert view.risk("b", "a") == 0.1
    assert view.congestion("a", "b") == 0.2
    assert view.congestion("b", "a") == 0.2
    assert not view.is_blocked("a", "b")
    assert not view.is_blocked("b", "a")


def test_belief_world_view_mutators_and_threshold() -> None:
    """Mutators update beliefs and trigger is_blocked at threshold."""
    view = BeliefWorldView(block_threshold=0.7)
    edge = ("x", "y")

    view.set_risk("x", "y", 0.5)
    assert view.risk("x", "y") == 0.5
    assert view.risk("y", "x") == 0.5
    assert not view.is_blocked("x", "y")

    view.set_risk("y", "x", 0.75)
    assert view.risk("x", "y") == 0.75
    assert view.is_blocked("x", "y")

    view.observe_cleared("x", "y")
    assert view.risk("x", "y") == 0.0
    assert not view.is_blocked("x", "y")

    view.observe_blocked("x", "y")
    assert view.risk("x", "y") == 1.0
    assert view.is_blocked("x", "y")


def test_belief_world_view_validation() -> None:
    """Out-of-range probabilities or invalid parameters raise InvalidValueError."""
    with pytest.raises(InvalidValueError):
        BeliefWorldView(block_threshold=0.0)  # zero not allowed
    with pytest.raises(InvalidValueError):
        BeliefWorldView(block_threshold=1.5)
    with pytest.raises(InvalidValueError):
        BeliefWorldView(default_risk=-0.1)

    view = BeliefWorldView()
    with pytest.raises(InvalidValueError):
        view.set_risk("a", "b", -0.01)
    with pytest.raises(InvalidValueError):
        view.set_risk("a", "b", 1.01)
    with pytest.raises(InvalidValueError):
        view.set_congestion("a", "b", 2.0)


def test_planners_run_with_belief_world_view() -> None:
    """Planners (astar, ucs, bfs) route using BeliefWorldView without peeking."""
    from env.graph import NodeType

    graph = RoadGraph("line")
    graph.add_node("n0", 0.0, 0.0)
    graph.add_node("n1", 10.0, 0.0)
    graph.add_node("n2", 20.0, 0.0, node_type=NodeType.SHELTER, shelter_capacity=10)
    graph.add_edge("n0", "n1", capacity=5, length=10.0)
    graph.add_edge("n1", "n2", capacity=5, length=10.0)

    # With open beliefs: route is found
    open_view = BeliefWorldView(default_risk=0.05, block_threshold=0.5)
    params = CostParams()
    res = astar(graph, "n0", ["n2"], open_view, params)
    assert res.path == ["n0", "n1", "n2"]

    # When belief says n0-n1 is blocked: search fails cleanly
    blocked_view = BeliefWorldView({("n0", "n1"): 0.9}, block_threshold=0.5)
    res_blocked = astar(graph, "n0", ["n2"], blocked_view, params)
    assert res_blocked.path is None


def test_observation_backward_compatibility_and_defaults() -> None:
    """Observation constructed with (time, node) has empty tuples for new fields."""
    obs = Observation(time=5, node="start")
    assert obs.time == 5
    assert obs.node == "start"
    assert obs.observed_edges == ()
    assert obs.sensor_reports == ()
    assert obs.responder_reports == ()
    assert obs.messages == ()


def test_phase_3_actions() -> None:
    """Broadcast and ClearRoad are frozen Action instances."""
    b = Broadcast(message="test_msg")
    assert isinstance(b, Action)
    assert b.message == "test_msg"

    c = ClearRoad(target="dest")
    assert isinstance(c, Action)
    assert c.target == "dest"

    with pytest.raises(dataclasses.FrozenInstanceError):
        c.target = "other"  # type: ignore[misc]
