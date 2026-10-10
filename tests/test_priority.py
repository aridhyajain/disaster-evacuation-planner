"""Tests for coordination/priority.py: the acting-order keys of the coordinated planner."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from agents.base import Action, Agent, Observation, Wait
from coordination.priority import PriorityOrder, vulnerable_first
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph
from env.hazard import HazardModel, HazardParams
from search.world_view import TrueWorldView
from sim.engine import SimConfig, Simulation

STILL = HazardParams(spread_prob=0.0, ignition_level=0.3, growth_rate=0.0, block_threshold=0.7)


def strip() -> RoadGraph:
    """p0 - p1 - p2 - p3 - p4 along the x axis (1 apart); p4 is a shelter."""
    g = RoadGraph("strip")
    for i in range(5):
        kind = NodeType.SHELTER if i == 4 else NodeType.INTERSECTION
        g.add_node(f"p{i}", float(i), 0.0, kind, 10 if i == 4 else None)
    for i in range(4):
        g.add_edge(f"p{i}", f"p{i + 1}", capacity=5)
    return g


class Idle(Agent):
    """An agent that only records the order in which it decides."""

    def __init__(self, agent_id: int, node: str, view: Any, order: list[int],
                 mobility_class: int = 0) -> None:
        """Create the agent; ``order`` collects the ids in deciding order."""
        super().__init__(agent_id, node, view, mobility_class)
        self.order = order

    def perceive(self, obs: Observation) -> None:
        """Nothing to perceive."""

    def decide(self) -> None:
        """Record that this agent decided now."""
        self.order.append(self.agent_id)

    def act(self) -> Action:
        """Always wait."""
        return Wait()


class RiskView:
    """A view whose risk is 1 on the given roads (as frozensets) and 0 elsewhere."""

    def __init__(self, risky: set[frozenset[str]]) -> None:
        """Remember the risky roads."""
        self.risky = risky
        self.calls = 0

    def risk(self, u: str, v: str) -> float:
        """1.0 on a risky road, else 0.0 (counts the calls)."""
        self.calls += 1
        return 1.0 if frozenset((u, v)) in self.risky else 0.0

    def congestion(self, u: str, v: str) -> float:
        """No congestion."""
        return 0.0

    def is_blocked(self, u: str, v: str) -> bool:
        """Nothing blocked."""
        return False


def test_vulnerable_first() -> None:
    view = RiskView(set())
    normal, vulnerable = Idle(0, "p0", view, []), Idle(1, "p0", view, [], mobility_class=1)
    assert vulnerable_first(vulnerable) < vulnerable_first(normal)
    assert sorted([normal, vulnerable], key=vulnerable_first)[0] is vulnerable


def test_distance_to_the_nearest_hazardous_road() -> None:
    view = RiskView({frozenset(("p0", "p1"))})
    key = PriorityOrder(strip(), view, lambda: 0)
    assert key.hazard_distance("p0") == 0.0
    assert key.hazard_distance("p1") == 0.0
    assert key.hazard_distance("p3") == 2.0
    assert key(Idle(0, "p3", view, [], mobility_class=1)) == (2.0, -1)
    assert "PriorityOrder" in repr(key)


def test_no_hazard_means_infinite_distance() -> None:
    key = PriorityOrder(strip(), RiskView(set()), lambda: 0)
    assert key.hazard_distance("p2") == math.inf
    assert key(Idle(0, "p2", RiskView(set()), [])) == (math.inf, 0)


def test_hazard_is_re_read_only_when_the_clock_moves() -> None:
    view = RiskView(set())
    clock = [0]
    key = PriorityOrder(strip(), view, lambda: clock[0])
    assert key.hazard_distance("p4") == math.inf
    calls = view.calls
    view.risky.add(frozenset(("p3", "p4")))
    assert key.hazard_distance("p0") == math.inf  # same clock: cached
    assert view.calls == calls
    clock[0] = 1
    assert key.hazard_distance("p0") == 3.0
    assert view.calls == calls + len(strip().edges())


def test_reads_the_hazard_from_the_view_not_the_graph() -> None:
    graph = strip()
    env = Environment(graph, HazardModel(STILL), np.random.default_rng(0))
    env.hazard_model.ignite(graph, [("p3", "p4")])  # the TRUE hazard is at the far end
    key = PriorityOrder(graph, RiskView({frozenset(("p0", "p1"))}), lambda: env.time)
    assert key.hazard_distance("p0") == 0.0  # the view wins
    truth = PriorityOrder(graph, TrueWorldView(env), lambda: env.time)
    assert truth.hazard_distance("p0") == 3.0


def test_the_engine_decides_nearest_to_the_hazard_first_then_vulnerable() -> None:
    graph = strip()
    env = Environment(graph, HazardModel(STILL), np.random.default_rng(0))
    env.hazard_model.ignite(graph, [("p0", "p1")])
    view = TrueWorldView(env)
    order: list[int] = []
    agents = [
        Idle(0, "p3", view, order),
        Idle(1, "p2", view, order),
        Idle(2, "p2", view, order, mobility_class=1),
        Idle(3, "p1", view, order),
    ]
    sim = Simulation(env, agents, SimConfig(max_steps=1),
                     order_key=PriorityOrder(graph, view, lambda: env.time))
    sim.step()
    assert order == [3, 2, 1, 0]


def test_validation() -> None:
    view = RiskView(set())
    with pytest.raises(InvalidValueError, match="RoadGraph"):
        PriorityOrder("strip", view, lambda: 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="WorldView"):
        PriorityOrder(strip(), object(), lambda: 0)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="clock"):
        PriorityOrder(strip(), view, 0)  # type: ignore[arg-type]
