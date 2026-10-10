"""Tests for eval/metrics.py: MetricsCollector and RunResult, with hand-checked numbers."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import numpy as np
import pytest

from agents.base import Action, Agent, AgentStatus, Observation, Wait
from agents.evacuee import EvacueeAgent
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph
from env.hazard import HazardModel, HazardParams
from eval.metrics import MetricsCollector, RunResult
from search.world_view import TrueWorldView
from sim.engine import SimConfig, Simulation

# Hazards that never change on their own: only what a test ignites.
STILL = HazardParams(spread_prob=0.0, ignition_level=0.3, growth_rate=0.0, block_threshold=0.7)


def fork() -> RoadGraph:
    """a - m, then m - s and m - t. Capacities 4, 1, 1; shelter s holds 2, shelter t holds 1."""
    g = RoadGraph("fork")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("m", 1.0, 0.0)
    g.add_node("s", 2.0, 0.0, NodeType.SHELTER, 2)
    g.add_node("t", 1.0, 1.0, NodeType.SHELTER, 1)
    g.add_edge("a", "m", capacity=4)
    g.add_edge("m", "s", capacity=1)
    g.add_edge("m", "t", capacity=1)
    return g


class FreeView:
    """A WorldView in which every road is empty, safe and open."""

    def risk(self, u: str, v: str) -> float:
        """No risk on any road."""
        return 0.0

    def congestion(self, u: str, v: str) -> float:
        """No congestion on any road."""
        return 0.0

    def is_blocked(self, u: str, v: str) -> bool:
        """No road is blocked."""
        return False


class DummyAgent(Agent):
    """An agent that does nothing; the tests set its status and counters by hand."""

    def perceive(self, obs: Observation) -> None:
        """Nothing to perceive."""

    def decide(self) -> None:
        """Nothing to decide."""

    def act(self) -> Action:
        """Always wait."""
        return Wait()


def dummies(n: int) -> list[DummyAgent]:
    """``n`` dummy agents with ids 0 .. n-1."""
    return [DummyAgent(i, "a", FreeView()) for i in range(n)]


def collect(n: int = 3, cutoff: int = 3, **kwargs: Any) -> tuple[MetricsCollector, RoadGraph]:
    """A fresh collector for ``n`` agents on the fork graph."""
    graph = fork()
    return MetricsCollector(graph, range(n), cutoff, **kwargs), graph


# ---------------------------------------------------------------------- the collector, fed by hand


def test_empty_run() -> None:
    collector, _ = collect(seed=7, planner="astar")
    result = collector.result(dummies(3))
    assert result == RunResult(
        n_agents=3, n_arrived=0, n_stranded=0, pct_evacuated=0.0, pct_evacuated_before_cutoff=0.0,
        mean_evacuation_time=None, worst_evacuation_time=None, peak_congestion=0.0,
        mean_congestion=0.0, total_wait_steps=0, max_waiting_agents=0,
        shelter_loads={"s": 0, "t": 0}, shelter_capacity_violations=0, total_plan_calls=0,
        total_replan_events=0, replans_by_reason={}, total_nodes_expanded=0,
        mean_nodes_expanded_per_search=None, mean_exposure=0.0, steps_run=0, cutoff=3, seed=7,
        planner="astar",
    )


def test_run_without_agents() -> None:
    collector, _ = collect(n=0)
    collector.record_step([])
    result = collector.result([])
    assert (result.n_agents, result.pct_evacuated, result.mean_exposure) == (0, 0.0, 0.0)
    assert result.steps_run == 1


def test_congestion_peak_and_mean() -> None:
    collector, graph = collect()
    graph.set_occupancy("a", "m", 3)  # 3 / 4
    collector.record_step([])
    graph.set_occupancy("a", "m", 1)  # 1 / 4
    graph.set_occupancy("m", "s", 1)  # 1 / 1
    collector.record_step([])
    graph.set_occupancy("a", "m", 0)
    graph.set_occupancy("m", "s", 0)
    collector.record_step([])  # nobody on any road: adds nothing to the mean
    result = collector.result(dummies(3))
    assert result.peak_congestion == 1.0
    # mean over the three road-timesteps that had an agent, not over all 3 x 3
    assert result.mean_congestion == pytest.approx((0.75 + 0.25 + 1.0) / 3)
    assert result.steps_run == collector.steps_recorded == 3


def test_congestion_saturates_at_one() -> None:
    collector, graph = collect()
    graph.set_occupancy("m", "s", 3)  # overcrowded: 3 on a capacity-1 road
    collector.record_step([])
    result = collector.result(dummies(3))
    assert result.peak_congestion == 1.0 and result.mean_congestion == 1.0


def test_peak_below_one() -> None:
    collector, graph = collect()
    graph.set_occupancy("a", "m", 2)
    collector.record_step([])
    assert collector.result(dummies(3)).peak_congestion == 0.5


def test_wait_steps_and_max_waiting() -> None:
    collector, _ = collect()
    for waiting in ([1, 2], [2], [], [0, 1, 2], [1]):
        collector.record_step(waiting)
    result = collector.result(dummies(3))
    assert result.total_wait_steps == 2 + 1 + 0 + 3 + 1
    assert result.max_waiting_agents == 3


def test_evacuation_times_and_percentages() -> None:
    collector, _ = collect(n=4, cutoff=3)
    collector.record_arrival(0, 2, "s")
    collector.record_arrival(2, 3, "s")  # exactly at the cutoff: counts
    collector.record_arrival(1, 5, "t")
    result = collector.result(dummies(4))
    assert (result.n_arrived, result.pct_evacuated) == (3, 75.0)
    assert result.pct_evacuated_before_cutoff == 50.0
    assert result.mean_evacuation_time == pytest.approx(10 / 3)
    assert result.worst_evacuation_time == 5
    assert result.cutoff == 3


@pytest.mark.parametrize("cutoff, expected", [(0, 0.0), (1, 0.0), (2, 50.0), (3, 50.0), (4, 100.0)])
def test_cutoff_boundary(cutoff: int, expected: float) -> None:
    collector, _ = collect(n=2, cutoff=cutoff)
    collector.record_arrival(0, 2, "s")
    collector.record_arrival(1, 4, "s")
    assert collector.result(dummies(2)).pct_evacuated_before_cutoff == expected


def test_shelter_loads_and_capacity_violations() -> None:
    collector, _ = collect(n=6)
    for agent_id, shelter in enumerate(["s", "s", "s", "t", "t"]):
        collector.record_arrival(agent_id, agent_id, shelter)
    result = collector.result(dummies(6))
    assert result.shelter_loads == {"s": 3, "t": 2}
    assert result.shelter_capacity_violations == (3 - 2) + (2 - 1)

    within, _ = collect(n=3)
    within.record_arrival(0, 1, "s")
    within.record_arrival(1, 1, "s")
    assert within.result(dummies(3)).shelter_loads == {"s": 2, "t": 0}  # empty shelters listed
    assert within.result(dummies(3)).shelter_capacity_violations == 0


def test_exposure_is_averaged_over_all_agents() -> None:
    collector, _ = collect()
    collector.record_exposure(0, 0.3)
    collector.record_exposure(0, 0.4)
    collector.record_exposure(2, 0.5)
    assert collector.exposure() == pytest.approx({0: 0.7, 1: 0.0, 2: 0.5})
    assert collector.result(dummies(3)).mean_exposure == pytest.approx(1.2 / 3)


def test_planning_counters_are_summed_over_the_agents() -> None:
    collector, _ = collect()
    agents = dummies(3)
    agents[0].plan_calls, agents[0].replan_events, agents[0].nodes_expanded_total = 3, 2, 30
    agents[0].replans_by_reason = {"road_blocked": 1, "no_plan": 1}
    agents[1].plan_calls, agents[1].replan_events, agents[1].nodes_expanded_total = 2, 1, 12
    agents[1].replans_by_reason = {"road_blocked": 1}
    agents[2].plan_calls, agents[2].nodes_expanded_total = 1, 3
    result = collector.result(agents)
    assert (result.total_plan_calls, result.total_replan_events) == (6, 3)
    assert result.replans_by_reason == {"no_plan": 1, "road_blocked": 2}
    assert list(result.replans_by_reason) == ["no_plan", "road_blocked"]  # sorted
    assert result.total_nodes_expanded == 45
    assert result.mean_nodes_expanded_per_search == 7.5


def test_stranded_count_reads_the_final_status() -> None:
    collector, _ = collect()
    agents = dummies(3)
    agents[1].status = AgentStatus.STRANDED
    agents[2].status = AgentStatus.ON_EDGE
    result = collector.result(agents)
    assert (result.n_stranded, result.n_arrived) == (1, 0)


def test_arrivals_and_exposure_are_copies() -> None:
    collector, _ = collect()
    collector.record_arrival(1, 4, "t")
    assert collector.arrivals() == {1: (4, "t")}
    collector.arrivals().clear()
    collector.exposure().clear()
    assert collector.arrivals() == {1: (4, "t")} and len(collector.exposure()) == 3
    assert collector.cutoff == 3


def test_collector_validation() -> None:
    with pytest.raises(InvalidValueError, match="graph"):
        MetricsCollector("fork", [0], 3)  # type: ignore[arg-type]
    for bad in (-1, 2.5, True, None):
        with pytest.raises(InvalidValueError, match="cutoff"):
            MetricsCollector(fork(), [0], bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="unique"):
        MetricsCollector(fork(), [0, 1, 1], 3)
    collector, _ = collect()
    with pytest.raises(InvalidValueError, match="unknown agent"):
        collector.record_arrival(9, 1, "s")
    with pytest.raises(InvalidValueError, match="unknown agent"):
        collector.record_exposure(9, 0.1)
    collector.record_arrival(0, 1, "s")
    with pytest.raises(InvalidValueError, match="already arrived"):
        collector.record_arrival(0, 2, "s")
    with pytest.raises(InvalidValueError, match="do not match"):
        collector.result(dummies(2))


# ---------------------------------------------------------------------- RunResult


def test_run_result_is_frozen_and_compared_by_value() -> None:
    first = collect(seed=1)[0].result(dummies(3))
    again = collect(seed=1)[0].result(dummies(3))
    assert first == again and first != collect(seed=2)[0].result(dummies(3))
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.n_agents = 9  # type: ignore[misc]


def test_to_dict_is_json_friendly() -> None:
    collector, graph = collect(seed=2026, planner="ucs")
    graph.set_occupancy("a", "m", 1)
    collector.record_step([1])
    collector.record_arrival(0, 1, "s")
    collector.record_exposure(0, 0.25)
    agents = dummies(3)
    agents[1].plan_calls, agents[1].replan_events = 2, 1
    agents[1].replans_by_reason = {"off_plan": 1}
    result = collector.result(agents)

    data = result.to_dict()
    assert set(data) == {field.name for field in dataclasses.fields(RunResult)}
    assert json.loads(json.dumps(data)) == data
    assert data["shelter_loads"] == {"s": 1, "t": 0} and data["planner"] == "ucs"
    assert data["mean_evacuation_time"] == 1.0 and data["seed"] == 2026
    data["shelter_loads"]["s"] = 99  # a copy: the result is unchanged
    data["replans_by_reason"].clear()
    assert result.shelter_loads == {"s": 1, "t": 0} and result.replans_by_reason == {"off_plan": 1}


def test_to_dict_with_no_arrivals_has_nulls() -> None:
    data = collect()[0].result(dummies(3)).to_dict()
    assert data["mean_evacuation_time"] is None and data["worst_evacuation_time"] is None
    assert data["mean_nodes_expanded_per_search"] is None
    assert json.loads(json.dumps(data)) == data


# ---------------------------------------------------------------------- a hand-checked run


def test_hand_checked_scenario() -> None:
    """Three agents start at a; the only way to shelter s is a - m (capacity 4), m - s (capacity 1).

    clock 0  all three enter a - m                       congestion a - m = 3/4
    clock 1  all at m; agent 0 enters m - s; 1, 2 wait   congestion m - s = 1, 2 waiting
    clock 2  agent 0 ARRIVES (time 2); agent 1 enters; 2 waits        m - s = 1, 1 waiting
    clock 3  agent 1 ARRIVES (time 3); agent 2 enters                 m - s = 1
    clock 4  agent 2 ARRIVES (time 4)
    """
    g = RoadGraph("corridor")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("m", 1.0, 0.0)
    g.add_node("s", 2.0, 0.0, NodeType.SHELTER, 2)  # room for 2, but 3 arrive
    g.add_edge("a", "m", capacity=4)
    g.add_edge("m", "s", capacity=1)
    env = Environment(g, HazardModel(STILL), np.random.default_rng(0))
    env.hazard_model.ignite(g, [("a", "m")], level=0.2)
    env.hazard_model.ignite(g, [("m", "s")])  # 0.3
    agents = [EvacueeAgent(i, "a", g, TrueWorldView(env)) for i in range(3)]
    config = SimConfig(max_steps=50, cutoff=3, seed=11, planner="astar")
    result = Simulation(env, agents, config).run()

    assert result == RunResult(
        n_agents=3,
        n_arrived=3,
        n_stranded=0,
        pct_evacuated=100.0,
        pct_evacuated_before_cutoff=pytest.approx(200 / 3),  # times 2 and 3 are <= cutoff 3
        mean_evacuation_time=3.0,  # (2 + 3 + 4) / 3
        worst_evacuation_time=4,
        peak_congestion=1.0,
        mean_congestion=pytest.approx((0.75 + 1.0 + 1.0 + 1.0) / 4),
        total_wait_steps=3,  # agent 1 once, agent 2 twice
        max_waiting_agents=2,
        shelter_loads={"s": 3},
        shelter_capacity_violations=1,  # 3 arrived, capacity 2
        total_plan_calls=3,
        total_replan_events=0,
        replans_by_reason={},
        total_nodes_expanded=6,  # each search expands a and m
        mean_nodes_expanded_per_search=2.0,
        mean_exposure=pytest.approx(0.2 + 0.3),  # one timestep on each road, for every agent
        steps_run=5,  # clocks 0..4
        cutoff=3,
        seed=11,
        planner="astar",
    )
