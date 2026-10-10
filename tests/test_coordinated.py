"""Tests for agents/coordinated.py: the coordinated evacuee in the engine, and full runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agents.base import Action, Agent, AgentStatus, Move, Observation, Wait
from agents.coordinated import CoordinatedAgent
from agents.evacuee import EvacueeAgent
from agents.shelter import ShelterRegistry
from coordination.reservation import ReservationTable
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph, UnknownNodeError
from env.hazard import HazardModel, HazardParams
from search.cost import CostParams
from search.space_time import SpaceTimeResult, TraversalTimes
from search.world_view import TrueWorldView
from sim.engine import SimConfig, Simulation
from sim.scenario import build_scenario

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
STILL = HazardParams(spread_prob=0.0, ignition_level=0.3, growth_rate=0.0, block_threshold=0.7)
GROW = HazardParams(spread_prob=0.0, ignition_level=0.5, growth_rate=0.1, block_threshold=0.7)


# ---------------------------------------------------------------------- helpers


def gate(shelter_capacity: int = 10) -> RoadGraph:
    """a - s: one road of length 1 and capacity 1."""
    g = RoadGraph("gate")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("s", 1.0, 0.0, NodeType.SHELTER, shelter_capacity)
    g.add_edge("a", "s", capacity=1)
    return g


def two_shelters() -> RoadGraph:
    """a - n - f in a line; 'n' has 1 place, 'f' has 5."""
    g = RoadGraph("two_shelters")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("n", 1.0, 0.0, NodeType.SHELTER, 1)
    g.add_node("f", 2.0, 0.0, NodeType.SHELTER, 5)
    g.add_edge("a", "n", capacity=5)
    g.add_edge("n", "f", capacity=5)
    return g


def lookahead(graph: RoadGraph | None = None) -> RoadGraph:
    """a - b - c - s (length 1 each) with the detour b - d - s (sqrt 2 each, 2 timesteps)."""
    g = RoadGraph("lookahead") if graph is None else graph
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 2.0, 0.0)
    g.add_node("s", 3.0, 0.0, NodeType.SHELTER, 10)
    g.add_node("d", 2.0, 1.0)
    g.add_edge("a", "b", capacity=5)
    g.add_edge("b", "c", capacity=5)
    g.add_edge("c", "s", capacity=5)
    g.add_edge("b", "d", capacity=5)
    g.add_edge("d", "s", capacity=5)
    return g


class World:
    """An environment plus the shared coordination state (table, registry, timing)."""

    def __init__(self, graph: RoadGraph, params: HazardParams = STILL, speed: float = 1.0) -> None:
        """Build the environment (speed 1 by default) and the shared state for ``graph``."""
        self.env = Environment(graph, HazardModel(params), np.random.default_rng(0), speed)
        self.table = ReservationTable(graph)
        self.shelters = ShelterRegistry.from_graph(graph)
        self.times = TraversalTimes.from_environment(self.env)

    def agent(self, agent_id: int, node: str, graph: RoadGraph | None = None,
              **kwargs: Any) -> CoordinatedAgent:
        """A coordinated agent of this world (wait cost = speed unless given)."""
        wait_cost = kwargs.pop("wait_cost", self.env.speed)
        return CoordinatedAgent(
            agent_id, node, self.env.graph if graph is None else graph, TrueWorldView(self.env),
            self.table, self.shelters, self.times, wait_cost, **kwargs,
        )

    def simulation(self, agents: list[Agent], max_steps: int = 30, **kwargs: Any) -> Simulation:
        """A Simulation of ``agents`` with this world's shelter registry."""
        return Simulation(self.env, agents, SimConfig(max_steps), shelters=self.shelters, **kwargs)


class Intruder(Agent):
    """An agent without reservations that moves ``a -> s`` at once (supports admission)."""

    supports_shelter_admission = True

    def perceive(self, obs: Observation) -> None:
        """Nothing to perceive."""

    def decide(self) -> None:
        """Nothing to decide."""

    def act(self) -> Action:
        """Move to 's' from 'a', otherwise wait."""
        return Move("s") if self.node == "a" else Wait()


class NoPeekGraph(RoadGraph):
    """RoadGraph that fails the test if the agent reads its dynamic state or capacity."""

    def hazard(self, u: str, v: str) -> float:
        """Reading the hazard from the graph fails the test."""
        raise AssertionError("agent code read hazard from the graph")

    def occupancy(self, u: str, v: str) -> int:
        """Reading the occupancy from the graph fails the test."""
        raise AssertionError("agent code read occupancy from the graph")

    def congestion(self, u: str, v: str) -> float:
        """Reading the congestion from the graph fails the test."""
        raise AssertionError("agent code read congestion from the graph")

    def capacity(self, u: str, v: str) -> int:
        """Reading the capacity from the graph fails the test."""
        raise AssertionError("agent code read capacity from the graph")


def arrivals(sim: Simulation) -> dict[int, tuple[int, str]]:
    """Agent id -> (evacuation time, shelter)."""
    return sim.metrics.arrivals()


# ---------------------------------------------------------------------- planning and following


def test_initial_state() -> None:
    world = World(gate())
    agent = world.agent(0, "a")
    assert agent.status is AgentStatus.AT_NODE and agent.plan is None
    assert agent.next_node is None and agent.next_departure is None and agent.step_index == 0
    assert agent.supports_shelter_admission
    assert agent.reservations is world.table and agent.shelters is world.shelters
    assert agent.wait_cost == 1.0 and agent.goals is None and agent.retry_interval == 5
    assert agent.params == CostParams() and agent.graph is world.env.graph and agent.time == 0
    assert agent.needs_replan() == "no_plan"
    assert agent.act() == Wait()


def test_first_decide_plans_and_reserves() -> None:
    world = World(gate())
    agent = world.agent(0, "a")
    agent.perceive(Observation(time=0, node="a"))
    agent.decide()
    assert isinstance(agent.plan, SpaceTimeResult)
    assert agent.plan.path == ["a", "s"] and agent.plan.departures == (0,)
    assert world.table.held_by(0) == ((("a", "s"), 0),)
    assert world.shelters.reservation_of(0) == "s"
    assert (agent.plan_calls, agent.replan_events, agent.replans_by_reason) == (1, 0, {})
    assert agent.nodes_expanded_total == agent.plan.nodes_expanded
    assert agent.needs_replan() is None
    assert agent.act() == Move("s")


def test_second_agent_waits_its_turn_and_is_never_refused() -> None:
    world = World(gate())
    agents = [world.agent(0, "a"), world.agent(1, "a")]
    sim = world.simulation(agents)
    first = sim.step()
    assert first.entered == (0,) and first.waiting == (1,)  # a deliberate Wait
    assert agents[1].plan.departures == (1,)  # type: ignore[union-attr]
    sim.run()
    assert arrivals(sim) == {0: (1, "s"), 1: (2, "s")}
    assert all(a.replan_events == 0 for a in agents)  # nobody had to replan


def test_a_full_shelter_sends_later_agents_to_the_next_one() -> None:
    world = World(two_shelters())
    agents = [world.agent(i, "a") for i in range(3)]
    sim = world.simulation(agents)
    sim.run()
    assert arrivals(sim) == {0: (1, "n"), 1: (2, "f"), 2: (2, "f")}
    assert sim.result().shelter_capacity_violations == 0
    assert world.shelters.loads() == {"n": 1, "f": 2}


def test_no_open_shelter_strands_without_calling_the_planner() -> None:
    world = World(gate(shelter_capacity=1))
    agents = [world.agent(0, "a"), world.agent(1, "a", retry_interval=5)]
    sim = world.simulation(agents, max_steps=12)
    sim.run()
    late = agents[1]
    assert arrivals(sim) == {0: (1, "s")}
    assert late.status is AgentStatus.STRANDED and late.plan is None
    assert late.no_shelter_attempts == 3  # clock 0, 5 and 10
    assert (late.plan_calls, late.replan_events, late.nodes_expanded_total) == (0, 0, 0)
    assert late.failed_plan_calls == 0
    assert sim.result().n_stranded == 1


def test_any_blocked_road_ahead_triggers_a_replan() -> None:
    world = World(lookahead(), GROW)
    world.env.hazard_model.ignite(world.env.graph, [("c", "s")], level=0.6)  # blocked from clock 1
    agent = world.agent(0, "a", params=CostParams(alpha=1.0, beta=0.0))
    sim = world.simulation([agent])
    sim.run()
    # Plan a-b-c-s at clock 0; at b (clock 1) the road c-s, TWO roads ahead, is blocked.
    (record,) = agent.replan_log
    assert (record.time, record.node, record.reason) == (1, "b", "road_blocked")
    assert record.old_path == ("a", "b", "c", "s") and record.new_path == ("b", "d", "s")
    assert arrivals(sim) == {0: (5, "s")}
    assert agent.replans_by_reason == {"road_blocked": 1}


def test_a_refused_entry_makes_the_agent_replan_off_schedule() -> None:
    world = World(gate())
    intruder = Intruder(0, "a", TrueWorldView(world.env))
    agent = world.agent(1, "a")
    sim = world.simulation([intruder, agent])
    first = sim.step()  # the intruder acts first and takes the only slot
    assert first.entered == (0,) and first.waiting == (1,)
    sim.run()
    assert agent.replans_by_reason == {"off_schedule": 1}
    assert arrivals(sim) == {0: (1, "s"), 1: (2, "s")}


def test_losing_the_shelter_place_triggers_a_replan() -> None:
    world = World(gate())
    agent = world.agent(0, "a")
    agent.perceive(Observation(0, "a"))
    agent.decide()
    world.shelters.release(0)
    assert agent.needs_replan() == "shelter_closed"
    agent.decide()
    assert agent.replans_by_reason == {"shelter_closed": 1}
    assert world.shelters.reservation_of(0) == "s"
    assert world.table.held_by(0) == ((("a", "s"), 0),)  # the old slot was given back first


def test_replanning_releases_future_slots_but_keeps_the_past() -> None:
    world = World(lookahead(), GROW)
    world.env.hazard_model.ignite(world.env.graph, [("c", "s")], level=0.6)
    agent = world.agent(0, "a", params=CostParams(alpha=1.0, beta=0.0))
    sim = world.simulation([agent])
    sim.step()
    sim.step()  # clock 1: replanned at b
    slots = world.table.held_by(0)
    assert (("a", "b"), 0) in slots  # the past crossing stays on record
    assert (("b", "c"), 1) not in slots and (("c", "s"), 2) not in slots
    assert (("b", "d"), 1) in slots and (("b", "d"), 2) in slots
    assert (("d", "s"), 3) in slots and (("d", "s"), 4) in slots


def test_goals_restrict_the_shelters() -> None:
    world = World(two_shelters())
    agent = world.agent(0, "a", goals=["f"])
    sim = world.simulation([agent])
    sim.run()
    assert arrivals(sim) == {0: (2, "f")}  # passes through n, where it has no place


def test_the_agent_never_reads_dynamic_state_from_the_graph() -> None:
    world = World(lookahead(), GROW)
    world.env.hazard_model.ignite(world.env.graph, [("c", "s")], level=0.6)
    agent = world.agent(0, "a", graph=lookahead(NoPeekGraph("no_peek")),
                        params=CostParams(alpha=1.0, beta=0.0))
    sim = world.simulation([agent])
    sim.run()
    assert arrivals(sim) == {0: (5, "s")}


def test_act_waits_unless_at_node_and_on_time() -> None:
    world = World(gate())
    agents = [world.agent(0, "a"), world.agent(1, "a")]
    for agent in agents:
        agent.perceive(Observation(0, "a"))
        agent.decide()
    assert agents[1].act() == Wait()  # departs at 1
    agents[1].perceive(Observation(1, "a"))
    assert agents[1].act() == Move("s")
    agents[0].status = AgentStatus.ON_EDGE
    assert agents[0].act() == Wait()


def test_constructor_validation() -> None:
    world = World(two_shelters())
    good: dict[str, Any] = dict(
        agent_id=0, start_node="a", graph=world.env.graph, view=TrueWorldView(world.env),
        reservations=world.table, shelters=world.shelters, traversal_time=world.times,
        wait_cost=1.0,
    )
    CoordinatedAgent(**good)
    for change, error in [
        ({"graph": "g"}, InvalidValueError),
        ({"start_node": "zzz"}, UnknownNodeError),
        ({"reservations": {}}, InvalidValueError),
        ({"shelters": {}}, InvalidValueError),
        ({"traversal_time": 3}, InvalidValueError),
        ({"wait_cost": -1.0}, InvalidValueError),
        ({"wait_cost": float("nan")}, InvalidValueError),
        ({"params": None}, InvalidValueError),
        ({"retry_interval": 0}, InvalidValueError),
        ({"goals": []}, InvalidValueError),
        ({"goals": "f"}, InvalidValueError),
        ({"goals": ["a"]}, InvalidValueError),  # not a shelter
        ({"mobility_class": 2}, InvalidValueError),
        ({"agent_id": -1}, InvalidValueError),
    ]:
        with pytest.raises(error):
            CoordinatedAgent(**{**good, **change})


# ---------------------------------------------------------------------- full runs


@pytest.fixture(scope="module")
def tight_runs() -> list[Simulation]:
    """Coordinated runs on city_grid_tight with 100 agents, seeds 0 .. 5."""
    sims = []
    for seed in range(6):
        sim = build_scenario(MAPS_DIR / "city_grid_tight.json", 100, seed, coordinated=True)
        sim.run(record_trace=True)
        sims.append(sim)
    return sims


def test_no_capacity_violation_on_the_tight_map(tight_runs: list[Simulation]) -> None:
    for sim in tight_runs:
        result = sim.result()
        assert result.shelter_capacity_violations == 0
        assert all(load <= 35 for load in result.shelter_loads.values())
        assert result.planner == "coordinated"


def test_plans_are_followed_exactly(tight_runs: list[Simulation]) -> None:
    for sim in tight_runs:
        times = sim.metrics.arrivals()
        for agent in sim.agents:
            assert isinstance(agent, CoordinatedAgent)
            # Nobody is ever refused entry or found off its plan.
            assert "off_schedule" not in agent.replans_by_reason
            assert "off_plan" not in agent.replans_by_reason
            if agent.agent_id in times and agent.plan is not None:
                assert times[agent.agent_id][0] == agent.plan.arrival_time
                assert times[agent.agent_id][1] == agent.plan.goal


def test_reservations_never_exceed_capacity(tight_runs: list[Simulation]) -> None:
    for sim in tight_runs:
        table = sim.agents[0].reservations  # type: ignore[attr-defined]
        graph = sim.env.graph
        for key in graph.edges():
            for t in range(table.end_time()):
                assert table.count(*key, t) <= graph.capacity(*key)


def test_same_fire_and_start_nodes_as_the_baselines(tight_runs: list[Simulation]) -> None:
    for seed, sim in enumerate(tight_runs):
        baseline = build_scenario(MAPS_DIR / "city_grid_tight.json", 100, seed, planner="astar")
        assert [a.node for a in build_scenario(
            MAPS_DIR / "city_grid_tight.json", 100, seed, coordinated=True).agents] == [
            a.node for a in baseline.agents]
        baseline.run(record_trace=True)
        steps = min(len(sim.trace), len(baseline.trace))
        for mine, theirs in zip(sim.trace[:steps], baseline.trace[:steps]):
            assert mine.hazards == theirs.hazards and mine.blocked == theirs.blocked


def test_overfull_map_shelters_at_most_its_capacity() -> None:
    for seed in range(3):
        sim = build_scenario(MAPS_DIR / "city_grid_overfull.json", 100, seed, coordinated=True,
                             max_steps=60)
        result = sim.run()
        assert result.n_arrived <= 90
        assert result.shelter_capacity_violations == 0
        unsheltered = [a for a in sim.agents if a.status is not AgentStatus.ARRIVED]
        assert len(unsheltered) == 100 - result.n_arrived
        assert any(a.no_shelter_attempts > 0 for a in unsheltered)  # type: ignore[attr-defined]


def test_coordinated_runs_are_deterministic() -> None:
    def run() -> tuple[Any, Any]:
        sim = build_scenario(MAPS_DIR / "campus.json", 40, 3, coordinated=True)
        return sim.run(record_trace=True), sim.trace

    assert run() == run()


def test_baseline_agents_are_unchanged_by_phase_2() -> None:
    sim = build_scenario(MAPS_DIR / "campus.json", 50, 1)
    assert all(type(a) is EvacueeAgent for a in sim.agents)
    assert sim.shelters is None
    result = sim.run()
    # The numbers HANDOFF.md pins for this command (Phase 1; it prints the mean as 2.9).
    assert (result.n_arrived, result.mean_evacuation_time, result.worst_evacuation_time) == (50, 2.88, 6)
    assert (result.total_wait_steps, result.total_nodes_expanded, result.steps_run) == (15, 212, 7)
