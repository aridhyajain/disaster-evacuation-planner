"""Tests for sim/scenario.py: build_scenario, spawn_agents, determinism and RNG isolation."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agents.base import AgentStatus
from agents.coordinated import CoordinatedAgent
from agents.evacuee import EvacueeAgent
from agents.shelter import ShelterRegistry
from coordination.priority import PriorityOrder
from coordination.reservation import ReservationTable
from env.environment import Environment
from env.graph import (
    EdgeKey,
    InvalidValueError,
    UnknownEdgeError,
    load_map,
    map_to_dict,
)
from env.hazard import HazardModel, HazardParams, HazardType
from eval.metrics import RunResult
from search.algorithms import astar, bfs, ucs
from search.cost import CostParams
from search.world_view import TrueWorldView
from sim.engine import SimConfig, Simulation, StepSnapshot
from sim.scenario import (
    PLANNERS,
    build_scenario,
    mobility_rng,
    scenario_rngs,
    spawn_agents,
    spawn_coordinated_agents,
)

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
TINY = MAPS_DIR / "tiny.json"
CAMPUS = MAPS_DIR / "campus.json"
CITY = MAPS_DIR / "city_grid.json"

FIRE = HazardParams.for_type(HazardType.FIRE)


def hazard_state(env: Environment) -> dict[EdgeKey, float]:
    """The hazard level of every road."""
    return {key: env.graph.hazard(*key) for key in env.graph.edges()}


def hazard_history(sim: Simulation) -> list[dict[EdgeKey, float]]:
    """Run ``sim`` to the end; return the hazard state before the run and after every timestep."""
    history = [hazard_state(sim.env)]
    while not sim.done:
        sim.step()
        history.append(hazard_state(sim.env))
    return history


def env_alone(map_path: Path, seed: int, steps: int) -> list[dict[EdgeKey, float]]:
    """The hazard history of the same scenario with NO agents and NO simulation engine."""
    env_rng, _ = scenario_rngs(seed)
    env = Environment(load_map(map_path), HazardModel(FIRE), env_rng)
    env.hazard_model.ignite_random(env.graph, 1, env.rng)
    history = [hazard_state(env)]
    for _ in range(steps):
        env.step()
        history.append(hazard_state(env))
    return history


def start_nodes(sim: Simulation) -> list[str]:
    """Where each agent stands, by agent id."""
    return [agent.node for agent in sim.agents]


def fresh_env(map_path: Path = TINY, seed: int = 0) -> Environment:
    """A FIRE environment whose Generator is the hazard stream of ``seed``."""
    return Environment(load_map(map_path), HazardModel(FIRE), scenario_rngs(seed)[0])


# ---------------------------------------------------------------------- scenario_rngs


def test_scenario_rngs_are_reproducible_and_independent() -> None:
    env_rng, agent_rng = scenario_rngs(2026)
    again_env, again_agent = scenario_rngs(2026)
    env_draws, agent_draws = env_rng.random(8), agent_rng.random(8)
    assert np.array_equal(env_draws, again_env.random(8))
    assert np.array_equal(agent_draws, again_agent.random(8))
    assert not np.array_equal(env_draws, agent_draws)  # two different streams
    assert not np.array_equal(env_draws, scenario_rngs(2027)[0].random(8))


@pytest.mark.parametrize("seed", [-1, 1.5, "7", None, True])
def test_scenario_rngs_reject_a_bad_seed(seed: Any) -> None:
    with pytest.raises(InvalidValueError, match="seed"):
        scenario_rngs(seed)


# ---------------------------------------------------------------------- spawn_agents


def test_spawn_agents_basics() -> None:
    env = fresh_env(CAMPUS)
    agents = spawn_agents(env, 40, np.random.default_rng(5))
    shelters = set(env.graph.shelters())
    assert [agent.agent_id for agent in agents] == list(range(40))
    assert all(isinstance(agent, EvacueeAgent) for agent in agents)
    assert all(env.graph.has_node(agent.node) and agent.node not in shelters for agent in agents)
    assert all(agent.status is AgentStatus.AT_NODE and agent.mobility_class == 0 for agent in agents)
    assert all(agent.graph is env.graph and agent.planner is astar for agent in agents)
    assert all(isinstance(agent.view, TrueWorldView) for agent in agents)
    assert len({id(agent.view) for agent in agents}) == 40  # one view each


def test_spawn_agents_draws_with_replacement() -> None:
    env = fresh_env(TINY)  # 7 non-shelter nodes
    agents = spawn_agents(env, 500, np.random.default_rng(1))
    used = {agent.node for agent in agents}
    assert len(agents) == 500
    assert used == set(env.graph.nodes()) - {"shelter"}  # every node used, the shelter never


def test_spawn_agents_is_deterministic_and_makes_one_draw() -> None:
    env = fresh_env(CAMPUS)
    first = [agent.node for agent in spawn_agents(env, 30, np.random.default_rng(9))]
    second = [agent.node for agent in spawn_agents(env, 30, np.random.default_rng(9))]
    other = [agent.node for agent in spawn_agents(env, 30, np.random.default_rng(10))]
    assert first == second != other

    rng, twin = np.random.default_rng(3), np.random.default_rng(3)
    spawn_agents(env, 30, rng)
    twin.integers(0, len(env.graph.nodes()) - len(env.graph.shelters()), size=30)
    assert rng.bit_generator.state == twin.bit_generator.state


def test_spawn_agents_passes_the_agent_settings_on() -> None:
    env = fresh_env(CAMPUS)
    params = CostParams(alpha=0.0, beta=5.0)
    goal = env.graph.shelters()[0]
    agents = spawn_agents(
        env, 3, np.random.default_rng(0), planner=bfs, cost_params=params, replan=False,
        goals=[goal], retry_interval=9,
    )
    for agent in agents:
        assert agent.planner is bfs and agent.params == params and agent.replan is False
        assert agent.goals == (goal,) and agent.retry_interval == 9


def test_spawn_agents_never_touches_the_environment_rng() -> None:
    env = fresh_env(CAMPUS)
    before = env.rng.bit_generator.state
    spawn_agents(env, 100, np.random.default_rng(0))
    assert env.rng.bit_generator.state == before
    with pytest.raises(InvalidValueError, match="hazard"):
        spawn_agents(env, 5, env.rng)


def test_spawn_zero_agents_draws_nothing() -> None:
    rng = np.random.default_rng(0)
    before = rng.bit_generator.state
    assert spawn_agents(fresh_env(), 0, rng) == []
    assert rng.bit_generator.state == before


def test_spawn_agents_validation() -> None:
    env = fresh_env()
    rng = np.random.default_rng(0)
    with pytest.raises(InvalidValueError, match="Environment"):
        spawn_agents(env.graph, 3, rng)  # type: ignore[arg-type]
    for bad in (-1, 2.5, True, "3"):
        with pytest.raises(InvalidValueError, match="n_agents"):
            spawn_agents(env, bad, rng)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="Generator"):
        spawn_agents(env, 3, 42)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- build_scenario


def test_build_scenario_basics() -> None:
    sim = build_scenario(CAMPUS, 25, 2026)
    assert isinstance(sim, Simulation)
    assert sim.time == 0 and not sim.done
    assert sim.config == SimConfig(max_steps=300, cutoff=None, seed=2026, planner="astar")
    assert [agent.agent_id for agent in sim.agents] == list(range(25))
    assert all(agent.planner is astar and agent.replan for agent in sim.agents)  # type: ignore[attr-defined]
    ignited = {key: level for key, level in hazard_state(sim.env).items() if level > 0}
    assert len(ignited) == 1 and set(ignited.values()) == {FIRE.ignition_level}
    assert sim.env.hazard_model.params == FIRE
    assert sim.env.speed == 2.0  # median road length of campus


@pytest.mark.parametrize("name, function", [("bfs", bfs), ("ucs", ucs), ("astar", astar)])
def test_planner_names_map_to_the_search_functions(name: str, function: Any) -> None:
    sim = build_scenario(TINY, 4, 1, planner=name)
    assert all(agent.planner is function for agent in sim.agents)  # type: ignore[attr-defined]
    assert sim.config.planner == name
    assert sim.run().planner == name


def test_planners_mapping_is_read_only() -> None:
    assert dict(PLANNERS) == {"bfs": bfs, "ucs": ucs, "astar": astar}
    with pytest.raises(TypeError):
        PLANNERS["dfs"] = bfs  # type: ignore[index]


def test_settings_reach_the_agents_and_the_config() -> None:
    params = CostParams(alpha=3.0, beta=0.5)
    sim = build_scenario(
        TINY, 5, 3, cost_params=params, replan=False, max_steps=40, cutoff=10, speed=0.5
    )
    assert all(agent.params == params and not agent.replan for agent in sim.agents)  # type: ignore[attr-defined]
    assert (sim.config.max_steps, sim.config.cutoff) == (40, 10)
    assert sim.env.speed == 0.5
    result = sim.run()
    assert (result.cutoff, result.seed) == (10, 3)


def test_map_can_be_a_path_a_string_or_a_graph() -> None:
    graph = load_map(TINY)
    untouched = map_to_dict(graph)
    from_path = build_scenario(TINY, 6, 4)
    from_str = build_scenario(str(TINY), 6, 4)
    from_graph = build_scenario(graph, 6, 4)
    assert from_graph.env.graph is not graph  # the caller's graph is copied
    results = [sim.run() for sim in (from_path, from_str, from_graph)]
    assert results[0] == results[1] == results[2]
    assert map_to_dict(graph) == untouched  # no hazard was written into the caller's graph
    assert all(graph.occupancy(*road) == 0 for road in graph.edges())


@pytest.mark.parametrize("planner", ["bfs", "ucs", "astar"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_path_graph_and_copied_graph_give_identical_results(planner: str, seed: int) -> None:
    # OI-003: RoadGraph.copy() keeps the neighbour order, so the tie-break between equal-cost
    # routes is the same however the scenario is built. (campus, 30 agents, seed 3 was the case
    # that differed in mean_congestion before the fix.)
    graph = load_map(CAMPUS)
    untouched = map_to_dict(graph)
    from_path = build_scenario(CAMPUS, 30, seed, planner=planner).run()
    from_graph = build_scenario(graph, 30, seed, planner=planner).run()
    from_copy = build_scenario(graph.copy(), 30, seed, planner=planner).run()
    from_copy_of_copy = build_scenario(graph.copy().copy(), 30, seed, planner=planner).run()
    assert from_path == from_graph == from_copy == from_copy_of_copy
    assert from_path.to_dict() == from_graph.to_dict() == from_copy.to_dict()
    assert map_to_dict(graph) == untouched


def test_path_and_graph_scenarios_have_identical_traces() -> None:
    graph = load_map(CAMPUS)
    by_path = build_scenario(CAMPUS, 80, 3, n_ignitions=3)
    by_graph = build_scenario(graph.copy(), 80, 3, n_ignitions=3)
    assert by_path.run(record_trace=True) == by_graph.run(record_trace=True)
    assert by_path.trace == by_graph.trace


def test_environment_copies_give_identical_runs() -> None:
    # The Phase 2 harness may prepare ONE environment and copy it for every method.
    sim = build_scenario(CAMPUS, 30, 3)
    expected = sim.run()
    env = Environment(load_map(CAMPUS), HazardModel(FIRE), scenario_rngs(3)[0])
    env.hazard_model.ignite_random(env.graph, 1, env.rng)
    results = []
    for clone in (env.copy(), env.copy().copy()):
        agents = spawn_agents(clone, 30, scenario_rngs(3)[1])
        results.append(Simulation(clone, agents, SimConfig(seed=3, planner="astar")).run())
    assert results[0] == results[1] == expected


def test_explicit_ignition_edges_make_no_random_draw() -> None:
    sim = build_scenario(TINY, 3, 8, ignition_edges=[("a", "b"), ("shelter", "f")], n_ignitions=5)
    ignited = {key for key, level in hazard_state(sim.env).items() if level > 0}
    assert ignited == {("a", "b"), ("f", "shelter")}  # n_ignitions is ignored
    assert sim.env.rng.bit_generator.state == scenario_rngs(8)[0].bit_generator.state
    nothing = build_scenario(TINY, 3, 8, ignition_edges=[])
    assert set(hazard_state(nothing.env).values()) == {0.0}


@pytest.mark.parametrize("n_ignitions", [0, 1, 3])
def test_random_ignitions(n_ignitions: int) -> None:
    sim = build_scenario(CAMPUS, 5, 12, n_ignitions=n_ignitions)
    assert sum(level > 0 for level in hazard_state(sim.env).values()) == n_ignitions


def test_hazard_type_and_hazard_params() -> None:
    flood = build_scenario(TINY, 2, 0, hazard_type=HazardType.FLOOD)
    assert flood.env.hazard_model.params == HazardParams.for_type(HazardType.FLOOD)
    assert max(hazard_state(flood.env).values()) == 0.1
    custom = HazardParams(spread_prob=0.5, ignition_level=0.4, growth_rate=0.2, block_threshold=0.9)
    sim = build_scenario(TINY, 2, 0, hazard_type=HazardType.FLOOD, hazard_params=custom)
    assert sim.env.hazard_model.params == custom  # explicit parameters win over the preset


def test_build_scenario_validation() -> None:
    with pytest.raises(InvalidValueError, match="planner"):
        build_scenario(TINY, 3, 0, planner="dijkstra")
    with pytest.raises(InvalidValueError, match="planner"):
        build_scenario(TINY, 3, 0, planner=astar)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="seed"):
        build_scenario(TINY, 3, -1)
    with pytest.raises(InvalidValueError, match="n_agents"):
        build_scenario(TINY, -3, 0)
    with pytest.raises(InvalidValueError, match="hazard_params"):
        build_scenario(TINY, 3, 0, hazard_params=(0.1, 0.3, 0.1, 0.7))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="hazard_type"):
        build_scenario(TINY, 3, 0, hazard_type="fire")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="max_steps"):
        build_scenario(TINY, 3, 0, max_steps=0)
    with pytest.raises(InvalidValueError, match="cannot ignite"):
        build_scenario(TINY, 3, 0, n_ignitions=99)
    with pytest.raises(UnknownEdgeError):
        build_scenario(TINY, 3, 0, ignition_edges=[("exit", "shelter")])
    with pytest.raises(FileNotFoundError):
        build_scenario(MAPS_DIR / "no_such_map.json", 3, 0)


def test_zero_agents() -> None:
    sim = build_scenario(TINY, 0, 0)
    assert sim.agents == () and sim.done


# ---------------------------------------------------------------------- determinism


def traced_run(seed: int, **kwargs: Any) -> tuple[RunResult, list[StepSnapshot]]:
    """Run a mid-sized city_grid scenario and return its result and full trace."""
    sim = build_scenario(CITY, 60, seed, max_steps=80, **kwargs)
    result = sim.run(record_trace=True)
    return result, sim.trace


@pytest.mark.parametrize("planner", ["bfs", "ucs", "astar"])
def test_same_seed_gives_identical_result_and_trace(planner: str) -> None:
    first_result, first_trace = traced_run(7, planner=planner)
    second_result, second_trace = traced_run(7, planner=planner)
    assert first_result == second_result
    assert first_trace == second_trace
    assert first_result.to_dict() == second_result.to_dict()
    assert len(first_trace) == first_result.steps_run > 5


def test_different_seeds_give_different_runs() -> None:
    first_result, first_trace = traced_run(7)
    second_result, second_trace = traced_run(8)
    assert first_trace != second_trace
    assert first_trace[0].hazards != second_trace[0].hazards  # another road is on fire
    assert first_trace[0].agents != second_trace[0].agents  # the agents start elsewhere
    assert dataclasses.replace(first_result, seed=None) != dataclasses.replace(second_result, seed=None)


def test_start_nodes_depend_only_on_the_seed() -> None:
    reference = start_nodes(build_scenario(CITY, 50, 2026))
    for kwargs in ({"planner": "bfs"}, {"planner": "ucs"}, {"replan": False}, {"n_ignitions": 4},
                   {"hazard_type": HazardType.FLOOD}, {"cost_params": CostParams(0.0, 0.0)}):
        assert start_nodes(build_scenario(CITY, 50, 2026, **kwargs)) == reference  # type: ignore[arg-type]
    assert start_nodes(build_scenario(CITY, 50, 2027)) != reference


# ---------------------------------------------------------------------- RNG isolation


@pytest.mark.parametrize("seed", [6, 2026])
def test_hazard_history_is_the_same_with_and_without_agents(seed: int) -> None:
    sim = build_scenario(CITY, 100, seed, max_steps=60)
    with_agents = hazard_history(sim)
    steps = sim.result().steps_run
    alone = env_alone(CITY, seed, steps)
    assert steps >= 15
    assert with_agents == alone  # before the run and after EVERY timestep
    for checkpoint in (0, 3, steps // 2, steps):
        assert with_agents[checkpoint] == alone[checkpoint]
    assert alone[-1] != alone[0]  # the fire did spread, so the comparison is not vacuous


def test_hazard_history_does_not_depend_on_the_planner_or_the_agents() -> None:
    seed = 6
    variants: list[dict[str, Any]] = [
        {"planner": "astar"},
        {"planner": "bfs"},
        {"planner": "ucs"},
        {"planner": "astar", "replan": False},
        {"planner": "astar", "n_agents": 10},
        {"planner": "astar", "cost_params": CostParams(alpha=5.0, beta=0.0)},
    ]
    histories = []
    for variant in variants:
        n_agents = variant.pop("n_agents", 100)
        histories.append(hazard_history(build_scenario(CITY, n_agents, seed, max_steps=60, **variant)))
    # Every variant sees the agent-free history, for as long as it runs (a run ends early
    # when all of its agents have arrived).
    reference = env_alone(CITY, seed, 60)
    for history in histories:
        assert len(history) > 5
        assert history == reference[: len(history)]
    assert max(len(history) for history in histories) == len(reference)
    # ... while the agents themselves did behave differently
    bfs_run = build_scenario(CITY, 100, seed, max_steps=60, planner="bfs").run()
    astar_run = build_scenario(CITY, 100, seed, max_steps=60, planner="astar").run()
    assert bfs_run.total_nodes_expanded != astar_run.total_nodes_expanded


@pytest.mark.parametrize("planner, replan", [("astar", True), ("bfs", True), ("ucs", False)])
def test_only_hazard_dynamics_advance_the_environment_rng(
    planner: str, replan: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed = 6
    sim = build_scenario(CITY, 80, seed, max_steps=40, planner=planner, replan=replan)
    env = sim.env

    # Building the scenario used the hazard stream for the ignition only.
    reference = fresh_env(CITY, seed)
    reference.hazard_model.ignite_random(reference.graph, 1, reference.rng)
    assert env.rng.bit_generator.state == reference.rng.bit_generator.state

    before_step: list[Any] = []
    after_step: list[Any] = []
    real_step = env.step

    def spying_step() -> Any:
        before_step.append(env.rng.bit_generator.state)
        report = real_step()
        after_step.append(env.rng.bit_generator.state)
        return report

    monkeypatch.setattr(env, "step", spying_step)
    twin = env.copy()  # same hazard state and Generator state, no agents
    result = sim.run(record_trace=True)

    assert result.steps_run == len(before_step) >= 15
    # Between two env.step() calls (arrivals, planning, moving, metrics, trace) nothing drew.
    assert before_step[0] == reference.rng.bit_generator.state
    assert before_step[1:] == after_step[:-1]
    # And the stream is exactly the one an agent-free environment consumes.
    for state in after_step:
        twin.step()
        assert twin.rng.bit_generator.state == state
    assert hazard_state(twin) == hazard_state(env)
    assert len({str(state) for state in after_step}) > 1  # the Generator was really used


# ---------------------------------------------------------------------- invariants on the sample maps


def test_invariants_hold_across_seeded_scenarios() -> None:
    scenarios: list[tuple[Path, int, int, dict[str, Any]]] = [
        (CAMPUS, 50, 0, {"n_ignitions": 6}),
        (CAMPUS, 50, 1, {"n_ignitions": 6}),
        (CAMPUS, 80, 2, {"n_ignitions": 3, "planner": "bfs"}),
        (CAMPUS, 50, 3, {"replan": False, "n_ignitions": 6}),
        (CITY, 100, 6, {}),
        (CITY, 100, 7, {}),
        (CITY, 100, 2026, {"planner": "ucs"}),
        (CITY, 150, 15, {"planner": "bfs"}),
        (CITY, 100, 7, {"replan": False}),
    ]
    totals = {"replans": 0, "waits": 0, "stranded": 0, "arrived": 0}
    for map_path, n_agents, seed, kwargs in scenarios:
        sim = build_scenario(map_path, n_agents, seed, max_steps=120, **kwargs)
        graph = sim.env.graph
        arrived_before = 0
        while not sim.done:
            sim.step()  # the engine's own invariant checks run here and would raise
            occupancy = {road: graph.occupancy(*road) for road in graph.edges()}
            assert all(occupancy[road] <= graph.capacity(*road) for road in occupancy)
            on_edge = sum(agent.status is AgentStatus.ON_EDGE for agent in sim.agents)
            assert sum(occupancy.values()) == on_edge
            arrived = sum(agent.status is AgentStatus.ARRIVED for agent in sim.agents)
            assert arrived >= arrived_before and arrived == len(sim.metrics.arrivals())
            arrived_before = arrived
        result = sim.result()
        assert result.n_arrived == arrived_before
        assert result.n_arrived + result.n_stranded <= result.n_agents == n_agents
        assert sum(result.shelter_loads.values()) == result.n_arrived
        assert 0.0 <= result.mean_congestion <= result.peak_congestion <= 1.0
        assert result.total_replan_events == sum(result.replans_by_reason.values())
        if not kwargs.get("replan", True):
            assert set(result.replans_by_reason) <= {"no_plan"}  # the static agent never reroutes
        totals["replans"] += result.replans_by_reason.get("road_blocked", 0)
        totals["waits"] += result.total_wait_steps
        totals["stranded"] += result.n_stranded
        totals["arrived"] += result.n_arrived
    # The batch really exercised queueing, replanning, trapped agents and arrivals.
    assert all(count > 0 for count in totals.values()), totals


# ---------------------------------------------------------------------- Phase 2 additions


def test_mobility_rng_is_the_third_child_and_leaves_the_first_two_alone() -> None:
    for seed in (0, 1, 2026):
        children = np.random.SeedSequence(seed).spawn(3)
        env_rng, agent_rng = scenario_rngs(seed)
        assert env_rng.random(4).tolist() == np.random.default_rng(children[0]).random(4).tolist()
        assert agent_rng.random(4).tolist() == np.random.default_rng(children[1]).random(4).tolist()
        assert mobility_rng(seed).random(4).tolist() == (
            np.random.default_rng(children[2]).random(4).tolist()
        )
    with pytest.raises(InvalidValueError, match="seed"):
        mobility_rng(-1)


def test_spawn_coordinated_agents_uses_the_same_start_nodes() -> None:
    env, _ = env_and_rng(CITY)
    plain = spawn_agents(env, 30, scenario_rngs(5)[1])
    shelters = ShelterRegistry.from_graph(env.graph)
    table = ReservationTable(env.graph)
    coordinated = spawn_coordinated_agents(env, 30, scenario_rngs(5)[1], table, shelters)
    assert [a.node for a in coordinated] == [a.node for a in plain]
    assert [a.agent_id for a in coordinated] == list(range(30))
    assert all(isinstance(a, CoordinatedAgent) for a in coordinated)
    assert all(a.reservations is table and a.shelters is shelters for a in coordinated)
    assert all(a.wait_cost == env.speed for a in coordinated)
    assert spawn_coordinated_agents(env, 0, scenario_rngs(5)[1], table, shelters) == []
    custom = spawn_coordinated_agents(env, 2, scenario_rngs(5)[1], table, shelters, wait_cost=0.5)
    assert all(a.wait_cost == 0.5 for a in custom)
    with pytest.raises(InvalidValueError, match="Generator"):
        spawn_coordinated_agents(env, 2, env.rng, table, shelters)


def env_and_rng(path: Path) -> tuple[Environment, np.random.Generator]:
    """A fresh FIRE environment on the map at ``path`` and its env Generator."""
    graph = load_map(path)
    env_rng, _ = scenario_rngs(0)
    return Environment(graph, HazardModel(HazardParams.for_type(HazardType.FIRE)), env_rng), env_rng


def test_coordinated_scenario_is_wired_together() -> None:
    sim = build_scenario(CITY, 20, 4, coordinated=True)
    assert sim.config.planner == "coordinated"
    assert isinstance(sim.shelters, ShelterRegistry)
    assert all(isinstance(a, CoordinatedAgent) for a in sim.agents)
    assert all(a.shelters is sim.shelters for a in sim.agents)  # type: ignore[attr-defined]
    assert len({id(a.reservations) for a in sim.agents}) == 1  # type: ignore[attr-defined]
    assert isinstance(sim._order_key, PriorityOrder)
    assert sim.run().planner == "coordinated"


def test_coordinated_needs_astar_with_replanning() -> None:
    with pytest.raises(InvalidValueError, match="coordinated"):
        build_scenario(TINY, 3, 0, coordinated=True, planner="ucs")
    with pytest.raises(InvalidValueError, match="coordinated"):
        build_scenario(TINY, 3, 0, coordinated=True, replan=False)
    with pytest.raises(InvalidValueError, match="coordinated must be a bool"):
        build_scenario(TINY, 3, 0, coordinated=1)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="wait_cost"):
        build_scenario(TINY, 3, 0, wait_cost=1.0)


def test_order_key_is_passed_to_the_simulation() -> None:
    def key(agent: Any) -> int:
        return -agent.agent_id

    assert build_scenario(TINY, 3, 0, order_key=key)._order_key is key
    assert build_scenario(TINY, 3, 0)._order_key is None  # Phase 1 default
    assert build_scenario(TINY, 3, 0, coordinated=True, order_key=key)._order_key is key
    with pytest.raises(InvalidValueError, match="order_key"):
        build_scenario(TINY, 3, 0, order_key=5)  # type: ignore[arg-type]


def test_order_key_changes_a_baseline_run_only_through_the_acting_order() -> None:
    default = build_scenario(CITY, 80, 2).run()
    reverse = build_scenario(CITY, 80, 2, order_key=lambda a: -a.agent_id).run()
    assert default.n_agents == reverse.n_agents
    assert default.total_plan_calls == reverse.total_plan_calls  # same plans at clock 0


@pytest.mark.parametrize("coordinated", [False, True])
def test_vulnerable_share_marks_agents_from_the_third_stream(coordinated: bool) -> None:
    base = build_scenario(CITY, 200, 9, coordinated=coordinated)
    half = build_scenario(CITY, 200, 9, coordinated=coordinated, vulnerable_share=0.5)
    every = build_scenario(CITY, 200, 9, coordinated=coordinated, vulnerable_share=1.0)
    assert all(a.mobility_class == 0 for a in base.agents)
    assert all(a.mobility_class == 1 for a in every.agents)
    expected = (mobility_rng(9).random(200) < 0.5).astype(int).tolist()
    assert [a.mobility_class for a in half.agents] == expected
    assert 60 < sum(expected) < 140
    # Same start nodes and the same fire whatever the share.
    assert [a.node for a in half.agents] == [a.node for a in base.agents]
    assert half.env.graph.edges() == base.env.graph.edges()
    assert [half.env.graph.hazard(*k) for k in half.env.graph.edges()] == [
        base.env.graph.hazard(*k) for k in base.env.graph.edges()
    ]


@pytest.mark.parametrize("share", [-0.1, 1.5, float("nan"), True, "0.5"])
def test_vulnerable_share_validation(share: Any) -> None:
    with pytest.raises(InvalidValueError, match="vulnerable_share"):
        build_scenario(TINY, 3, 0, vulnerable_share=share)


def test_phase_1_scenarios_are_unchanged_by_the_new_parameters() -> None:
    for planner in ("bfs", "ucs", "astar"):
        explicit = build_scenario(
            CAMPUS, 30, 3, planner=planner, order_key=None, coordinated=False,
            vulnerable_share=0.0, wait_cost=None,
        ).run()
        assert explicit == build_scenario(CAMPUS, 30, 3, planner=planner).run()
