"""Tests for env/environment.py: Environment, StepReport and EdgeUnavailableError."""

from __future__ import annotations

import dataclasses
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from env.environment import EdgeUnavailableError, Environment, StepReport
from env.graph import (
    InvalidValueError,
    NodeType,
    RoadGraph,
    RoadGraphError,
    UnknownEdgeError,
    load_map,
    map_to_dict,
)
from env.hazard import HazardModel, HazardParams, HazardType
from env.map_generator import generate_grid_map

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"

FIRE = HazardParams.for_type(HazardType.FIRE)
# Deterministic: always spreads; 0.5 on ignition, 1.0 (blocked) one step later.
CERTAIN = HazardParams(spread_prob=1.0, ignition_level=0.5, growth_rate=0.5, block_threshold=1.0)


def small_graph() -> RoadGraph:
    """a - b - c - s in a line, with road lengths 1, 2 and 10 and capacities 2, 1 and 3."""
    g = RoadGraph("small")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 3.0, 0.0)
    g.add_node("s", 3.0, 10.0, NodeType.SHELTER, 10)
    g.add_edge("a", "b", capacity=2)
    g.add_edge("b", "c", capacity=1)
    g.add_edge("c", "s", capacity=3)
    return g


def make_env(
    graph: RoadGraph | None = None,
    params: HazardParams = CERTAIN,
    seed: int = 0,
    speed: float | None = None,
) -> Environment:
    """Environment on ``graph`` (default: ``small_graph()``) with a freshly seeded Generator."""
    return Environment(
        small_graph() if graph is None else graph,
        HazardModel(params),
        np.random.default_rng(seed),
        speed,
    )


def fire_env(seed: int) -> Environment:
    """A 6x6 grid with FIRE parameters and one random road ignited from the env's own rng."""
    env = make_env(generate_grid_map(6, 6, 2, 0), FIRE, seed)
    env.hazard_model.ignite_random(env.graph, 1, env.rng)
    return env


def run(env: Environment, steps: int) -> list[tuple[StepReport, dict[str, Any]]]:
    """Step ``env`` and return each report with the full map state after that step."""
    return [(env.step(), map_to_dict(env.graph)) for _ in range(steps)]


def rng_state(env: Environment) -> dict[str, Any]:
    """Snapshot of the internal state of the environment's Generator."""
    return env.rng.bit_generator.state


# ---------------------------------------------------------------------- construction


def test_initial_state() -> None:
    g = small_graph()
    model = HazardModel(CERTAIN)
    rng = np.random.default_rng(0)
    env = Environment(g, model, rng)
    assert env.graph is g  # the TRUE graph, not a copy
    assert env.hazard_model is model
    assert env.rng is rng
    assert env.time == 0
    assert isinstance(env.time, int) and isinstance(env.speed, float)


def test_default_speed_is_the_median_edge_length() -> None:
    assert make_env().speed == 2.0  # lengths 1, 2, 10
    g = small_graph()
    g.add_edge("a", "c", capacity=1, length=4.0)
    assert make_env(g).speed == 3.0  # lengths 1, 2, 4, 10 -> mean of the middle two


def test_explicit_speed() -> None:
    assert make_env(speed=5).speed == 5.0
    assert make_env(speed=0.25).speed == 0.25


@pytest.mark.parametrize("speed", [0, -1.0, float("nan"), float("inf"), True, "fast"])
def test_invalid_speed(speed: Any) -> None:
    with pytest.raises(InvalidValueError, match="speed"):
        make_env(speed=speed)


def test_default_speed_needs_at_least_one_road() -> None:
    g = RoadGraph("lonely")
    g.add_node("s", 0.0, 0.0, NodeType.SHELTER, 1)
    with pytest.raises(InvalidValueError, match="no roads"):
        make_env(g)
    assert make_env(g, speed=1.0).speed == 1.0


def test_constructor_checks_argument_types() -> None:
    g, model, rng = small_graph(), HazardModel(CERTAIN), np.random.default_rng(0)
    with pytest.raises(InvalidValueError, match="graph"):
        Environment("maps/tiny.json", model, rng)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="hazard_model"):
        Environment(g, CERTAIN, rng)  # type: ignore[arg-type]
    for bad_rng in (None, 42, np.random.RandomState(0)):
        with pytest.raises(InvalidValueError, match="numpy.random.Generator"):
            Environment(g, model, bad_rng)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- traversal time


def test_traversal_time_is_ceil_of_length_over_speed() -> None:
    env = make_env()  # speed 2
    assert env.traversal_time("a", "b") == 1  # ceil(0.5)
    assert env.traversal_time("b", "c") == 1  # exactly one timestep
    assert env.traversal_time("c", "s") == 5
    assert env.traversal_time("s", "c") == 5  # either direction
    assert make_env(speed=3).traversal_time("c", "s") == 4  # ceil(3.33)
    assert make_env(speed=4).traversal_time("c", "s") == 3  # ceil(2.5)
    assert all(isinstance(env.traversal_time(u, v), int) for u, v in env.graph.edges())


def test_traversal_time_is_at_least_one() -> None:
    env = make_env(speed=1000.0)
    assert [env.traversal_time(u, v) for u, v in env.graph.edges()] == [1, 1, 1]


def test_traversal_time_guards_against_float_error() -> None:
    length = 0.1 * 3  # 0.30000000000000004
    assert length / 0.1 > 3  # a plain ceil() would give 4
    g = RoadGraph("float")
    g.add_node("p", 0.0, 0.0)
    g.add_node("q", 0.2, 0.0, NodeType.SHELTER, 1)
    g.add_edge("p", "q", capacity=1, length=length)
    assert make_env(g, speed=0.1).traversal_time("p", "q") == 3
    # A genuinely longer road still rounds up.
    g.add_node("r", 0.4, 0.0)
    g.add_edge("q", "r", capacity=1, length=0.301)
    assert make_env(g, speed=0.1).traversal_time("q", "r") == 4


def test_traversal_time_unknown_edge() -> None:
    with pytest.raises(UnknownEdgeError):
        make_env().traversal_time("a", "c")


@pytest.mark.parametrize(
    "name, speed, shortest, median, longest",
    [("tiny", 1.0, 1, 1, 2), ("campus", 2.0, 1, 1, 2), ("city_grid", 1.0, 1, 1, 1)],
)
def test_sample_maps_default_speed_and_traversal_times(
    name: str, speed: float, shortest: int, median: int, longest: int
) -> None:
    env = make_env(load_map(MAPS_DIR / f"{name}.json"))
    lengths = sorted(env.graph.length(u, v) for u, v in env.graph.edges())
    assert env.speed == speed == statistics.median(lengths)
    times = sorted(env.traversal_time(u, v) for u, v in env.graph.edges())
    assert (times[0], statistics.median_low(times), times[-1]) == (shortest, median, longest)


# ---------------------------------------------------------------------- entering and leaving


def test_enter_and_leave_update_occupancy() -> None:
    env = make_env()
    assert env.can_enter("a", "b")
    env.enter_edge("a", "b")
    assert env.graph.occupancy("a", "b") == 1 and env.can_enter("b", "a")
    env.enter_edge("b", "a")  # the other direction shares the same capacity
    assert env.graph.occupancy("a", "b") == 2
    assert env.graph.congestion("a", "b") == 1.0
    env.leave_edge("a", "b")
    env.leave_edge("b", "a")
    assert env.graph.occupancy("a", "b") == 0


def test_capacity_is_hard() -> None:
    env = make_env()
    env.enter_edge("b", "c")  # capacity 1
    assert not env.can_enter("b", "c") and not env.can_enter("c", "b")
    assert not env.is_blocked("b", "c")  # full is not the same as blocked
    with pytest.raises(EdgeUnavailableError, match="full"):
        env.enter_edge("c", "b")
    assert env.graph.occupancy("b", "c") == 1  # unchanged by the refused entry
    env.leave_edge("b", "c")
    assert env.can_enter("b", "c")
    env.enter_edge("b", "c")


def test_blocked_edge_cannot_be_entered() -> None:
    env = make_env()
    env.hazard_model.ignite(env.graph, [("a", "b")], level=0.99)
    assert not env.is_blocked("a", "b") and env.can_enter("a", "b")  # threshold is 1.0
    env.hazard_model.ignite(env.graph, [("a", "b")], level=1.0)
    assert env.is_blocked("a", "b") and env.is_blocked("b", "a")
    assert not env.can_enter("a", "b")
    with pytest.raises(EdgeUnavailableError, match="blocked"):
        env.enter_edge("a", "b")
    assert env.graph.occupancy("a", "b") == 0
    env.hazard_model.clear(env.graph, "a", "b")
    assert env.can_enter("a", "b")


def test_edge_unavailable_error_is_a_road_graph_error() -> None:
    assert issubclass(EdgeUnavailableError, RoadGraphError)
    assert not issubclass(EdgeUnavailableError, InvalidValueError)


def test_leave_empty_edge_raises() -> None:
    env = make_env()
    with pytest.raises(InvalidValueError, match="empty"):
        env.leave_edge("a", "b")
    assert env.graph.occupancy("a", "b") == 0


def test_agent_on_an_edge_that_becomes_blocked_is_not_removed() -> None:
    env = make_env()
    env.enter_edge("a", "b")
    env.hazard_model.ignite(env.graph, [("a", "b")], level=1.0)
    env.step()
    assert env.is_blocked("a", "b")
    assert env.graph.occupancy("a", "b") == 1  # still there; the engine decides what happens
    env.leave_edge("a", "b")  # leaving a blocked road is allowed
    assert env.graph.occupancy("a", "b") == 0


def test_reset_occupancy() -> None:
    env = make_env()
    env.enter_edge("a", "b")
    env.enter_edge("a", "b")
    env.enter_edge("c", "s")
    env.reset_occupancy()
    assert all(env.graph.occupancy(u, v) == 0 for u, v in env.graph.edges())


def test_unknown_edges_raise() -> None:
    env = make_env()
    for method in (env.is_blocked, env.can_enter, env.enter_edge, env.leave_edge):
        with pytest.raises(UnknownEdgeError):
            method("a", "s")


# ---------------------------------------------------------------------- step


def test_step_advances_the_clock_and_reports_changes() -> None:
    env = make_env()
    env.hazard_model.ignite(env.graph, [("a", "b")])
    assert env.step() == StepReport(time=1, newly_ignited=(("b", "c"),), newly_blocked=(("a", "b"),))
    assert env.time == 1
    assert env.step() == StepReport(time=2, newly_ignited=(("c", "s"),), newly_blocked=(("b", "c"),))
    assert env.step() == StepReport(time=3, newly_ignited=(), newly_blocked=(("c", "s"),))
    # Nothing left to change: a blocked road is reported only once.
    assert env.step() == StepReport(time=4, newly_ignited=(), newly_blocked=())
    assert env.time == 4


def test_step_reports_roads_blocked_at_the_moment_they_ignite() -> None:
    instant = HazardParams(spread_prob=1.0, ignition_level=1.0, growth_rate=0.0, block_threshold=0.7)
    env = make_env(params=instant)
    env.hazard_model.ignite(env.graph, [("a", "b")])
    report = env.step()
    assert report.newly_ignited == report.newly_blocked == (("b", "c"),)  # a-b was blocked before


def test_step_without_hazard_only_advances_the_clock() -> None:
    env = make_env(params=FIRE)
    before = map_to_dict(env.graph)
    for expected_time in range(1, 6):
        assert env.step() == StepReport(expected_time, (), ())
    assert map_to_dict(env.graph) == before


def test_step_does_not_touch_occupancy() -> None:
    env = make_env()
    env.enter_edge("c", "s")
    env.hazard_model.ignite(env.graph, [("a", "b")])
    env.step()
    assert env.graph.occupancy("c", "s") == 1


def test_step_report_is_frozen_with_tuples() -> None:
    env = fire_env(1)
    reports = [env.step() for _ in range(15)]
    assert any(r.newly_ignited for r in reports) and any(r.newly_blocked for r in reports)
    for report in reports:
        assert isinstance(report.newly_ignited, tuple) and isinstance(report.newly_blocked, tuple)
        assert list(report.newly_ignited) == sorted(report.newly_ignited)
        assert list(report.newly_blocked) == sorted(report.newly_blocked)
    with pytest.raises(dataclasses.FrozenInstanceError):
        reports[0].time = 99  # type: ignore[misc]


# ---------------------------------------------------------------------- reproducibility


def test_same_seed_gives_identical_hazard_evolution() -> None:
    assert run(fire_env(3), 30) == run(fire_env(3), 30)


def test_different_seeds_give_different_hazard_evolution() -> None:
    assert run(fire_env(3), 30) != run(fire_env(4), 30)


def test_only_hazard_dynamics_touch_the_environment_rng() -> None:
    env = fire_env(2)
    env.step()
    state = rng_state(env)

    # Everything an agent, planner or the simulation engine does with the environment:
    u, v = env.graph.edges()[0]
    _ = (env.time, env.speed, env.graph, env.hazard_model)
    env.traversal_time(u, v)
    env.is_blocked(u, v)
    env.can_enter(u, v)
    env.enter_edge(u, v)
    env.leave_edge(u, v)
    env.reset_occupancy()
    env.copy().step()  # stepping a copy must not advance the original either
    model = env.hazard_model
    model.is_blocked(env.graph, u, v)
    model.blocked_edges(env.graph)
    model.ignite(env.graph, [(u, v)])
    model.clear(env.graph, u, v)
    repr(env)
    assert rng_state(env) == state

    env.step()  # hazard dynamics do draw from it
    assert rng_state(env) != state


def test_agent_activity_does_not_change_the_hazard_evolution() -> None:
    quiet, busy = fire_env(8), fire_env(8)
    agent_rng = np.random.default_rng(123)  # agents bring their own Generator
    edges = busy.graph.edges()
    quiet_reports, busy_reports = [], []
    for _ in range(25):
        for index in agent_rng.permutation(len(edges))[:10]:
            u, v = edges[index]
            if busy.can_enter(u, v):
                busy.enter_edge(u, v)
            busy.traversal_time(u, v)
        quiet_reports.append(quiet.step())
        busy_reports.append(busy.step())
    assert quiet_reports == busy_reports
    assert [quiet.graph.hazard(u, v) for u, v in edges] == [busy.graph.hazard(u, v) for u, v in edges]
    assert sum(busy.graph.occupancy(u, v) for u, v in edges) > 0


# ---------------------------------------------------------------------- copy


def test_copy_starts_out_identical() -> None:
    env = fire_env(5)
    for _ in range(4):
        env.step()
    env.enter_edge(*env.graph.edges()[3])
    clone = env.copy()
    assert clone is not env and clone.graph is not env.graph
    assert clone.rng is not env.rng and clone.hazard_model is not env.hazard_model
    assert clone.time == env.time == 4
    assert clone.speed == env.speed
    assert clone.hazard_model.params == env.hazard_model.params
    assert map_to_dict(clone.graph) == map_to_dict(env.graph)
    assert clone.graph.occupancy(*env.graph.edges()[3]) == 1
    assert rng_state(clone) == rng_state(env)


def test_copy_is_independent() -> None:
    env = fire_env(5)
    env.step()
    snapshot = (env.time, map_to_dict(env.graph), rng_state(env))
    occupancy = [env.graph.occupancy(u, v) for u, v in env.graph.edges()]

    clone = env.copy()
    for _ in range(10):
        clone.step()
    u, v = clone.graph.edges()[0]
    clone.hazard_model.clear(clone.graph, u, v)
    for a, b in clone.graph.edges():
        if clone.can_enter(a, b):
            clone.enter_edge(a, b)
    assert (env.time, map_to_dict(env.graph), rng_state(env)) == snapshot
    assert [env.graph.occupancy(a, b) for a, b in env.graph.edges()] == occupancy

    # ... and the other way round.
    clone_snapshot = (clone.time, map_to_dict(clone.graph), rng_state(clone))
    for _ in range(3):
        env.step()
    env.reset_occupancy()
    assert (clone.time, map_to_dict(clone.graph), rng_state(clone)) == clone_snapshot


@pytest.mark.parametrize("steps_before_copy", [0, 7])
def test_copy_replays_the_same_hazard_evolution(steps_before_copy: int) -> None:
    env = fire_env(6)
    for _ in range(steps_before_copy):
        env.step()
    clones = [env.copy(), env.copy()]
    original = run(env, 30)
    assert len({report.newly_ignited for report, _ in original}) > 1  # something happens
    for clone in clones:
        assert run(clone, 30) == original
    assert env.time == clones[0].time == steps_before_copy + 30


def test_copy_keeps_an_explicit_speed() -> None:
    env = make_env(speed=7.5)
    assert env.copy().speed == 7.5
