"""Tests for the road sensors, the belief update and their wiring (Phase 3 addendum).

Covers ``uncertainty/sensing.py``, ``Simulation(sensing=...)``, ``build_scenario(...,
sensor_noise=...)`` and the rule that responders are not evacuees (DD-038, DD-039).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agents.base import AgentStatus
from agents.evacuee import EvacueeAgent
from agents.responder import ResponderAgent
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph, edge_key, load_map
from env.hazard import HazardModel, HazardParams, HazardType
from eval.belief_metrics import evaluate_belief_accuracy, score_blocked_beliefs
from search.world_view import BeliefWorldView, TrueWorldView
from sim.engine import SimConfig, Simulation
from sim.scenario import (
    build_scenario,
    comms_rng,
    inference_rng,
    mobility_rng,
    responder_rng,
    scenario_rngs,
    sensor_rng,
)
from uncertainty.bayes_net import BayesNetParams, SensorReport
from uncertainty.sensing import (
    DEFAULT_LW_SAMPLES,
    MAX_SENSOR_NOISE,
    BeliefSensing,
    BeliefTracker,
    SensorNetwork,
    noise_params,
)

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
TINY = MAPS_DIR / "tiny.json"
CAMPUS = MAPS_DIR / "campus.json"
TIGHT = MAPS_DIR / "city_grid_tight.json"


def line_environment(blocked: bool = True) -> Environment:
    """a - b - c - s (shelter); road b-c is blocked if ``blocked``; nothing ever spreads."""
    graph = RoadGraph("line")
    for index, name in enumerate(("a", "b", "c")):
        graph.add_node(name, float(index), 0.0)
    graph.add_node("s", 3.0, 0.0, node_type=NodeType.SHELTER, shelter_capacity=10)
    for u, v in (("a", "b"), ("b", "c"), ("c", "s")):
        graph.add_edge(u, v, capacity=5, length=1.0)
    params = HazardParams(spread_prob=0.0, ignition_level=1.0, growth_rate=0.0, block_threshold=0.7)
    env = Environment(graph, HazardModel(params), np.random.default_rng(0), speed=1.0)
    if blocked:
        env.hazard_model.ignite(graph, [("b", "c")])
    return env


def make_sensing(env: Environment, noise: float, seed: int = 0) -> BeliefSensing:
    params = noise_params(noise)
    return BeliefSensing(
        SensorNetwork(
            env.graph,
            np.random.default_rng(seed),
            params.sensor_true_positive,
            params.sensor_false_positive,
        ),
        BeliefTracker(env.graph, BeliefWorldView(), params, np.random.default_rng(seed + 1)),
    )


# ------------------------------------------------------------------ noise_params


def test_noise_params_define_sensor_noise() -> None:
    params = noise_params(0.2)
    assert params.sensor_true_positive == pytest.approx(0.8)
    assert params.sensor_false_positive == pytest.approx(0.2)
    default = BayesNetParams()
    assert params.prior_blocked == default.prior_blocked
    assert params.spread_boost == default.spread_boost
    base = BayesNetParams(prior_blocked=0.1, spread_boost=0.3)
    assert noise_params(0.0, base) == BayesNetParams(
        prior_blocked=0.1, spread_boost=0.3, sensor_true_positive=1.0, sensor_false_positive=0.0
    )
    assert MAX_SENSOR_NOISE == 0.5 and DEFAULT_LW_SAMPLES == 500


@pytest.mark.parametrize("noise", [-0.01, 0.51, 1.0, True, "0.1", None, float("nan")])
def test_noise_params_reject_bad_noise(noise: object) -> None:
    with pytest.raises(InvalidValueError):
        noise_params(noise)  # type: ignore[arg-type]


def test_noise_params_reject_a_bad_base() -> None:
    with pytest.raises(InvalidValueError):
        noise_params(0.1, base="params")  # type: ignore[arg-type]


# ------------------------------------------------------------------ SensorNetwork


def test_perfect_sensors_report_the_truth_in_sorted_road_order() -> None:
    env = line_environment()
    sensors = SensorNetwork(env.graph, np.random.default_rng(1), 1.0, 0.0)
    reports = sensors.sense(env)
    assert sensors.edges == tuple(sorted(env.graph.edges()))
    assert [report.edge for report in reports] == list(sensors.edges)
    assert {report.edge: report.blocked for report in reports} == {
        ("a", "b"): False, ("b", "c"): True, ("c", "s"): False,
    }
    assert all(isinstance(report, SensorReport) and report.confidence == 1.0 for report in reports)


def test_sensor_error_rates_match_the_noise() -> None:
    env = line_environment()
    sensors = SensorNetwork(env.graph, np.random.default_rng(3), 0.8, 0.2)
    hits = {key: 0 for key in sensors.edges}
    rounds = 4000
    for _ in range(rounds):
        for report in sensors.sense(env):
            hits[report.edge] += report.blocked
    assert hits[("b", "c")] / rounds == pytest.approx(0.8, abs=0.03)  # true positives
    assert hits[("a", "b")] / rounds == pytest.approx(0.2, abs=0.03)  # false positives
    assert hits[("c", "s")] / rounds == pytest.approx(0.2, abs=0.03)


def test_sense_makes_one_draw_and_never_touches_the_environment() -> None:
    env = line_environment()
    rng = np.random.default_rng(5)
    sensors = SensorNetwork(env.graph, rng, 0.9, 0.1)
    env_state = env.rng.bit_generator.state
    hazards = {key: env.graph.hazard(*key) for key in env.graph.edges()}
    sensors.sense(env)
    twin = np.random.default_rng(5)
    twin.random(len(sensors.edges))
    assert rng.bit_generator.state == twin.bit_generator.state
    assert env.rng.bit_generator.state == env_state
    assert {key: env.graph.hazard(*key) for key in env.graph.edges()} == hazards
    assert env.time == 0


def test_sensor_network_is_reproducible() -> None:
    env = line_environment()
    first = SensorNetwork(env.graph, np.random.default_rng(9), 0.7, 0.3)
    second = SensorNetwork(env.graph, np.random.default_rng(9), 0.7, 0.3)
    assert [first.sense(env) for _ in range(5)] == [second.sense(env) for _ in range(5)]


def test_sensor_network_validation() -> None:
    env = line_environment()
    rng = np.random.default_rng(0)
    with pytest.raises(InvalidValueError):
        SensorNetwork("graph", rng, 0.9, 0.1)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        SensorNetwork(env.graph, None, 0.9, 0.1)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        SensorNetwork(env.graph, rng, 1.2, 0.1)
    with pytest.raises(InvalidValueError):
        SensorNetwork(env.graph, rng, 0.9, -0.1)
    with pytest.raises(InvalidValueError):
        SensorNetwork(env.graph, rng, 0.9, 0.1).sense("env")  # type: ignore[arg-type]


# ------------------------------------------------------------------ BeliefTracker


def test_noise_free_belief_equals_the_truth_at_once() -> None:
    env = line_environment()
    sensing = make_sensing(env, 0.0)
    sensing.observe(env)
    view = sensing.view
    assert view.is_blocked("b", "c") and view.risk("c", "b") == 1.0
    assert not view.is_blocked("a", "b") and view.risk("a", "b") == 0.0
    report = evaluate_belief_accuracy(env, view)
    assert (report.precision, report.recall, report.f1) == (1.0, 1.0, 1.0)


def test_noise_free_belief_follows_a_cleared_road() -> None:
    env = line_environment()
    sensing = make_sensing(env, 0.0)
    sensing.observe(env)
    env.hazard_model.clear(env.graph, "b", "c")
    sensing.observe(env)
    assert not sensing.view.is_blocked("b", "c")


def test_evidence_accumulates_over_timesteps() -> None:
    """At noise 0.2 one 'blocked' report is not enough; repeated ones are."""
    env = line_environment(blocked=False)
    params = noise_params(0.2)
    view = BeliefWorldView()
    tracker = BeliefTracker(env.graph, view, params, np.random.default_rng(4), n_samples=20000)
    positive = [SensorReport(edge=("a", "b"), blocked=True)]
    risks = []
    for _ in range(4):
        tracker.update(positive)
        risks.append(view.risk("a", "b"))
    # exact values: 0.174, 0.457, 0.771, 0.931 (odds x4 per report, from a prior of 0.05)
    assert risks == pytest.approx([0.174, 0.457, 0.771, 0.931], abs=0.03)
    assert not view.is_blocked("b", "c") and view.risk("b", "c") == 0.05  # no report: unchanged
    # 'not blocked' reports bring it back down; the belief never freezes at an extreme
    for _ in range(6):
        tracker.update([SensorReport(edge=("a", "b"), blocked=False)])
    assert view.risk("a", "b") < 0.05


def test_a_believed_blocked_neighbour_raises_the_prior() -> None:
    env = line_environment(blocked=False)
    params = noise_params(0.2)
    positive = [SensorReport(edge=("a", "b"), blocked=True)]

    alone = BeliefWorldView()
    BeliefTracker(env.graph, alone, params, np.random.default_rng(1), n_samples=20000).update(positive)

    beside = BeliefWorldView({("b", "c"): 1.0})
    BeliefTracker(env.graph, beside, params, np.random.default_rng(1), n_samples=20000).update(positive)

    # prior 0.05 -> 0.174; prior 1 - 0.95 * (1 - 0.15) = 0.1925 -> 0.488 (no hazard type)
    assert alone.risk("a", "b") == pytest.approx(0.174, abs=0.03)
    assert beside.risk("a", "b") == pytest.approx(0.488, abs=0.03)
    assert beside.risk("b", "c") == 1.0  # no report for it


def test_the_spread_term_does_not_compound() -> None:
    """Under steady 'not blocked' reports a road beside a blocked one stays believed clear."""
    env = line_environment(blocked=False)
    view = BeliefWorldView({("b", "c"): 1.0})
    tracker = BeliefTracker(env.graph, view, noise_params(0.3), np.random.default_rng(2))
    for _ in range(40):
        tracker.update([SensorReport(edge=("a", "b"), blocked=False)])
        assert view.risk("a", "b") < 0.2


def test_tracker_accepts_reports_in_either_direction_and_is_reproducible() -> None:
    env = line_environment(blocked=False)
    views = []
    for edge in (("a", "b"), ("b", "a")):
        view = BeliefWorldView()
        tracker = BeliefTracker(env.graph, view, noise_params(0.1), np.random.default_rng(8))
        tracker.update([SensorReport(edge=edge, blocked=True)])
        views.append(view.all_beliefs())
    assert views[0] == views[1] and list(views[0]) == [edge_key("a", "b")]


def test_tracker_validation() -> None:
    env = line_environment()
    view = BeliefWorldView()
    params = noise_params(0.1)
    rng = np.random.default_rng(0)
    with pytest.raises(InvalidValueError):
        BeliefTracker("graph", view, params, rng)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        BeliefTracker(env.graph, TrueWorldView(env), params, rng)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        BeliefTracker(env.graph, view, "params", rng)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        BeliefTracker(env.graph, view, params, None)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        BeliefTracker(env.graph, view, params, rng, hazard_type="fire")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        BeliefTracker(env.graph, view, params, rng, n_samples=0)
    tracker = BeliefTracker(env.graph, view, params, rng)
    assert tracker.view is view and tracker.params == params and tracker.n_samples == 500
    with pytest.raises(InvalidValueError):
        tracker.update([("a", "b")])  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        tracker.update([SensorReport(edge=("a", "zz"), blocked=True)])
    with pytest.raises(InvalidValueError):
        BeliefSensing("sensors", tracker)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        BeliefSensing(SensorNetwork(env.graph, rng, 0.9, 0.1), "tracker")  # type: ignore[arg-type]


# ------------------------------------------------------------------ belief metrics helper


def test_score_blocked_beliefs_matches_evaluate_belief_accuracy() -> None:
    env = line_environment()
    view = BeliefWorldView({("a", "b"): 0.9, ("b", "c"): 0.8})
    blocked = env.hazard_model.blocked_edges(env.graph)
    report = score_blocked_beliefs(env.graph.edges(), blocked, view)
    assert report == evaluate_belief_accuracy(env, view)
    assert (report.tp, report.fp, report.tn, report.fn) == (1, 1, 1, 0)
    reversed_truth = score_blocked_beliefs(env.graph.edges(), [("c", "b")], view)
    assert reversed_truth == report
    with pytest.raises(InvalidValueError):
        score_blocked_beliefs(env.graph.edges(), blocked, TrueWorldView(env))  # type: ignore[arg-type]


# ------------------------------------------------------------------ the engine hook


def test_the_engine_updates_the_belief_before_the_agents_decide() -> None:
    """With sensing the belief agent sees the blocked road in the first timestep."""
    env = line_environment()
    sensing = make_sensing(env, 0.0)
    agent = EvacueeAgent(0, "a", env.graph, sensing.view)
    sim = Simulation(env, [agent], SimConfig(max_steps=4), sensing=sensing)
    assert sim.sensing is sensing
    sim.step()
    assert sensing.view.is_blocked("b", "c")
    assert agent.status is AgentStatus.STRANDED  # the only route is believed (and is) blocked


def test_without_sensing_the_belief_agent_walks_up_to_the_blocked_road() -> None:
    env = line_environment()
    view = BeliefWorldView()
    agent = EvacueeAgent(0, "a", env.graph, view)
    result = Simulation(env, [agent], SimConfig(max_steps=6)).run()
    assert view.all_beliefs() == {}
    assert agent.node == "b" and agent.status is AgentStatus.AT_NODE
    assert result.n_arrived == 0 and result.total_wait_steps == 5


def test_sensor_reports_reach_the_agents_through_the_observation() -> None:
    env = line_environment()
    sensing = make_sensing(env, 0.0)
    responder = ResponderAgent(1, "a", env.graph, sensing.view)
    evacuee = EvacueeAgent(0, "c", env.graph, sensing.view)
    sim = Simulation(env, [evacuee, responder], SimConfig(max_steps=3), sensing=sensing)
    sim.step()
    assert responder.targets == (("b", "c"),)  # the responder reads Observation.sensor_reports


def test_simulation_rejects_a_bad_sensing_object() -> None:
    env = line_environment()
    with pytest.raises(InvalidValueError):
        Simulation(env, [], sensing="sensors")  # type: ignore[arg-type]


# ------------------------------------------------------------------ responders are not evacuees


def test_responders_do_not_count_as_evacuees() -> None:
    assert EvacueeAgent.counts_as_evacuee is True
    assert ResponderAgent.counts_as_evacuee is False
    env = line_environment(blocked=False)
    view = TrueWorldView(env)
    evacuee = EvacueeAgent(0, "c", env.graph, view)
    responder = ResponderAgent(1, "a", env.graph, view)
    sim = Simulation(env, [evacuee, responder], SimConfig(max_steps=50))
    assert sim.agents == (evacuee, responder) and sim.evacuees == (evacuee,)
    result = sim.run()
    assert result.n_agents == 1 and result.n_arrived == 1 and result.pct_evacuated == 100.0
    assert result.steps_run == 2  # the run ends when the evacuee has arrived
    assert result.total_wait_steps == 0  # the idle responder is not a waiting evacuee
    assert responder.status is AgentStatus.AT_NODE


def test_a_responder_passing_a_shelter_is_not_admitted() -> None:
    env = line_environment()
    view = TrueWorldView(env)
    evacuee = EvacueeAgent(0, "a", env.graph, view, retry_interval=1)
    # the responder starts ON the shelter node and walks away from it towards its target
    responder = ResponderAgent(1, "s", env.graph, view, targets=[("a", "b")])
    sim = Simulation(env, [evacuee, responder], SimConfig(max_steps=8))
    assert responder.status is AgentStatus.AT_NODE  # standing on the shelter, not ARRIVED
    result = sim.run()
    assert result.shelter_loads == {"s": 0} and result.n_agents == 1


def test_a_run_with_only_responders_still_lasts_until_max_steps() -> None:
    env = line_environment()
    responder = ResponderAgent(0, "a", env.graph, TrueWorldView(env))
    sim = Simulation(env, [responder], SimConfig(max_steps=3))
    assert not sim.done
    result = sim.run()
    assert result.steps_run == 3 and result.n_agents == 0


def test_the_responder_row_of_the_harness_no_longer_loses_two_percent() -> None:
    from eval.harness import method_by_label, run_one

    belief = run_one(TIGHT, 40, 0, method_by_label("belief"))
    responder = run_one(TIGHT, 40, 0, method_by_label("responder"))
    assert responder.n_agents == 40 and responder.pct_evacuated == 100.0
    # without sensors the two responders get no target and change nothing
    assert dataclass_fields(responder) == dataclass_fields(belief)


def dataclass_fields(result: object) -> dict[str, object]:
    return dict(result.to_dict())  # type: ignore[attr-defined]


# ------------------------------------------------------------------ build_scenario(sensor_noise=...)


def test_the_two_new_streams_are_children_5_and_6_and_leave_the_others_alone() -> None:
    seed = 11
    children = np.random.SeedSequence(seed).spawn(7)
    expected = [np.random.default_rng(child).random(3).tolist() for child in children]
    env_rng, agent_rng = scenario_rngs(seed)
    actual = [
        rng.random(3).tolist()
        for rng in (
            env_rng, agent_rng, mobility_rng(seed), comms_rng(seed), responder_rng(seed),
            sensor_rng(seed), inference_rng(seed),
        )
    ]
    assert actual == expected
    for bad in (-1, 1.5, True):
        with pytest.raises(InvalidValueError):
            sensor_rng(bad)  # type: ignore[arg-type]
        with pytest.raises(InvalidValueError):
            inference_rng(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("extra", [{}, {"n_responders": 2}, {"coordinated": True}])
def test_sensor_noise_none_is_exactly_the_scenario_without_the_parameter(
    extra: dict[str, object],
) -> None:
    for seed in (0, 3):
        before = build_scenario(CAMPUS, 30, seed, belief_view=True, **extra)  # type: ignore[arg-type]
        after = build_scenario(
            CAMPUS, 30, seed, belief_view=True, sensor_noise=None, **extra  # type: ignore[arg-type]
        )
        assert after.sensing is None and before.sensing is None
        assert after.run() == before.run()
        assert after.agents[0].view.all_beliefs() == {}  # type: ignore[attr-defined]


def test_sensor_noise_builds_the_sensing_of_the_shared_view() -> None:
    sim = build_scenario(TINY, 4, 2, belief_view=True, sensor_noise=0.2, n_responders=1)
    sensing = sim.sensing
    assert isinstance(sensing, BeliefSensing)
    assert all(agent.view is sensing.view for agent in sim.agents)
    assert sensing.sensors.true_positive == pytest.approx(0.8)
    assert sensing.sensors.false_positive == pytest.approx(0.2)
    assert sensing.tracker.params == noise_params(0.2)
    assert sim.config.planner == "belief"


def test_sensor_noise_validation() -> None:
    with pytest.raises(InvalidValueError, match="belief_view"):
        build_scenario(TINY, 4, 1, sensor_noise=0.1)
    for bad in (-0.1, 0.6, "0.1", True):
        with pytest.raises(InvalidValueError):
            build_scenario(TINY, 4, 1, belief_view=True, sensor_noise=bad)  # type: ignore[arg-type]


def test_sensing_runs_are_reproducible_and_do_not_change_the_fire() -> None:
    def hazard_history(**kwargs: object) -> list[tuple[tuple[str, str], ...]]:
        sim = build_scenario(TIGHT, 30, 4, max_steps=12, **kwargs)  # type: ignore[arg-type]
        history = []
        while not sim.done:
            history.append(tuple(sim.step().hazard_report.newly_ignited))
        return history

    first = build_scenario(TIGHT, 30, 4, belief_view=True, sensor_noise=0.2).run()
    second = build_scenario(TIGHT, 30, 4, belief_view=True, sensor_noise=0.2).run()
    assert first == second
    plain = hazard_history()
    sensed = hazard_history(belief_view=True, sensor_noise=0.3)
    assert sensed == plain[: len(sensed)]


def test_sensing_lets_belief_agents_escape_a_road_that_becomes_blocked() -> None:
    """campus, 150 agents, seed 3: without sensors 30 agents queue at a blocked road for ever."""
    blind = build_scenario(CAMPUS, 150, 3, belief_view=True).run()
    sensed = build_scenario(CAMPUS, 150, 3, belief_view=True, sensor_noise=0.1).run()
    assert blind.pct_evacuated == pytest.approx(80.0) and blind.total_replan_events == 0
    assert sensed.pct_evacuated == 100.0
    assert sensed.replans_by_reason.get("road_blocked", 0) > 0


def test_noise_free_sensing_tracks_the_fire_exactly() -> None:
    sim = build_scenario(load_map(TIGHT), 20, 1, belief_view=True, sensor_noise=0.0, max_steps=25)
    graph = sim.env.graph
    while not sim.done:
        truth = sim.env.hazard_model.blocked_edges(graph)
        sim.step()
        believed = [key for key in sorted(graph.edges()) if sim.sensing.view.is_blocked(*key)]  # type: ignore[union-attr]
        assert believed == truth
    assert sim.env.hazard_model.params == HazardParams.for_type(HazardType.FIRE)
