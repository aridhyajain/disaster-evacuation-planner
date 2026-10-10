"""Tests for sim/engine.py: the timestep order, queueing, replanning, stranded agents, invariants."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agents.base import Action, Agent, AgentStatus, Move, Observation, Wait
from agents.evacuee import EvacueeAgent, ReplanRecord
from agents.shelter import ShelterAgent, ShelterRegistry
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph, load_map
from env.hazard import HazardModel, HazardParams
from search.algorithms import astar
from search.cost import CostParams
from search.world_view import TrueWorldView
from sim.engine import (
    AgentSnapshot,
    InvalidActionError,
    SimConfig,
    Simulation,
    SimulationError,
    SimulationInvariantError,
    StepSnapshot,
    StepSummary,
)

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"

# Hazards that never change on their own: only what a test ignites.
STILL = HazardParams(spread_prob=0.0, ignition_level=0.3, growth_rate=0.0, block_threshold=0.7)
# No spread; an ignited road is at 0.5, then 0.6, then 0.7 = BLOCKED from clock 2 on.
GROW = HazardParams(spread_prob=0.0, ignition_level=0.5, growth_rate=0.1, block_threshold=0.7)


def corridor() -> RoadGraph:
    """a - m - s: a wide road (capacity 4) then a capacity-1 road; one timestep each."""
    g = RoadGraph("corridor")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("m", 1.0, 0.0)
    g.add_node("s", 2.0, 0.0, NodeType.SHELTER, 2)
    g.add_edge("a", "m", capacity=4)
    g.add_edge("m", "s", capacity=1)
    return g


def bottleneck() -> RoadGraph:
    """a - s: one capacity-1 road of length 2 (two timesteps at speed 1)."""
    g = RoadGraph("bottleneck")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("s", 2.0, 0.0, NodeType.SHELTER, 5)
    g.add_edge("a", "s", capacity=1)
    return g


def diamond() -> RoadGraph:
    """start - a - b - s (length 1 each) with the detour a - c - s (sqrt(5) each, 3 timesteps)."""
    g = RoadGraph("diamond")
    g.add_node("start", 0.0, 0.0, NodeType.EXIT)
    g.add_node("a", 1.0, 0.0)
    g.add_node("b", 2.0, 0.0)
    g.add_node("s", 3.0, 0.0, NodeType.SHELTER, 10)
    g.add_node("c", 2.0, 2.0)
    g.add_edge("start", "a", capacity=5)
    g.add_edge("a", "b", capacity=5)
    g.add_edge("b", "s", capacity=5)
    g.add_edge("a", "c", capacity=5)
    g.add_edge("c", "s", capacity=5)
    return g


def approach() -> RoadGraph:
    """r - q - p - s: two roads of length 1, then a road of length 3 (capacity 2) to the shelter."""
    g = RoadGraph("approach")
    g.add_node("r", 0.0, 0.0)
    g.add_node("q", 1.0, 0.0)
    g.add_node("p", 2.0, 0.0)
    g.add_node("s", 5.0, 0.0, NodeType.SHELTER, 10)
    g.add_edge("r", "q", capacity=5)
    g.add_edge("q", "p", capacity=5)
    g.add_edge("p", "s", capacity=2)
    return g


def make_env(
    graph: RoadGraph, params: HazardParams = STILL, speed: float | None = None, seed: int = 0
) -> Environment:
    """Environment on ``graph`` with a freshly seeded Generator."""
    return Environment(graph, HazardModel(params), np.random.default_rng(seed), speed)


def evacuee(env: Environment, agent_id: int, node: str, **kwargs: Any) -> EvacueeAgent:
    """An A* evacuee with the true world view of ``env``."""
    return EvacueeAgent(agent_id, node, env.graph, TrueWorldView(env), **kwargs)


def run_all(sim: Simulation) -> list[StepSummary]:
    """Step ``sim`` until it is done and return every StepSummary."""
    summaries = []
    while not sim.done:
        summaries.append(sim.step())
    return summaries


def arrival_times(sim: Simulation) -> dict[int, int]:
    """Agent id -> evacuation time of the agents that have arrived."""
    return {agent_id: time for agent_id, (time, _) in sim.metrics.arrivals().items()}


class RouteAgent(Agent):
    """Test agent that follows a fixed ``node -> next node`` table and logs every call."""

    def __init__(
        self, agent_id: int, node: str, env: Environment, route: dict[str, Any], log: list[Any]
    ) -> None:
        """Create the agent with its ``node -> next step`` table and the shared call log."""
        super().__init__(agent_id, node, TrueWorldView(env))
        self.route = route
        self.log = log

    def perceive(self, obs: Observation) -> None:
        """Log the call with the observed time and node."""
        self.log.append(("perceive", self.agent_id, obs.time, obs.node))

    def decide(self) -> None:
        """Log the call."""
        self.log.append(("decide", self.agent_id))

    def act(self) -> Action:
        """Log the call and return the step the table gives for the current node."""
        self.log.append(("act", self.agent_id))
        step = self.route.get(self.node)
        if isinstance(step, Action):
            return step
        return Wait() if step is None else Move(step)


# ---------------------------------------------------------------------- SimConfig


def test_sim_config_defaults_and_cutoff() -> None:
    config = SimConfig()
    assert (config.max_steps, config.cutoff, config.seed, config.planner) == (300, None, None, None)
    assert config.effective_cutoff == 300  # None means max_steps
    assert SimConfig(max_steps=50, cutoff=20).effective_cutoff == 20
    assert SimConfig(max_steps=50, cutoff=0).effective_cutoff == 0
    assert SimConfig(10, 5) == SimConfig(10, 5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.max_steps = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_steps": 0},
        {"max_steps": -5},
        {"max_steps": 2.5},
        {"max_steps": True},
        {"cutoff": -1},
        {"cutoff": 1.5},
        {"seed": "2026"},
        {"planner": astar},
    ],
)
def test_sim_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(InvalidValueError):
        SimConfig(**kwargs)


# ---------------------------------------------------------------------- construction


def test_simulation_initial_state() -> None:
    env = make_env(corridor())
    agents = [evacuee(env, 2, "a"), evacuee(env, 0, "m")]
    config = SimConfig(max_steps=20)
    sim = Simulation(env, agents, config)
    assert sim.env is env and sim.config is config
    assert [agent.agent_id for agent in sim.agents] == [0, 2]  # by ascending id
    assert sim.time == 0 and not sim.done
    assert sim.trace == [] and sim.record_trace is False
    assert sim.result().steps_run == 0


def test_simulation_constructor_validation() -> None:
    env = make_env(corridor())
    with pytest.raises(InvalidValueError, match="Environment"):
        Simulation(env.graph, [], SimConfig())  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="SimConfig"):
        Simulation(env, [], {"max_steps": 5})  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="order_key"):
        Simulation(env, [], SimConfig(), order_key="agent_id")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="Agent"):
        Simulation(env, ["agent"], SimConfig())  # type: ignore[list-item]
    with pytest.raises(InvalidValueError, match="unique"):
        Simulation(env, [evacuee(env, 1, "a"), evacuee(env, 1, "m")], SimConfig())
    stray = RouteAgent(0, "nowhere", env, {}, [])
    with pytest.raises(InvalidValueError, match="unknown node"):
        Simulation(env, [stray], SimConfig())
    moving = evacuee(env, 0, "a")
    moving.status = AgentStatus.ON_EDGE
    with pytest.raises(InvalidValueError, match="AT_NODE"):
        Simulation(env, [moving], SimConfig())


def test_simulation_needs_a_fresh_environment() -> None:
    stepped = make_env(corridor())
    stepped.step()
    with pytest.raises(InvalidValueError, match="clock starts at 0"):
        Simulation(stepped, [], SimConfig())
    occupied = make_env(corridor())
    occupied.enter_edge("a", "m")
    with pytest.raises(InvalidValueError, match="already has agents"):
        Simulation(occupied, [], SimConfig())


def test_no_agents_is_done_at_once() -> None:
    sim = Simulation(make_env(corridor()), [], SimConfig())
    assert sim.done
    result = sim.run()
    assert (result.n_agents, result.steps_run, result.pct_evacuated) == (0, 0, 0.0)


def test_agent_starting_on_a_shelter_has_arrived_at_time_zero() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "s")], SimConfig())
    assert sim.agents[0].status is AgentStatus.ARRIVED and sim.done
    result = sim.run()
    assert (result.n_arrived, result.mean_evacuation_time, result.steps_run) == (1, 0.0, 0)
    assert result.shelter_loads == {"s": 1}


# ---------------------------------------------------------------------- a single agent


def test_single_agent_on_tiny_follows_the_astar_path() -> None:
    env = make_env(load_map(MAPS_DIR / "tiny.json"))
    expected = astar(env.graph, "exit", None, TrueWorldView(env), CostParams())
    assert expected.path == ["exit", "a", "b", "c", "shelter"]
    travel_time = sum(env.traversal_time(u, v) for u, v in zip(expected.path, expected.path[1:]))
    assert travel_time == 4

    agent = evacuee(env, 0, "exit")
    sim = Simulation(env, [agent], SimConfig(max_steps=50))
    result = sim.run(record_trace=True)

    assert agent.status is AgentStatus.ARRIVED and agent.node == "shelter"
    assert arrival_times(sim) == {0: travel_time}
    assert result.mean_evacuation_time == travel_time == result.worst_evacuation_time
    assert result.steps_run == travel_time + 1  # the timestep of the arrival is simulated too
    assert agent.plan == tuple(expected.path)
    assert (result.total_plan_calls, result.total_replan_events) == (1, 0)
    assert result.total_nodes_expanded == expected.nodes_expanded
    assert result.total_wait_steps == 0
    roads = [snap.agents[0].edge for snap in sim.trace]
    assert roads == [("exit", "a"), ("a", "b"), ("b", "c"), ("c", "shelter"), None]


@pytest.mark.parametrize("start", ["exit", "a", "b", "c", "d", "e", "f"])
def test_evacuation_time_is_the_sum_of_traversal_times_on_tiny(start: str) -> None:
    # speed 0.7: a road of length 1 takes 2 timesteps, the road of length 1.6 takes 3
    env = make_env(load_map(MAPS_DIR / "tiny.json"), speed=0.7)
    path = astar(env.graph, start, None, TrueWorldView(env), CostParams()).path
    assert path is not None
    expected = sum(env.traversal_time(u, v) for u, v in zip(path, path[1:]))
    sim = Simulation(env, [evacuee(env, 0, start)], SimConfig(max_steps=50))
    sim.run()
    assert arrival_times(sim) == {0: expected}


def test_evacuation_time_with_uneven_roads() -> None:
    g = RoadGraph("uneven")  # a - b - c - s with lengths 1, 2, 10; speed = median = 2
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 3.0, 0.0)
    g.add_node("s", 3.0, 10.0, NodeType.SHELTER, 10)
    g.add_edge("a", "b", capacity=2)
    g.add_edge("b", "c", capacity=1)
    g.add_edge("c", "s", capacity=3)
    env = make_env(g)
    assert [env.traversal_time(*road) for road in g.edges()] == [1, 1, 5]
    sim = Simulation(env, [evacuee(env, 0, "a")], SimConfig(max_steps=50))
    sim.run(record_trace=True)
    assert arrival_times(sim) == {0: 7}
    # on the long road for exactly 5 timesteps (clocks 2..6), a fifth further each time
    progress = [snap.agents[0].progress for snap in sim.trace if snap.agents[0].edge == ("c", "s")]
    assert progress == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])


# ---------------------------------------------------------------------- the order of one timestep


def test_phases_run_in_order_decide_for_all_then_act_for_all() -> None:
    env = make_env(corridor())
    log: list[Any] = []
    route = {"a": "m", "m": "s"}
    agents = [RouteAgent(i, "a", env, route, log) for i in (0, 1)]
    sim = Simulation(env, agents, SimConfig(max_steps=10))

    sim.step()
    assert log == [
        ("perceive", 0, 0, "a"), ("decide", 0), ("perceive", 1, 0, "a"), ("decide", 1),
        ("act", 0), ("act", 1),
    ]
    log.clear()
    summary = sim.step()  # both reached m in phase 1 and are told so in phase 2
    assert log == [
        ("perceive", 0, 1, "m"), ("decide", 0), ("perceive", 1, 1, "m"), ("decide", 1),
        ("act", 0), ("act", 1),
    ]
    assert summary.entered == (0,) and summary.waiting == (1,)  # m - s holds one agent
    log.clear()
    summary = sim.step()  # agent 0 has arrived: it is no longer asked anything
    assert summary.arrived == (0,)
    assert log == [("perceive", 1, 2, "m"), ("decide", 1), ("act", 1)]


def test_capacity_freed_by_an_arrival_is_usable_in_the_same_timestep() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "m"), evacuee(env, 1, "a")], SimConfig(max_steps=10))

    first = sim.step()  # clock 0: agent 0 enters the capacity-1 road, agent 1 the wide road
    assert first.entered == (0, 1) and env.graph.occupancy("m", "s") == 1
    second = sim.step()  # clock 1: agent 0 leaves m - s (phase 1), agent 1 enters it (phase 3)
    assert second.arrived == (0,) and second.entered == (1,) and second.waiting == ()
    assert env.graph.occupancy("m", "s") == 1
    third = sim.step()
    assert third.arrived == (1,)

    assert arrival_times(sim) == {0: 1, 1: 2}
    assert sim.result().total_wait_steps == 0  # agent 1 never had to wait for the slot


def test_agents_at_the_same_node_compete_for_a_full_road() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "m"), evacuee(env, 1, "m")], SimConfig(max_steps=10))
    summaries = run_all(sim)
    assert summaries[0].entered == (0,) and summaries[0].waiting == (1,)
    assert arrival_times(sim) == {0: 1, 1: 2}
    assert sim.result().total_wait_steps == 1


def test_order_key_changes_who_acts_first() -> None:
    def times(order_key: Any) -> dict[int, int]:
        env = make_env(corridor())
        agents = [evacuee(env, 0, "m"), evacuee(env, 1, "m")]
        sim = Simulation(env, agents, SimConfig(max_steps=10), order_key=order_key)
        sim.run()
        return arrival_times(sim)

    assert times(None) == {0: 1, 1: 2}  # default: ascending agent_id
    assert times(lambda agent: -agent.agent_id) == {0: 2, 1: 1}
    assert times(lambda agent: 0) == {0: 1, 1: 2}  # ties are broken by agent_id


def test_order_key_is_evaluated_every_timestep() -> None:
    env = make_env(corridor())
    seen: list[list[str]] = []

    def key(agent: Agent) -> int:
        seen[-1].append(agent.node)
        return agent.agent_id

    sim = Simulation(env, [evacuee(env, 0, "a"), evacuee(env, 1, "a")], SimConfig(10), key)
    for _ in range(2):
        seen.append([])
        sim.step()
    assert seen == [["a", "a"], ["m", "m"]]  # the key sees the nodes AFTER the arrivals


def test_hazards_advance_last_and_are_seen_from_the_next_timestep() -> None:
    env = make_env(approach(), GROW, speed=1.0)
    env.hazard_model.ignite(env.graph, [("p", "s")], level=0.6)  # blocked after one env.step
    seen: list[tuple[int, bool]] = []

    class Watcher(RouteAgent):
        def decide(self) -> None:
            seen.append((sim.time, self.view.is_blocked("p", "s")))

    sim = Simulation(env, [Watcher(0, "r", env, {}, [])], SimConfig(max_steps=3))
    summary = sim.step()
    assert summary.time == 0 and summary.hazard_report.time == 1
    assert summary.hazard_report.newly_blocked == (("p", "s"),)
    sim.step()
    assert seen == [(0, False), (1, True)]


# ---------------------------------------------------------------------- queueing


def test_queue_at_a_capacity_one_bottleneck() -> None:
    env = make_env(bottleneck(), speed=1.0)
    assert env.traversal_time("a", "s") == 2
    sim = Simulation(env, [evacuee(env, i, "a") for i in range(3)], SimConfig(max_steps=30))

    summaries = []
    while not sim.done:
        summaries.append(sim.step())
        assert env.graph.occupancy("a", "s") <= 1  # they cross one at a time

    assert [s.entered for s in summaries] == [(0,), (), (1,), (), (2,), (), ()]
    assert [s.waiting for s in summaries] == [(1, 2), (1, 2), (2,), (2,), (), (), ()]
    assert [s.arrived for s in summaries] == [(), (), (0,), (), (1,), (), (2,)]
    assert arrival_times(sim) == {0: 2, 1: 4, 2: 6}  # staggered by the traversal time
    result = sim.result()
    assert result.total_wait_steps == 6  # 0 + 2 + 4
    assert result.max_waiting_agents == 2
    assert result.peak_congestion == 1.0 and result.mean_congestion == 1.0
    assert result.total_replan_events == 0  # a full road is waited for, not replanned around


def test_waiting_agents_count_toward_no_road() -> None:
    env = make_env(bottleneck(), speed=1.0)
    sim = Simulation(env, [evacuee(env, i, "a") for i in range(3)], SimConfig(max_steps=30))
    sim.step()
    assert sum(env.graph.occupancy(*road) for road in env.graph.edges()) == 1
    statuses = [agent.status for agent in sim.agents]
    assert statuses == [AgentStatus.ON_EDGE, AgentStatus.AT_NODE, AgentStatus.AT_NODE]


# ---------------------------------------------------------------------- replanning


def blocked_ahead(replan: bool, max_steps: int = 40) -> tuple[Simulation, EvacueeAgent]:
    """Diamond with b - s ignited: open when the agent plans, blocked when it reaches b."""
    env = make_env(diamond(), GROW)
    env.hazard_model.ignite(env.graph, [("b", "s")])
    agent = evacuee(env, 0, "start", replan=replan)
    return Simulation(env, [agent], SimConfig(max_steps=max_steps)), agent


def test_agent_replans_when_the_road_ahead_becomes_blocked() -> None:
    sim, agent = blocked_ahead(replan=True)
    env = sim.env
    assert env.traversal_time("a", "c") == env.traversal_time("c", "s") == 3  # ceil(sqrt(5))

    sim.step()
    assert agent.plan == ("start", "a", "b", "s")  # b - s is hazardous (0.5) but still cheapest
    sim.step()
    assert env.is_blocked("b", "s") and agent.replan_events == 0  # blocked; agent still on a - b
    sim.step()  # clock 2: at b, the next road is blocked -> replan
    assert agent.replan_log == [
        ReplanRecord(time=2, node="b", reason="road_blocked",
                     old_path=("start", "a", "b", "s"), new_path=("b", "a", "c", "s"))
    ]
    result = sim.run()

    assert agent.status is AgentStatus.ARRIVED
    assert arrival_times(sim) == {0: 9}  # 2 to reach b, then 1 + 3 + 3 over the detour
    assert (result.total_plan_calls, result.total_replan_events) == (2, 1)
    assert result.replans_by_reason == {"road_blocked": 1}
    assert result.total_wait_steps == 0 and result.n_stranded == 0
    assert result.mean_exposure == 0.0  # it never set foot on the burning road


def test_static_agent_does_not_replan_and_waits_at_the_blocked_road() -> None:
    sim, agent = blocked_ahead(replan=False, max_steps=12)
    result = sim.run()
    assert agent.status is AgentStatus.AT_NODE and agent.node == "b"
    assert agent.plan == ("start", "a", "b", "s")
    assert (result.total_plan_calls, result.total_replan_events) == (1, 0)
    assert result.replans_by_reason == {}
    assert (result.n_arrived, result.n_stranded) == (0, 0)  # waiting is not stranded
    assert result.total_wait_steps == 10  # clocks 2..11
    assert result.steps_run == 12 and sim.done


def test_agent_on_a_road_when_it_blocks_finishes_crossing() -> None:
    env = make_env(approach(), GROW, speed=1.0)
    env.hazard_model.ignite(env.graph, [("p", "s")])  # 0.5, 0.6, then 0.7 = blocked at clock 2
    assert env.traversal_time("p", "s") == 3
    agents = [evacuee(env, 0, "p"), evacuee(env, 1, "q"), evacuee(env, 2, "r")]
    sim = Simulation(env, agents, SimConfig(max_steps=12))

    sim.step()  # clock 0: agent 0 enters p - s
    assert not env.is_blocked("p", "s")  # 0.6 at clock 1
    sim.step()  # clock 1: agent 1 enters p - s while it is still open
    assert env.is_blocked("p", "s") and env.graph.occupancy("p", "s") == 2  # 0.7 at clock 2
    summary = sim.step()  # clock 2: the road is blocked with two agents on it
    assert env.graph.occupancy("p", "s") == 2  # nobody was removed
    assert [agent.status for agent in agents[:2]] == [AgentStatus.ON_EDGE] * 2
    assert summary.stranded == (2,)  # agent 2 reached p too late: no way in, no other route
    result = sim.run()

    assert arrival_times(sim) == {0: 3, 1: 4}  # both finish crossing the blocked road
    exposure = sim.metrics.exposure()
    assert exposure[0] == pytest.approx(0.5 + 0.6 + 0.7)  # the hazard of each timestep on it
    assert exposure[1] == pytest.approx(0.6 + 0.7 + 0.8)
    assert exposure[2] == 0.0
    assert result.mean_exposure == pytest.approx((1.8 + 2.1) / 3)
    assert env.graph.occupancy("p", "s") == 0


# ---------------------------------------------------------------------- stranded


def test_stranded_agent_never_arrives_and_retries_on_schedule() -> None:
    env = make_env(approach(), STILL, speed=1.0)
    env.hazard_model.ignite(env.graph, [("p", "s")], level=1.0)  # the only way in is blocked
    calls: list[int] = []

    def planner(graph: Any, start: Any, goals: Any, view: Any, params: Any) -> Any:
        calls.append(env.time)
        return astar(graph, start, goals, view, params)

    agent = evacuee(env, 0, "r", planner=planner, retry_interval=5)
    sim = Simulation(env, [agent], SimConfig(max_steps=12))
    summaries = run_all(sim)
    result = sim.result()

    assert calls == [0, 5, 10]  # retry_interval respected
    assert all(summary.stranded == (0,) for summary in summaries)
    assert all(summary.waiting == () and summary.entered == () for summary in summaries)
    assert agent.status is AgentStatus.STRANDED and agent.node == "r"
    assert (result.n_arrived, result.n_stranded, result.pct_evacuated) == (0, 1, 0.0)
    assert result.mean_evacuation_time is None and result.worst_evacuation_time is None
    assert result.steps_run == 12  # a stranded agent does not end the run early
    assert result.total_wait_steps == 0  # stranded is not "waiting for a road"
    assert (result.total_plan_calls, result.total_replan_events) == (3, 2)
    assert result.replans_by_reason == {"no_plan": 2}


def test_stranded_agent_leaves_when_the_road_is_cleared() -> None:
    env = make_env(approach(), STILL, speed=1.0)
    env.hazard_model.ignite(env.graph, [("q", "p")], level=1.0)
    agent = evacuee(env, 0, "q", retry_interval=4)
    sim = Simulation(env, [agent], SimConfig(max_steps=30))
    for _ in range(2):
        sim.step()
    assert agent.status is AgentStatus.STRANDED
    env.hazard_model.clear(env.graph, "q", "p")  # a responder clears the road at clock 2
    sim.step()
    sim.step()
    assert agent.status is AgentStatus.STRANDED  # clocks 2 and 3: not yet time to retry
    sim.step()  # clock 4: retry, route found, and it moves in the same timestep
    assert agent.status is AgentStatus.ON_EDGE
    sim.run()
    assert arrival_times(sim) == {0: 4 + 1 + 3}
    assert agent.replans_by_reason == {"no_plan": 1}


# ---------------------------------------------------------------------- done, run, step


def test_done_when_everyone_has_arrived() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "a")], SimConfig(max_steps=100))
    result = sim.run()
    assert sim.done and sim.time == 3 == result.steps_run  # arrived at clock 2
    with pytest.raises(SimulationError, match="finished"):
        sim.step()


def test_done_when_max_steps_is_reached() -> None:
    env = make_env(bottleneck(), speed=1.0)
    sim = Simulation(env, [evacuee(env, i, "a") for i in range(3)], SimConfig(max_steps=5))
    result = sim.run()
    assert sim.done and sim.time == 5 == result.steps_run
    assert arrival_times(sim) == {0: 2, 1: 4}  # agent 2 would arrive at clock 6
    assert (result.n_arrived, result.n_stranded) == (2, 0)
    assert sim.agents[2].status is AgentStatus.ON_EDGE


def test_result_can_be_read_while_stepping() -> None:
    env = make_env(bottleneck(), speed=1.0)
    sim = Simulation(env, [evacuee(env, i, "a") for i in range(2)], SimConfig(max_steps=30))
    for _ in range(3):
        sim.step()
    partial = sim.result()
    assert (partial.steps_run, partial.n_arrived, partial.total_wait_steps) == (3, 1, 2)
    assert sim.run() == sim.result() != partial


# ---------------------------------------------------------------------- trace and snapshots


def test_trace_is_only_recorded_on_request() -> None:
    def simulate(record: bool) -> Simulation:
        env = make_env(corridor())
        sim = Simulation(env, [evacuee(env, 0, "a")], SimConfig(max_steps=20))
        sim.run(record_trace=record)
        return sim

    assert simulate(False).trace == []
    traced = simulate(True)
    assert len(traced.trace) == traced.result().steps_run == 3
    assert [snap.time for snap in traced.trace] == [0, 1, 2]
    assert traced.result() == simulate(False).result()  # recording changes nothing


def test_record_trace_flag_works_with_manual_stepping() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "a")], SimConfig(max_steps=20))
    sim.step()
    sim.record_trace = True
    sim.step()
    assert [snap.time for snap in sim.trace] == [1]


def test_snapshot_contents() -> None:
    env = make_env(approach(), GROW, speed=1.0)
    env.hazard_model.ignite(env.graph, [("p", "s")])
    sim = Simulation(env, [evacuee(env, 0, "p"), evacuee(env, 1, "r")], SimConfig(max_steps=4))
    sim.run(record_trace=True)
    first, second, third, last = sim.trace

    assert isinstance(first, StepSnapshot) and first.time == 0
    assert first.agents == (
        AgentSnapshot(0, AgentStatus.ON_EDGE, "p", ("p", "s"), 0.0),
        AgentSnapshot(1, AgentStatus.ON_EDGE, "r", ("r", "q"), 0.0),
    )
    assert first.hazards == ((("p", "s"), 0.5),) and first.blocked == ()
    assert second.agents[0].progress == pytest.approx(1 / 3)
    assert second.agents[1].edge == ("q", "p")  # the direction of travel, not the sorted key
    assert third.hazards == ((("p", "s"), 0.7),) and third.blocked == (("p", "s"),)
    assert third.agents[0].progress == pytest.approx(2 / 3)
    assert third.agents[1] == AgentSnapshot(1, AgentStatus.STRANDED, "p")
    assert last.agents[0] == AgentSnapshot(0, AgentStatus.ARRIVED, "s")
    assert sim.snapshot().time == 4  # the live state, after the last env.step()
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.time = 9  # type: ignore[misc]


# ---------------------------------------------------------------------- bad actions and invariants


def test_move_to_a_node_that_is_not_adjacent_is_rejected() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [RouteAgent(0, "a", env, {"a": "s"}, [])], SimConfig())
    with pytest.raises(InvalidActionError, match="not joined"):
        sim.step()


def test_unknown_action_is_rejected() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [RouteAgent(0, "a", env, {"a": Action()}, [])], SimConfig())
    with pytest.raises(InvalidActionError, match="unknown action"):
        sim.step()


def test_move_onto_a_blocked_road_is_refused_and_counts_as_waiting() -> None:
    env = make_env(corridor())
    env.hazard_model.ignite(env.graph, [("a", "m")], level=0.9)
    sim = Simulation(env, [RouteAgent(0, "a", env, {"a": "m"}, [])], SimConfig(max_steps=4))
    summaries = run_all(sim)
    assert all(s.waiting == (0,) and s.entered == () for s in summaries)
    assert env.graph.occupancy("a", "m") == 0
    assert sim.agents[0].status is AgentStatus.AT_NODE
    assert sim.result().total_wait_steps == 4


def test_invariant_occupancy_must_match_the_agents_on_the_road() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "a")], SimConfig())
    env.graph.set_occupancy("a", "m", 1)  # a phantom agent the engine does not know about
    with pytest.raises(SimulationInvariantError, match="environment counts 2"):
        sim.step()


def test_invariant_capacity_is_never_exceeded() -> None:
    env = make_env(corridor())
    sim = Simulation(env, [evacuee(env, 0, "a")], SimConfig())
    sim.step()
    env.graph.set_occupancy("m", "s", 2)  # capacity 1
    with pytest.raises(SimulationInvariantError, match="capacity"):
        sim.step()


def test_invariant_nobody_enters_a_blocked_road(monkeypatch: pytest.MonkeyPatch) -> None:
    env = make_env(corridor())
    env.hazard_model.ignite(env.graph, [("a", "m")], level=0.9)
    # A broken environment that lets agents onto blocked roads.
    monkeypatch.setattr(env, "can_enter", lambda u, v: True)
    monkeypatch.setattr(
        env, "enter_edge", lambda u, v: env.graph.set_occupancy(u, v, env.graph.occupancy(u, v) + 1)
    )
    sim = Simulation(env, [RouteAgent(0, "a", env, {"a": "m"}, [])], SimConfig())
    with pytest.raises(SimulationInvariantError, match="while it was blocked"):
        sim.step()


def test_invariant_status_must_match_the_bookkeeping() -> None:
    env = make_env(bottleneck(), speed=1.0)
    sim = Simulation(env, [evacuee(env, 0, "a"), evacuee(env, 1, "a")], SimConfig())
    sim.step()
    sim.agents[1].status = AgentStatus.ON_EDGE  # agent 1 is really waiting at a
    with pytest.raises(SimulationInvariantError, match="disagree"):
        sim.step()


# ---------------------------------------------------------------------- shelter admission (Phase 2)


class AdmissionRouteAgent(RouteAgent):
    """RouteAgent that declares it copes with shelter refusal (for the admission tests)."""

    supports_shelter_admission = True


def two_shelters() -> RoadGraph:
    """a - n - f in a line, one timestep each; 'n' (1 place) and 'f' (5 places) are shelters."""
    g = RoadGraph("two_shelters")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("n", 1.0, 0.0, NodeType.SHELTER, 1)
    g.add_node("f", 2.0, 0.0, NodeType.SHELTER, 5)
    g.add_edge("a", "n", capacity=5)
    g.add_edge("n", "f", capacity=5)
    return g


def test_without_a_registry_every_shelter_ends_the_journey() -> None:
    env = make_env(two_shelters())
    agents = [RouteAgent(0, "a", env, {"a": "n", "n": "f"}, [])]
    sim = Simulation(env, agents, SimConfig(10))
    sim.run()
    assert arrival_times(sim) == {0: 1}
    assert sim.metrics.arrivals()[0][1] == "n"  # Phase 1: the first shelter reached
    assert sim.shelters is None


def test_an_agent_with_a_place_elsewhere_passes_through() -> None:
    env = make_env(two_shelters())
    shelters = ShelterRegistry.from_graph(env.graph)
    shelters.reserve(0, "f")
    agents = [AdmissionRouteAgent(0, "a", env, {"a": "n", "n": "f"}, [])]
    sim = Simulation(env, agents, SimConfig(10), shelters=shelters)
    summaries = run_all(sim)
    assert sim.metrics.arrivals() == {0: (2, "f")}
    assert summaries[1].arrived == () and summaries[2].arrived == (0,)
    assert shelters.loads() == {"n": 0, "f": 1}
    assert sim.shelters is shelters


def test_a_full_shelter_refuses_a_walk_in() -> None:
    env = make_env(two_shelters())
    shelters = ShelterRegistry.from_graph(env.graph)
    shelters.reserve(9, "n")  # the only place at n belongs to someone else
    log: list[Any] = []
    agents = [AdmissionRouteAgent(0, "a", env, {"a": "n"}, log)]
    sim = Simulation(env, agents, SimConfig(6), shelters=shelters)
    run_all(sim)
    assert sim.metrics.arrivals() == {}
    assert agents[0].status is AgentStatus.AT_NODE and agents[0].node == "n"
    result = sim.result()
    assert result.shelter_capacity_violations == 0 and result.n_arrived == 0


def test_a_walk_in_is_admitted_to_a_free_place() -> None:
    env = make_env(two_shelters())
    shelters = ShelterRegistry.from_graph(env.graph)
    agents = [AdmissionRouteAgent(i, "a", env, {"a": "n", "n": "f"}, []) for i in range(3)]
    sim = Simulation(env, agents, SimConfig(10), shelters=shelters)
    sim.run()
    # n has one place: the lowest id gets it; the others pass through to f.
    assert sim.metrics.arrivals() == {0: (1, "n"), 1: (2, "f"), 2: (2, "f")}
    assert sim.result().shelter_capacity_violations == 0


def test_starting_on_a_shelter_needs_admission_too() -> None:
    env = make_env(two_shelters())
    shelters = ShelterRegistry.from_graph(env.graph)
    agents = [AdmissionRouteAgent(i, "n", env, {"n": "f"}, []) for i in range(2)]
    sim = Simulation(env, agents, SimConfig(10), shelters=shelters)
    assert agents[0].status is AgentStatus.ARRIVED  # the one free place, time 0
    assert agents[1].status is AgentStatus.AT_NODE
    sim.run()
    assert sim.metrics.arrivals() == {0: (0, "n"), 1: (1, "f")}


def test_a_reservation_made_while_standing_at_the_shelter_admits_next_timestep() -> None:
    env = make_env(two_shelters())
    shelters = ShelterRegistry.from_graph(env.graph)
    shelters.reserve(9, "n")
    agent = AdmissionRouteAgent(0, "a", env, {"a": "n"}, [])
    sim = Simulation(env, [agent], SimConfig(10), shelters=shelters)
    sim.step()
    sim.step()  # clock 1: at n, not admitted (n is reserved for agent 9)
    assert agent.status is AgentStatus.AT_NODE
    shelters.release(9)
    shelters.reserve(0, "n")
    summary = sim.step()  # clock 2: admitted in the arrivals phase
    assert summary.arrived == (0,) and sim.metrics.arrivals() == {0: (2, "n")}


def test_a_registry_needs_agents_that_support_admission() -> None:
    env = make_env(two_shelters())
    shelters = ShelterRegistry.from_graph(env.graph)
    with pytest.raises(InvalidValueError, match="does not support shelter admission"):
        Simulation(env, [evacuee(env, 0, "a")], SimConfig(), shelters=shelters)
    with pytest.raises(InvalidValueError, match="does not support shelter admission"):
        Simulation(env, [RouteAgent(0, "a", env, {}, [])], SimConfig(), shelters=shelters)
    assert not EvacueeAgent.supports_shelter_admission
    assert not Agent.supports_shelter_admission


def test_the_registry_must_match_the_map() -> None:
    env = make_env(two_shelters())
    wrong = ShelterRegistry([ShelterAgent("n", 1)])
    agents = [AdmissionRouteAgent(0, "a", env, {}, [])]
    with pytest.raises(InvalidValueError, match="one shelter agent per shelter"):
        Simulation(env, agents, SimConfig(), shelters=wrong)
    with pytest.raises(InvalidValueError, match="ShelterRegistry"):
        Simulation(env, agents, SimConfig(), shelters={"n": 1})  # type: ignore[arg-type]
