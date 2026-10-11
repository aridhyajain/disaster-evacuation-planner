"""Unit tests for ResponderAgent and ClearRoad action execution (Phase 3)."""

from __future__ import annotations

import numpy as np
import pytest

from agents.base import AgentStatus, ClearRoad, Move, Observation, Wait
from agents.evacuee import EvacueeAgent
from agents.responder import ResponderAgent
from comms.bus import CommunicationBus, Message
from env.environment import Environment
from env.graph import InvalidValueError, NodeType, RoadGraph
from env.hazard import HazardModel, HazardParams
from search.cost import CostParams
from search.world_view import TrueWorldView
from sim.engine import SimConfig, Simulation
from uncertainty.bayes_net import ResponderReport


def make_test_environment() -> tuple[Environment, np.random.Generator]:
    graph = RoadGraph("responder_net")
    graph.add_node("r0", 0.0, 0.0)
    graph.add_node("r1", 10.0, 0.0)
    graph.add_node("s0", 20.0, 0.0, node_type=NodeType.SHELTER, shelter_capacity=10)
    graph.add_edge("r0", "r1", capacity=5, length=10.0)
    graph.add_edge("r1", "s0", capacity=5, length=10.0)

    params = HazardParams(spread_prob=0.0, ignition_level=1.0, growth_rate=0.0, block_threshold=0.7)
    rng = np.random.default_rng(42)
    env = Environment(graph, HazardModel(params), rng, speed=10.0)
    return env, rng


def test_responder_initialization_and_validation() -> None:
    """ResponderAgent validates constructor parameters."""
    env, _ = make_test_environment()
    view = TrueWorldView(env)

    resp = ResponderAgent(agent_id=0, start_node="r0", graph=env.graph, view=view, targets=[("r0", "r1")])
    assert resp.agent_id == 0
    assert resp.node == "r0"
    assert resp.targets == (("r0", "r1"),)

    with pytest.raises(InvalidValueError):
        ResponderAgent(agent_id=-1, start_node="r0", graph=env.graph, view=view)


def test_responder_clearing_action_in_simulation() -> None:
    """Engine executes ClearRoad and resets hazard of the blocked road to 0.0."""
    env, _ = make_test_environment()
    graph = env.graph
    view = TrueWorldView(env)

    # Ignite and block edge r0-r1
    env.hazard_model.ignite(graph, [("r0", "r1")], level=0.9)
    assert env.is_blocked("r0", "r1")

    # Responder at r0 with target ("r0", "r1")
    responder = ResponderAgent(agent_id=1, start_node="r0", graph=graph, view=view, targets=[("r0", "r1")])
    sim = Simulation(env, [responder], config=SimConfig(max_steps=5))

    # Step 1: Responder perceives, decides, and executes ClearRoad("r1")
    sim.step()
    # Road hazard is cleared to 0.0
    assert graph.hazard("r0", "r1") == 0.0
    assert not env.is_blocked("r0", "r1")
    assert responder.cleared_count == 1


def test_responder_broadcast_and_evacuee_interaction() -> None:
    """Responder clears road, broadcasts report, and evacuee uses newly safe road."""
    env, rng = make_test_environment()
    graph = env.graph
    view = TrueWorldView(env)

    # Block road r0-r1
    env.hazard_model.ignite(graph, [("r0", "r1")], level=1.0)
    assert env.is_blocked("r0", "r1")

    bus_rng = np.random.default_rng(999)
    comms = CommunicationBus(graph, bus_rng)

    # Evacuee at r0 trying to reach s0, with retry_interval=1 for immediate replanning
    evacuee = EvacueeAgent(
        agent_id=0, start_node="r0", graph=graph, view=view, goals=["s0"], retry_interval=1
    )
    # Responder at r0 targeting ("r0", "r1")
    responder = ResponderAgent(agent_id=1, start_node="r0", graph=graph, view=view, targets=[("r0", "r1")])

    sim = Simulation(env, [evacuee, responder], config=SimConfig(max_steps=10), comms=comms)

    # Step 0:
    # Evacuee cannot find route through blocked r0-r1 -> becomes STRANDED
    # Responder executes ClearRoad("r1")
    sim.step()
    assert evacuee.status is AgentStatus.STRANDED
    assert not env.is_blocked("r0", "r1")

    # Step 1:
    # Responder broadcasts clearance report
    sim.step()

    # Step 2+: Evacuee retries planning, finds open route, and moves toward s0
    while not sim.done and sim.time < 5:
        sim.step()

    assert evacuee.status in (AgentStatus.ON_EDGE, AgentStatus.ARRIVED)
