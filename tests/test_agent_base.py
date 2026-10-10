"""Tests for agents/base.py: AgentStatus, Observation, the actions and the Agent base class."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from agents.base import Action, Agent, AgentStatus, Move, Observation, Wait
from env.graph import InvalidValueError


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


class EchoAgent(Agent):
    """Smallest concrete agent: remembers its observations and always waits."""

    def __init__(self, agent_id: int, node: str, view: Any, mobility_class: int = 0) -> None:
        """Create the agent with an empty list of seen observations."""
        super().__init__(agent_id, node, view, mobility_class)
        self.seen: list[Observation] = []

    def perceive(self, obs: Observation) -> None:
        """Remember the observation."""
        self.seen.append(obs)

    def decide(self) -> None:
        """Nothing to decide."""

    def act(self) -> Action:
        """Always wait."""
        return Wait()


# ---------------------------------------------------------------------- status, observation, actions


def test_agent_status_members() -> None:
    assert {status.name for status in AgentStatus} == {"AT_NODE", "ON_EDGE", "ARRIVED", "STRANDED"}


def test_observation_is_a_frozen_value() -> None:
    obs = Observation(time=3, node="a")
    assert (obs.time, obs.node) == (3, "a")
    assert obs == Observation(3, "a") and obs != Observation(4, "a")
    with pytest.raises(dataclasses.FrozenInstanceError):
        obs.time = 4  # type: ignore[misc]


def test_observation_can_be_extended_with_default_fields() -> None:
    """Phase 3 adds fields with defaults; code written for Phase 1 keeps working."""

    @dataclasses.dataclass(frozen=True)
    class RicherObservation(Observation):
        observed_edges: tuple[tuple[str, str], ...] = ()
        messages: tuple[str, ...] = ()

    obs = RicherObservation(time=1, node="a")  # built exactly like a Phase 1 observation
    agent = EchoAgent(0, "a", FreeView())
    agent.perceive(obs)
    assert agent.seen[0].time == 1 and agent.seen[0].node == "a"
    assert isinstance(obs, Observation) and obs.messages == ()


def test_actions_are_frozen_values() -> None:
    assert isinstance(Wait(), Action) and isinstance(Move("b"), Action)
    assert Wait() == Wait() and Move("b") == Move("b") and Move("b") != Move("c")
    assert Wait() != Move("b")
    assert Move("b").target == "b"
    with pytest.raises(dataclasses.FrozenInstanceError):
        Move("b").target = "c"  # type: ignore[misc]
    assert len({Move("b"), Move("b"), Wait()}) == 2  # hashable


# ---------------------------------------------------------------------- Agent


def test_agent_is_abstract() -> None:
    with pytest.raises(TypeError):
        Agent(0, "a", FreeView())  # type: ignore[abstract]

    class NoAct(Agent):
        def perceive(self, obs: Observation) -> None: ...

        def decide(self) -> None: ...

    with pytest.raises(TypeError):
        NoAct(0, "a", FreeView())  # type: ignore[abstract]


def test_agent_initial_attributes() -> None:
    view = FreeView()
    agent = EchoAgent(7, "a", view, mobility_class=1)
    assert agent.agent_id == 7 and agent.node == "a"
    assert agent.status is AgentStatus.AT_NODE
    assert agent.mobility_class == 1
    assert agent.view is view
    assert (agent.plan_calls, agent.replan_events, agent.nodes_expanded_total) == (0, 0, 0)
    assert agent.replans_by_reason == {}
    assert EchoAgent(0, "a", view).mobility_class == 0
    assert "agent_id=7" in repr(agent) and "AT_NODE" in repr(agent)


def test_agents_do_not_share_counter_dictionaries() -> None:
    first, second = EchoAgent(0, "a", FreeView()), EchoAgent(1, "a", FreeView())
    first.replans_by_reason["road_blocked"] = 1
    assert second.replans_by_reason == {}


def test_sensor_decision_actuator_cycle() -> None:
    agent = EchoAgent(0, "a", FreeView())
    agent.perceive(Observation(0, "a"))
    assert agent.decide() is None
    assert agent.act() == Wait()
    assert agent.seen == [Observation(0, "a")]


@pytest.mark.parametrize("agent_id", [-1, 1.5, True, "0", None])
def test_invalid_agent_id(agent_id: Any) -> None:
    with pytest.raises(InvalidValueError, match="agent_id"):
        EchoAgent(agent_id, "a", FreeView())


@pytest.mark.parametrize("node", ["", None, 3])
def test_invalid_node(node: Any) -> None:
    with pytest.raises(InvalidValueError, match="node"):
        EchoAgent(0, node, FreeView())


@pytest.mark.parametrize("view", [None, object(), "view"])
def test_view_must_be_a_world_view(view: Any) -> None:
    with pytest.raises(InvalidValueError, match="WorldView"):
        EchoAgent(0, "a", view)


@pytest.mark.parametrize("mobility_class", [2, -1, 0.5, True, None])
def test_invalid_mobility_class(mobility_class: Any) -> None:
    with pytest.raises(InvalidValueError, match="mobility_class"):
        EchoAgent(0, "a", FreeView(), mobility_class)
