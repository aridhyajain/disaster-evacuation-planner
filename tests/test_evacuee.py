"""Tests for agents/evacuee.py: EvacueeAgent (planning, replan triggers, stranded, counters)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from agents.base import AgentStatus, Move, Observation, Wait
from agents.evacuee import EvacueeAgent, ReplanRecord
from env.graph import EdgeKey, InvalidValueError, NodeType, RoadGraph, UnknownNodeError, edge_key
from search.algorithms import SearchResult, astar, bfs, ucs
from search.cost import CostParams

REPO_ROOT = Path(__file__).resolve().parent.parent

SHORT = ("start", "a", "b", "s")  # length 3
DETOUR = ("start", "a", "c", "s")  # length 1 + 2 * sqrt(5)


class StubView:
    """A WorldView the test controls: a set of blocked roads, no risk, no congestion."""

    def __init__(self, blocked: tuple[tuple[str, str], ...] = ()) -> None:
        """Start with the given roads blocked."""
        self.blocked: set[EdgeKey] = {edge_key(u, v) for u, v in blocked}

    def block(self, u: str, v: str) -> None:
        """Block road ``u - v`` from now on."""
        self.blocked.add(edge_key(u, v))

    def risk(self, u: str, v: str) -> float:
        """No risk on any road."""
        return 0.0

    def congestion(self, u: str, v: str) -> float:
        """No congestion on any road."""
        return 0.0

    def is_blocked(self, u: str, v: str) -> bool:
        """True for the roads the test has blocked."""
        return edge_key(u, v) in self.blocked


class NoPeekGraph(RoadGraph):
    """A RoadGraph that fails the test if dynamic state is read from it."""

    def hazard(self, u: str, v: str) -> float:
        """Reading the hazard from the graph fails the test."""
        raise AssertionError("the agent read hazard from the graph")

    def occupancy(self, u: str, v: str) -> int:
        """Reading the occupancy from the graph fails the test."""
        raise AssertionError("the agent read occupancy from the graph")

    def congestion(self, u: str, v: str) -> float:
        """Reading the congestion from the graph fails the test."""
        raise AssertionError("the agent read congestion from the graph")


def diamond(cls: type[RoadGraph] = RoadGraph) -> RoadGraph:
    """start - a - b - s (three roads of length 1) with the detour a - c - s (sqrt(5) each)."""
    g = cls("diamond")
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


class CountingPlanner:
    """astar that records the start node of every call."""

    def __init__(self) -> None:
        """Start with an empty list of calls."""
        self.calls: list[str] = []

    def __call__(self, graph: Any, start: Any, goals: Any, view: Any, params: Any) -> SearchResult:
        self.calls.append(start)
        return astar(graph, start, goals, view, params)


def make_agent(view: StubView | None = None, node: str = "start", **kwargs: Any) -> EvacueeAgent:
    """An evacuee on the diamond graph with a StubView."""
    graph = kwargs.pop("graph", None) or diamond()
    return EvacueeAgent(0, node, graph, view if view is not None else StubView(), **kwargs)


def at(agent: EvacueeAgent, time: int, node: str) -> None:
    """One sensor + decision step, as the engine does it."""
    agent.perceive(Observation(time, node))
    agent.decide()


# ---------------------------------------------------------------------- construction


def test_initial_state() -> None:
    agent = make_agent()
    assert agent.status is AgentStatus.AT_NODE and agent.node == "start"
    assert agent.plan is None and agent.next_node is None
    assert agent.needs_replan() == "no_plan"
    assert agent.act() == Wait()  # nothing planned yet
    assert (agent.plan_calls, agent.replan_events, agent.nodes_expanded_total) == (0, 0, 0)
    assert agent.replans_by_reason == {} and agent.replan_log == [] and agent.failed_plan_calls == 0
    assert agent.planner is astar and agent.params == CostParams()
    assert agent.goals is None and agent.replan is True and agent.retry_interval == 5
    assert agent.mobility_class == 0 and agent.time == 0


def test_constructor_validation() -> None:
    graph, view = diamond(), StubView()
    with pytest.raises(InvalidValueError, match="graph"):
        EvacueeAgent(0, "start", "diamond", view)  # type: ignore[arg-type]
    with pytest.raises(UnknownNodeError, match="start node"):
        EvacueeAgent(0, "nowhere", graph, view)
    with pytest.raises(InvalidValueError, match="planner"):
        EvacueeAgent(0, "start", graph, view, planner="astar")  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="params"):
        EvacueeAgent(0, "start", graph, view, params=(1.0, 2.0))  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="replan"):
        EvacueeAgent(0, "start", graph, view, replan=1)  # type: ignore[arg-type]
    for bad in (0, -1, 2.5, True):
        with pytest.raises(InvalidValueError, match="retry_interval"):
            EvacueeAgent(0, "start", graph, view, retry_interval=bad)  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError, match="goals"):
        EvacueeAgent(0, "start", graph, view, goals="s")
    with pytest.raises(InvalidValueError, match="goals"):
        EvacueeAgent(0, "start", graph, view, goals=[])
    with pytest.raises(UnknownNodeError, match="goal"):
        EvacueeAgent(0, "start", graph, view, goals=["nowhere"])
    with pytest.raises(InvalidValueError, match="WorldView"):
        EvacueeAgent(0, "start", graph, graph)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- planning and following


def test_first_decide_plans_the_cheapest_route() -> None:
    agent = make_agent()
    at(agent, 0, "start")
    expected = astar(diamond(), "start", None, StubView(), CostParams())
    assert agent.plan == SHORT == tuple(expected.path or ())
    assert agent.status is AgentStatus.AT_NODE
    assert agent.plan_calls == 1
    assert agent.replan_events == 0 and agent.replans_by_reason == {}  # first plan is no replan
    assert agent.nodes_expanded_total == expected.nodes_expanded
    assert agent.needs_replan() is None


def test_act_moves_along_the_plan() -> None:
    agent = make_agent()
    actions = []
    for time, node in enumerate(SHORT[:-1]):
        at(agent, time, node)
        actions.append(agent.act())
    assert actions == [Move("a"), Move("b"), Move("s")]
    assert agent.plan_calls == 1  # following a valid plan never calls the planner again
    agent.perceive(Observation(3, "s"))
    assert agent.next_node is None and agent.act() == Wait()  # end of the plan


def test_act_waits_unless_at_node() -> None:
    agent = make_agent()
    at(agent, 0, "start")
    for status in (AgentStatus.ON_EDGE, AgentStatus.ARRIVED, AgentStatus.STRANDED):
        agent.status = status
        assert agent.act() == Wait()
    agent.status = AgentStatus.AT_NODE
    assert agent.act() == Move("a")


def test_decide_does_nothing_on_a_road_or_after_arrival() -> None:
    planner = CountingPlanner()
    agent = make_agent(planner=planner)
    for status in (AgentStatus.ON_EDGE, AgentStatus.ARRIVED):
        agent.status = status
        agent.decide()
    assert planner.calls == [] and agent.plan is None


@pytest.mark.parametrize("planner", [bfs, ucs, astar])
def test_any_planner_with_the_shared_signature_works(planner: Any) -> None:
    agent = make_agent(planner=planner)
    at(agent, 0, "start")
    assert agent.planner is planner and agent.plan == SHORT


def test_planner_gets_the_agents_own_arguments() -> None:
    seen: list[tuple[Any, ...]] = []

    def spy(graph: Any, start: Any, goals: Any, view: Any, params: Any) -> SearchResult:
        seen.append((graph, start, goals, view, params))
        return astar(graph, start, goals, view, params)

    graph, view, params = diamond(), StubView(), CostParams(alpha=0.5, beta=3.0)
    agent = EvacueeAgent(0, "a", graph, view, planner=spy, params=params, goals=["s", "s"])
    at(agent, 0, "a")
    assert seen == [(graph, "a", ("s",), view, params)]
    assert agent.goals == ("s",)


def test_goals_restrict_where_the_agent_goes() -> None:
    agent = make_agent(goals=["c"])
    at(agent, 0, "start")
    assert agent.plan == ("start", "a", "c")


def test_world_is_read_through_the_view_not_the_graph() -> None:
    # The graph says b - s is impassable; the view says it is fine. The view wins.
    graph = diamond()
    graph.set_hazard("b", "s", 1.0)
    agent = make_agent(graph=graph)
    at(agent, 0, "start")
    assert agent.plan == SHORT
    # The graph says everything is fine; the view says a - b is blocked. The view wins.
    blocked = make_agent(StubView((("a", "b"),)))
    at(blocked, 0, "start")
    assert blocked.plan == DETOUR


def test_agent_never_reads_dynamic_state_from_the_graph() -> None:
    view = StubView()
    agent = make_agent(view, graph=diamond(NoPeekGraph))
    at(agent, 0, "start")
    assert agent.act() == Move("a")
    at(agent, 1, "a")
    assert agent.act() == Move("b")
    view.block("b", "s")
    at(agent, 2, "b")  # replans around the blocked road
    assert agent.act() == Move("a")
    assert agent.replans_by_reason == {"road_blocked": 1}


# ---------------------------------------------------------------------- replan triggers


def test_needs_replan_road_blocked_looks_at_the_next_road_only() -> None:
    view = StubView()
    agent = make_agent(view)
    at(agent, 0, "start")
    view.block("b", "s")  # two roads ahead: not a trigger yet
    assert agent.needs_replan() is None
    agent.perceive(Observation(1, "a"))
    assert agent.needs_replan() is None
    agent.perceive(Observation(2, "b"))  # now it is the next road
    assert agent.needs_replan() == "road_blocked"


def test_needs_replan_off_plan() -> None:
    agent = make_agent()
    at(agent, 0, "start")
    agent.perceive(Observation(1, "c"))  # c is not on start - a - b - s
    assert agent.needs_replan() == "off_plan"
    assert agent.act() == Wait()
    agent.decide()
    assert agent.plan == ("c", "s")
    assert agent.replan_events == 1 and agent.replans_by_reason == {"off_plan": 1}
    assert agent.act() == Move("s")


def test_needs_replan_is_pure() -> None:
    planner = CountingPlanner()
    agent = make_agent(planner=planner)
    for _ in range(3):
        assert agent.needs_replan() == "no_plan"
    assert planner.calls == [] and agent.plan_calls == 0


def test_blocked_road_triggers_a_replan() -> None:
    view = StubView()
    agent = make_agent(view)
    at(agent, 0, "start")
    at(agent, 1, "a")
    view.block("b", "s")
    at(agent, 2, "b")
    assert agent.plan == ("b", "a", "c", "s")
    assert agent.status is AgentStatus.AT_NODE
    assert (agent.plan_calls, agent.replan_events) == (2, 1)
    assert agent.replans_by_reason == {"road_blocked": 1}
    assert agent.replan_log == [
        ReplanRecord(time=2, node="b", reason="road_blocked", old_path=SHORT,
                     new_path=("b", "a", "c", "s"))
    ]
    assert agent.act() == Move("a")
    first = astar(diamond(), "start", None, StubView(), CostParams()).nodes_expanded
    second = astar(diamond(), "b", None, view, CostParams()).nodes_expanded
    assert agent.nodes_expanded_total == first + second


def test_counters_stay_consistent() -> None:
    view = StubView()
    agent = make_agent(view)
    at(agent, 0, "start")
    view.block("start", "a")
    at(agent, 1, "start")  # road_blocked -> no route -> stranded
    at(agent, 6, "start")  # retry -> still no route
    assert agent.replan_events == agent.plan_calls - 1 == 2
    assert sum(agent.replans_by_reason.values()) == agent.replan_events
    assert agent.replans_by_reason == {"road_blocked": 1, "no_plan": 1}
    assert len(agent.replan_log) == agent.replan_events
    assert agent.failed_plan_calls == 2


# ---------------------------------------------------------------------- static-route baseline


def test_static_agent_plans_once_and_waits_at_a_blocked_road() -> None:
    view = StubView()
    planner = CountingPlanner()
    agent = make_agent(view, planner=planner, replan=False)
    at(agent, 0, "start")
    at(agent, 1, "a")
    view.block("b", "s")
    for time in range(2, 12):
        at(agent, time, "b")
        assert agent.needs_replan() is None
        assert agent.act() == Wait()  # it does not try to enter a road it knows is blocked
    assert planner.calls == ["start"] and agent.plan == SHORT
    assert (agent.plan_calls, agent.replan_events) == (1, 0)
    assert agent.status is AgentStatus.AT_NODE  # waiting, not stranded
    view.blocked.clear()
    at(agent, 12, "b")
    assert agent.act() == Move("s")  # the same route, once the road is open again


def test_static_agent_ignores_off_plan() -> None:
    agent = make_agent(replan=False)
    at(agent, 0, "start")
    at(agent, 1, "c")
    assert agent.needs_replan() is None and agent.act() == Wait()
    assert agent.plan_calls == 1


def test_static_agent_without_a_route_retries_until_it_has_one() -> None:
    view = StubView((("start", "a"),))
    agent = make_agent(view, replan=False, retry_interval=2)
    at(agent, 0, "start")
    assert agent.status is AgentStatus.STRANDED and agent.needs_replan() == "no_plan"
    view.blocked.clear()
    at(agent, 1, "start")
    assert agent.status is AgentStatus.STRANDED  # too early to retry
    at(agent, 2, "start")
    assert agent.status is AgentStatus.AT_NODE and agent.plan == SHORT
    assert agent.plan_calls == 2 and agent.needs_replan() is None


# ---------------------------------------------------------------------- stranded


def test_no_route_makes_the_agent_stranded() -> None:
    agent = make_agent(StubView((("start", "a"),)))
    at(agent, 0, "start")
    assert agent.status is AgentStatus.STRANDED
    assert agent.plan is None and agent.act() == Wait()
    assert (agent.plan_calls, agent.replan_events, agent.failed_plan_calls) == (1, 0, 1)
    # the failed search expanded only the start node (no road out of it is usable)
    assert agent.nodes_expanded_total == 1


def test_stranded_agent_retries_every_retry_interval() -> None:
    planner = CountingPlanner()
    agent = make_agent(StubView((("start", "a"),)), planner=planner, retry_interval=5)
    called_at = []
    for time in range(0, 17):
        before = len(planner.calls)
        at(agent, time, "start")
        if len(planner.calls) > before:
            called_at.append(time)
        assert agent.status is AgentStatus.STRANDED
    assert called_at == [0, 5, 10, 15]
    assert agent.replan_events == 3 and agent.replans_by_reason == {"no_plan": 3}
    assert [(r.time, r.old_path, r.new_path) for r in agent.replan_log] == [
        (5, None, None), (10, None, None), (15, None, None)
    ]


def test_stranded_agent_recovers_when_a_route_appears() -> None:
    view = StubView((("start", "a"),))
    agent = make_agent(view, retry_interval=3)
    at(agent, 0, "start")
    view.blocked.clear()
    at(agent, 2, "start")
    assert agent.status is AgentStatus.STRANDED  # the road is open, but it is not time to retry
    at(agent, 3, "start")
    assert agent.status is AgentStatus.AT_NODE and agent.plan == SHORT
    assert agent.act() == Move("a")
    assert agent.replans_by_reason == {"no_plan": 1}
    assert agent.replan_log[-1] == ReplanRecord(3, "start", "no_plan", None, SHORT)


def test_losing_the_only_route_strands_a_replanning_agent() -> None:
    view = StubView()
    agent = make_agent(view)
    at(agent, 0, "start")
    at(agent, 1, "a")
    view.block("a", "b")
    view.block("a", "c")
    at(agent, 2, "a")
    assert agent.status is AgentStatus.STRANDED and agent.plan is None
    assert agent.replans_by_reason == {"road_blocked": 1}
    assert agent.replan_log[-1].new_path is None and agent.replan_log[-1].old_path == SHORT


# ---------------------------------------------------------------------- determinism


def test_identical_agents_behave_identically() -> None:
    def journey() -> list[Any]:
        view = StubView()
        agent = make_agent(view)
        log: list[Any] = []
        for time, node in enumerate(["start", "a", "b", "b", "a", "c"]):
            if time == 2:
                view.block("b", "s")
            at(agent, time, node)
            log.append((agent.act(), agent.plan, agent.status, dict(agent.replans_by_reason)))
        return log

    assert journey() == journey()


@pytest.mark.parametrize("module", ["agents/base.py", "agents/evacuee.py"])
def test_agent_modules_import_no_random_number_generator(module: str) -> None:
    tree = ast.parse((REPO_ROOT / module).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"random", "numpy", "secrets"}
    assert not any(hasattr(EvacueeAgent, name) for name in ("rng", "random"))
