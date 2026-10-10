"""Tests for search/world_view.py: the WorldView protocol and TrueWorldView."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from env.environment import Environment
from env.graph import (
    InvalidValueError,
    NodeType,
    RoadGraph,
    UnknownEdgeError,
    UnknownNodeError,
    load_map,
    map_to_dict,
)
from env.hazard import HazardModel, HazardParams, HazardType
from search.world_view import TrueWorldView, WorldView

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
SAMPLE_MAPS = ("tiny", "campus", "city_grid")

FIRE = HazardParams.for_type(HazardType.FIRE)  # block_threshold 0.7


def small_graph() -> RoadGraph:
    """a - b - c - s in a line, with road lengths 1, 2 and 10 and capacities 2, 1 and 4."""
    g = RoadGraph("small")
    g.add_node("a", 0.0, 0.0, NodeType.EXIT)
    g.add_node("b", 1.0, 0.0)
    g.add_node("c", 3.0, 0.0)
    g.add_node("s", 3.0, 10.0, NodeType.SHELTER, 10)
    g.add_edge("a", "b", capacity=2)
    g.add_edge("b", "c", capacity=1)
    g.add_edge("c", "s", capacity=4)
    return g


def make_env(graph: RoadGraph | None = None, seed: int = 0) -> Environment:
    """FIRE environment on ``graph`` (default: ``small_graph()``)."""
    return Environment(
        small_graph() if graph is None else graph, HazardModel(FIRE), np.random.default_rng(seed)
    )


class FixedView:
    """A WorldView that is not derived from anything: it only has the three methods."""

    def risk(self, u: str, v: str) -> float:
        """A fixed risk of 0.25 on every road."""
        return 0.25

    def congestion(self, u: str, v: str) -> float:
        """A fixed congestion of 0.5 on every road."""
        return 0.5

    def is_blocked(self, u: str, v: str) -> bool:
        """No road is blocked."""
        return False


class RiskOnly:
    """Not a WorldView: congestion and is_blocked are missing."""

    def risk(self, u: str, v: str) -> float:
        """No risk on any road."""
        return 0.0


# ---------------------------------------------------------------------- protocol


def test_true_world_view_is_a_world_view() -> None:
    assert isinstance(TrueWorldView(make_env()), WorldView)


def test_any_object_with_the_three_methods_is_a_world_view() -> None:
    assert isinstance(FixedView(), WorldView)


@pytest.mark.parametrize("other", [RiskOnly(), object(), None, "view"])
def test_objects_without_the_three_methods_are_not_world_views(other: Any) -> None:
    assert not isinstance(other, WorldView)


def test_graph_and_environment_are_not_world_views() -> None:
    # A planner cannot be handed the graph or the environment by mistake.
    env = make_env()
    assert not isinstance(env.graph, WorldView)
    assert not isinstance(env, WorldView)


# ---------------------------------------------------------------------- TrueWorldView


@pytest.mark.parametrize("env", [None, "env", small_graph(), FixedView()])
def test_constructor_requires_an_environment(env: Any) -> None:
    with pytest.raises(InvalidValueError, match="Environment"):
        TrueWorldView(env)


def test_risk_is_the_true_hazard() -> None:
    env = make_env()
    view = TrueWorldView(env)
    assert view.risk("a", "b") == 0.0
    env.graph.set_hazard("a", "b", 0.35)
    assert view.risk("a", "b") == 0.35
    assert view.risk("b", "a") == 0.35  # either order


def test_congestion_is_the_true_congestion() -> None:
    env = make_env()
    view = TrueWorldView(env)
    assert view.congestion("c", "s") == 0.0
    env.enter_edge("c", "s")
    assert view.congestion("c", "s") == 0.25  # 1 of capacity 4
    assert view.congestion("s", "c") == 0.25
    env.graph.set_occupancy("c", "s", 9)  # overcrowded: saturates at 1
    assert view.congestion("c", "s") == 1.0


def test_is_blocked_uses_the_block_threshold() -> None:
    env = make_env()
    view = TrueWorldView(env)
    assert view.is_blocked("b", "c") is False
    env.graph.set_hazard("b", "c", 0.69)
    assert view.is_blocked("b", "c") is False
    env.graph.set_hazard("b", "c", 0.7)
    assert view.is_blocked("b", "c") is True
    assert view.is_blocked("c", "b") is True
    env.hazard_model.clear(env.graph, "b", "c")
    assert view.is_blocked("b", "c") is False


def test_view_is_live_not_a_snapshot() -> None:
    env = make_env()
    view = TrueWorldView(env)
    env.hazard_model.ignite(env.graph, [("a", "b")])  # 0.3, grows 0.1 per step
    assert view.risk("a", "b") == 0.3
    for _ in range(4):
        env.step()
    assert view.risk("a", "b") == pytest.approx(0.7)
    assert view.is_blocked("a", "b") is True


def test_a_full_road_is_congested_but_not_blocked() -> None:
    env = make_env()
    view = TrueWorldView(env)
    env.enter_edge("b", "c")  # capacity 1
    assert not env.can_enter("b", "c")
    assert view.congestion("b", "c") == 1.0
    assert view.is_blocked("b", "c") is False


def test_unknown_roads_raise() -> None:
    view = TrueWorldView(make_env())
    for method in (view.risk, view.congestion, view.is_blocked):
        with pytest.raises(UnknownEdgeError):
            method("a", "s")
        with pytest.raises(UnknownNodeError):
            method("a", "nowhere")


def test_reading_the_view_changes_nothing() -> None:
    env = make_env()
    env.hazard_model.ignite(env.graph, [("a", "b")])
    env.enter_edge("c", "s")
    view = TrueWorldView(env)
    before_map = map_to_dict(env.graph)
    before_occupancy = [env.graph.occupancy(u, v) for u, v in env.graph.edges()]
    before_rng = env.rng.bit_generator.state
    for u, v in env.graph.edges():
        view.risk(u, v)
        view.congestion(u, v)
        view.is_blocked(u, v)
    assert map_to_dict(env.graph) == before_map
    assert [env.graph.occupancy(u, v) for u, v in env.graph.edges()] == before_occupancy
    assert env.rng.bit_generator.state == before_rng  # RNG isolation
    assert env.time == 0


@pytest.mark.parametrize("map_name", SAMPLE_MAPS)
def test_matches_the_environment_on_the_sample_maps(map_name: str) -> None:
    env = make_env(load_map(MAPS_DIR / f"{map_name}.json"), seed=5)
    env.hazard_model.ignite_random(env.graph, 1, env.rng)
    for _ in range(10):
        env.step()
    traffic = np.random.default_rng(99)  # not the environment's Generator
    for u, v in env.graph.edges():
        env.graph.set_occupancy(u, v, int(traffic.integers(0, env.graph.capacity(u, v) + 1)))
    view = TrueWorldView(env)
    for u, v in env.graph.edges():
        assert view.risk(u, v) == env.graph.hazard(u, v)
        assert view.congestion(u, v) == env.graph.congestion(u, v)
        assert view.is_blocked(u, v) == env.is_blocked(u, v)
        assert 0.0 <= view.risk(u, v) <= 1.0
        assert 0.0 <= view.congestion(u, v) <= 1.0
