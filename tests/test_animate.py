"""Tests for viz/animate.py: frames, PNG and GIF output, animation, edge cases (Agg backend)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: no window may open during the tests

import pytest
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba

from agents.base import AgentStatus
from env.graph import InvalidValueError, RoadGraph, load_map
from env.hazard import HazardType
from eval.metrics import RunResult
from sim.engine import AgentSnapshot, StepSnapshot
from sim.scenario import build_scenario
from viz.animate import (
    COLOUR_BLOCKED,
    COLOUR_MOVING,
    COLOUR_ROAD,
    COLOUR_STRANDED,
    COLOUR_WAITING,
    MIN_ROAD_WIDTH,
    agent_position,
    animate,
    draw_frame,
    hazard_colour,
    road_width,
    save_frame_png,
    save_gif,
)

MAPS_DIR = Path(__file__).resolve().parent.parent / "maps"
TINY = MAPS_DIR / "tiny.json"
TIGHT = MAPS_DIR / "city_grid_tight.json"


def recorded(
    map_path: Path = TINY, n_agents: int = 8, seed: int = 1, **kw: Any
) -> tuple[RoadGraph, list[StepSnapshot], RunResult]:
    """Run a scenario with a trace; returns (graph, trace, result)."""
    sim = build_scenario(map_path, n_agents, seed, **kw)
    result = sim.run(record_trace=True)
    return sim.env.graph, sim.trace, result


def agent_dots(ax: Axes) -> list[PathCollection]:
    """The scatter collection(s) holding the agents (zorder 4)."""
    return [c for c in ax.collections if isinstance(c, PathCollection) and c.get_zorder() == 4]


def dot_colours(ax: Axes) -> list[tuple[float, ...]]:
    """The RGBA face colour of every agent dot on ``ax``."""
    return [tuple(rgba) for c in agent_dots(ax) for rgba in c.get_facecolors()]


def mark_rendered(animation: FuncAnimation) -> None:
    """Tell matplotlib an animation that a test only inspected counts as rendered.

    Otherwise it warns "Animation was deleted without rendering anything" at garbage collection.
    """
    animation._draw_was_started = True


def title_numbers(ax: Axes) -> str:
    """The left-aligned title of ``ax`` (timestep and agent counts)."""
    return ax.get_title(loc="left")


# ------------------------------------------------------------------ pure helpers


def test_hazard_colour_is_grey_then_orange_to_red() -> None:
    assert hazard_colour(0.0) == COLOUR_ROAD
    low, mid, high = hazard_colour(0.05), hazard_colour(0.5), hazard_colour(1.0)
    assert low != COLOUR_ROAD
    assert low[0] > 0.8 and low[1] > 0.5  # orange: strong red, medium green
    assert high[1] == 0.0 and high[0] > 0.8  # red: no green
    assert low[1] > mid[1] > high[1]  # green falls steadily from orange to red
    assert hazard_colour(7.0) == high  # clipped


def test_road_width_is_proportional_to_capacity_with_a_floor() -> None:
    assert road_width(10, 10) == pytest.approx(2 * road_width(5, 10))
    assert road_width(1, 100) == MIN_ROAD_WIDTH
    assert road_width(10, 10) > road_width(2, 10)


def test_agent_position_at_node_and_interpolated() -> None:
    positions = {"a": (0.0, 0.0), "b": (4.0, 2.0)}
    at_node = AgentSnapshot(0, AgentStatus.AT_NODE, "a")
    assert agent_position(at_node, positions) == (0.0, 0.0)
    moving = AgentSnapshot(1, AgentStatus.ON_EDGE, "a", edge=("a", "b"), progress=0.5)
    assert agent_position(moving, positions) == (2.0, 1.0)
    backwards = AgentSnapshot(2, AgentStatus.ON_EDGE, "b", edge=("b", "a"), progress=0.25)
    assert agent_position(backwards, positions) == (3.0, 1.5)  # direction of travel


# ------------------------------------------------------------------ draw_frame


def test_draw_frame_runs_on_every_frame_of_a_recorded_trace() -> None:
    graph, trace, _ = recorded(TIGHT, 40, 3)
    assert len(trace) > 1
    ax = draw_frame(graph, trace[0])
    assert isinstance(ax, Axes)
    for snapshot in trace:  # also reuses (and clears) the same axes
        assert draw_frame(graph, snapshot, ax) is ax
        assert f"t = {snapshot.time}" in ax.get_title(loc="left")


def test_title_counts_match_the_snapshot() -> None:
    graph, trace, _ = recorded(TIGHT, 40, 3)
    snapshot = trace[len(trace) // 2]
    by_status = {s: sum(a.status is s for a in snapshot.agents) for s in AgentStatus}
    text = title_numbers(draw_frame(graph, snapshot))
    assert f"t = {snapshot.time}" in text
    assert f"arrived {by_status[AgentStatus.ARRIVED]}/40" in text
    assert f"on a road {by_status[AgentStatus.ON_EDGE]}" in text
    assert f"waiting {by_status[AgentStatus.AT_NODE]}" in text
    assert f"stranded {by_status[AgentStatus.STRANDED]}" in text
    assert f"blocked roads {len(snapshot.blocked)}" in text


def test_arrived_agents_are_not_drawn_and_dots_are_coloured_by_status() -> None:
    graph, trace, _ = recorded(TIGHT, 40, 3)
    for snapshot in (trace[0], trace[len(trace) // 2], trace[-1]):
        ax = draw_frame(graph, snapshot)
        not_arrived = sum(a.status is not AgentStatus.ARRIVED for a in snapshot.agents)
        assert sum(len(c.get_offsets()) for c in agent_dots(ax)) == not_arrived
    first = dot_colours(draw_frame(graph, trace[0]))
    assert set(first) <= {to_rgba(COLOUR_MOVING), to_rgba(COLOUR_WAITING), to_rgba(COLOUR_STRANDED)}
    assert to_rgba(COLOUR_MOVING) in first  # everybody has just entered a road at t = 0
    assert not dot_colours(draw_frame(graph, trace[-1]))  # everybody arrived


def test_shelter_label_shows_the_load_and_the_capacity() -> None:
    graph, trace, result = recorded(TINY, 8, 1)
    ax = draw_frame(graph, trace[-1])
    labels = [t.get_text() for t in ax.texts]
    assert f"shelter\n{result.shelter_loads['shelter']}/20" in labels


def test_blocked_roads_are_drawn_dashed_and_black() -> None:
    graph, trace, _ = recorded(
        TIGHT, 30, 5, hazard_type=HazardType.EARTHQUAKE, n_ignitions=6, max_steps=15
    )
    snapshot = trace[0]
    assert len(snapshot.blocked) == 6  # earthquake: blocked the moment it is hit
    ax = draw_frame(graph, snapshot)
    dashed = [c for c in ax.collections if c.get_zorder() == 1.5]
    assert len(dashed) == 1 and len(dashed[0].get_segments()) == 6
    assert tuple(dashed[0].get_colors()[0]) == to_rgba(COLOUR_BLOCKED)
    assert dashed[0].get_linestyle()[0][1] is not None  # a dash pattern, not a solid line
    assert "blocked roads 6" in title_numbers(ax)


def test_hazard_colours_appear_on_the_roads() -> None:
    graph, trace, _ = recorded(TIGHT, 30, 3, max_steps=12)
    snapshot = trace[-1]
    assert snapshot.hazards
    ax = draw_frame(graph, snapshot)
    roads = [c for c in ax.collections if c.get_zorder() == 1][0]
    colours = {tuple(c) for c in roads.get_colors()}
    assert any(c != to_rgba(COLOUR_ROAD) for c in colours)  # at least one hazardous road
    assert to_rgba(COLOUR_ROAD) in colours  # and the rest is grey


def test_trace_with_zero_hazard() -> None:
    graph, trace, result = recorded(TINY, 8, 1, ignition_edges=[])
    assert all(not s.hazards and not s.blocked for s in trace)
    ax = draw_frame(graph, trace[0])
    assert "blocked roads 0" in title_numbers(ax)
    roads = [c for c in ax.collections if c.get_zorder() == 1][0]
    assert {tuple(c) for c in roads.get_colors()} == {to_rgba(COLOUR_ROAD)}
    assert result.mean_exposure == 0.0


def test_trace_with_stranded_agents() -> None:
    # Earthquake blocks all three roads into the only shelter: nobody can ever arrive.
    graph, trace, result = recorded(
        TINY, 6, 0, hazard_type=HazardType.EARTHQUAKE, max_steps=12,
        ignition_edges=[("c", "shelter"), ("e", "shelter"), ("f", "shelter")],
    )
    assert result.n_stranded == 6
    ax = draw_frame(graph, trace[-1])
    assert "stranded 6" in title_numbers(ax)
    assert set(dot_colours(ax)) == {to_rgba(COLOUR_STRANDED)}
    assert sum(len(c.get_offsets()) for c in agent_dots(ax)) == 6


def test_agents_on_one_node_are_fanned_out_but_deterministically() -> None:
    graph, trace, _ = recorded(TIGHT, 100, 3)
    positions = [tuple(p) for c in agent_dots(draw_frame(graph, trace[0])) for p in c.get_offsets()]
    again = [tuple(p) for c in agent_dots(draw_frame(graph, trace[0])) for p in c.get_offsets()]
    assert positions == again
    assert len(set(positions)) > 90  # 100 agents on 97 nodes: crowds are spread, not stacked


def test_draw_frame_rejects_wrong_types() -> None:
    graph, trace, _ = recorded()
    with pytest.raises(InvalidValueError):
        draw_frame("not a graph", trace[0])  # type: ignore[arg-type]
    with pytest.raises(InvalidValueError):
        draw_frame(graph, "not a snapshot")  # type: ignore[arg-type]


def test_drawing_does_not_change_the_run() -> None:
    sim_a = build_scenario(TINY, 8, 1)
    sim_b = build_scenario(TINY, 8, 1)
    plain = sim_a.run()
    traced = sim_b.run(record_trace=True)
    draw_frame(sim_b.env.graph, sim_b.trace[0])
    assert plain == traced


# ------------------------------------------------------------------ files and animation


def test_save_frame_png_writes_a_png(tmp_path: Path) -> None:
    graph, trace, _ = recorded(TIGHT, 30, 3)
    target = save_frame_png(tmp_path / "sub" / "frame.png", graph, trace, 2)
    assert target.is_file() and target.stat().st_size > 1000
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    final = save_frame_png(tmp_path / "final.png", graph, trace)  # default: the last frame
    assert final.stat().st_size > 1000


def test_save_frame_png_validation(tmp_path: Path) -> None:
    graph, trace, _ = recorded()
    with pytest.raises(InvalidValueError, match="frame_index"):
        save_frame_png(tmp_path / "x.png", graph, trace, len(trace))
    with pytest.raises(InvalidValueError, match=".png"):
        save_frame_png(tmp_path / "x.gif", graph, trace)
    with pytest.raises(InvalidValueError, match="empty"):
        save_frame_png(tmp_path / "x.png", graph, [])


def test_save_gif_of_a_short_run(tmp_path: Path) -> None:
    graph, trace, _ = recorded(TINY, 8, 1)
    target = save_gif(tmp_path / "run.gif", graph, trace, fps=4, dpi=40)
    assert target.is_file() and target.stat().st_size > 1000
    assert target.read_bytes()[:4] == b"GIF8"


def test_save_gif_validation(tmp_path: Path) -> None:
    graph, trace, _ = recorded()
    with pytest.raises(InvalidValueError, match=".gif"):
        save_gif(tmp_path / "x.png", graph, trace)
    with pytest.raises(InvalidValueError, match="fps"):
        save_gif(tmp_path / "x.gif", graph, trace, fps=0)
    with pytest.raises(InvalidValueError, match="empty"):
        save_gif(tmp_path / "x.gif", graph, [])


def test_animate_returns_a_funcanimation_with_one_frame_per_snapshot() -> None:
    graph, trace, _ = recorded(TIGHT, 30, 3)
    animation = animate(graph, trace)
    assert isinstance(animation, FuncAnimation)
    assert list(animation.new_frame_seq()) == list(range(len(trace)))
    animation._draw_frame(0)  # renders a frame without raising
    mark_rendered(animation)


def test_frame_step_always_includes_the_last_frame() -> None:
    graph, trace, _ = recorded(TIGHT, 30, 3)
    animation = animate(graph, trace, frame_step=4)
    frames = list(animation.new_frame_seq())
    assert frames[0] == 0 and frames[-1] == len(trace) - 1
    assert frames[1] == 4
    animation._draw_frame(frames[-1])
    mark_rendered(animation)
    with pytest.raises(InvalidValueError, match="frame_step"):
        animate(graph, trace, frame_step=0)


def test_animate_rejects_an_empty_or_bad_trace() -> None:
    graph = load_map(TINY)
    with pytest.raises(InvalidValueError, match="empty"):
        animate(graph, [])
    with pytest.raises(InvalidValueError, match="StepSnapshot"):
        animate(graph, ["x"])  # type: ignore[list-item]
    with pytest.raises(InvalidValueError):
        animate("graph", [])  # type: ignore[arg-type]


def test_a_single_snapshot_trace_works(tmp_path: Path) -> None:
    sim = build_scenario(TINY, 3, 0)
    only = [sim.snapshot()]
    graph: RoadGraph = sim.env.graph
    assert save_frame_png(tmp_path / "start.png", graph, only).stat().st_size > 0
    assert save_gif(tmp_path / "start.gif", graph, only, dpi=40).stat().st_size > 0
