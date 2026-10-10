"""Visualisation of a recorded run: single frames, animations and GIFs (Phase 1, step 5).

The input is the ``StepSnapshot`` trace recorded by ``Simulation.run(record_trace=True)``
(``sim.trace``) and the ``RoadGraph`` of the run. Nothing here changes the simulation.

* ``draw_frame``      draws ONE snapshot on a matplotlib ``Axes``.
* ``animate``         builds a ``FuncAnimation`` over the trace.
* ``save_gif``        writes the animation as a GIF (Pillow writer).
* ``save_frame_png``  writes one frame as a PNG.

HEADLESS: this module never imports ``pyplot`` and never calls ``show()``. Figures are plain
``matplotlib.figure.Figure`` objects with an Agg canvas, so saving works without a display and
without touching the global matplotlib backend. An interactive window is the caller's business
(``sim/run.py --animate`` creates the pyplot figure and passes it to ``animate``).

What the colours mean: see ``viz/animate.txt`` (and DD-018 in docs/design_decisions.md).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from agents.base import AgentStatus
from env.graph import InvalidValueError, NodeId, NodeType, RoadGraph
from sim.engine import AgentSnapshot, StepSnapshot

Point = tuple[float, float]
Colour = tuple[float, float, float]

# --- colours (see viz/animate.txt) -------------------------------------------------------
COLOUR_MOVING = "tab:blue"        # agent on a road
COLOUR_WAITING = "tab:orange"     # agent at a node that did not get onto a road
COLOUR_STRANDED = "tab:red"       # agent with no route at all
COLOUR_ROAD: Colour = (0.70, 0.70, 0.70)       # hazard level 0
COLOUR_HAZARD_LOW: Colour = (1.00, 0.60, 0.00)  # orange: lowest non-zero hazard
COLOUR_HAZARD_HIGH: Colour = (0.85, 0.00, 0.00)  # red: hazard level 1
COLOUR_BLOCKED = "black"          # blocked road (dashed)
COLOUR_SHELTER = "tab:green"
COLOUR_EXIT = "mediumblue"
COLOUR_INTERSECTION = "0.55"
COLOUR_OVER_CAPACITY = "tab:red"  # shelter label when its load exceeds its capacity

MAX_ROAD_WIDTH = 5.0   # line width (points) of a road with the largest capacity of the map
MIN_ROAD_WIDTH = 0.8   # floor, so that low-capacity roads stay visible
FIGURE_SIZE = (9.5, 7.5)  # inches


def hazard_colour(level: float) -> Colour:
    """Colour of a road with hazard ``level``: grey at 0, then orange (just above 0) to red (1).

    Args:
        level: Hazard level in [0, 1]; values outside are clipped.
    """
    if level <= 0.0:
        return COLOUR_ROAD
    t = min(level, 1.0)
    return tuple(  # type: ignore[return-value]
        low + (high - low) * t for low, high in zip(COLOUR_HAZARD_LOW, COLOUR_HAZARD_HIGH)
    )


def road_width(capacity: int, max_capacity: int) -> float:
    """Line width of a road: proportional to its capacity, never below ``MIN_ROAD_WIDTH``."""
    return max(MIN_ROAD_WIDTH, MAX_ROAD_WIDTH * capacity / max(1, max_capacity))


def agent_position(
    agent: AgentSnapshot, positions: dict[NodeId, Point]
) -> Point:
    """Where to draw an agent: at its node, or interpolated along its road by ``progress``."""
    x0, y0 = positions[agent.node]
    if agent.edge is None or agent.progress is None:
        return (x0, y0)
    (ox, oy), (tx, ty) = positions[agent.edge[0]], positions[agent.edge[1]]
    return (ox + (tx - ox) * agent.progress, oy + (ty - oy) * agent.progress)


def _new_figure() -> Figure:
    """A headless figure (Agg canvas, no pyplot) with room for the legend on the right."""
    fig = Figure(figsize=FIGURE_SIZE)
    FigureCanvasAgg(fig)
    fig.subplots_adjust(left=0.04, right=0.76, top=0.91, bottom=0.04)
    return fig


def _check_graph(graph: object) -> None:
    """Raise ``InvalidValueError`` unless ``graph`` is a ``RoadGraph``."""
    if not isinstance(graph, RoadGraph):
        raise InvalidValueError(f"graph must be a RoadGraph, got {graph!r}")


def _check_trace(trace: object) -> None:
    """Raise ``InvalidValueError`` unless ``trace`` is a non-empty sequence of ``StepSnapshot``."""
    if isinstance(trace, (str, bytes)) or not isinstance(trace, Sequence):
        raise InvalidValueError(f"trace must be a sequence of StepSnapshot, got {trace!r}")
    if len(trace) == 0:
        raise InvalidValueError(
            "the trace is empty: run the simulation with record_trace=True "
            "(and at least one agent, otherwise no timestep is simulated)"
        )
    for item in trace:
        if not isinstance(item, StepSnapshot):
            raise InvalidValueError(f"trace must contain StepSnapshot objects, got {item!r}")


def _frame_indices(n_frames: int, frame_step: int) -> list[int]:
    """Indices 0, step, 2*step, ... always ending with the last frame."""
    if isinstance(frame_step, bool) or not isinstance(frame_step, int) or frame_step < 1:
        raise InvalidValueError(f"frame_step must be an int >= 1, got {frame_step!r}")
    indices = list(range(0, n_frames, frame_step))
    if indices[-1] != n_frames - 1:
        indices.append(n_frames - 1)
    return indices


def _spread_agents(
    points: list[Point], unit: float
) -> list[Point]:
    """Fan out agents that share the same spot, so a crowd stays countable.

    Agents are placed on a deterministic sunflower spiral around the shared point (no
    randomness is involved). An agent alone on its spot is not moved.
    """
    groups: dict[tuple[float, float], list[int]] = {}
    for index, (x, y) in enumerate(points):
        groups.setdefault((round(x, 6), round(y, 6)), []).append(index)
    out = list(points)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    base = 0.09 * unit
    cap = 0.40 * unit
    for members in groups.values():
        if len(members) < 2:
            continue
        for rank, index in enumerate(members):
            radius = min(cap, base * math.sqrt(rank + 0.5))
            angle = rank * golden_angle
            x, y = points[index]
            out[index] = (x + radius * math.cos(angle), y + radius * math.sin(angle))
    return out


def draw_frame(
    graph: RoadGraph,
    snapshot: StepSnapshot,
    ax: Axes | None = None,
    *,
    show_legend: bool = True,
) -> Axes:
    """Draw one snapshot of a run on ``ax`` and return the axes.

    Drawing (details and colours in ``viz/animate.txt``): intersections as small grey dots,
    exits as blue triangles, shelters as green squares labelled with their id and
    ``load/capacity``; roads as lines whose width is proportional to capacity and whose colour
    follows the hazard level (grey, orange to red), blocked roads black and dashed; agents as
    dots at their node or interpolated along their road, blue = moving, orange = waiting,
    red = stranded (arrived agents are not drawn). The title shows the timestep, the number of
    agents arrived / on a road / waiting / stranded and the number of blocked roads.

    Args:
        graph: The road graph of the run (static topology and positions only are used).
        snapshot: The ``StepSnapshot`` to draw.
        ax: Axes to draw on; it is cleared first. ``None`` creates a new headless figure.
        show_legend: Draw the legend (outside the axes, on the right).

    Returns:
        The axes the frame was drawn on.

    Raises:
        InvalidValueError: If ``graph`` or ``snapshot`` has the wrong type.
    """
    _check_graph(graph)
    if not isinstance(snapshot, StepSnapshot):
        raise InvalidValueError(f"snapshot must be a StepSnapshot, got {snapshot!r}")
    if ax is None:
        ax = _new_figure().add_subplot(111)
    ax.clear()

    positions: dict[NodeId, Point] = {n: graph.position(n) for n in graph.nodes()}
    roads = graph.edges()
    xs = [p[0] for p in positions.values()]
    ys = [p[1] for p in positions.values()]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    lengths = sorted(graph.length(*key) for key in roads)
    unit = lengths[len(lengths) // 2] if lengths else 1.0
    pad = 0.07 * span + 0.5 * unit
    centre = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)

    hazards = dict(snapshot.hazards)
    blocked = set(snapshot.blocked)
    max_capacity = max((graph.capacity(*key) for key in roads), default=1)

    # Roads: normal ones coloured by hazard, blocked ones black and dashed.
    open_segments, open_colours, open_widths = [], [], []
    blocked_segments, blocked_widths = [], []
    for key in roads:
        segment = (positions[key[0]], positions[key[1]])
        width = road_width(graph.capacity(*key), max_capacity)
        if key in blocked:
            blocked_segments.append(segment)
            blocked_widths.append(width)
        else:
            open_segments.append(segment)
            open_colours.append(hazard_colour(hazards.get(key, 0.0)))
            open_widths.append(width)
    ax.add_collection(
        LineCollection(open_segments, colors=open_colours, linewidths=open_widths,
                       capstyle="round", zorder=1)
    )
    ax.add_collection(
        LineCollection(blocked_segments, colors=COLOUR_BLOCKED, linewidths=blocked_widths,
                       linestyles=(0, (2.5, 1.8)), zorder=1.5)
    )

    # Nodes.
    by_type: dict[NodeType, list[Point]] = {t: [] for t in NodeType}
    for node, point in positions.items():
        by_type[graph.node_type(node)].append(point)
    for node_type, marker, size, colour in (
        (NodeType.INTERSECTION, "o", 14, COLOUR_INTERSECTION),
        (NodeType.EXIT, "^", 85, COLOUR_EXIT),
        (NodeType.SHELTER, "s", 150, COLOUR_SHELTER),
    ):
        points = by_type[node_type]
        if points:
            ax.scatter([p[0] for p in points], [p[1] for p in points], s=size, c=colour,
                       marker=marker, edgecolors="white", linewidths=0.6, zorder=2)

    # Shelter labels: id and load / capacity (load = agents that ARRIVED at that shelter).
    loads: dict[NodeId, int] = {}
    for agent in snapshot.agents:
        if agent.status is AgentStatus.ARRIVED:
            loads[agent.node] = loads.get(agent.node, 0) + 1
    for shelter in graph.shelters():
        x, y = positions[shelter]
        load, capacity = loads.get(shelter, 0), graph.shelter_capacity(shelter)
        dx = -1 if x < centre[0] else 1
        dy = -1 if y < centre[1] else 1
        ax.annotate(
            f"{shelter}\n{load}/{capacity}",
            (x, y),
            xytext=(dx * 11, dy * 11),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="top" if dy < 0 else "bottom",
            fontsize=8,
            fontweight="bold" if load > capacity else "normal",
            color=COLOUR_OVER_CAPACITY if load > capacity else "black",
            zorder=3,
        )

    # Agents (arrived agents are not drawn: they are counted in the shelter labels).
    drawn = [a for a in snapshot.agents if a.status is not AgentStatus.ARRIVED]
    points = _spread_agents([agent_position(a, positions) for a in drawn], unit)
    colours = []
    for agent in drawn:
        if agent.status is AgentStatus.ON_EDGE:
            colours.append(COLOUR_MOVING)
        elif agent.status is AgentStatus.STRANDED:
            colours.append(COLOUR_STRANDED)
        else:  # AT_NODE: after phase 4 of a timestep this is an agent that did not move
            colours.append(COLOUR_WAITING)
    if points:
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=26, c=colours,
                   edgecolors="white", linewidths=0.5, zorder=4)

    counts = {status: 0 for status in AgentStatus}
    for agent in snapshot.agents:
        counts[agent.status] += 1
    ax.set_title(
        f"{graph.name}   t = {snapshot.time}\n"
        f"arrived {counts[AgentStatus.ARRIVED]}/{len(snapshot.agents)}   "
        f"on a road {counts[AgentStatus.ON_EDGE]}   "
        f"waiting {counts[AgentStatus.AT_NODE]}   "
        f"stranded {counts[AgentStatus.STRANDED]}   "
        f"blocked roads {len(snapshot.blocked)}",
        fontsize=10,
        loc="left",
    )
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    if show_legend:
        ax.legend(handles=_legend_handles(), loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  fontsize=8, frameon=False, borderaxespad=0.0)
    return ax


def _legend_handles() -> list[Line2D]:
    """Legend entries: agent status, road state, node type."""

    def dot(label: str, colour: str, marker: str = "o", size: float = 6.0) -> Line2D:
        return Line2D([], [], linestyle="", marker=marker, markersize=size,
                      markerfacecolor=colour, markeredgecolor="white", label=label)

    def line(label: str, colour: Colour | str, style: str = "-") -> Line2D:
        return Line2D([], [], color=colour, linewidth=3, linestyle=style, label=label)

    return [
        dot("agent moving (on a road)", COLOUR_MOVING),
        dot("agent waiting (road full / blocked)", COLOUR_WAITING),
        dot("agent stranded (no route)", COLOUR_STRANDED),
        line("road, no hazard", COLOUR_ROAD),
        line("hazard, low", hazard_colour(0.1)),
        line("hazard, high", hazard_colour(1.0)),
        line("blocked road", COLOUR_BLOCKED, "--"),
        dot("shelter (load/capacity)", COLOUR_SHELTER, "s", 8),
        dot("exit", COLOUR_EXIT, "^", 7),
        dot("intersection", COLOUR_INTERSECTION, "o", 4),
    ]


def animate(
    graph: RoadGraph,
    trace: Sequence[StepSnapshot],
    *,
    interval_ms: int = 200,
    frame_step: int = 1,
    fig: Figure | None = None,
    repeat: bool = False,
) -> FuncAnimation:
    """Build a ``FuncAnimation`` over the trace (one frame per snapshot, last one included).

    The animation is not shown or saved here. Keep a reference to the returned object while
    it is displayed (matplotlib stops animating an object that is garbage-collected).

    Args:
        graph: The road graph of the run.
        trace: ``sim.trace`` (at least one snapshot).
        interval_ms: Delay between frames in milliseconds (int >= 1).
        frame_step: Draw every ``frame_step``-th snapshot (int >= 1); the last snapshot is
            always drawn.
        fig: Figure to animate in; its first axes is used (created if the figure has none).
            ``None`` creates a headless figure with an Agg canvas.
        repeat: Loop the animation when shown interactively.

    Raises:
        InvalidValueError: If an argument has the wrong type or range, or the trace is empty.
    """
    _check_graph(graph)
    _check_trace(trace)
    if isinstance(interval_ms, bool) or not isinstance(interval_ms, int) or interval_ms < 1:
        raise InvalidValueError(f"interval_ms must be an int >= 1, got {interval_ms!r}")
    frames = _frame_indices(len(trace), frame_step)
    if fig is None:
        fig = _new_figure()
    else:
        fig.subplots_adjust(left=0.04, right=0.76, top=0.91, bottom=0.04)
    ax = fig.axes[0] if fig.axes else fig.add_subplot(111)
    snapshots = list(trace)

    def update(index: int) -> tuple[()]:
        draw_frame(graph, snapshots[index], ax)
        return ()

    return FuncAnimation(
        fig, update, frames=frames, interval=interval_ms, repeat=repeat, blit=False,
        cache_frame_data=False,
    )


def save_gif(
    path: str | Path,
    graph: RoadGraph,
    trace: Sequence[StepSnapshot],
    *,
    fps: int = 5,
    dpi: int = 70,
    frame_step: int = 1,
) -> Path:
    """Render the trace as an animated GIF (Pillow writer) and return the path.

    Args:
        path: Output file; must end in ``.gif``. Missing parent folders are created.
        graph: The road graph of the run.
        trace: ``sim.trace`` (at least one snapshot).
        fps: Frames per second (int >= 1).
        dpi: Resolution; the figure is 9.5 x 7.5 inches, so 70 gives 665 x 525 pixels.
        frame_step: Use every ``frame_step``-th snapshot (the last one is always used).

    Raises:
        InvalidValueError: If an argument is invalid, the trace is empty or the path does
            not end in ``.gif``.
    """
    target = Path(path)
    if target.suffix.lower() != ".gif":
        raise InvalidValueError(f"path must end in .gif, got {str(path)!r}")
    for name, value in (("fps", fps), ("dpi", dpi)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise InvalidValueError(f"{name} must be an int >= 1, got {value!r}")
    animation = animate(graph, trace, interval_ms=max(1, round(1000 / fps)),
                        frame_step=frame_step)
    target.parent.mkdir(parents=True, exist_ok=True)
    animation.save(str(target), writer=PillowWriter(fps=fps), dpi=dpi)
    return target


def save_frame_png(
    path: str | Path,
    graph: RoadGraph,
    trace: Sequence[StepSnapshot],
    frame_index: int = -1,
    *,
    dpi: int = 100,
) -> Path:
    """Draw one frame of the trace and save it as a PNG; returns the path.

    Args:
        path: Output file; must end in ``.png``. Missing parent folders are created.
        graph: The road graph of the run.
        trace: ``sim.trace`` (at least one snapshot).
        frame_index: Index into the trace; negative counts from the end (-1 = final frame).
        dpi: Resolution (int >= 1).

    Raises:
        InvalidValueError: If an argument is invalid, the trace is empty, ``frame_index`` is
            out of range or the path does not end in ``.png``.
    """
    target = Path(path)
    if target.suffix.lower() != ".png":
        raise InvalidValueError(f"path must end in .png, got {str(path)!r}")
    _check_graph(graph)
    _check_trace(trace)
    if isinstance(frame_index, bool) or not isinstance(frame_index, int) or not (
        -len(trace) <= frame_index < len(trace)
    ):
        raise InvalidValueError(
            f"frame_index must be an int in [{-len(trace)}, {len(trace) - 1}], got {frame_index!r}"
        )
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
        raise InvalidValueError(f"dpi must be an int >= 1, got {dpi!r}")
    ax = draw_frame(graph, trace[frame_index])
    target.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(str(target), dpi=dpi)
    return target
