"""The full experiments of Phase 3: four parameter sweeps over many seeds (Phase 3 addendum).

Methodology section 8 asks for runs that vary map size, agent count, hazard spread rate and
sensor noise, each over several random seeds, reported as mean and variance. This module adds
those sweeps ON TOP OF ``eval/harness.py``: the methods are the harness ``Method``s, every run
is the ``build_scenario`` call of ``harness.run_one`` (plus the swept setting), and the
statistics are ``harness.aggregate`` (``Stat``: mean and sample std over the seeds
``0 .. N-1``). So, as in the harness, every method of one sweep point faces the same fire and
the same start nodes for a given seed.

    sweep         varies                                   fixed
    agent_count   50, 100, 150, 200 agents                 city_grid_tight, fire
    spread        fire spread_prob 0.05 .. 0.20            city_grid_tight, 100 agents
    map_size      6x6, 8x8, 10x10, 14x14 generated grids   agents = nodes, capacity ~105 %
    noise         sensor noise 0.0 .. 0.4                  city_grid_tight, 100 agents

For every sweep it writes a JSON file (per point and method: mean, std and n of every
metric), a CSV file with the same numbers and one PNG line plot per plotted metric.

    python -m eval.experiments                 # all four sweeps, seeds 0..19
    python -m eval.experiments --quick         # a smoke run of a few seconds
    python -m eval.experiments --publish       # also copy the results to docs/results/

Full reference documentation: ``eval/experiments.txt``.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import io
import json
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from env.graph import InvalidValueError, MapFormatError, save_map
from env.hazard import HazardParams, HazardType
from env.map_generator import generate_grid_map
from eval.belief_metrics import score_blocked_beliefs
from eval.harness import Method, aggregate, method_by_label
from eval.metrics import RunResult
from eval.quick_compare import Stat, _stat
from search.world_view import BeliefWorldView
from sim.run import REPO_ROOT, int_at_least, resolve_map_path
from sim.scenario import build_scenario

# ------------------------------------------------------------------ what is swept

# The sweeps, in the order they are run.
SWEEPS: tuple[str, ...] = ("agent_count", "spread", "map_size", "noise")

# The methods of the first three sweeps, in plot and table order (labels of the harness).
METHOD_LABELS: tuple[str, ...] = ("static", "astar", "coordinated", "belief", "responder")

# The noise sweep: the belief-based methods are swept; the true-state methods do not depend
# on the sensors, so they are run once and shown as flat reference lines.
NOISE_METHOD_LABELS: tuple[str, ...] = ("belief", "responder")
NOISE_REFERENCE_LABELS: tuple[str, ...] = ("astar", "coordinated")

DEFAULT_MAP = "city_grid_tight"
DEFAULT_AGENTS = 100
DEFAULT_SEEDS = 20
DEFAULT_MAX_STEPS = 300
# Sensor noise of the belief-based methods in the sweeps that do not vary it (DD-040).
DEFAULT_SENSOR_NOISE = 0.1

AGENT_COUNTS: tuple[int, ...] = (50, 100, 150, 200)
SPREAD_PROBS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
GRID_SIZES: tuple[int, ...] = (6, 8, 10, 14)
NOISE_LEVELS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4)

# --quick: 3 seeds, two points per sweep, small agent counts, short runs.
QUICK_SEEDS = 3
QUICK_AGENTS = 20
QUICK_MAX_STEPS = 60
QUICK_AGENT_COUNTS: tuple[int, ...] = (10, 20)
QUICK_SPREAD_PROBS: tuple[float, ...] = (0.05, 0.20)
QUICK_GRID_SIZES: tuple[int, ...] = (4, 6)
QUICK_NOISE_LEVELS: tuple[float, ...] = (0.0, 0.3)

# The generated grids of the map-size sweep follow the recipe of maps/city_grid.json
# (env/map_generator.txt): same generator seed, 3 shelters, road capacity 10, and the same
# density of exits (4 per 100 nodes) and of capacity-2 bottleneck roads (10 per 180 roads).
GRID_MAP_SEED = 42
GRID_SHELTERS = 3
GRID_ROAD_CAPACITY = 10
GRID_LOW_CAPACITY = 2
# Total shelter capacity as a percentage of the agent count (rounded up per shelter).
GRID_CAPACITY_PERCENT = 105

DEFAULT_OUT = REPO_ROOT / "outputs" / "experiments"
QUICK_OUT = REPO_ROOT / "outputs" / "experiments_quick"
RESULTS_DIR = REPO_ROOT / "docs" / "results"

# ------------------------------------------------------------------ what is measured

# (key, long name, unit): the metrics of every sweep point. The first eight are columns of the
# harness (same meanings: DD-020 ``replans`` without the "no_plan" retries); the last three are
# the belief accuracy and exist for the belief-based methods only.
METRICS: tuple[tuple[str, str, str], ...] = (
    ("pct_evacuated", "Agents evacuated", "% of agents"),
    ("mean_evacuation_time", "Mean evacuation time", "timesteps"),
    ("worst_evacuation_time", "Worst evacuation time", "timesteps"),
    ("total_wait_steps", "Waiting", "agent-timesteps per run"),
    ("shelter_capacity_violations", "Shelter capacity violations", "agents beyond capacity"),
    ("total_nodes_expanded", "Search effort", "nodes expanded per run"),
    ("mean_exposure", "Hazard exposure", "cumulative hazard per agent"),
    ("replans", "Replans (without no_plan retries)", "replans per run"),
    ("belief_precision", "Belief precision", "0 to 1"),
    ("belief_recall", "Belief recall", "0 to 1"),
    ("belief_f1", "Belief accuracy (F1)", "0 to 1"),
)
BELIEF_METRICS: tuple[str, ...] = ("belief_precision", "belief_recall", "belief_f1")

# The metrics that get a PNG plot in every sweep, and the extra one of the noise sweep.
PLOT_METRICS: tuple[str, ...] = (
    "pct_evacuated",
    "mean_evacuation_time",
    "total_wait_steps",
    "shelter_capacity_violations",
)
NOISE_PLOT_METRICS: tuple[str, ...] = PLOT_METRICS + ("belief_f1",)
# Metrics whose values span orders of magnitude between the methods (a coordinated run waits
# about 2 agent-timesteps, a static one thousands): plotted on a symmetric-log axis that is
# linear below 1.
LOG_PLOT_METRICS: tuple[str, ...] = ("total_wait_steps",)

# The columns of the printed tables and of docs/results/README.md.
KEY_METRICS: tuple[tuple[str, str], ...] = (
    ("pct_evacuated", "%evac"),
    ("mean_evacuation_time", "mean_t"),
    ("worst_evacuation_time", "worst_t"),
    ("total_wait_steps", "wait_steps"),
    ("shelter_capacity_violations", "cap_viol"),
)

# ------------------------------------------------------------------ how it is drawn

# One fixed colour, marker, line style and legend name per method (the colour follows the
# method, never its position in a plot). Colours: five slots of a categorical palette checked
# for colour-vision-deficiency separation; the markers repeat the identity without colour.
# Lines are drawn in this order, and the two methods that often coincide with the one drawn
# before them (astar with static, responder with belief) are dashed, so both stay visible.
METHOD_STYLE: Mapping[str, tuple[str, str, str, str]] = MappingProxyType(
    {
        "static": ("#2a78d6", "s", "-", "static routes"),
        "astar": ("#eb6834", "o", "--", "independent A*"),
        "coordinated": ("#1baf7a", "D", "-", "coordinated"),
        "belief": ("#eda100", "^", "-", "belief A*"),
        "responder": ("#e87ba4", "v", "--", "belief A* + responders"),
    }
)
PLOT_SURFACE = "#fcfcfb"
PLOT_INK = "#0b0b0b"
PLOT_INK_SECONDARY = "#52514e"
PLOT_GRID = "#e4e3df"
BAND_ALPHA = 0.14


@dataclass(frozen=True)
class SweepPoint:
    """One value of a sweep: the scenario every method is run on.

    Attributes:
        x: The swept value (the horizontal position in the plots).
        tick: The label of that value (e.g. ``"10x10"``).
        map_path: The JSON map of the scenario.
        n_agents: Number of evacuees.
        hazard_params: Explicit hazard parameters, or ``None`` for the fire preset.
        sensor_noise: Sensor noise of the belief-based methods.
        max_steps: The run stops when the clock reaches this.
    """

    x: float
    tick: str
    map_path: Path
    n_agents: int
    hazard_params: HazardParams | None
    sensor_noise: float
    max_steps: int


@dataclass(frozen=True)
class SweepSpec:
    """One sweep: its points and its methods.

    Attributes:
        name: One of ``SWEEPS``.
        title: What is varied, for plot titles.
        x_label: Label of the horizontal axis, with its unit.
        context: The fixed settings, as one line for plot subtitles.
        points: The swept values, in ascending order.
        methods: Labels of the methods that are run at every point.
        reference_methods: Labels of the methods that do not depend on the swept value; they
            are run once (at the first point) and repeated at every point.
    """

    name: str
    title: str
    x_label: str
    context: str
    points: tuple[SweepPoint, ...]
    methods: tuple[str, ...]
    reference_methods: tuple[str, ...] = ()


@dataclass(frozen=True)
class PointResult:
    """The statistics of one method at one sweep point.

    Attributes:
        x, tick: The sweep value and its label.
        method: The method label.
        n_agents: Number of evacuees per run.
        map_name: Name of the map file, without ``.json``.
        n_seeds: Number of runs aggregated (seeds 0 .. n_seeds - 1).
        reference: True for a reference method (the same runs are repeated at every point).
        stats: Metric key -> ``Stat``. The belief metrics are present only for belief-based
            methods.
    """

    x: float
    tick: str
    method: str
    n_agents: int
    map_name: str
    n_seeds: int
    reference: bool
    stats: Mapping[str, Stat]


@dataclass(frozen=True)
class SweepResult:
    """All ``PointResult``s of one sweep, by point and then by method.

    Attributes:
        spec: The sweep that was run.
        n_seeds: Number of seeds per point and method.
        quick: True for a ``--quick`` run.
        points: The results, point by point, methods in ``spec`` order (reference methods
            last).
    """

    spec: SweepSpec
    n_seeds: int
    quick: bool
    points: tuple[PointResult, ...]

    def stat(self, x: float, method: str, metric: str) -> Stat | None:
        """The ``Stat`` of ``metric`` for ``method`` at ``x``; ``None`` if there is none."""
        for point in self.points:
            if point.x == x and point.method == method:
                return point.stats.get(metric)
        return None


# ------------------------------------------------------------------ building the sweeps


def grid_recipe(size: int) -> dict[str, int]:
    """The agent count and generator arguments of the ``size`` x ``size`` map (map-size sweep).

    The rule (DD-040): one agent per node; three shelters whose capacity is
    ``ceil(1.05 * agents / 3)`` each, so the total capacity is about 105 % of the agent count
    (never less); exits and capacity-2 bottleneck roads in the density of ``city_grid``.
    For ``size = 10`` this is exactly the layout and capacity of ``maps/city_grid_tight.json``.

    Raises:
        InvalidValueError: If ``size`` is not an int >= 3.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 3:
        raise InvalidValueError(f"grid size must be an int >= 3, got {size!r}")
    n_agents = size * size
    roads = 2 * size * (size - 1)
    return {
        "n_agents": n_agents,
        "shelters": GRID_SHELTERS,
        "shelter_capacity": -(-GRID_CAPACITY_PERCENT * n_agents // (100 * GRID_SHELTERS)),
        "exits": round(4 * n_agents / 100),
        "low_capacity_roads": round(10 * roads / 180),
    }


def write_grid_map(size: int, maps_dir: Path) -> Path:
    """Generate the ``size`` x ``size`` map of the map-size sweep and save it in ``maps_dir``.

    Returns:
        The path of the written file, ``maps_dir / "grid_{size}x{size}.json"``. The same
        ``size`` always gives the same file (seeded generation, ``GRID_MAP_SEED``).
    """
    recipe = grid_recipe(size)
    name = f"grid_{size}x{size}"
    graph = generate_grid_map(
        size,
        size,
        recipe["shelters"],
        GRID_MAP_SEED,
        exits=recipe["exits"],
        spacing=1.0,
        road_capacity=GRID_ROAD_CAPACITY,
        low_capacity_roads=recipe["low_capacity_roads"],
        low_capacity=GRID_LOW_CAPACITY,
        shelter_capacity=recipe["shelter_capacity"],
        name=name,
    )
    maps_dir.mkdir(parents=True, exist_ok=True)
    path = maps_dir / f"{name}.json"
    save_map(graph, path)
    return path


def build_sweep(name: str, out_dir: Path, quick: bool = False) -> SweepSpec:
    """The ``SweepSpec`` called ``name``.

    Args:
        name: One of ``SWEEPS``.
        out_dir: The output folder; the map-size sweep writes its maps to ``out_dir/maps``
            (the other sweeps write nothing here).
        quick: ``True`` gives the two-point, small-agent-count version.

    Raises:
        InvalidValueError: For an unknown sweep name.
    """
    tight = resolve_map_path(DEFAULT_MAP)
    agents = QUICK_AGENTS if quick else DEFAULT_AGENTS
    max_steps = QUICK_MAX_STEPS if quick else DEFAULT_MAX_STEPS
    fire = HazardParams.for_type(HazardType.FIRE)
    noise_text = f"sensor noise {DEFAULT_SENSOR_NOISE:g} for the belief methods"

    def point(x: float, tick: str, **changes: object) -> SweepPoint:
        base = SweepPoint(x, tick, tight, agents, None, DEFAULT_SENSOR_NOISE, max_steps)
        return dataclasses.replace(base, **changes)  # type: ignore[arg-type]

    if name == "agent_count":
        counts = QUICK_AGENT_COUNTS if quick else AGENT_COUNTS
        return SweepSpec(
            name,
            "agent count",
            "Number of evacuees (agents)",
            f"{DEFAULT_MAP} (105 shelter places), fire, {noise_text}",
            tuple(point(n, str(n), n_agents=n) for n in counts),
            METHOD_LABELS,
        )
    if name == "spread":
        probs = QUICK_SPREAD_PROBS if quick else SPREAD_PROBS
        return SweepSpec(
            name,
            "hazard spread rate",
            "Fire spread probability (per hazardous neighbouring road and timestep)",
            f"{DEFAULT_MAP}, {agents} agents, {noise_text}",
            tuple(
                point(p, f"{p:.2f}", hazard_params=dataclasses.replace(fire, spread_prob=p))
                for p in probs
            ),
            METHOD_LABELS,
        )
    if name == "map_size":
        sizes = QUICK_GRID_SIZES if quick else GRID_SIZES
        return SweepSpec(
            name,
            "map size",
            "Grid size (nodes = agents)",
            f"generated grids, one agent per node, shelter capacity ~105 %, fire, {noise_text}",
            tuple(
                point(
                    size,
                    f"{size}x{size}",
                    map_path=write_grid_map(size, out_dir / "maps"),
                    n_agents=grid_recipe(size)["n_agents"],
                )
                for size in sizes
            ),
            METHOD_LABELS,
        )
    if name == "noise":
        levels = QUICK_NOISE_LEVELS if quick else NOISE_LEVELS
        return SweepSpec(
            name,
            "sensor noise",
            "Sensor noise (probability that a road sensor reports the wrong state)",
            f"{DEFAULT_MAP}, {agents} agents, fire; true-state methods use no sensors (flat lines)",
            tuple(point(level, f"{level:.1f}", sensor_noise=level) for level in levels),
            NOISE_METHOD_LABELS,
            NOISE_REFERENCE_LABELS,
        )
    raise InvalidValueError(f"unknown sweep {name!r}; choose from {', '.join(SWEEPS)}")


# ------------------------------------------------------------------ running


def run_scenario(
    map_path: str | Path,
    n_agents: int,
    seed: int,
    method: Method,
    *,
    hazard_params: HazardParams | None = None,
    sensor_noise: float | None = None,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> tuple[RunResult, tuple[float, float, float] | None]:
    """Run one scenario of ``method`` and return its result and its belief accuracy.

    The scenario is the ``build_scenario`` call of ``eval.harness.run_one`` with two more
    settings: ``hazard_params`` and, for a belief-based method only, ``sensor_noise``. With
    both ``None`` the ``RunResult`` equals that of ``run_one`` (tested).

    BELIEF ACCURACY (belief-based methods): ``(precision, recall, F1)`` of "the view believes
    the road is blocked" against "the road is blocked", over all roads of the map, scored
    with ``eval.belief_metrics`` at the END OF THE EVACUATION: the last timestep in which an
    evacuee reached a shelter. For a run in which everybody arrives that is the final timestep
    of the run. The belief is the view after that timestep's update and the truth is the
    state the sensors measured in that timestep. The three scores are averaged over the
    evacuee agents (which today all share one view). ``None`` for a method without a belief
    view and for a run in which nobody arrived.

    Raises:
        InvalidValueError: For a bad ``method`` or anything ``build_scenario`` rejects.
    """
    if not isinstance(method, Method):
        raise InvalidValueError(f"method must be a Method, got {method!r}")
    sim = build_scenario(
        map_path,
        n_agents,
        seed,
        hazard_params=hazard_params,
        planner=method.planner,
        replan=method.replan,
        max_steps=max_steps,
        coordinated=method.coordinated,
        belief_view=method.belief_view,
        n_responders=method.n_responders,
        sensor_noise=sensor_noise if method.belief_view else None,
    )
    if not method.belief_view:
        return sim.run(), None
    graph = sim.env.graph
    edges = graph.edges()
    accuracy: tuple[float, float, float] | None = None
    while not sim.done:
        truly_blocked = sim.env.hazard_model.blocked_edges(graph)
        summary = sim.step()
        if summary.arrived:
            scores = []
            cache: dict[int, tuple[float, float, float]] = {}
            for agent in sim.evacuees:
                view = agent.view
                if not isinstance(view, BeliefWorldView):
                    continue
                if id(view) not in cache:
                    report = score_blocked_beliefs(edges, truly_blocked, view)
                    cache[id(view)] = (report.precision, report.recall, report.f1)
                scores.append(cache[id(view)])
            if scores:
                accuracy = (
                    sum(s[0] for s in scores) / len(scores),
                    sum(s[1] for s in scores) / len(scores),
                    sum(s[2] for s in scores) / len(scores),
                )
    return sim.result(), accuracy


def run_point(point: SweepPoint, method: Method, n_seeds: int, reference: bool) -> PointResult:
    """Run ``method`` on ``point`` over the seeds ``0 .. n_seeds - 1`` and aggregate."""
    results: list[RunResult] = []
    accuracies: list[tuple[float, float, float] | None] = []
    for seed in range(n_seeds):
        result, accuracy = run_scenario(
            point.map_path,
            point.n_agents,
            seed,
            method,
            hazard_params=point.hazard_params,
            sensor_noise=point.sensor_noise,
            max_steps=point.max_steps,
        )
        results.append(result)
        accuracies.append(accuracy)
    row = aggregate(method, results)
    stats: dict[str, Stat] = {
        key: getattr(row, key) for key, _, _ in METRICS if key not in BELIEF_METRICS
    }
    if method.belief_view:
        for index, key in enumerate(BELIEF_METRICS):
            stats[key] = _stat([None if a is None else a[index] for a in accuracies])
    return PointResult(
        x=point.x,
        tick=point.tick,
        method=method.label,
        n_agents=point.n_agents,
        map_name=point.map_path.stem,
        n_seeds=n_seeds,
        reference=reference,
        stats=MappingProxyType(stats),
    )


def point_weight(spec: SweepSpec, index: int, n_seeds: int) -> float:
    """Rough relative cost of point ``index`` of ``spec``: agents x runs (for the estimate)."""
    methods = len(spec.methods) + (len(spec.reference_methods) if index == 0 else 0)
    return float(spec.points[index].n_agents * methods * n_seeds)


def run_sweep(
    spec: SweepSpec,
    n_seeds: int = DEFAULT_SEEDS,
    *,
    quick: bool = False,
    on_point: Callable[[int, float], None] | None = None,
) -> SweepResult:
    """Run every method of ``spec`` at every point over the seeds ``0 .. n_seeds - 1``.

    Args:
        spec: The sweep (``build_sweep``).
        n_seeds: Number of seeds (int >= 1).
        quick: Recorded in the result (and in the JSON).
        on_point: Called after each point with ``(point index, seconds it took)``.

    Returns:
        The ``SweepResult``. Deterministic: the same arguments give equal results.

    Raises:
        InvalidValueError: For a bad ``n_seeds`` or anything ``build_scenario`` rejects.
        MapFormatError, FileNotFoundError: If a map cannot be loaded.
    """
    if isinstance(n_seeds, bool) or not isinstance(n_seeds, int) or n_seeds < 1:
        raise InvalidValueError(f"n_seeds must be an int >= 1, got {n_seeds!r}")
    references: list[PointResult] = []
    points: list[PointResult] = []
    for index, point in enumerate(spec.points):
        started = time.perf_counter()
        for label in spec.methods:
            points.append(run_point(point, method_by_label(label), n_seeds, reference=False))
        if index == 0:
            references = [
                run_point(point, method_by_label(label), n_seeds, reference=True)
                for label in spec.reference_methods
            ]
        points.extend(dataclasses.replace(ref, x=point.x, tick=point.tick) for ref in references)
        if on_point is not None:
            on_point(index, time.perf_counter() - started)
    return SweepResult(spec=spec, n_seeds=n_seeds, quick=quick, points=tuple(points))


# ------------------------------------------------------------------ JSON and CSV


def sweep_command(name: str, n_seeds: int, quick: bool) -> str:
    """The command that reproduces the files of sweep ``name`` (without ``--out``)."""
    command = f"python -m eval.experiments --sweeps {name} --seeds {n_seeds}"
    return command + (" --quick" if quick else "")


def sweep_to_dict(result: SweepResult) -> dict[str, object]:
    """``result`` as a JSON-friendly dictionary (see ``eval/experiments.txt`` for the keys)."""
    spec = result.spec
    return {
        "sweep": spec.name,
        "title": spec.title,
        "x_label": spec.x_label,
        "context": spec.context,
        "command": sweep_command(spec.name, result.n_seeds, result.quick),
        "quick": result.quick,
        "n_seeds": result.n_seeds,
        "seeds": f"0..{result.n_seeds - 1}",
        "x_values": [point.x for point in spec.points],
        "x_ticks": [point.tick for point in spec.points],
        "methods": list(spec.methods),
        "reference_methods": list(spec.reference_methods),
        "metrics": {key: {"name": name, "unit": unit} for key, name, unit in METRICS},
        "points": [
            {
                "x": point.x,
                "tick": point.tick,
                "method": point.method,
                "reference": point.reference,
                "map": point.map_name,
                "n_agents": point.n_agents,
                "n_seeds": point.n_seeds,
                "stats": {key: dataclasses.asdict(stat) for key, stat in point.stats.items()},
            }
            for point in result.points
        ],
    }


def sweep_to_json(result: SweepResult) -> str:
    """``result`` as a JSON document: per point and method the mean, std and n of every metric."""
    return json.dumps(sweep_to_dict(result), indent=2) + "\n"


def sweep_to_csv(result: SweepResult) -> str:
    """``result`` as CSV: one row per point and method, three columns per metric.

    Columns: ``sweep, x, tick, method, reference, map, n_agents, n_seeds`` and then
    ``<metric>_mean, <metric>_std, <metric>_n`` for every metric of ``METRICS``. A cell is
    empty where the metric is undefined (belief metrics of a true-state method, or a mean
    over no run).
    """
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    header = ["sweep", "x", "tick", "method", "reference", "map", "n_agents", "n_seeds"]
    for key, _, _ in METRICS:
        header += [f"{key}_mean", f"{key}_std", f"{key}_n"]
    writer.writerow(header)
    for point in result.points:
        row: list[object] = [
            result.spec.name, point.x, point.tick, point.method, int(point.reference),
            point.map_name, point.n_agents, point.n_seeds,
        ]
        for key, _, _ in METRICS:
            stat = point.stats.get(key)
            if stat is None:
                row += ["", "", ""]
            else:
                row += [
                    "" if stat.mean is None else repr(stat.mean),
                    "" if stat.std is None else repr(stat.std),
                    stat.n,
                ]
        writer.writerow(row)
    return buffer.getvalue()


# ------------------------------------------------------------------ plots


def _metric_text(metric: str) -> tuple[str, str]:
    """``(name, unit)`` of ``metric``."""
    for key, name, unit in METRICS:
        if key == metric:
            return name, unit
    raise InvalidValueError(f"unknown metric {metric!r}")


def plot_metric(result: SweepResult, metric: str, path: Path) -> None:
    """Write one PNG line plot of ``metric`` against the swept value.

    One line per method: the mean over the seeds, with a shaded band of +/- one sample
    standard deviation (clipped to the range the metric can take: >= 0, and <= 100 for a
    percentage, <= 1 for a belief score). Reference methods get a thinner line and
    "(true state)" in the legend. A method without values for ``metric`` is left out. The
    metrics of ``LOG_PLOT_METRICS`` get a symmetric-log vertical axis (linear from 0 to 1). The figure is drawn with the Agg canvas (no pyplot, no
    window, no global matplotlib state).
    """
    name, unit = _metric_text(metric)
    spec = result.spec
    xs = [point.x for point in spec.points]
    upper_limit = 100.0 if metric == "pct_evacuated" else 1.0 if metric in BELIEF_METRICS else None

    figure = Figure(figsize=(9.0, 5.6), dpi=150, facecolor=PLOT_SURFACE)
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.10, 0.25, 0.86, 0.57), facecolor=PLOT_SURFACE)
    log_axis = metric in LOG_PLOT_METRICS
    for label in sorted(spec.methods + spec.reference_methods, key=list(METHOD_STYLE).index):
        colour, marker, line_style, legend = METHOD_STYLE[label]
        stats = [result.stat(x, label, metric) for x in xs]
        if any(stat is None or stat.mean is None for stat in stats):
            continue
        means = [stat.mean for stat in stats]  # type: ignore[union-attr]
        stds = [stat.std or 0.0 for stat in stats]  # type: ignore[union-attr]
        low = [max(0.0, mean - std) for mean, std in zip(means, stds)]
        high = [mean + std for mean, std in zip(means, stds)]
        if upper_limit is not None:
            high = [min(upper_limit, value) for value in high]
        reference = label in spec.reference_methods
        axes.fill_between(xs, low, high, color=colour, alpha=BAND_ALPHA, linewidth=0)
        axes.plot(
            xs,
            means,
            color=colour,
            linewidth=1.5 if reference else 2.0,
            linestyle=line_style,
            marker=marker,
            markersize=8,
            markeredgecolor=PLOT_SURFACE,
            markeredgewidth=1.5,
            label=legend + (" (true state)" if reference else ""),
            zorder=3,
        )
    axes.set_xticks(xs)
    axes.set_xticklabels([point.tick for point in spec.points])
    axes.set_xlabel(spec.x_label, fontsize=12, color=PLOT_INK)
    axes.set_ylabel(
        f"{name} ({unit}{', log scale' if log_axis else ''})", fontsize=12, color=PLOT_INK
    )
    axes.tick_params(labelsize=11, colors=PLOT_INK_SECONDARY, length=0)
    axes.grid(True, axis="y", color=PLOT_GRID, linewidth=1.0)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(PLOT_GRID)
    bottom, top = axes.get_ylim()
    if log_axis:
        axes.set_yscale("symlog", linthresh=1.0)
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axes.set_ylim(0.0, top * 1.5)
    else:
        axes.set_ylim(
            min(0.0, bottom), top if upper_limit is None else max(top, upper_limit * 1.02)
        )
    figure.text(
        0.10, 0.95, f"{name} by {spec.title}", fontsize=15, color=PLOT_INK, ha="left", va="center"
    )
    figure.text(
        0.10,
        0.885,
        f"line = mean over seeds 0..{result.n_seeds - 1}, shaded band = +/- 1 sample std\n"
        f"{spec.context}",
        fontsize=9.5,
        color=PLOT_INK_SECONDARY,
        ha="left",
        va="center",
        linespacing=1.5,
    )
    figure.legend(
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=11,
        labelcolor=PLOT_INK,
        handlelength=2.6,
        columnspacing=2.0,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", facecolor=PLOT_SURFACE)


def plot_metrics_of(result: SweepResult) -> tuple[str, ...]:
    """The metrics that are plotted for ``result`` (``belief_f1`` only for the noise sweep)."""
    return NOISE_PLOT_METRICS if result.spec.name == "noise" else PLOT_METRICS


def write_sweep(result: SweepResult, out_dir: Path) -> list[Path]:
    """Write the JSON, the CSV and the PNG plots of ``result`` into ``out_dir``.

    Returns:
        The written files: ``<sweep>.json``, ``<sweep>.csv`` and ``<sweep>_<metric>.png``
        for every plotted metric, in that order.

    Raises:
        OSError: If a file cannot be written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    name = result.spec.name
    json_path = out_dir / f"{name}.json"
    json_path.write_text(sweep_to_json(result), encoding="utf-8", newline="\n")
    csv_path = out_dir / f"{name}.csv"
    csv_path.write_text(sweep_to_csv(result), encoding="utf-8", newline="\n")
    written = [json_path, csv_path]
    for metric in plot_metrics_of(result):
        png_path = out_dir / f"{name}_{metric}.png"
        plot_metric(result, metric, png_path)
        written.append(png_path)
    return written


# ------------------------------------------------------------------ tables and README


def _cell(key: str, stat: Mapping[str, object] | None) -> str:
    """``mean (std)`` of a stat dictionary; ``-`` when undefined.

    Digits as in the harness (one decimal, none from 1000 on); two decimals for the belief
    scores and for other means below 1.
    """
    if stat is None or stat.get("mean") is None or stat.get("std") is None:
        return "-"
    mean, std = float(stat["mean"]), float(stat["std"])  # type: ignore[arg-type]
    if key in BELIEF_METRICS or 0 < abs(mean) < 1:
        digits = 2
    else:
        digits = 0 if abs(mean) >= 1000 else 1
    return f"{mean:.{digits}f} ({std:.{digits}f})"


def table_rows(data: Mapping[str, object]) -> tuple[list[str], list[list[str]]]:
    """Header and rows of the headline table of one sweep dictionary (``sweep_to_dict``).

    One row per sweep value and method; the columns are ``KEY_METRICS`` and, where a
    belief-based method is present, ``belief_f1``.
    """
    points = data["points"]
    assert isinstance(points, list)
    with_belief = any("belief_f1" in point["stats"] for point in points)
    columns = list(KEY_METRICS) + ([("belief_f1", "belief_F1")] if with_belief else [])
    header = [str(data["sweep"]), "method"] + [short for _, short in columns]
    rows = [
        [str(point["tick"]), str(point["method"])]
        + [_cell(key, point["stats"].get(key)) for key, _ in columns]
        for point in points
    ]
    return header, rows


def format_table(data: Mapping[str, object]) -> str:
    """The headline table of one sweep as aligned text (for the terminal)."""
    header, rows = table_rows(data)
    widths = [max(len(line[i]) for line in [header] + rows) for i in range(len(header))]

    def render(cells: list[str]) -> str:
        return "  ".join(
            cell.ljust(width) if i < 2 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    return "\n".join([render(header), "  ".join("-" * w for w in widths)] + [render(r) for r in rows])


def format_markdown_table(data: Mapping[str, object]) -> str:
    """The headline table of one sweep as a Markdown table."""
    header, rows = table_rows(data)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def results_readme(results_dir: Path) -> str:
    """The text of ``README.md`` for a folder of published results.

    Built from the ``<sweep>.json`` files found in ``results_dir`` (in ``SWEEPS`` order), so
    it always describes the files that are actually there: every file, the command that
    produced it and the headline numbers of every sweep.
    """
    lines = [
        "# Experiment results (Phase 3)",
        "",
        "Generated by `python -m eval.experiments --publish`; do not edit by hand. The method",
        "and metric definitions, the sweep rules and the limitations are in",
        "[eval/experiments.txt](../../eval/experiments.txt) and in HANDOFF.md (Phase 3",
        "addendum). Every number is a mean over the seeds with the sample standard deviation",
        "in brackets; every method of a sweep point faces the same fire and the same start",
        "nodes for a given seed.",
        "",
        "Run from the repository root with the project virtual environment (`python` below is",
        "`venv/Scripts/python.exe` on Windows, `venv/bin/python` on macOS / Linux). `--publish`",
        "added to a command copies its files into this folder and rewrites this README.",
        "",
        "## Files",
        "",
        "| File | Contents | Command |",
        "|---|---|---|",
    ]
    sections: list[str] = []
    for name in SWEEPS:
        json_path = results_dir / f"{name}.json"
        if not json_path.is_file():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        command = f"`{data['command']}`"
        what = f"{data['title']} sweep, seeds {data['seeds']}"
        lines.append(f"| `{name}.json` | {what}: mean, std and n of every metric | {command} |")
        if (results_dir / f"{name}.csv").is_file():
            lines.append(f"| `{name}.csv` | the same numbers, one row per point and method | {command} |")
        for metric in NOISE_PLOT_METRICS:
            if (results_dir / f"{name}_{metric}.png").is_file():
                metric_name, unit = _metric_text(metric)
                lines.append(
                    f"| `{name}_{metric}.png` | plot: {metric_name} ({unit}) by "
                    f"{data['title']} | {command} |"
                )
        sections += [
            f"### {data['title'].capitalize()} (`{name}`)",
            "",
            f"{data['context']}. Seeds {data['seeds']}.",
            "",
            format_markdown_table(data),
            "",
        ]
    lines += [
        "",
        "## Headline numbers",
        "",
        "Columns: `%evac` = agents evacuated (%), `mean_t` / `worst_t` = mean / worst evacuation",
        "time of the agents that arrived (timesteps), `wait_steps` = agent-timesteps spent",
        "waiting, `cap_viol` = agents beyond shelter capacity, `belief_F1` = accuracy of the",
        "blocked-road belief at the end of the evacuation (belief-based methods only).",
        "",
    ]
    return "\n".join(lines + sections)


def publish(written: Sequence[Path], results_dir: Path) -> list[Path]:
    """Copy result files into ``results_dir`` and rewrite its ``README.md``.

    Returns:
        The files now in ``results_dir`` that were copied, followed by the README.

    Raises:
        OSError: If a file cannot be copied or written.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    copied = [Path(shutil.copyfile(path, results_dir / path.name)) for path in written]
    readme = results_dir / "README.md"
    readme.write_text(results_readme(results_dir), encoding="utf-8", newline="\n")
    return copied + [readme]


# ------------------------------------------------------------------ command line


def _duration(seconds: float) -> str:
    """``seconds`` as ``"12 s"`` or ``"3 min 20 s"``."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    return f"{int(seconds // 60)} min {int(seconds % 60)} s"


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of ``python -m eval.experiments``."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.experiments",
        description="Phase 3 experiments: sweeps over agent count, hazard spread rate, map "
        "size and sensor noise, each over seeds 0..N-1.",
    )
    parser.add_argument("--sweeps", default=",".join(SWEEPS), metavar="A,B,...",
                        help="comma-separated sweeps (default: all of " + ", ".join(SWEEPS) + ")")
    parser.add_argument("--seeds", type=int_at_least(1), default=None, metavar="N",
                        help=f"number of seeds, 0..N-1 (default {DEFAULT_SEEDS}; "
                        f"{QUICK_SEEDS} with --quick)")
    parser.add_argument("--quick", action="store_true",
                        help=f"smoke run: {QUICK_SEEDS} seeds, two points per sweep, "
                        f"{QUICK_AGENTS} agents, at most {QUICK_MAX_STEPS} timesteps")
    parser.add_argument("--out", type=Path, default=None, metavar="PATH",
                        help="output folder (default outputs/experiments, or "
                        "outputs/experiments_quick with --quick)")
    parser.add_argument("--publish", type=Path, nargs="?", const=RESULTS_DIR, default=None,
                        metavar="DIR",
                        help="also copy the JSON, CSV and PNG files to DIR (default "
                        "docs/results) and rewrite its README.md; not allowed with --quick")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code (0 success, 2 bad arguments, 1 write error).

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv[1:]``.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_request:  # argparse already printed the message to stderr
        return exit_request.code if isinstance(exit_request.code, int) else 2
    names = [part.strip() for part in args.sweeps.split(",") if part.strip()]
    unknown = [name for name in names if name not in SWEEPS]
    if not names or unknown or len(set(names)) != len(names):
        problem = f"unknown sweep(s) {', '.join(unknown)}" if unknown else "no or repeated sweeps"
        print(f"error: {problem}; choose from {', '.join(SWEEPS)}", file=sys.stderr)
        return 2
    if args.quick and args.publish is not None:
        print("error: --quick results are a smoke test and cannot be published", file=sys.stderr)
        return 2
    n_seeds = args.seeds if args.seeds is not None else (QUICK_SEEDS if args.quick else DEFAULT_SEEDS)
    out_dir = args.out if args.out is not None else (QUICK_OUT if args.quick else DEFAULT_OUT)

    started = time.perf_counter()
    written: list[Path] = []
    tables: list[str] = []
    try:
        specs = [build_sweep(name, out_dir, args.quick) for name in names]
        total_weight = sum(
            point_weight(spec, i, n_seeds) for spec in specs for i in range(len(spec.points))
        )
        print(
            f"{len(specs)} sweep(s), seeds 0..{n_seeds - 1}"
            + (" (quick)" if args.quick else "")
            + f", output in {out_dir}"
        )
        announced = False
        for spec in specs:
            runs = len(spec.methods) * n_seeds

            def report(index: int, seconds: float, spec: SweepSpec = spec, runs: int = runs) -> None:
                nonlocal announced
                point = spec.points[index]
                print(
                    f"  [{spec.name} {index + 1}/{len(spec.points)}] {spec.title} = {point.tick}: "
                    f"{runs + (len(spec.reference_methods) * n_seeds if index == 0 else 0)} runs "
                    f"in {_duration(seconds)}",
                    flush=True,
                )
                if not announced:
                    announced = True
                    expected = seconds * total_weight / point_weight(spec, index, n_seeds)
                    print(
                        f"  expected total duration: about {_duration(expected)} (rough: scaled "
                        f"by agents x runs from this first point)",
                        flush=True,
                    )

            result = run_sweep(spec, n_seeds, quick=args.quick, on_point=report)
            written += write_sweep(result, out_dir)
            tables.append(f"{spec.title} sweep ({spec.context})\n" + format_table(sweep_to_dict(result)))
    except (InvalidValueError, MapFormatError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print()
    print("\n\n".join(tables))
    print()
    print("cells are mean (sample std) over the seeds; '-' = undefined")
    for path in written:
        print(f"wrote {path}")
    if args.publish is not None:
        try:
            for path in publish(written, args.publish):
                print(f"published {path}")
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    print(f"total runtime: {_duration(time.perf_counter() - started)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
