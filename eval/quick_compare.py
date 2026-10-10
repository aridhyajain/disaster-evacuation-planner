"""Quick multi-seed comparison of the Phase 1 planners (Phase 1, step 5).

For one map and one number of agents it runs every method over the seeds 0 .. N-1 and
reports the mean and standard deviation of the main metrics:

    bfs, ucs, astar   the three planners, with replanning (independent agents)
    static            astar with replan=False (the static-route baseline)

All methods face the SAME fire and the SAME start nodes for a given seed
(``sim.scenario``: one seed, two independent streams), so the table compares like with like.

This is the SEED of Phase 2's evaluation harness: the same loop (scenario per method and seed,
``RunResult`` per run, aggregate) will gain the coordinated planner, more metrics, parameter
sweeps and plots there.

    python -m eval.quick_compare --map city_grid_tight --agents 100 --seeds 20

Full reference documentation: ``eval/quick_compare.txt``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from env.graph import InvalidValueError, MapFormatError
from env.hazard import HazardType
from eval.metrics import RunResult
from sim.run import int_at_least, map_argument, resolve_map_path
from sim.scenario import build_scenario

# (label, planner name, replan flag): the methods of the table, in this order.
METHODS: tuple[tuple[str, str, bool], ...] = (
    ("bfs", "bfs", True),
    ("ucs", "ucs", True),
    ("astar", "astar", True),
    ("static", "astar", False),
)

# (column key, short header, long name): the columns of the table, in this order. The keys
# are the field names of ``ComparisonRow``.
COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("pct_evacuated", "%evac", "pct_evacuated"),
    ("mean_evacuation_time", "mean_t", "mean_evacuation_time"),
    ("worst_evacuation_time", "worst_t", "worst_evacuation_time"),
    ("total_wait_steps", "wait_steps", "total_wait_steps"),
    ("max_waiting_agents", "max_wait", "max_waiting_agents"),
    ("shelter_capacity_violations", "cap_viol", "shelter_capacity_violations"),
    ("replans", "replans", "total_replan_events excluding 'no_plan' retries"),
    ("no_plan_retries", "no_plan", "'no_plan' retries of stranded agents"),
    ("n_stranded", "stranded", "n_stranded"),
    ("total_nodes_expanded", "nodes_exp", "total_nodes_expanded"),
)


@dataclass(frozen=True)
class Stat:
    """Mean and sample standard deviation of one metric over the seeds of one method.

    Attributes:
        mean: Mean over the runs where the metric is defined; ``None`` if it is defined in
            none (e.g. the mean evacuation time when nobody arrived).
        std: Sample standard deviation (``ddof=1``); 0.0 with a single value; ``None`` iff
            ``mean`` is ``None``.
        n: Number of runs in which the metric was defined (<= number of seeds).
    """

    mean: float | None
    std: float | None
    n: int


@dataclass(frozen=True)
class ComparisonRow:
    """One method of the comparison: the statistics of every column over the seeds.

    Attributes:
        method: Label from ``METHODS`` ("bfs", "ucs", "astar", "static").
        planner: Planner name passed to ``build_scenario``.
        replan: Replanning flag passed to ``build_scenario``.
        n_seeds: Number of runs aggregated (seeds 0 .. n_seeds - 1).
        pct_evacuated, mean_evacuation_time, worst_evacuation_time, total_wait_steps,
        max_waiting_agents, shelter_capacity_violations, n_stranded, total_nodes_expanded:
            The ``RunResult`` fields of the same name (eval/metrics.txt).
        replans: ``total_replan_events`` WITHOUT the "no_plan" retries of stranded agents:
            re-routings that were caused by the world (``road_blocked``, ``off_plan``).
        no_plan_retries: The "no_plan" retries alone (``replans_by_reason["no_plan"]``).
    """

    method: str
    planner: str
    replan: bool
    n_seeds: int
    pct_evacuated: Stat
    mean_evacuation_time: Stat
    worst_evacuation_time: Stat
    total_wait_steps: Stat
    max_waiting_agents: Stat
    shelter_capacity_violations: Stat
    replans: Stat
    no_plan_retries: Stat
    n_stranded: Stat
    total_nodes_expanded: Stat


def _stat(values: Sequence[float | int | None]) -> Stat:
    """Mean and sample std of the values that are not ``None``."""
    defined = [float(v) for v in values if v is not None]
    if not defined:
        return Stat(None, None, 0)
    std = float(np.std(defined, ddof=1)) if len(defined) > 1 else 0.0
    return Stat(float(np.mean(defined)), std, len(defined))


def split_replans(result: RunResult) -> tuple[int, int]:
    """Return ``(replans, no_plan_retries)`` of a run.

    ``no_plan_retries`` is the number of "no_plan" replans (the periodic retries of a stranded
    agent); ``replans`` is every other replan event (``total_replan_events`` minus those).
    """
    no_plan = result.replans_by_reason.get("no_plan", 0)
    return result.total_replan_events - no_plan, no_plan


def run_one(
    map_path: str | Path,
    n_agents: int,
    seed: int,
    planner: str,
    replan: bool,
    *,
    hazard_type: HazardType = HazardType.FIRE,
    n_ignitions: int = 1,
    max_steps: int = 300,
    cutoff: int | None = None,
) -> RunResult:
    """Run one scenario headless and return its ``RunResult`` (a thin ``build_scenario`` call)."""
    return build_scenario(
        map_path,
        n_agents,
        seed,
        hazard_type=hazard_type,
        n_ignitions=n_ignitions,
        planner=planner,
        replan=replan,
        max_steps=max_steps,
        cutoff=cutoff,
    ).run()


def compare(
    map_path: str | Path,
    n_agents: int,
    n_seeds: int = 20,
    *,
    hazard_type: HazardType = HazardType.FIRE,
    n_ignitions: int = 1,
    max_steps: int = 300,
    cutoff: int | None = None,
) -> list[ComparisonRow]:
    """Run every method of ``METHODS`` over the seeds ``0 .. n_seeds - 1`` and aggregate.

    Args:
        map_path: Path of a JSON map (use ``sim.run.resolve_map_path`` for a bare name).
        n_agents: Number of evacuees per run (int >= 0).
        n_seeds: Number of seeds (int >= 1); the seeds are 0 .. n_seeds - 1.
        hazard_type, n_ignitions, max_steps, cutoff: Passed to ``build_scenario``.

    Returns:
        One ``ComparisonRow`` per method, in the order of ``METHODS``. Deterministic: the same
        arguments give equal rows.

    Raises:
        InvalidValueError: If ``n_seeds`` is not an int >= 1, or ``build_scenario`` rejects an
            argument.
        MapFormatError, FileNotFoundError: If the map cannot be loaded.
    """
    if isinstance(n_seeds, bool) or not isinstance(n_seeds, int) or n_seeds < 1:
        raise InvalidValueError(f"n_seeds must be an int >= 1, got {n_seeds!r}")
    # The PATH goes to build_scenario for every run (a loaded RoadGraph would be copied, and
    # RoadGraph.copy() does not keep the neighbour order, which changes tie-breaking between
    # equal-cost routes): the numbers are exactly those of build_scenario("maps/<name>.json").
    rows: list[ComparisonRow] = []
    for label, planner, replan in METHODS:
        results = [
            run_one(map_path, n_agents, seed, planner, replan, hazard_type=hazard_type,
                    n_ignitions=n_ignitions, max_steps=max_steps, cutoff=cutoff)
            for seed in range(n_seeds)
        ]
        split = [split_replans(r) for r in results]
        rows.append(
            ComparisonRow(
                method=label,
                planner=planner,
                replan=replan,
                n_seeds=n_seeds,
                pct_evacuated=_stat([r.pct_evacuated for r in results]),
                mean_evacuation_time=_stat([r.mean_evacuation_time for r in results]),
                worst_evacuation_time=_stat([r.worst_evacuation_time for r in results]),
                total_wait_steps=_stat([r.total_wait_steps for r in results]),
                max_waiting_agents=_stat([r.max_waiting_agents for r in results]),
                shelter_capacity_violations=_stat(
                    [r.shelter_capacity_violations for r in results]
                ),
                replans=_stat([s[0] for s in split]),
                no_plan_retries=_stat([s[1] for s in split]),
                n_stranded=_stat([r.n_stranded for r in results]),
                total_nodes_expanded=_stat([r.total_nodes_expanded for r in results]),
            )
        )
    return rows


def _cell(stat: Stat) -> str:
    if stat.mean is None or stat.std is None:
        return "-"
    digits = 0 if abs(stat.mean) >= 1000 else 1
    return f"{stat.mean:.{digits}f} ({stat.std:.{digits}f})"


def format_table(rows: Sequence[ComparisonRow]) -> str:
    """Render rows as a text table of ``mean (std)`` cells, with a legend of the columns."""
    headers = ["method"] + [short for _, short, _ in COLUMNS]
    body = [
        [row.method] + [_cell(getattr(row, key)) for key, _, _ in COLUMNS] for row in rows
    ]
    widths = [max(len(line[i]) for line in [headers] + body) for i in range(len(headers))]

    def render(cells: list[str]) -> str:
        return "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(cells, widths))
        )

    lines = [render(headers), "  ".join("-" * w for w in widths)] + [render(r) for r in body]
    lines.append("")
    lines.append("cells are mean (sample std) over the seeds; '-' = undefined (nobody arrived)")
    for _, short, long_name in COLUMNS:
        lines.append(f"  {short:<10} {long_name}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of ``python -m eval.quick_compare``."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.quick_compare",
        description="Compare bfs, ucs, astar and static routes over seeds 0..N-1.",
    )
    parser.add_argument("--map", type=map_argument, default="campus", metavar="NAME|PATH",
                        help="a map in maps/ without .json, or a path (default: campus)")
    parser.add_argument("--agents", type=int_at_least(0), default=50,
                        help="number of evacuees per run (default 50)")
    parser.add_argument("--seeds", type=int_at_least(1), default=20,
                        help="number of seeds, 0..N-1 (default 20)")
    parser.add_argument("--hazard", choices=[t.value for t in HazardType], default="fire",
                        help="hazard preset (default fire)")
    parser.add_argument("--ignitions", type=int_at_least(0), default=1,
                        help="number of roads ignited at the start (default 1)")
    parser.add_argument("--max-steps", type=int_at_least(1), default=300,
                        help="the run stops when the clock reaches this (default 300)")
    parser.add_argument("--cutoff", type=int_at_least(0), default=None,
                        help="timesteps for the 'evacuated before cutoff' metric")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code (0 success, 2 bad arguments).

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv[1:]``.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_request:  # argparse already printed the message to stderr
        return exit_request.code if isinstance(exit_request.code, int) else 2
    try:
        rows = compare(
            resolve_map_path(args.map), args.agents, args.seeds,
            hazard_type=HazardType(args.hazard), n_ignitions=args.ignitions,
            max_steps=args.max_steps, cutoff=args.cutoff,
        )
    except (InvalidValueError, MapFormatError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        f"map {Path(args.map).stem}, {args.agents} agents, seeds 0..{args.seeds - 1}, "
        f"{args.hazard}, {args.ignitions} ignition(s), max {args.max_steps} steps"
    )
    print()
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
