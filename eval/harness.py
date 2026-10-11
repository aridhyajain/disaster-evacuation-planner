"""The evaluation harness: every method on identical scenarios over many seeds (Phase 2).

This EXTENDS ``eval/quick_compare.py`` (DD-019) instead of starting over: the same loop (one
scenario per method and seed, built with ``build_scenario`` from the map path, seeds
``0 .. N-1``), the same statistics (``Stat``: mean and sample std) and the same ten columns
with the same meanings (DD-020: ``replans`` without the ``no_plan`` retries; DD-021: no
ranking by ``peak_congestion``). It adds:

* the coordinated method (``coordinated``: space-time A*, reservation table, shelter admission,
  priority ordering) next to the four baselines ``bfs``, ``ucs``, ``astar`` (independent A*)
  and ``static``;
* two columns: ``exposure`` (mean cumulative hazard exposure per agent) and ``mean_cong``
  (mean congestion of the roads in use);
* a choice of methods, a share of vulnerable agents, the raw per-seed results, and a JSON
  dump of the rows.

``quick_compare`` itself is unchanged and still prints the Phase 1 table.

    python -m eval.harness --map city_grid_tight --agents 100 --seeds 20

Full reference documentation: ``eval/harness.txt``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from env.graph import InvalidValueError, MapFormatError
from env.hazard import HazardType
from eval.metrics import RunResult
from eval.quick_compare import COLUMNS as QUICK_COLUMNS
from eval.quick_compare import METHODS as QUICK_METHODS
from eval.quick_compare import ComparisonRow, Stat, _stat, split_replans
from sim.run import int_at_least, map_argument, resolve_map_path, unit_float
from sim.scenario import build_scenario


@dataclass(frozen=True)
class Method:
    """One method of the harness: how ``build_scenario`` is called for it.

    Attributes:
        label: Name in the table.
        planner: Planner name passed to ``build_scenario``.
        replan: Replanning flag passed to ``build_scenario``.
        coordinated: ``coordinated`` flag passed to ``build_scenario``.
        belief_view: ``belief_view`` flag passed to ``build_scenario`` (Phase 3).
        n_responders: Number of responder agents (Phase 3).
    """

    label: str
    planner: str
    replan: bool
    coordinated: bool = False
    belief_view: bool = False
    n_responders: int = 0


# The methods of the harness, in table order: the four of quick_compare, then coordinated.
METHODS: tuple[Method, ...] = tuple(
    Method(label, planner, replan) for label, planner, replan in QUICK_METHODS
) + (Method("coordinated", "astar", True, coordinated=True),)

# Complete registry of methods (including Phase 3 additions).
REGISTRY: tuple[Method, ...] = METHODS + (
    Method("belief", "astar", True, belief_view=True),
    Method("responder", "astar", True, belief_view=True, n_responders=2),
)

# The columns: the ten of quick_compare (same keys, headers and meanings), then two more.
COLUMNS: tuple[tuple[str, str, str], ...] = QUICK_COLUMNS + (
    ("mean_exposure", "exposure", "mean_exposure (cumulative hazard per agent)"),
    ("mean_congestion", "mean_cong", "mean_congestion (roads in use)"),
)

# Columns whose values are small fractions are printed with two decimals (all others as in
# quick_compare: one decimal, none from 1000 on).
TWO_DECIMALS: Mapping[str, int] = MappingProxyType({"mean_exposure": 2, "mean_congestion": 2})


@dataclass(frozen=True)
class HarnessRow(ComparisonRow):
    """A ``ComparisonRow`` extended with the Phase 2 and Phase 3 fields.

    Attributes (in addition to those of ``ComparisonRow``):
        coordinated: The ``coordinated`` flag of the method.
        mean_exposure: ``Stat`` of ``RunResult.mean_exposure``.
        mean_congestion: ``Stat`` of ``RunResult.mean_congestion``.
        belief_view: The ``belief_view`` flag of the method.
        n_responders: Number of responder agents.
    """

    coordinated: bool
    mean_exposure: Stat
    mean_congestion: Stat
    belief_view: bool = False
    n_responders: int = 0


def method_by_label(label: str) -> Method:
    """The method called ``label``.

    Raises:
        InvalidValueError: If there is no such method.
    """
    for method in REGISTRY:
        if method.label == label:
            return method
    raise InvalidValueError(
        f"unknown method {label!r}; choose from {', '.join(m.label for m in REGISTRY)}"
    )


def run_one(
    map_path: str | Path,
    n_agents: int,
    seed: int,
    method: Method,
    *,
    hazard_type: HazardType = HazardType.FIRE,
    n_ignitions: int = 1,
    max_steps: int = 300,
    cutoff: int | None = None,
    vulnerable_share: float = 0.0,
) -> RunResult:
    """Run one scenario of ``method`` headless and return its ``RunResult``."""
    if not isinstance(method, Method):
        raise InvalidValueError(f"method must be a Method, got {method!r}")
    return build_scenario(
        map_path,
        n_agents,
        seed,
        hazard_type=hazard_type,
        n_ignitions=n_ignitions,
        planner=method.planner,
        replan=method.replan,
        max_steps=max_steps,
        cutoff=cutoff,
        coordinated=method.coordinated,
        vulnerable_share=vulnerable_share,
        belief_view=method.belief_view,
        n_responders=method.n_responders,
    ).run()


def run_all(
    map_path: str | Path,
    n_agents: int,
    n_seeds: int = 20,
    *,
    methods: Sequence[str] | None = None,
    hazard_type: HazardType = HazardType.FIRE,
    n_ignitions: int = 1,
    max_steps: int = 300,
    cutoff: int | None = None,
    vulnerable_share: float = 0.0,
) -> dict[str, list[RunResult]]:
    """Run every chosen method over the seeds ``0 .. n_seeds - 1``.

    Args:
        map_path: Path of a JSON map (use ``sim.run.resolve_map_path`` for a bare name).
        n_agents: Number of evacuees per run.
        n_seeds: Number of seeds (int >= 1).
        methods: Labels of the methods to run, in the order wanted; ``None`` = all of
            ``METHODS``.
        hazard_type, n_ignitions, max_steps, cutoff, vulnerable_share: Passed to
            ``build_scenario`` for every run, so every method faces the same scenarios.

    Returns:
        Method label -> the ``RunResult`` of seeds 0 .. n_seeds - 1, in seed order.

    Raises:
        InvalidValueError: For a bad ``n_seeds``, an unknown or repeated method, or anything
            ``build_scenario`` rejects.
        MapFormatError, FileNotFoundError: If the map cannot be loaded.
    """
    if isinstance(n_seeds, bool) or not isinstance(n_seeds, int) or n_seeds < 1:
        raise InvalidValueError(f"n_seeds must be an int >= 1, got {n_seeds!r}")
    labels = [m.label for m in METHODS] if methods is None else list(methods)
    if not labels:
        raise InvalidValueError("methods is empty")
    if len(set(labels)) != len(labels):
        raise InvalidValueError(f"methods must not repeat, got {labels!r}")
    chosen = [method_by_label(label) for label in labels]
    return {
        method.label: [
            run_one(map_path, n_agents, seed, method, hazard_type=hazard_type,
                    n_ignitions=n_ignitions, max_steps=max_steps, cutoff=cutoff,
                    vulnerable_share=vulnerable_share)
            for seed in range(n_seeds)
        ]
        for method in chosen
    }


def aggregate(method: Method, results: Sequence[RunResult]) -> HarnessRow:
    """The ``HarnessRow`` of ``method`` over ``results`` (one per seed)."""
    split = [split_replans(r) for r in results]
    return HarnessRow(
        method=method.label,
        planner=method.planner,
        replan=method.replan,
        n_seeds=len(results),
        pct_evacuated=_stat([r.pct_evacuated for r in results]),
        mean_evacuation_time=_stat([r.mean_evacuation_time for r in results]),
        worst_evacuation_time=_stat([r.worst_evacuation_time for r in results]),
        total_wait_steps=_stat([r.total_wait_steps for r in results]),
        max_waiting_agents=_stat([r.max_waiting_agents for r in results]),
        shelter_capacity_violations=_stat([r.shelter_capacity_violations for r in results]),
        replans=_stat([s[0] for s in split]),
        no_plan_retries=_stat([s[1] for s in split]),
        n_stranded=_stat([r.n_stranded for r in results]),
        total_nodes_expanded=_stat([r.total_nodes_expanded for r in results]),
        coordinated=method.coordinated,
        mean_exposure=_stat([r.mean_exposure for r in results]),
        mean_congestion=_stat([r.mean_congestion for r in results]),
        belief_view=getattr(method, "belief_view", False),
        n_responders=getattr(method, "n_responders", 0),
    )


def compare(
    map_path: str | Path,
    n_agents: int,
    n_seeds: int = 20,
    *,
    methods: Sequence[str] | None = None,
    hazard_type: HazardType = HazardType.FIRE,
    n_ignitions: int = 1,
    max_steps: int = 300,
    cutoff: int | None = None,
    vulnerable_share: float = 0.0,
) -> list[HarnessRow]:
    """Run the chosen methods (default: all) over seeds ``0 .. n_seeds - 1`` and aggregate.

    Arguments and errors are those of ``run_all``. Deterministic: the same arguments give
    equal rows. For the four baselines the ten shared columns equal those of
    ``eval.quick_compare.compare`` with the same arguments.

    Returns:
        One ``HarnessRow`` per method, in the order of ``methods``.
    """
    runs = run_all(
        map_path, n_agents, n_seeds, methods=methods, hazard_type=hazard_type,
        n_ignitions=n_ignitions, max_steps=max_steps, cutoff=cutoff,
        vulnerable_share=vulnerable_share,
    )
    return [aggregate(method_by_label(label), results) for label, results in runs.items()]


def _cell(key: str, stat: Stat) -> str:
    """One ``mean (std)`` cell; ``-`` when undefined. Digits as in quick_compare, except for
    the columns of ``TWO_DECIMALS``."""
    if stat.mean is None or stat.std is None:
        return "-"
    digits = TWO_DECIMALS.get(key, 0 if abs(stat.mean) >= 1000 else 1)
    return f"{stat.mean:.{digits}f} ({stat.std:.{digits}f})"


def format_table(rows: Sequence[HarnessRow]) -> str:
    """Render rows as a text table of ``mean (std)`` cells, with a legend of the columns."""
    headers = ["method"] + [short for _, short, _ in COLUMNS]
    body = [
        [row.method] + [_cell(key, getattr(row, key)) for key, _, _ in COLUMNS] for row in rows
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


def rows_to_json(rows: Sequence[HarnessRow]) -> str:
    """The rows as a JSON document (a list of objects; every ``Stat`` as mean / std / n)."""
    return json.dumps([dataclasses.asdict(row) for row in rows], indent=2) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of ``python -m eval.harness``."""
    parser = argparse.ArgumentParser(
        prog="python -m eval.harness",
        description="Compare the baselines and the coordinated planner over seeds 0..N-1.",
    )
    parser.add_argument("--map", type=map_argument, default="campus", metavar="NAME|PATH",
                        help="a map in maps/ without .json, or a path (default: campus)")
    parser.add_argument("--agents", type=int_at_least(0), default=50,
                        help="number of evacuees per run (default 50)")
    parser.add_argument("--seeds", type=int_at_least(1), default=20,
                        help="number of seeds, 0..N-1 (default 20)")
    parser.add_argument("--methods", default=None, metavar="A,B,...",
                        help="comma-separated methods (default: all of "
                        + ", ".join(m.label for m in METHODS) + ")")
    parser.add_argument("--hazard", choices=[t.value for t in HazardType], default="fire",
                        help="hazard preset (default fire)")
    parser.add_argument("--ignitions", type=int_at_least(0), default=1,
                        help="number of roads ignited at the start (default 1)")
    parser.add_argument("--max-steps", type=int_at_least(1), default=300,
                        help="the run stops when the clock reaches this (default 300)")
    parser.add_argument("--cutoff", type=int_at_least(0), default=None,
                        help="timesteps for the 'evacuated before cutoff' metric")
    parser.add_argument("--vulnerable", type=unit_float, default=0.0, metavar="P",
                        help="share of vulnerable agents, 0..1 (default 0); only the "
                        "coordinated method uses it (priority order)")
    parser.add_argument("--json", type=Path, default=None, metavar="PATH",
                        help="also write the rows as JSON")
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
    methods = None
    if args.methods is not None:
        methods = [part.strip() for part in args.methods.split(",") if part.strip()]
    try:
        rows = compare(
            resolve_map_path(args.map), args.agents, args.seeds, methods=methods,
            hazard_type=HazardType(args.hazard), n_ignitions=args.ignitions,
            max_steps=args.max_steps, cutoff=args.cutoff, vulnerable_share=args.vulnerable,
        )
    except (InvalidValueError, MapFormatError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(
        f"map {Path(args.map).stem}, {args.agents} agents, seeds 0..{args.seeds - 1}, "
        f"{args.hazard}, {args.ignitions} ignition(s), max {args.max_steps} steps"
        + (f", vulnerable share {args.vulnerable:g}" if args.vulnerable else "")
    )
    print()
    print(format_table(rows))
    if args.json is not None:
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(rows_to_json(rows), encoding="utf-8")
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
