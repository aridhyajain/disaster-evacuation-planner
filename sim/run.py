"""Command-line entry point: run one evacuation scenario (Phase 1, step 5).

    python -m sim.run --map campus --agents 50 --seed 1 --planner astar
    python -m sim.run --map city_grid_tight --agents 100 --seed 4 --gif outputs/run.gif
    python -m sim.run --map city_grid --agents 100 --seed 6 --gif outputs/long.gif --gif-step 5
    python -m sim.run --map tiny --agents 10 --animate
    python -m sim.run --map city_grid_tight --agents 100 --seed 7 --coordinated

It builds a scenario with ``sim.scenario.build_scenario``, runs it, prints a readable summary
of the ``RunResult`` and optionally writes a JSON file, a PNG of the final frame, a GIF, or
opens an interactive animation window (only with ``--animate``).

``main(argv)`` returns the exit code instead of exiting, so tests can call it directly.
Exit codes: 0 success, 2 bad arguments (argparse's own code, also used for invalid values
and unreadable maps), 1 an output file could not be written.

Full reference documentation: ``sim/run.txt``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from env.graph import InvalidValueError, MapFormatError, RoadGraph
from env.hazard import HazardParams, HazardType
from eval.metrics import RunResult
from sim.engine import StepSnapshot
from sim.scenario import PLANNERS, build_scenario

REPO_ROOT = Path(__file__).resolve().parent.parent
MAPS_DIR = REPO_ROOT / "maps"


def available_maps() -> list[str]:
    """Names (without ``.json``) of the maps in the ``maps/`` folder, sorted."""
    return sorted(path.stem for path in MAPS_DIR.glob("*.json"))


def resolve_map_path(name_or_path: str | Path) -> Path:
    """Turn a map name or a path into the path of an existing map file.

    A bare name (no folder separator, no ``.json``) is looked up as ``maps/<name>.json`` in
    the repository, whatever the current directory. Anything else is a path: it is tried as
    given and then relative to the repository root.

    Raises:
        FileNotFoundError: If no such map exists (the message lists the available maps).
    """
    text = str(name_or_path)
    candidate = Path(text)
    is_bare_name = candidate.suffix.lower() != ".json" and not any(s in text for s in "/\\")
    if is_bare_name and (MAPS_DIR / f"{text}.json").is_file():
        return MAPS_DIR / f"{text}.json"
    for option in (candidate, REPO_ROOT / candidate):
        if option.is_file():
            return option
    raise FileNotFoundError(
        f"map {text!r} not found: there is no maps/{text}.json and no file at that path "
        f"(available maps: {', '.join(available_maps())})"
    )


# ------------------------------------------------------------------ argument types


def int_at_least(minimum: int) -> Callable[[str], int]:
    """argparse ``type=`` for an integer >= ``minimum`` (raises ``ArgumentTypeError`` else)."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {value}")
        return value

    return parse


def unit_float(text: str) -> float:
    """argparse ``type=`` for a number in [0, 1]."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 <= value <= 1.0:  # also rejects nan
        raise argparse.ArgumentTypeError(f"must be a number between 0 and 1, got {text}")
    return value


def output_path(suffix: str) -> Callable[[str], Path]:
    """argparse ``type=`` for a file name that ends in ``suffix`` (e.g. ``".gif"``)."""

    def parse(text: str) -> Path:
        path = Path(text)
        if path.suffix.lower() != suffix:
            raise argparse.ArgumentTypeError(f"must be a file name ending in {suffix}, got {text!r}")
        return path

    return parse


def map_argument(text: str) -> Path:
    """argparse ``type=`` for ``--map``: a map name or path, resolved by ``resolve_map_path``."""
    try:
        return resolve_map_path(text)
    except FileNotFoundError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of ``python -m sim.run`` (see the module docstring)."""
    parser = argparse.ArgumentParser(
        prog="python -m sim.run",
        description="Run one multi-agent disaster evacuation scenario and print its metrics.",
    )
    parser.add_argument(
        "--map", type=map_argument, default="campus", metavar="NAME|PATH",
        help="a map in maps/ without .json (%s) or a path to a map file; default: campus"
        % ", ".join(available_maps()),
    )
    parser.add_argument("--agents", type=int_at_least(0), default=50,
                        help="number of evacuees (default 50)")
    parser.add_argument("--seed", type=int_at_least(0), default=0,
                        help="scenario seed: fixes the hazard and the start nodes (default 0)")
    parser.add_argument("--planner", choices=tuple(PLANNERS), default="astar",
                        help="route planner of every agent (default astar)")
    parser.add_argument("--hazard", choices=[t.value for t in HazardType], default="fire",
                        help="hazard preset (default fire)")
    parser.add_argument("--ignitions", type=int_at_least(0), default=1,
                        help="number of roads ignited at the start (default 1)")
    parser.add_argument("--spread", type=unit_float, default=None, metavar="P",
                        help="override the preset's spread_prob (0..1)")
    parser.add_argument("--growth", type=unit_float, default=None, metavar="G",
                        help="override the preset's growth_rate (0..1)")
    parser.add_argument("--max-steps", type=int_at_least(1), default=300,
                        help="the run stops when the clock reaches this (default 300)")
    parser.add_argument("--cutoff", type=int_at_least(0), default=None,
                        help="timesteps for the 'evacuated before cutoff' metric "
                        "(default: max-steps)")
    parser.add_argument("--static", action="store_true",
                        help="static-route baseline: agents never replan")
    parser.add_argument("--coordinated", action="store_true",
                        help="coordinated method (Phase 2): space-time A* with a shared "
                        "reservation table, shelter admission and priority ordering; needs "
                        "--planner astar and no --static")
    parser.add_argument("--vulnerable", type=unit_float, default=0.0, metavar="P",
                        help="share of vulnerable agents (mobility class 1), 0..1 (default 0)")
    parser.add_argument("--belief", action="store_true",
                        help="belief-based world view (Phase 3): agents plan using BeliefWorldView")
    parser.add_argument("--responders", type=int_at_least(0), default=0, metavar="N",
                        help="number of emergency responder agents to spawn (default 0)")
    parser.add_argument("--animate", action="store_true",
                        help="open an interactive animation window after the run")
    parser.add_argument("--gif", type=output_path(".gif"), default=None, metavar="PATH",
                        help="write an animated GIF of the run")
    parser.add_argument("--gif-step", type=int_at_least(1), default=1, metavar="N",
                        help="with --gif: use every Nth timestep as a frame; the last timestep "
                        "is always included (default 1 = every timestep)")
    parser.add_argument("--png", type=output_path(".png"), default=None, metavar="PATH",
                        help="write the final frame as a PNG")
    parser.add_argument("--json", type=Path, default=None, metavar="PATH",
                        help="write the RunResult as JSON")
    return parser


# ------------------------------------------------------------------ output


def format_summary(
    result: RunResult,
    graph: RoadGraph,
    map_name: str,
    hazard_name: str,
    hazard_params: HazardParams,
    n_ignitions: int,
    replan: bool,
    max_steps: int,
    coordinated: bool = False,
) -> str:
    """Render a ``RunResult`` as the readable text block that ``main`` prints.

    ``coordinated=True`` describes the run as the coordinated method (Phase 2) in the
    ``planner`` line; everything else is printed the same way for every method.
    """

    def number(value: float | int | None, digits: int = 1) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    shelters = "  ".join(
        f"{shelter} {load}/{graph.shelter_capacity(shelter)}"
        + (f" (+{load - graph.shelter_capacity(shelter)})" if load > graph.shelter_capacity(shelter) else "")
        for shelter, load in result.shelter_loads.items()
    )
    reasons = ", ".join(f"{k} {v}" for k, v in result.replans_by_reason.items()) or "none"
    lines = [
        "Disaster evacuation run",
        f"  map        {map_name}  ({len(graph.nodes())} nodes, {len(graph.edges())} roads, "
        f"{len(graph.shelters())} shelter(s))",
        f"  hazard     {hazard_name}: spread_prob {hazard_params.spread_prob:g}, growth_rate "
        f"{hazard_params.growth_rate:g}, block_threshold {hazard_params.block_threshold:g}, "
        f"{n_ignitions} ignition(s)",
        f"  planner    {result.planner}, "
        + (
            "space-time A*, reservations, shelter admission, priority order"
            if coordinated
            else ("replanning on" if replan else "static route (no replanning)")
        ),
        f"  run        seed {result.seed}, {result.n_agents} agents, max {max_steps} steps, "
        f"cutoff {result.cutoff}",
        "Results",
        f"  evacuated              {result.n_arrived}/{result.n_agents} "
        f"({result.pct_evacuated:.1f} %), before cutoff {result.pct_evacuated_before_cutoff:.1f} %",
        f"  evacuation time        mean {number(result.mean_evacuation_time)}, "
        f"worst {number(result.worst_evacuation_time, 0)}  (timesteps)",
        f"  stranded at the end    {result.n_stranded}",
        f"  waiting                {result.total_wait_steps} wait steps in total, "
        f"at most {result.max_waiting_agents} agents at once",
        f"  congestion             peak {result.peak_congestion:.2f}, "
        f"mean {result.mean_congestion:.2f}",
        f"  shelters (load/cap)    {shelters}",
        f"  capacity violations    {result.shelter_capacity_violations} agents beyond capacity",
        f"  planning               {result.total_plan_calls} planner calls, "
        f"{result.total_replan_events} replans ({reasons})",
        f"  search effort          {result.total_nodes_expanded} nodes expanded, "
        f"mean {number(result.mean_nodes_expanded_per_search)} per search",
        f"  hazard exposure        mean {result.mean_exposure:.2f} per agent",
        f"  steps run              {result.steps_run}",
    ]
    return "\n".join(lines)


def _show_interactive(graph: RoadGraph, trace: Sequence[StepSnapshot]) -> None:
    """Open the interactive animation window and block until it is closed."""
    import matplotlib.pyplot as plt  # imported here: only --animate needs a window

    from viz.animate import FIGURE_SIZE, animate

    fig = plt.figure(figsize=FIGURE_SIZE)
    animation = animate(graph, trace, fig=fig)  # keep the reference while the window is open
    plt.show()
    del animation


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code (see the module docstring).

    Args:
        argv: Arguments without the program name; ``None`` uses ``sys.argv[1:]``.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exit_request:  # argparse already printed the message to stderr
        return exit_request.code if isinstance(exit_request.code, int) else 2

    hazard_type = HazardType(args.hazard)
    overrides = {}
    if args.spread is not None:
        overrides["spread_prob"] = args.spread
    if args.growth is not None:
        overrides["growth_rate"] = args.growth
    hazard_params = dataclasses.replace(HazardParams.for_type(hazard_type), **overrides)

    try:
        # The map goes to build_scenario as a path. A loaded RoadGraph would give exactly the
        # same run: RoadGraph.copy() keeps the neighbour order (OI-003, resolved).
        sim = build_scenario(
            args.map,
            args.agents,
            args.seed,
            hazard_type=hazard_type,
            n_ignitions=args.ignitions,
            hazard_params=hazard_params,
            planner=args.planner,
            replan=not args.static,
            max_steps=args.max_steps,
            cutoff=args.cutoff,
            coordinated=args.coordinated,
            vulnerable_share=args.vulnerable,
            belief_view=args.belief,
            n_responders=args.responders,
        )
    except (InvalidValueError, MapFormatError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    wants_trace = bool(args.animate or args.gif or args.png)
    result = sim.run(record_trace=wants_trace)
    print(
        format_summary(
            result, sim.env.graph, sim.env.graph.name, args.hazard, hazard_params, args.ignitions,
            not args.static, args.max_steps, coordinated=args.coordinated,
        )
    )

    try:
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
            print(f"wrote {args.json}")
        if wants_trace:
            # With no agents nothing is simulated, so the trace is empty: show the start state.
            trace = sim.trace or [sim.snapshot()]
            from viz.animate import save_frame_png, save_gif  # matplotlib only when needed

            if args.png is not None:
                print(f"wrote {save_frame_png(args.png, sim.env.graph, trace)}")
            if args.gif is not None:
                written = save_gif(args.gif, sim.env.graph, trace, frame_step=args.gif_step)
                print(f"wrote {written}")
            if args.animate:
                _show_interactive(sim.env.graph, trace)
    except (OSError, InvalidValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
