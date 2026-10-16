"""Record runs of the simulator as compact JSON for the replay website (web/index.html).

Usage (from the project folder):
    python -m web.export_runs                      # rewrites web/runs.json
    python -m web.export_runs --out other.json

The runs are made with the project's own build_scenario and Simulation.run; nothing is
re-implemented here. See web/export_runs.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agents.base import AgentStatus
from env.graph import RoadGraph, load_map
from sim.scenario import build_scenario

ROOT = Path(__file__).resolve().parent.parent
MAP_PATH = ROOT / "maps" / "city_grid_tight.json"
OUT_PATH = Path(__file__).resolve().parent / "runs.json"

AGENT_COUNTS = (50, 100, 150)
SEEDS = (3, 7, 11)
METHODS: dict[str, dict[str, Any]] = {
    "astar": {},
    "coordinated": {"coordinated": True},
    "belief": {"belief_view": True, "sensor_noise": 0.1},
}
TAIL_FRAMES = 3  # frames kept after the last step in which anyone moves or waits

# Agent status codes in a frame: 0 on a road, 1 waiting, 2 stranded.
_STATUS = {AgentStatus.ON_EDGE: 0, AgentStatus.AT_NODE: 1, AgentStatus.STRANDED: 2}


def map_to_dict(graph: RoadGraph) -> dict[str, Any]:
    """The static map: nodes [id, x, y, type, shelter places], roads [u, v, capacity], shelters."""
    nodes = graph.nodes()
    index = {n: i for i, n in enumerate(nodes)}
    shelters = graph.shelters()
    return {
        "name": graph.name,
        "nodes": [
            [n, round(graph.position(n)[0], 3), round(graph.position(n)[1], 3),
             graph.node_type(n).value, graph.shelter_capacity(n) if n in shelters else 0]
            for n in nodes
        ],
        "edges": [[index[u], index[v], graph.capacity(u, v)] for u, v in graph.edges()],
        "shelters": [index[s] for s in shelters],
    }


def _position(graph: RoadGraph, agent: Any) -> tuple[float, float]:
    """Where the agent is drawn: its node, or on its road at `progress` while ON_EDGE."""
    if agent.status == AgentStatus.ON_EDGE and agent.edge is not None:
        ax, ay = graph.position(agent.edge[0])
        bx, by = graph.position(agent.edge[1])
        f = agent.progress or 0.0
        return ax + (bx - ax) * f, ay + (by - ay) * f
    return graph.position(agent.node)


def frame_of(graph: RoadGraph, snapshot: Any) -> dict[str, Any]:
    """One StepSnapshot as a frame: t, a (flat x, y, status of unarrived agents), h (hazard
    levels as [road index, level]), b (blocked road indices), n (arrived), l (arrivals per shelter)."""
    eidx = {tuple(e): i for i, e in enumerate(graph.edges())}
    shelters = graph.shelters()
    arrived = {s: 0 for s in shelters}
    flat: list[float] = []
    for a in snapshot.agents:
        if a.status == AgentStatus.ARRIVED:
            arrived[a.node] += 1
            continue
        x, y = _position(graph, a)
        flat += [round(x, 2), round(y, 2), _STATUS[a.status]]
    return {
        "t": snapshot.time,
        "a": flat,
        "h": [[eidx[tuple(e)], round(level, 2)] for e, level in snapshot.hazards],
        "b": [eidx[tuple(e)] for e in snapshot.blocked],
        "n": sum(arrived.values()),
        "l": [arrived[s] for s in shelters],
    }


def record_run(map_path: Path, n_agents: int, seed: int, **method_kwargs: Any) -> dict[str, Any]:
    """Run one scenario and return {"frames": [...], "m": {...}} (frame 0 is the start state)."""
    sim = build_scenario(str(map_path), n_agents, seed, **method_kwargs)
    graph = sim.env.graph
    first = frame_of(graph, sim.snapshot())
    first["t"] = 0
    result = sim.run(record_trace=True)
    frames = [first] + [frame_of(graph, s) for s in sim.trace]
    last_active = 0
    for i, f in enumerate(frames):
        if any(f["a"][j + 2] in (0, 1) for j in range(0, len(f["a"]), 3)):
            last_active = i
    frames = frames[: min(len(frames), last_active + TAIL_FRAMES + 1)]
    d = result.to_dict()
    return {
        "frames": frames,
        "m": {
            "n": d["n_agents"], "arrived": d["n_arrived"], "stranded": d["n_stranded"],
            "pct": round(d["pct_evacuated"], 1),
            "mean": round(d["mean_evacuation_time"], 1),
            "worst": d["worst_evacuation_time"],
            "wait": d["total_wait_steps"],
            "viol": d["shelter_capacity_violations"],
            "loads": d["shelter_loads"],
            "steps": d["steps_run"],
        },
    }


def export_all(map_path: Path = MAP_PATH) -> dict[str, Any]:
    """Every (method, agents, seed) combination: {"map": ..., "runs": {"method|agents|seed": run}}."""
    runs = {}
    for method, kwargs in METHODS.items():
        for n_agents in AGENT_COUNTS:
            for seed in SEEDS:
                runs[f"{method}|{n_agents}|{seed}"] = record_run(map_path, n_agents, seed, **kwargs)
    return {"map": map_to_dict(load_map(str(map_path))), "runs": runs}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Record simulator runs for the replay website.")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="output JSON (default web/runs.json)")
    args = parser.parse_args(argv)
    data = export_all()
    args.out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {args.out} ({len(data['runs'])} runs)")


if __name__ == "__main__":
    main()
