"""Scenario builder: map + hazard + agents -> a ready ``Simulation`` (Phase 1, step 4).

``build_scenario`` turns a map, a number of agents and ONE seed into a ``Simulation``.

RANDOMNESS: the seed is split with ``numpy.random.SeedSequence(seed).spawn(2)`` into two
INDEPENDENT Generators:

    env_rng    hazard only: the initial ignitions and the hazard spread (owned by the
               ``Environment``)
    agent_rng  spawning the agents only

so the same seed gives the identical hazard history whatever the planner, the replan flag or
the number of agents.

Full reference documentation: ``sim/scenario.txt``.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from agents.evacuee import EvacueeAgent
from env.environment import Environment
from env.graph import InvalidValueError, NodeId, RoadGraph, load_map
from env.hazard import HazardModel, HazardParams, HazardType
from search.algorithms import SearchFunction, astar, bfs, ucs
from search.cost import CostParams
from search.world_view import TrueWorldView
from sim.engine import SimConfig, Simulation

# Planner names accepted by ``build_scenario`` (read-only).
PLANNERS: Mapping[str, SearchFunction] = MappingProxyType({"bfs": bfs, "ucs": ucs, "astar": astar})


def _require_count(name: str, value: object) -> None:
    """Raise ``InvalidValueError`` unless ``value`` is an int >= 0 (not a bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise InvalidValueError(f"{name} must be an int >= 0, got {value!r}")


def scenario_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Split ``seed`` into the two independent Generators ``(env_rng, agent_rng)``.

    Raises:
        InvalidValueError: If ``seed`` is not an int >= 0.
    """
    _require_count("seed", seed)
    env_seq, agent_seq = np.random.SeedSequence(int(seed)).spawn(2)
    return np.random.default_rng(env_seq), np.random.default_rng(agent_seq)


def spawn_agents(
    env: Environment,
    n_agents: int,
    rng: np.random.Generator,
    planner: SearchFunction = astar,
    cost_params: CostParams = CostParams(),
    replan: bool = True,
    goals: Iterable[NodeId] | None = None,
    retry_interval: int = 5,
) -> list[EvacueeAgent]:
    """Create ``n_agents`` evacuees (ids 0 .. n-1) at random non-shelter nodes.

    The start nodes are drawn uniformly WITH replacement from the non-shelter nodes in map
    order, with a single ``rng.integers`` call. Nodes have no capacity limit, so several
    agents may start at the same node. Each agent gets its own ``TrueWorldView(env)`` and
    ``env.graph`` as its topology reference.

    Args:
        env: The environment the agents will move in.
        n_agents: Number of agents (int >= 0).
        rng: The AGENT Generator. Must not be ``env.rng`` (RNG isolation).
        planner, cost_params, replan, goals, retry_interval: Passed to every ``EvacueeAgent``.

    Raises:
        InvalidValueError: If an argument has the wrong type, ``rng`` is ``env.rng``, or
            agents are requested on a map without non-shelter nodes.
    """
    if not isinstance(env, Environment):
        raise InvalidValueError(f"env must be an Environment, got {env!r}")
    _require_count("n_agents", n_agents)
    if not isinstance(rng, np.random.Generator):
        raise InvalidValueError(f"rng must be a numpy.random.Generator, got {rng!r}")
    if rng is env.rng:
        raise InvalidValueError(
            "agents must not be spawned with the environment's Generator (it is for hazard "
            "dynamics only); pass a separate one, e.g. from scenario_rngs(seed)"
        )
    graph = env.graph
    shelters = set(graph.shelters())
    candidates = [node for node in graph.nodes() if node not in shelters]
    if n_agents == 0:
        return []
    if not candidates:
        raise InvalidValueError(f"map {graph.name!r} has no non-shelter node to spawn agents at")
    picks = rng.integers(0, len(candidates), size=int(n_agents))
    return [
        EvacueeAgent(
            agent_id,
            candidates[int(pick)],
            graph,
            TrueWorldView(env),
            planner=planner,
            params=cost_params,
            goals=goals,
            replan=replan,
            retry_interval=retry_interval,
        )
        for agent_id, pick in enumerate(picks)
    ]


def build_scenario(
    map_path_or_graph: str | Path | RoadGraph,
    n_agents: int,
    seed: int,
    hazard_type: HazardType = HazardType.FIRE,
    n_ignitions: int = 1,
    ignition_edges: Iterable[tuple[NodeId, NodeId]] | None = None,
    hazard_params: HazardParams | None = None,
    planner: str = "astar",
    cost_params: CostParams = CostParams(),
    replan: bool = True,
    max_steps: int = 300,
    cutoff: int | None = None,
    speed: float | None = None,
) -> Simulation:
    """Build a ready-to-run ``Simulation`` from a map, a number of agents and a seed.

    Args:
        map_path_or_graph: A JSON map file, or a ``RoadGraph`` (which is COPIED, so the
            caller's graph is never changed). Both give the same run: the copy keeps the
            neighbour order of the original.
        n_agents: Number of evacuees (ids 0 .. n-1), spawned by ``spawn_agents``.
        seed: Int >= 0; split into the hazard Generator and the agent Generator.
        hazard_type: Selects the ``HazardParams`` preset when ``hazard_params`` is ``None``.
        n_ignitions: Number of roads ignited at random with the hazard Generator. Ignored
            when ``ignition_edges`` is given.
        ignition_edges: Roads to ignite instead of random ones (no random draw is made).
        hazard_params: Explicit hazard parameters; overrides the preset of ``hazard_type``.
        planner: ``"bfs"``, ``"ucs"`` or ``"astar"``.
        cost_params: Weights of the cost function, for every agent.
        replan: ``False`` gives the static-route baseline.
        max_steps, cutoff: See ``SimConfig``.
        speed: Length units per timestep; ``None`` = the median road length.

    Returns:
        A ``Simulation`` at clock 0 whose ``config`` carries ``seed`` and ``planner``.

    Raises:
        InvalidValueError: For an unknown planner name or any argument out of range.
        MapFormatError, FileNotFoundError: If the map file cannot be loaded.
        UnknownNodeError, UnknownEdgeError: If an ignition road does not exist.
    """
    if not isinstance(planner, str) or planner not in PLANNERS:
        raise InvalidValueError(
            f"planner must be one of {', '.join(repr(name) for name in PLANNERS)}, got {planner!r}"
        )
    if hazard_params is None:
        hazard_params = HazardParams.for_type(hazard_type)
    elif not isinstance(hazard_params, HazardParams):
        raise InvalidValueError(f"hazard_params must be a HazardParams, got {hazard_params!r}")
    if isinstance(map_path_or_graph, RoadGraph):
        graph = map_path_or_graph.copy()
    else:
        graph = load_map(map_path_or_graph)
    env_rng, agent_rng = scenario_rngs(seed)
    config = SimConfig(max_steps=max_steps, cutoff=cutoff, seed=int(seed), planner=planner)

    env = Environment(graph, HazardModel(hazard_params), env_rng, speed)
    if ignition_edges is not None:
        env.hazard_model.ignite(graph, ignition_edges)
    else:
        env.hazard_model.ignite_random(graph, n_ignitions, env.rng)

    agents = spawn_agents(
        env, n_agents, agent_rng, planner=PLANNERS[planner], cost_params=cost_params, replan=replan
    )
    return Simulation(env, agents, config)
