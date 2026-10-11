"""Scenario builder: map + hazard + agents -> a ready ``Simulation`` (Phase 1, step 4).

``build_scenario`` turns a map, a number of agents and ONE seed into a ``Simulation``.

RANDOMNESS: the seed is split with ``numpy.random.SeedSequence(seed).spawn(2)`` into two
INDEPENDENT Generators:

    env_rng    hazard only: the initial ignitions and the hazard spread (owned by the
               ``Environment``)
    agent_rng  spawning the agents only

so the same seed gives the identical hazard history whatever the planner, the replan flag or
the number of agents.

Phase 2 adds a THIRD stream, ``mobility_rng(seed)`` = child 2 of ``SeedSequence(seed).spawn(3)``,
used only to mark agents as vulnerable (``vulnerable_share``). Spawning a third child leaves
the first two unchanged (DD-015), so every Phase 1 scenario is exactly as before; with
``vulnerable_share = 0`` (the default) the third stream is not even created.

``build_scenario(..., coordinated=True)`` builds the coordinated method of Phase 2: the same
map, fire and start nodes, but ``CoordinatedAgent`` evacuees that share one
``ReservationTable`` and one ``ShelterRegistry``, shelter admission in the engine, and the
priority order of ``coordination.priority.PriorityOrder`` (DD-029).

Full reference documentation: ``sim/scenario.txt``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from agents.base import Agent
from agents.coordinated import CoordinatedAgent
from agents.evacuee import EvacueeAgent
from agents.responder import ResponderAgent
from agents.shelter import ShelterRegistry
from comms.bus import CommunicationBus
from coordination.priority import PriorityOrder
from coordination.reservation import ReservationTable
from env.environment import Environment
from env.graph import EdgeKey, InvalidValueError, NodeId, RoadGraph, edge_key, load_map
from env.hazard import HazardModel, HazardParams, HazardType
from search.algorithms import SearchFunction, astar, bfs, ucs
from search.cost import CostParams
from search.space_time import TraversalTimes
from search.world_view import BeliefWorldView, TrueWorldView, WorldView
from sim.engine import SimConfig, Simulation
from uncertainty.sensing import BeliefSensing, BeliefTracker, SensorNetwork, noise_params

# Planner names accepted by ``build_scenario`` (read-only).
PLANNERS: Mapping[str, SearchFunction] = MappingProxyType({"bfs": bfs, "ucs": ucs, "astar": astar})

# The planner label of a coordinated run (``SimConfig.planner`` / ``RunResult.planner``).
COORDINATED_LABEL = "coordinated"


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


def mobility_rng(seed: int) -> np.random.Generator:
    """The third stream of ``seed``: child 2 of ``SeedSequence(seed).spawn(3)``.

    Used only to draw which agents are vulnerable. The first two children of ``spawn(3)`` are
    the streams of ``scenario_rngs``, so this stream is independent of them and creating it
    changes nothing else.

    Raises:
        InvalidValueError: If ``seed`` is not an int >= 0.
    """
    _require_count("seed", seed)
    return np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(3)[2])


def comms_rng(seed: int) -> np.random.Generator:
    """The fourth stream of ``seed``: child 3 of ``SeedSequence(seed).spawn(4)``.

    Used for stochastic message loss on the communication bus.
    """
    _require_count("seed", seed)
    return np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(4)[3])


def responder_rng(seed: int) -> np.random.Generator:
    """The fifth stream of ``seed``: child 4 of ``SeedSequence(seed).spawn(5)``.

    Used for spawning responder agents independently of evacuees.
    """
    _require_count("seed", seed)
    return np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(5)[4])


def sensor_rng(seed: int) -> np.random.Generator:
    """The sixth stream of ``seed``: child 5 of ``SeedSequence(seed).spawn(6)``.

    Used only for the noise of the road sensors (``sensor_noise``, DD-039).
    """
    _require_count("seed", seed)
    return np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(6)[5])


def inference_rng(seed: int) -> np.random.Generator:
    """The seventh stream of ``seed``: child 6 of ``SeedSequence(seed).spawn(7)``.

    Used only for the likelihood-weighting samples of the belief update (DD-039).
    """
    _require_count("seed", seed)
    return np.random.default_rng(np.random.SeedSequence(int(seed)).spawn(7)[6])


def _start_nodes(env: Environment, n_agents: int, rng: np.random.Generator) -> list[NodeId]:
    """Validate the spawning arguments and draw the start nodes (one ``rng.integers`` call).

    Shared by ``spawn_agents`` and ``spawn_coordinated_agents`` so that both draw exactly the
    same start nodes for the same Generator state.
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
    return [candidates[int(pick)] for pick in picks]


def spawn_agents(
    env: Environment,
    n_agents: int,
    rng: np.random.Generator,
    planner: SearchFunction = astar,
    cost_params: CostParams = CostParams(),
    replan: bool = True,
    goals: Iterable[NodeId] | None = None,
    retry_interval: int = 5,
    view: WorldView | None = None,
) -> list[EvacueeAgent]:
    """Create ``n_agents`` evacuees (ids 0 .. n-1) at random non-shelter nodes.

    The start nodes are drawn uniformly WITH replacement from the non-shelter nodes in map
    order, with a single ``rng.integers`` call. Nodes have no capacity limit, so several
    agents may start at the same node. Each agent gets its own ``TrueWorldView(env)`` (or
    custom ``view``) and ``env.graph`` as its topology reference.

    Args:
        env: The environment the agents will move in.
        n_agents: Number of agents (int >= 0).
        rng: The AGENT Generator. Must not be ``env.rng`` (RNG isolation).
        planner, cost_params, replan, goals, retry_interval: Passed to every ``EvacueeAgent``.
        view: Optional custom WorldView (e.g. BeliefWorldView); defaults to TrueWorldView(env).

    Raises:
        InvalidValueError: If an argument has the wrong type, ``rng`` is ``env.rng``, or
            agents are requested on a map without non-shelter nodes.
    """
    starts = _start_nodes(env, n_agents, rng)
    return [
        EvacueeAgent(
            agent_id,
            start,
            env.graph,
            TrueWorldView(env) if view is None else view,
            planner=planner,
            params=cost_params,
            goals=goals,
            replan=replan,
            retry_interval=retry_interval,
        )
        for agent_id, start in enumerate(starts)
    ]


def spawn_responders(
    env: Environment,
    n_responders: int,
    rng: np.random.Generator,
    start_id: int = 0,
    cost_params: CostParams = CostParams(),
    targets: Iterable[EdgeKey] | None = None,
    view: WorldView | None = None,
) -> list[ResponderAgent]:
    """Create ``n_responders`` responder agents at random non-shelter nodes."""
    starts = _start_nodes(env, n_responders, rng)
    v = TrueWorldView(env) if view is None else view
    return [
        ResponderAgent(
            agent_id=start_id + i,
            start_node=start,
            graph=env.graph,
            view=v,
            params=cost_params,
            targets=targets,
        )
        for i, start in enumerate(starts)
    ]


def spawn_coordinated_agents(
    env: Environment,
    n_agents: int,
    rng: np.random.Generator,
    reservations: ReservationTable,
    shelters: ShelterRegistry,
    cost_params: CostParams = CostParams(),
    goals: Iterable[NodeId] | None = None,
    retry_interval: int = 5,
    wait_cost: float | None = None,
    view: WorldView | None = None,
) -> list[CoordinatedAgent]:
    """Create ``n_agents`` coordinated evacuees (ids 0 .. n-1) at random non-shelter nodes.

    The start nodes are drawn exactly as in ``spawn_agents`` (same single ``rng.integers``
    call), so the same Generator state gives the same start nodes for both kinds of agent.
    All agents share ``reservations`` and ``shelters``; each gets its own
    ``TrueWorldView(env)`` (or custom ``view``), ``env.graph`` as its topology reference and
    the road timing as a ``TraversalTimes`` (not the environment itself, DD-016).

    Args:
        env: The environment the agents will move in.
        n_agents: Number of agents (int >= 0).
        rng: The AGENT Generator. Must not be ``env.rng`` (RNG isolation).
        reservations: The shared reservation table (for the roads of ``env.graph``).
        shelters: The shared shelter registry (pass the same one to the ``Simulation``).
        cost_params, goals, retry_interval: Passed to every ``CoordinatedAgent``.
        wait_cost: Cost of one timestep of waiting; ``None`` means ``env.speed``, the length
            a free road takes in one timestep (DD-026).
        view: Optional custom WorldView (e.g. BeliefWorldView); defaults to TrueWorldView(env).

    Raises:
        InvalidValueError: As ``spawn_agents``, or for a bad ``wait_cost`` or registry.
    """
    starts = _start_nodes(env, n_agents, rng)
    if not starts:
        return []
    times = TraversalTimes.from_environment(env)
    cost_of_waiting = env.speed if wait_cost is None else wait_cost
    v = TrueWorldView(env) if view is None else view
    return [
        CoordinatedAgent(
            agent_id,
            start,
            env.graph,
            v,
            reservations,
            shelters,
            times,
            cost_of_waiting,
            params=cost_params,
            goals=goals,
            retry_interval=retry_interval,
        )
        for agent_id, start in enumerate(starts)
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
    order_key: Callable[[Agent], Any] | None = None,
    coordinated: bool = False,
    vulnerable_share: float = 0.0,
    wait_cost: float | None = None,
    belief_view: bool = False,
    n_responders: int = 0,
    comms_radius: float = float("inf"),
    comms_loss: float = 0.0,
    sensor_noise: float | None = None,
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
        order_key: Acting-order key passed to ``Simulation`` (priority ordering); ``None``
            means ascending ``agent_id``, except for ``coordinated=True``, where ``None``
            means ``PriorityOrder`` (hazard proximity, then mobility class).
        coordinated: ``True`` builds the coordinated method: ``CoordinatedAgent`` evacuees
            (space-time A*, one shared ``ReservationTable``) and shelter admission
            (``Simulation(shelters=ShelterRegistry)``). Requires ``planner="astar"`` and
            ``replan=True``. ``RunResult.planner`` is then ``"coordinated"``.
        vulnerable_share: Probability in [0, 1] that an agent is vulnerable
            (``mobility_class`` 1), drawn from ``mobility_rng(seed)``. 0 draws nothing.
        wait_cost: Coordinated agents only: cost of one timestep of waiting; ``None`` means
            the environment's speed (DD-026).
        belief_view: ``True`` gives every agent one shared ``BeliefWorldView`` instead of a
            ``TrueWorldView`` (Phase 3). ``RunResult.planner`` is then ``"belief"`` (unless
            ``coordinated``).
        n_responders: Number of ``ResponderAgent``s added after the evacuees (Phase 3).
        comms_radius, comms_loss: Settings of the ``CommunicationBus`` (Phase 3).
        sensor_noise: Belief runs only (DD-039). ``None`` (the default) builds no sensors:
            nothing ever updates the belief view, exactly as before this parameter existed.
            A number in [0, 0.5] puts one sensor on every road with
            ``sensor_true_positive = 1 - sensor_noise`` and
            ``sensor_false_positive = sensor_noise``, and a ``BeliefSensing`` that turns the
            reports of every timestep into the shared belief (``Simulation(sensing=...)``).
            The sensor noise is drawn from ``sensor_rng(seed)`` and the likelihood-weighting
            samples from ``inference_rng(seed)``.

    Returns:
        A ``Simulation`` at clock 0 whose ``config`` carries ``seed`` and ``planner``.

    Raises:
        InvalidValueError: For an unknown planner name, ``coordinated`` combined with
            another planner or ``replan=False``, ``sensor_noise`` without ``belief_view``,
            or any argument out of range.
        MapFormatError, FileNotFoundError: If the map file cannot be loaded.
        UnknownNodeError, UnknownEdgeError: If an ignition road does not exist.
    """
    if not isinstance(planner, str) or planner not in PLANNERS:
        raise InvalidValueError(
            f"planner must be one of {', '.join(repr(name) for name in PLANNERS)}, got {planner!r}"
        )
    if not isinstance(coordinated, bool):
        raise InvalidValueError(f"coordinated must be a bool, got {coordinated!r}")
    if coordinated and (planner != "astar" or replan is not True):
        raise InvalidValueError(
            "coordinated agents plan with space-time A* and always replan: use "
            f"planner='astar' and replan=True with coordinated=True (got planner={planner!r}, "
            f"replan={replan!r})"
        )
    if order_key is not None and not callable(order_key):
        raise InvalidValueError(f"order_key must be None or a callable, got {order_key!r}")
    if (
        isinstance(vulnerable_share, bool)
        or not isinstance(vulnerable_share, Real)
        or not math.isfinite(vulnerable_share)
        or not 0.0 <= vulnerable_share <= 1.0
    ):
        raise InvalidValueError(
            f"vulnerable_share must be a number in [0, 1], got {vulnerable_share!r}"
        )
    if wait_cost is not None and not coordinated:
        raise InvalidValueError("wait_cost is only used by coordinated agents (coordinated=True)")
    sensor_params = None if sensor_noise is None else noise_params(sensor_noise)
    if sensor_params is not None and not belief_view:
        raise InvalidValueError(
            "sensor_noise is only used by belief-based agents (belief_view=True)"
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
    label = COORDINATED_LABEL if coordinated else ("belief" if belief_view else planner)
    config = SimConfig(max_steps=max_steps, cutoff=cutoff, seed=int(seed), planner=label)

    env = Environment(graph, HazardModel(hazard_params), env_rng, speed)
    if ignition_edges is not None:
        env.hazard_model.ignite(graph, ignition_edges)
    else:
        env.hazard_model.ignite_random(graph, n_ignitions, env.rng)

    comms: CommunicationBus | None = None
    if n_responders > 0 or comms_loss > 0.0 or math.isfinite(comms_radius) or belief_view:
        comms = CommunicationBus(graph, comms_rng(seed), radius=comms_radius, loss_rate=comms_loss)

    agent_view = BeliefWorldView(default_risk=0.05, block_threshold=0.5) if belief_view else None

    sensing: BeliefSensing | None = None
    if sensor_params is not None and agent_view is not None:
        sensing = BeliefSensing(
            SensorNetwork(
                graph,
                sensor_rng(seed),
                sensor_params.sensor_true_positive,
                sensor_params.sensor_false_positive,
            ),
            BeliefTracker(
                graph, agent_view, sensor_params, inference_rng(seed), hazard_type=hazard_type
            ),
        )

    agents: list[Agent]
    shelters: ShelterRegistry | None = None
    if coordinated:
        shelters = ShelterRegistry.from_graph(graph)
        agents = list(
            spawn_coordinated_agents(
                env, n_agents, agent_rng, ReservationTable(graph), shelters,
                cost_params=cost_params, wait_cost=wait_cost, view=agent_view,
            )
        )
        if order_key is None:
            order_view = agent_view if agent_view is not None else TrueWorldView(env)
            order_key = PriorityOrder(graph, order_view, lambda: env.time)
    else:
        agents = list(
            spawn_agents(
                env, n_agents, agent_rng, planner=PLANNERS[planner], cost_params=cost_params,
                replan=replan, view=agent_view,
            )
        )

    if n_responders > 0:
        resps = spawn_responders(
            env, n_responders, responder_rng(seed), start_id=len(agents),
            cost_params=cost_params, targets=list(env.hazard_model.blocked_edges(graph)),
            view=agent_view,
        )
        agents.extend(resps)

    if vulnerable_share > 0.0 and agents:
        vulnerable = mobility_rng(seed).random(len(agents)) < vulnerable_share
        for agent, is_vulnerable in zip(agents, vulnerable):
            agent.mobility_class = 1 if is_vulnerable else 0
    return Simulation(
        env, agents, config, order_key=order_key, shelters=shelters, comms=comms, sensing=sensing
    )

