"""The simulation engine: the discrete timestep loop (Phase 1, step 4).

``Simulation`` drives an ``Environment`` and a list of agents. ONE TIMESTEP, at clock ``t``,
is always these five phases in this order:

    1. ARRIVALS   agents whose crossing is finished leave their road and stand at the far
                  node; at a shelter they are ARRIVED with evacuation time ``t``. With a
                  shelter registry (``Simulation(shelters=...)``, Phase 2) an agent at a
                  shelter node is ARRIVED only if the shelter admits it; otherwise it stays
                  AT_NODE there (it passes through, or replans).
    2. DECIDE     every AT_NODE or STRANDED agent, in acting order: perceive, then decide.
    3. ACT / MOVE every AT_NODE agent, in acting order: act. A Move enters the road if the
                  environment allows it, otherwise the agent waits at its node.
    4. EXPOSURE   every agent on a road accumulates the road's current hazard; the metrics
       / METRICS  record the timestep; the invariants are checked.
    5. HAZARDS    ``env.step()`` advances the hazard and the clock to ``t + 1``.

The engine never draws random numbers: the only thing that advances ``env.rng`` is the
``env.step()`` of phase 5. With ``Simulation(sensing=...)`` (Phase 3 addendum, DD-039) the
sensors are read and the shared belief is updated at the start of phase 2, from the sensing
object's own Generators.

Only agents with ``counts_as_evacuee`` (every agent except the responders) can be ARRIVED, end
the run and appear in the ``RunResult`` (DD-038).

Full reference documentation, including the exact time accounting: ``sim/engine.txt``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from agents.base import Agent, AgentStatus, Broadcast, ClearRoad, Move, Observation, Wait
from agents.shelter import ShelterRegistry
from env.environment import Environment, StepReport
from env.graph import EdgeKey, InvalidValueError, NodeId, NodeType, edge_key
from eval.metrics import MetricsCollector, RunResult
from uncertainty.sensing import BeliefSensing


class SimulationError(Exception):
    """Base class for every error raised by the simulation engine."""


class InvalidActionError(SimulationError):
    """An agent returned an action the engine cannot carry out (a bug in the agent)."""


class SimulationInvariantError(SimulationError):
    """An internal consistency check failed (a bug in the engine or the environment)."""


@dataclass(frozen=True)
class SimConfig:
    """Settings of one run (immutable).

    Attributes:
        max_steps: The run stops when the clock reaches this value (int >= 1), so at most
            ``max_steps`` timesteps are simulated.
        cutoff: Timesteps for the "evacuated before cutoff" metric; ``None`` means
            ``max_steps``. It only affects that metric: agents are not removed at the cutoff.
        seed: Label copied into ``RunResult.seed``; it does not affect the run.
        planner: Label copied into ``RunResult.planner``; it does not affect the run.

    Raises:
        InvalidValueError: If a value has the wrong type or is out of range.
    """

    max_steps: int = 300
    cutoff: int | None = None
    seed: int | None = None
    planner: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or (
            self.max_steps < 1
        ):
            raise InvalidValueError(f"max_steps must be an int >= 1, got {self.max_steps!r}")
        if self.cutoff is not None and (
            isinstance(self.cutoff, bool) or not isinstance(self.cutoff, int) or self.cutoff < 0
        ):
            raise InvalidValueError(f"cutoff must be None or an int >= 0, got {self.cutoff!r}")
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise InvalidValueError(f"seed must be None or an int, got {self.seed!r}")
        if self.planner is not None and not isinstance(self.planner, str):
            raise InvalidValueError(f"planner must be None or a str, got {self.planner!r}")

    @property
    def effective_cutoff(self) -> int:
        """``cutoff``, or ``max_steps`` when ``cutoff`` is ``None``."""
        return self.max_steps if self.cutoff is None else self.cutoff


@dataclass(frozen=True)
class StepSummary:
    """What happened in one timestep.

    Attributes:
        time: The clock of the timestep (its value during phases 1 to 4).
        arrived: Ids of the agents that reached a shelter in phase 1, ascending.
        entered: Ids of the agents that entered a road in phase 3, in acting order.
        waiting: Ids of the AT_NODE agents that did not get onto a road in phase 3 (their
            Move was refused because the road was full or blocked, or they returned Wait), in
            acting order.
        stranded: Ids of the agents that are STRANDED after phase 2, ascending.
        hazard_report: The ``StepReport`` of phase 5 (its ``time`` is ``time + 1``).
    """

    time: int
    arrived: tuple[int, ...]
    entered: tuple[int, ...]
    waiting: tuple[int, ...]
    stranded: tuple[int, ...]
    hazard_report: StepReport


@dataclass(frozen=True)
class AgentSnapshot:
    """Where one agent is, for the visualiser.

    Attributes:
        agent_id: The agent's id.
        status: Its ``AgentStatus``.
        node: The node it is at; while ON_EDGE, the node it left.
        edge: ``(origin, target)`` in the direction of travel while ON_EDGE, else ``None``.
        progress: While ON_EDGE, the fraction of the crossing already done, in [0, 1)
            (0.0 in the timestep the road was entered); else ``None``.
    """

    agent_id: int
    status: AgentStatus
    node: NodeId
    edge: tuple[NodeId, NodeId] | None = None
    progress: float | None = None


@dataclass(frozen=True)
class StepSnapshot:
    """The visible state of one timestep, taken after phase 4 (before the hazards advance).

    Attributes:
        time: The clock of the timestep.
        agents: One ``AgentSnapshot`` per agent, by ascending agent id.
        hazards: ``(edge_key, level)`` for every road with hazard > 0, sorted by key.
        blocked: The keys of the blocked roads, sorted.
    """

    time: int
    agents: tuple[AgentSnapshot, ...]
    hazards: tuple[tuple[EdgeKey, float], ...]
    blocked: tuple[EdgeKey, ...]


@dataclass
class _Transit:
    """Engine bookkeeping for one agent that is on a road."""

    origin: NodeId
    target: NodeId
    total: int  # traversal time of the road
    remaining: int  # timesteps until the agent stands at ``target``
    entered_blocked: bool  # True would mean the road was blocked when it was entered


class Simulation:
    """Discrete-time simulation of agents evacuating through an ``Environment``.

    The clock is ``env.time`` and starts at 0. See the module docstring for the order of the
    five phases of a timestep.
    """

    def __init__(
        self,
        env: Environment,
        agents: Iterable[Agent],
        config: SimConfig = SimConfig(),
        order_key: Callable[[Agent], Any] | None = None,
        shelters: ShelterRegistry | None = None,
        comms: Any = None,
        sensing: BeliefSensing | None = None,
    ) -> None:
        """Set up a run.

        Args:
            env: A fresh environment (clock 0, no agent on any road). The simulation takes
                ownership: nothing else may step it or move agents through it.
            agents: The agents, each AT_NODE at a node of ``env.graph``, with unique ids.
                An agent that starts on a shelter is ARRIVED at once with evacuation time 0
                (with ``shelters``: only if that shelter admits it).
            config: Run settings.
            order_key: Sort key that fixes the order in which agents decide and act in each
                timestep; ties are broken by ``agent_id``. ``None`` = ascending ``agent_id``.
                It is evaluated once per timestep, after the arrivals.
            shelters: Shelter admission (Phase 2, DD-027). ``None`` (the default) keeps the
                Phase 1 rule: reaching any shelter node ends the journey. With a
                ``ShelterRegistry`` (one shelter agent per shelter node of the map), an agent
                standing at a shelter node is ARRIVED only if ``shelters.admits`` it; the
                admission is recorded in the registry. Every agent must then have
                ``supports_shelter_admission`` True.
            comms: The communication bus (Phase 3), or ``None``.
            sensing: Noisy road sensors and the belief update (Phase 3 addendum, DD-039).
                ``None`` (the default) means no sensor report is ever produced. With a
                ``BeliefSensing``, ``sensing.observe(env)`` is called once per timestep at the
                start of phase 2 and its reports are handed to every agent as
                ``Observation.sensor_reports``.

        Raises:
            InvalidValueError: If an argument has the wrong type, the environment is not
                fresh, agent ids repeat, an agent is not AT_NODE at a known node, the registry
                does not match the map's shelters, or an agent does not support shelter
                admission.
        """
        if not isinstance(env, Environment):
            raise InvalidValueError(f"env must be an Environment, got {env!r}")
        if not isinstance(config, SimConfig):
            raise InvalidValueError(f"config must be a SimConfig, got {config!r}")
        if order_key is not None and not callable(order_key):
            raise InvalidValueError(f"order_key must be None or a callable, got {order_key!r}")
        if shelters is not None:
            if not isinstance(shelters, ShelterRegistry):
                raise InvalidValueError(
                    f"shelters must be None or a ShelterRegistry, got {shelters!r}"
                )
            if sorted(shelters.nodes()) != sorted(env.graph.shelters()):
                raise InvalidValueError(
                    "the shelter registry must have exactly one shelter agent per shelter "
                    f"node of map {env.graph.name!r}"
                )
        if sensing is not None and not isinstance(sensing, BeliefSensing):
            raise InvalidValueError(f"sensing must be None or a BeliefSensing, got {sensing!r}")
        if env.time != 0:
            raise InvalidValueError(
                f"the simulation clock starts at 0, but the environment is at time {env.time}"
            )
        graph = env.graph
        occupied = [key for key in graph.edges() if graph.occupancy(*key) != 0]
        if occupied:
            raise InvalidValueError(
                f"the environment already has agents on {len(occupied)} road(s), e.g. "
                f"{occupied[0]!r}; call env.reset_occupancy() first"
            )
        agent_list = list(agents)
        for agent in agent_list:
            if not isinstance(agent, Agent):
                raise InvalidValueError(f"agents must be Agent objects, got {agent!r}")
            if not graph.has_node(agent.node):
                raise InvalidValueError(f"{agent!r} is at an unknown node of map {graph.name!r}")
            if agent.status is not AgentStatus.AT_NODE:
                raise InvalidValueError(f"{agent!r} must start with status AT_NODE")
            if shelters is not None and not agent.supports_shelter_admission:
                raise InvalidValueError(
                    f"{agent!r} does not support shelter admission (a refused agent would wait "
                    f"at the shelter for ever); use shelters=None or an agent class whose "
                    f"supports_shelter_admission is True"
                )
        agent_list.sort(key=lambda agent: agent.agent_id)
        ids = [agent.agent_id for agent in agent_list]
        if len(set(ids)) != len(ids):
            raise InvalidValueError("agent ids must be unique")

        self._env = env
        self._agents: tuple[Agent, ...] = tuple(agent_list)
        # The agents that evacuate (DD-038): everybody except the responders.
        self._evacuees: tuple[Agent, ...] = tuple(a for a in agent_list if a.counts_as_evacuee)
        self._evacuee_ids = frozenset(agent.agent_id for agent in self._evacuees)
        self._config = config
        self._order_key = order_key
        self._shelters = shelters
        self._comms = comms
        self._sensing = sensing
        self._transit: dict[int, _Transit] = {}
        self._metrics = MetricsCollector(
            graph,
            [agent.agent_id for agent in self._evacuees],
            config.effective_cutoff,
            seed=config.seed,
            planner=config.planner,
        )
        self._trace: list[StepSnapshot] = []
        self.record_trace: bool = False

        if shelters is None:
            for agent in self._evacuees:
                if graph.node_type(agent.node) is NodeType.SHELTER:
                    agent.status = AgentStatus.ARRIVED
                    self._metrics.record_arrival(agent.agent_id, 0, agent.node)
        else:
            self._admit_at_shelters(0)

    # ------------------------------------------------------------------ state

    @property
    def env(self) -> Environment:
        """The environment (true world state and clock)."""
        return self._env

    @property
    def agents(self) -> tuple[Agent, ...]:
        """All agents, by ascending ``agent_id``."""
        return self._agents

    @property
    def evacuees(self) -> tuple[Agent, ...]:
        """The agents with ``counts_as_evacuee``, by ascending ``agent_id`` (DD-038)."""
        return self._evacuees

    @property
    def config(self) -> SimConfig:
        """The run settings."""
        return self._config

    @property
    def metrics(self) -> MetricsCollector:
        """The collector this simulation feeds."""
        return self._metrics

    @property
    def shelters(self) -> ShelterRegistry | None:
        """The shelter registry that decides admission, or ``None`` (Phase 1 rule)."""
        return self._shelters

    @property
    def comms(self) -> Any:
        """The communication bus, or ``None``."""
        return self._comms

    @property
    def sensing(self) -> BeliefSensing | None:
        """The sensors and belief update of this run, or ``None`` (no sensor reports)."""
        return self._sensing

    @property
    def time(self) -> int:
        """The simulation clock (``env.time``): the number of timesteps simulated so far."""
        return self._env.time

    @property
    def done(self) -> bool:
        """True when every evacuee is ARRIVED or the clock has reached ``max_steps``.

        STRANDED agents do not end the run: they keep retrying until ``max_steps``. Agents
        that are not evacuees (responders) are not waited for (DD-038); a run that has no
        evacuee at all but other agents lasts until ``max_steps``.
        """
        waited_for = self._evacuees if self._evacuees else self._agents
        return self._env.time >= self._config.max_steps or all(
            agent.status is AgentStatus.ARRIVED for agent in waited_for
        )

    @property
    def trace(self) -> list[StepSnapshot]:
        """One ``StepSnapshot`` per timestep simulated while ``record_trace`` was True."""
        return self._trace

    # ------------------------------------------------------------------ running

    def run(self, record_trace: bool = False) -> RunResult:
        """Step until ``done`` and return the ``RunResult``.

        Args:
            record_trace: If True, a ``StepSnapshot`` of every timestep is appended to
                ``trace``.
        """
        self.record_trace = record_trace
        while not self.done:
            self.step()
        return self.result()

    def result(self) -> RunResult:
        """The ``RunResult`` of the timesteps simulated so far (the evacuees only, DD-038)."""
        return self._metrics.result(self._evacuees)

    def step(self) -> StepSummary:
        """Simulate one timestep (the five phases of the module docstring).

        Raises:
            SimulationError: If the simulation is already ``done``.
            InvalidActionError: If an agent returns an unknown action or a Move to a node
                that is not joined to its current node by a road.
            SimulationInvariantError: If an internal consistency check fails.
        """
        if self.done:
            raise SimulationError("the simulation is finished; step() cannot be called again")
        env = self._env
        graph = env.graph
        now = env.time

        # 1. ARRIVALS: all leave_edge calls of the timestep happen before any enter_edge.
        arrived: list[int] = []
        for agent in self._agents:
            transit = self._transit.get(agent.agent_id)
            if transit is None:
                continue
            transit.remaining -= 1
            if transit.remaining > 0:
                continue
            env.leave_edge(transit.origin, transit.target)
            del self._transit[agent.agent_id]
            agent.node = transit.target
            if (
                self._shelters is None
                and agent.counts_as_evacuee
                and graph.node_type(transit.target) is NodeType.SHELTER
            ):
                agent.status = AgentStatus.ARRIVED
                self._metrics.record_arrival(agent.agent_id, now, transit.target)
                arrived.append(agent.agent_id)
            else:
                agent.status = AgentStatus.AT_NODE
        if self._shelters is not None:
            # Admission (DD-027): every AT_NODE agent standing at a shelter node, the ones
            # that just arrived and the ones that were already there, by ascending id.
            arrived.extend(self._admit_at_shelters(now))

        # 2. DECIDE: everyone plans against the same state, before anyone moves.
        if self._comms is not None:
            self._comms.advance_step()
        # Sensors are read and the shared belief is updated before the acting order is
        # computed, so the order and every plan of this timestep use the same belief.
        sensor_reports = () if self._sensing is None else self._sensing.observe(env)
        order = self._acting_order()
        for agent in order:
            if agent.status in (AgentStatus.AT_NODE, AgentStatus.STRANDED):
                messages = ()
                if self._comms is not None:
                    messages = tuple(
                        self._comms.receive_for_node(agent.node, recipient_id=agent.agent_id)
                    )
                agent.perceive(
                    Observation(
                        time=now,
                        node=agent.node,
                        sensor_reports=sensor_reports,
                        messages=messages,
                    )
                )
                agent.decide()
        stranded = tuple(
            agent.agent_id for agent in self._agents if agent.status is AgentStatus.STRANDED
        )

        # 3. ACT / MOVE
        entered: list[int] = []
        waiting: list[int] = []
        for agent in order:
            if agent.status is not AgentStatus.AT_NODE:
                continue
            action = agent.act()
            if isinstance(action, Wait):
                waiting.append(agent.agent_id)
            elif isinstance(action, ClearRoad):
                origin, target = agent.node, action.target
                if not graph.has_edge(origin, target):
                    raise InvalidActionError(
                        f"{agent!r} tried to clear road to {target!r}, which is not joined to "
                        f"{origin!r} by a road"
                    )
                env.hazard_model.clear(graph, origin, target)
            elif isinstance(action, Broadcast):
                if self._comms is not None:
                    from comms.bus import Message

                    self._comms.broadcast(
                        Message(
                            sender_id=agent.agent_id,
                            time=now,
                            sender_node=agent.node,
                            payload=action.message,
                        )
                    )
            elif isinstance(action, Move):
                origin, target = agent.node, action.target
                if not graph.has_edge(origin, target):
                    raise InvalidActionError(
                        f"{agent!r} tried to move to {target!r}, which is not joined to "
                        f"{origin!r} by a road"
                    )
                was_blocked = env.is_blocked(origin, target)
                if env.can_enter(origin, target):
                    env.enter_edge(origin, target)
                    total = env.traversal_time(origin, target)
                    self._transit[agent.agent_id] = _Transit(
                        origin, target, total, total, was_blocked
                    )
                    agent.status = AgentStatus.ON_EDGE
                    entered.append(agent.agent_id)
                else:
                    waiting.append(agent.agent_id)
            else:
                raise InvalidActionError(f"{agent!r} returned an unknown action {action!r}")

        # 4. EXPOSURE and METRICS
        for agent in self._agents:
            transit = self._transit.get(agent.agent_id)
            if transit is not None and agent.counts_as_evacuee:
                self._metrics.record_exposure(
                    agent.agent_id, graph.hazard(transit.origin, transit.target)
                )
        self._metrics.record_step([i for i in waiting if i in self._evacuee_ids])
        self._check_invariants()
        if self.record_trace:
            self._trace.append(self.snapshot())

        # 5. HAZARDS: newly blocked roads are visible to the agents from the next timestep.
        report = env.step()
        return StepSummary(
            time=now,
            arrived=tuple(arrived),
            entered=tuple(entered),
            waiting=tuple(waiting),
            stranded=stranded,
            hazard_report=report,
        )

    def snapshot(self) -> StepSnapshot:
        """The visible state right now (agents, hazardous roads, blocked roads)."""
        env = self._env
        graph = env.graph
        records: list[AgentSnapshot] = []
        for agent in self._agents:
            transit = self._transit.get(agent.agent_id)
            if transit is None:
                records.append(AgentSnapshot(agent.agent_id, agent.status, agent.node))
            else:
                records.append(
                    AgentSnapshot(
                        agent.agent_id,
                        agent.status,
                        agent.node,
                        (transit.origin, transit.target),
                        (transit.total - transit.remaining) / transit.total,
                    )
                )
        hazards = tuple(
            (key, graph.hazard(*key)) for key in sorted(graph.edges()) if graph.hazard(*key) > 0.0
        )
        return StepSnapshot(
            time=env.time,
            agents=tuple(records),
            hazards=hazards,
            blocked=tuple(env.hazard_model.blocked_edges(graph)),
        )

    # ------------------------------------------------------------------ internals

    def _admit_at_shelters(self, now: int) -> list[int]:
        """Admit every AT_NODE agent at a shelter node that the registry admits.

        Agents are considered by ascending id. Admitted agents become ARRIVED with evacuation
        time ``now``. Returns their ids, ascending.
        """
        shelters = self._shelters
        assert shelters is not None
        admitted: list[int] = []
        for agent in self._evacuees:
            if agent.status is not AgentStatus.AT_NODE or not shelters.is_shelter(agent.node):
                continue
            if shelters.admits(agent.agent_id, agent.node):
                shelters.admit(agent.agent_id, agent.node)
                agent.status = AgentStatus.ARRIVED
                self._metrics.record_arrival(agent.agent_id, now, agent.node)
                admitted.append(agent.agent_id)
        return admitted

    def _acting_order(self) -> tuple[Agent, ...]:
        """The agents in the order they decide and act in this timestep."""
        if self._order_key is None:
            return self._agents
        key = self._order_key
        return tuple(sorted(self._agents, key=lambda agent: (key(agent), agent.agent_id)))

    def _check_invariants(self) -> None:
        """Raise ``SimulationInvariantError`` if the world and the bookkeeping disagree."""
        graph = self._env.graph
        on_road: dict[EdgeKey, int] = {}
        for agent in self._agents:
            transit = self._transit.get(agent.agent_id)
            if (transit is not None) != (agent.status is AgentStatus.ON_EDGE):
                raise SimulationInvariantError(
                    f"{agent!r}: status and road bookkeeping disagree at time {self._env.time}"
                )
            if transit is None:
                continue
            if transit.entered_blocked:
                raise SimulationInvariantError(
                    f"{agent!r} entered road ({transit.origin!r}, {transit.target!r}) while it "
                    f"was blocked"
                )
            key = edge_key(transit.origin, transit.target)
            on_road[key] = on_road.get(key, 0) + 1
        for key in graph.edges():
            occupancy = graph.occupancy(*key)
            if occupancy > graph.capacity(*key):
                raise SimulationInvariantError(
                    f"road {key!r} holds {occupancy} agents but its capacity is "
                    f"{graph.capacity(*key)} (time {self._env.time})"
                )
            if occupancy != on_road.get(key, 0):
                raise SimulationInvariantError(
                    f"road {key!r}: the environment counts {occupancy} agents, the engine has "
                    f"{on_road.get(key, 0)} on it (time {self._env.time})"
                )
