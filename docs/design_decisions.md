# Design decisions

Running log of design decisions that affect later phases (AGENTS.md rule j). Add new entries at the end
of the relevant section; do not rewrite old ones. If a decision is reversed, add a new entry that says so
and refers to the old one.

Each entry gives the **decision**, **why** it was made, and which **phase(s) it affects**. The details of
each API are in the per-file `.txt` docs.

## Decisions

### DD-001 — Undirected road graph, roads keyed by `edge_key`

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 1)
- **Decision:** The road network is an undirected graph with one edge per road. `(u, v)` and `(v, u)` are
  the same road, and capacity, occupancy and hazard are shared by both directions of travel. Every
  dictionary keyed by road uses `edge_key(u, v)` (the two node ids in sorted order), never a raw `(u, v)`
  tuple.
- **Why:** Roads are bidirectional, so storing each road once removes any chance of the two directions
  disagreeing about hazard or occupancy. A canonical key means that two modules can never file the same
  road under two different keys.
- **Affects:** Phase 1 (search, simulation engine). Phase 2: the reservation table must key edge
  reservations by `edge_key`, and two agents crossing the same road in opposite directions draw on the
  same capacity; the key carries no direction, so head-on conflicts need the direction stored separately
  if they are to be treated specially. Phase 3: belief dictionaries and broadcast messages use `edge_key`.
- **See:** `env/graph.txt`.

### DD-002 — Edge capacity = maximum number of agents on the road at the same time

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 2)
- **Decision:** The methodology's "capacity (persons per timestep)" is interpreted as the maximum number
  of agents that can be on a road at the same time (at every timestep the road holds at most `capacity`
  persons, both directions combined). It is not a flow rate: it does not limit how many agents may enter
  per timestep. `congestion(e) = min(1, occupancy / capacity)`.
- **Why:** The methodology defines congestion as "current occupancy over capacity", which only makes sense
  if capacity is in the same unit as occupancy (agents on the road). It also matches the reservation
  table of section 4, which claims `(edge, timestep)` pairs: "at most `capacity` reservations per edge
  per timestep" is exactly this definition.
- **Affects:** Phase 1 (cost function, simulation engine, congestion metrics). Phase 2: the reservation
  table enforces at most `capacity(e)` agents on edge `e` at each timestep. Phase 3: observed-congestion
  messages and the peak/mean congestion metrics use this definition.
- **See:** `env/graph.txt`, DD-004.

### DD-003 — Hazard model: per-edge level in [0, 1], synchronous spread, block threshold

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 2)
- **Decision:**
  - Each road has one hazard level in [0, 1], stored only in the `RoadGraph` (single source of truth).
    `HazardModel` is stateless apart from its immutable `HazardParams`.
  - One timestep is a synchronous update computed from a snapshot of the levels at the start of the step:
    hazardous roads (level in (0, 1)) grow by `growth_rate`, clipped to 1; a hazard-free road adjacent
    (sharing a node) to `k >= 1` hazardous roads ignites with probability `1 - (1 - spread_prob)^k` and is
    set to `ignition_level`. A road ignited in a step neither grows nor spreads in that step, so the
    hazard advances at most one ring of roads per timestep.
  - A road is **blocked** when its level is `>= block_threshold`. Below the threshold it is hazardous but
    passable.
  - Hazard never decreases except through `HazardModel.clear` (responder action); a cleared road can
    re-ignite.
  - Candidates are processed in sorted `edge_key` order with one vectorised `rng.random(n)` draw.
  - Presets per hazard type (`HazardParams.for_type`): FIRE 0.10 / 0.3 / 0.10 / 0.7, FLOOD 0.05 / 0.1 /
    0.05 / 0.6, EARTHQUAKE 0.0 / 1.0 / 0.0 / 0.7 (spread_prob / ignition_level / growth_rate /
    block_threshold).
  - Levels are rounded to 9 decimals after growth so that float error cannot shift the timestep on which
    a road becomes blocked.
- **Why:** A continuous level gives the cost function a graded `risk(e)` while the threshold gives the
  simulation a crisp "impassable" rule. The synchronous, sorted, single-draw update makes the evolution
  depend only on the map, the parameters and the seed, not on the order in which edges happen to be
  stored, which is required for reproducible experiments. The one-ring limit keeps the spread speed
  bounded and easy to reason about. Keeping the level in the graph means `graph.copy()` /
  `Environment.copy()` capture the whole hazard state.
- **Affects:** Phase 1: the risk-provider hook will initially return the true hazard level; planners
  must treat blocked roads as impassable. Phase 2: the replanning trigger ("edge on the committed path
  blocked above threshold") uses `block_threshold`; the responder agent uses `clear`. (Correction,
  step 6: the responder agent belongs to Phase 3, see the phase table in `README.md`.) Phase 3: the
  Bayesian network's `HazardType -> HazardSpread -> RoadBlocked(e)` nodes should mirror these dynamics
  (spread probability per hazard type, blocked = level >= threshold); "hazard spread rate" in the
  experiments is `spread_prob`.
- **See:** `env/hazard.txt`.

### DD-004 — Time model: discrete timesteps, traversal time, default speed, hard capacity

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 2)
- **Decision:**
  - Time is discrete; `Environment.time` starts at 0 and `Environment.step()` advances it by 1.
  - All agents move at one uniform `speed` (length units per timestep). Crossing a road takes
    `traversal_time(e) = max(1, ceil(length / speed))` timesteps (the quotient is rounded to 9 decimals
    first to absorb float error). It is constant per road: hazard and congestion do not slow agents down,
    they only raise the edge cost.
  - Default speed = median road length of the map, so a typical road takes one timestep.
  - An agent counts toward a road's occupancy from the timestep it enters until the timestep it leaves.
  - Capacity is **hard**: a full road refuses entry (`EdgeUnavailableError`), the agent waits at its node
    and tries again. Waiting agents count toward no road, and nodes have no capacity limit.
  - A blocked road refuses entry. An agent already on a road when it becomes blocked is not removed by
    the environment; the simulation engine decides what happens to it.
- **Why:** Integer traversal times are what the time-expanded search of Phase 2 needs: a state is a
  `(node, timestep)` pair. Uniform speed is a stated assumption of the methodology (section 11). Tying the
  default speed to the median road length makes maps with different coordinate scales (tiny: 1, campus:
  2) behave alike without tuning. Hard capacity makes congestion produce real queues and waiting, which
  is what the coordinated planner is supposed to reduce and the metrics are supposed to show.
- **Affects:** Phase 1: A*/UCS path cost stays `cost(e)` (distance-based), but simulated travel time is
  the sum of `traversal_time`; the simulation engine implements waiting. Phase 2: space-time A* moves
  from `(u, t)` to `(v, t + traversal_time(u, v))`, must reserve the edge for every timestep in between,
  and needs `wait` as an action; the exact set of reserved timesteps depends on OI-001. Phase 3:
  evacuation-time metrics are in timesteps.
- **See:** `env/environment.txt`.

### DD-005 — The Environment's random Generator is used for hazard dynamics only

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 2)
- **Decision:** `Environment` owns its own `numpy.random.Generator`, and the only thing that draws from
  it is hazard dynamics (`Environment.step`, plus scenario setup such as
  `hazard_model.ignite_random(env.graph, n, env.rng)` before the run). Agents, planners, the
  communication bus (message loss), sensor noise and the simulation engine must use separate Generators.
  `Environment.copy()` copies the Generator state, so a copy replays exactly the same hazard evolution.
- **Why:** Every method that is compared must face an identical disaster for the same seed. If agents
  shared the Generator, a method that happens to draw more random numbers (tie-breaking, message loss)
  would shift the hazard stream and the comparison would be between different scenarios.
- **Affects:** Phase 1: the simulation engine must create separate Generators for agents (for example
  with `numpy.random.SeedSequence(seed).spawn(...)`). Phase 2: baselines are run on `env.copy()` of one
  prepared environment. Phase 3: message loss and sensor noise need their own Generators; the evaluation
  harness builds one environment per (configuration, seed) and copies it for every method.
- **See:** `env/environment.txt`, `tests/test_environment.py`
  (`test_only_hazard_dynamics_touch_the_environment_rng`).

### DD-006 — The `WorldView` hook: one protocol between planning and the world

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 3)
- **Decision:** Planning reads the world in exactly one place: a `WorldView` object passed to the cost
  function and to every search. It is a `typing.Protocol` with three methods that each take the two end
  nodes of a road: `risk(u, v) -> float` in [0, 1], `congestion(u, v) -> float` in [0, 1] and
  `is_blocked(u, v) -> bool`. Phase 1 ships `TrueWorldView(env)` (risk = true hazard level, congestion =
  true occupancy over capacity, is_blocked = hazard >= block threshold; live, not a snapshot). Search and
  cost code may read only topology and geometry from the `RoadGraph` (neighbours, length, straight-line
  distance) and never hazard, occupancy or congestion. This is the "risk-provider hook" announced in
  DD-003 and `env/environment.txt`.
- **Why one protocol rather than three callables:**
  - The three answers must come from the same picture of the world. In Phase 3 `risk` and `is_blocked`
    are two readings of one posterior (P(blocked) and "P(blocked) above a threshold"); passing them as
    separate functions would allow a planner to be given the risk of one belief state and the blockage of
    another.
  - One parameter keeps the search signature short and stable. Adding a fourth question later (for
    example a predicted value) extends the protocol without changing any call site.
  - An object can hold state (the agent's belief dictionary, the environment) and has a name, a type and
    a `.txt` doc; `isinstance(view, WorldView)` lets the searches reject a wrong argument up front.
  - A protocol needs no inheritance, so `uncertainty/` does not have to import a base class from
    `search/` and test stubs are three-line classes.
- **Affects:** Phase 1: agents hold a view and pass it to the planner. Phase 2: space-time A*, the
  replanning trigger and the baselines take a `WorldView`; they must not read `env.graph.hazard` or
  `env.is_blocked` directly. Phase 3: Tarun provides a `BeliefWorldView` (risk = posterior P(blocked),
  is_blocked = posterior above a threshold, congestion = the agent's estimate) and passes it instead of
  `TrueWorldView`; no search code changes. Its values must be in [0, 1] (DD-007), symmetric in `(u, v)`
  and stable during one search call.
- **See:** `search/world_view.txt`; `tests/test_algorithms.py` (stub view that disagrees with the graph,
  `NoPeekGraph`).

### DD-007 — Cost function: weights `alpha, beta >= 0`, out-of-range view values raise

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 3)
- **Decision:** `edge_cost = length * (1 + alpha * congestion) * (1 + beta * risk)` with the weights in a
  frozen `CostParams(alpha=1.0, beta=2.0)`. Both weights must be finite and >= 0; they are tunable
  experiment parameters and the defaults are only a starting point. If the view returns a congestion or
  risk that is not a number in [0, 1], `edge_cost` raises `InvalidValueError`; it never clamps. A blocked
  road still has a finite cost: blockage is a separate question (DD-008).
- **Why:** With non-negative weights and factors in [0, 1], `edge_cost >= length`, and map files guarantee
  `length >= straight-line distance`; this chain is what makes the A* heuristic admissible and
  consistent. A negative weight or a silently clamped bad value would break that guarantee (or hide a
  bug in a belief model) without any visible error.
- **Affects:** Phase 2: space-time A* must use `edge_cost` for the cost of a move, so that its costs are
  comparable with the Phase 1 planners. Phase 3: the belief view must return probabilities in [0, 1];
  the sensitivity experiments vary `alpha` and `beta` through `CostParams`.
- **See:** `search/cost.txt`.

### DD-008 — Blocked roads are unusable in planning

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 3)
- **Decision:** Every search skips a road for which `view.is_blocked(u, v)` is true; such a road is never
  part of a returned path, whatever its cost. If no goal can be reached without blocked roads the result
  is "no path" (`path=None`, `cost=inf`), not an expensive path through the hazard. A road that is merely
  full (occupancy = capacity) is not blocked: it has congestion 1 and is only more expensive.
- **Why:** The environment refuses entry to a blocked road (DD-004), so a plan through one cannot be
  executed. Expressing blockage as a very high cost instead would need an arbitrary "large" number, would
  let the planner trade a blocked road against a long detour, and would make "no route exists"
  indistinguishable from "the route is expensive". Fullness is temporary and is handled by waiting
  (Phase 1) and reservations (Phase 2), so it stays a cost.
- **Affects:** Phase 1: an agent whose search returns no path must have a fallback (wait and replan).
  Phase 2: space-time A* applies the same rule; the replanning trigger fires when a road of the committed
  path becomes blocked in the agent's view. Phase 3: the threshold used by the belief view's `is_blocked`
  decides how cautious agents are; a road believed blocked is avoided even if it is actually open, and
  the reverse.
- **See:** `search/algorithms.txt`.

### DD-009 — A* heuristic uses the goal set of the search; closed set without reopening

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 3)
- **Decision:** `h(n)` is the smallest straight-line distance from `n` to any of the goals **passed to the
  search**, not to any shelter of the map (`straight_line_heuristic(graph, node, goals)`). With
  `goals=None` the goals are all shelters and `h` equals `RoadGraph.nearest_shelter_distance`. A* keeps a
  closed set and never reopens a node.
- **Why:** The goal set is what the search is actually trying to reach. When some shelters are closed
  (full), the distance to the nearest open one is a larger, still valid lower bound, so A* expands fewer
  nodes; the all-shelters heuristic would stay admissible but pull the search toward shelters it may not
  use. The heuristic is consistent (metric + `edge_cost >= length >= straight-line distance`), so a
  node's cost is final when it is first expanded and reopening is never needed.
- **Affects:** Phase 2: the shelter agent closes a shelter by leaving it out of `goals`; space-time A*
  should reuse `straight_line_heuristic` (it stays admissible there as long as waiting has a cost >= 0).
  Phase 3: unchanged by beliefs, because the heuristic uses geometry only.
- **See:** `search/algorithms.txt`.

### DD-010 — One definition of `nodes_expanded` for every planner

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 3)
- **Decision:** `nodes_expanded` is the number of nodes taken off the frontier **and expanded** (their
  neighbours generated). Each node counts at most once. Stale or duplicate heap entries are not counted.
  The goal node that ends the search is taken off the frontier but not expanded, so it is not counted.
  Hence: start is a goal -> 0; no path -> the number of nodes reachable from the start over unblocked
  roads. BFS, UCS and A* all test for the goal when a node leaves the frontier, so the number means the
  same for all three.
- **Why:** The evaluation compares search effort across algorithms; that is only meaningful if the
  counter is defined once. Counting heap pops would penalise UCS and A* for an implementation detail
  (lazy deletion) that BFS does not have.
- **Affects:** Phase 2: space-time A* reports `nodes_expanded` with the same rule, counting expanded
  `(node, timestep)` states. Phase 3: the "nodes expanded" metric in the experiments is this number.
- **See:** `search/algorithms.txt`.

### DD-011 — Shared search signature and `SearchResult`; no `reservations` parameter

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 3)
- **Decision:** `bfs`, `ucs` and `astar` share one signature,
  `fn(graph, start, goals, view, params) -> SearchResult` (`goals=None` means all shelters), and return a
  frozen `SearchResult(path, cost, nodes_expanded, goal)` whose `cost` is always the cost of the path
  under `edge_cost`, for BFS as well. The signature deliberately has **no `reservations` parameter**.
  Phase 2's space-time A* will be a **separate function** in `search/` that takes the reservation table
  and the current time as its own arguments, must reuse `edge_cost` and `WorldView`, and must return the
  same `SearchResult` type.
- **Why:** The Phase 1 searches work on nodes; a reservation table constrains `(road, timestep)` pairs
  and needs a search over `(node, timestep)` states with a wait action. An optional `reservations`
  argument on the Phase 1 functions would either be ignored by BFS/UCS/A* (a parameter that silently
  does nothing) or force three space-time variants that nobody needs. Keeping it out leaves the baselines
  simple and exactly as described in the methodology, while the shared result type and the shared cost
  function keep every planner comparable in the evaluation harness.
- **Affects:** Phase 1: agents take a planner of type `SearchFunction`. Phase 2: add
  `space_time_astar(...)` in `search/` rather than changing these functions; the independent-A* baseline
  is `astar` called per agent. A space-time path contains waits, so Phase 2 has to decide how to carry
  the timing next to `SearchResult.path` (for example repeated nodes or a companion list) and record it
  here. If the shared signature ever has to change, rule g applies (`HANDOFF.md` and the `.txt` docs).
- **See:** `search/algorithms.txt`.

### DD-012 — Order of one timestep (resolves OI-001)

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Decision:** `Simulation.step()` simulates the timestep of clock value `t` in five phases, always in
  this order:
  1. **Arrivals.** Every agent on a road has one timestep less to go; those that reach 0 leave the road
     (`env.leave_edge`) and stand at the far node. At a shelter the agent is ARRIVED.
  2. **Decide.** Every AT_NODE or STRANDED agent, in acting order: `perceive(Observation)`, then
     `decide()`. All agents decide before any agent moves.
  3. **Act / move.** Every AT_NODE agent, in acting order: `act()`. A `Move` enters the road only if
     `env.can_enter`; then the agent is ON_EDGE for `env.traversal_time(u, v)` timesteps. If the road is
     full or blocked the agent stays at its node, and the timestep is one wait step for it.
  4. **Exposure and metrics.** Every agent on a road (including those that just entered) adds the road's
     current hazard to its exposure; the metrics record the timestep; the invariants are checked.
  5. **Hazards.** `env.step()` advances the hazard and the clock to `t + 1`.

  The answers to the questions of OI-001:
  - **Leave before enter.** All `leave_edge` calls of a timestep come before any `enter_edge` call, so
    capacity freed by an arrival is usable in the same timestep, and an agent that reaches a node may
    enter its next road in the same timestep. Agent order matters only among agents that compete for the
    last slots of the same road in phase 3.
  - **Hazards advance after the agents move.** A road that becomes blocked in phase 5 of timestep `t` is
    seen by the agents from timestep `t + 1`.
  - **Occupancy.** An agent that enters a road at clock `t` with traversal time `T` counts toward its
    occupancy in the timesteps `t, ..., t + T - 1` and is at the far node at clock `t + T`. The timestep
    in which it leaves does **not** count.
  - **Blocked while on the road.** An agent that is on a road when it becomes blocked is not removed and
    does not turn back: it finishes the crossing in the normal time and accumulates the hazard as
    exposure. No agent can enter a blocked road. Agents never die in Phase 1.
  - **Acting order** is ascending `agent_id` unless `Simulation(order_key=...)` is given; the key is
    evaluated once per timestep after the arrivals, ties are broken by `agent_id`.
- **Why:** Leave-before-enter makes a full road behave like a queue with a steady flow instead of
  stalling for a timestep at every hand-over, and it removes the dependence on agent order for
  everything except genuine competition for one slot. Deciding for all agents before any moves means
  every planner sees the same world in a timestep, so the comparison between planners is not affected by
  who happened to plan first. Advancing the hazard last gives one unambiguous state per clock value: what
  the agents plan against at clock `t` is exactly what the visualiser shows and the metrics record for
  `t`. Letting agents finish a road that blocks under them avoids inventing casualty or turn-back rules
  that the methodology does not define, while the exposure metric still shows the cost.
- **Affects:** Phase 2: the reservation table must reserve `(road, t), ..., (road, t + T - 1)` for a
  crossing that starts at `t`; a slot freed at `t + T` may be reserved by another agent for `t + T`.
  Space-time A* moves from `(u, t)` to `(v, t + T)` and may leave `v` at `t + T` itself. Priority
  ordering plugs in through `order_key`. A plan made at clock `t` cannot know about roads that block in
  phase 5 of `t`; the replanning trigger fires at `t + 1` at the earliest. Phase 3: observations are
  delivered in phase 2, so messages sent in timestep `t` can be delivered at `t + 1` at the earliest;
  the communication bus needs its own phase (suggested: between 2 and 3, or after 4).
- **See:** `sim/engine.txt`, `env/environment.txt`; `tests/test_engine.py`.

### DD-013 — Time accounting: evacuation time, end of the run, cutoff

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Decision:**
  - The simulation clock is `Environment.time`; a `Simulation` needs a fresh environment (clock 0, no
    occupancy).
  - An agent's **evacuation time** is the clock value at the start of the timestep in which it became
    ARRIVED. An agent that never waits has an evacuation time equal to the sum of the traversal times of
    its roads. An agent that starts on a shelter has evacuation time 0.
  - The run is **done** when every agent is ARRIVED or the clock reaches `max_steps`. STRANDED agents do
    not end the run: they keep retrying until `max_steps`. The timesteps `0 .. max_steps - 1` are
    simulated, so the latest possible evacuation time is `max_steps - 1`.
  - The **cutoff** (`SimConfig.cutoff`, `None` = `max_steps`) only feeds the metric
    `pct_evacuated_before_cutoff`: the share of agents with evacuation time `<= cutoff`. Agents are not
    removed, stopped or marked at the cutoff.
- **Why:** Tying the evacuation time to the arrival phase makes it independent of the acting order and
  equal to what a reader would compute by hand from the path. Keeping the cutoff a pure metric means one
  run can be evaluated against several cutoffs and the dynamics (queues, congestion) are not distorted by
  agents disappearing.
- **Affects:** Phase 2: the evaluation harness must compare methods with the same `max_steps` and
  `cutoff`. Phase 3: "percentage evacuated before the cutoff" in the experiments is this metric; if the
  boundary (`<=`) or a hazard-driven deadline is wanted instead, change it in `eval/metrics.py` and
  record it here.
- **See:** `sim/engine.txt`, `eval/metrics.txt`.

### DD-014 — Phase 1 shelters accept everybody

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Decision:** In Phase 1 an agent that reaches any shelter node is ARRIVED, whatever the shelter's
  capacity. The metrics count the load of each shelter and report `shelter_capacity_violations` (agents
  beyond capacity, summed over shelters). Nobody is turned away, and the agents do not look at shelter
  capacity when they choose a goal.
- **Why:** Shelter admission is the shelter agent's job (Phase 2). Counting violations now gives the
  baselines a number that the coordinated planner is expected to bring to zero.
- **Affects:** Phase 2: the shelter agent enforces admission, most simply by closing a full shelter
  (leaving it out of `goals`, DD-009); see OI-002 for what the engine still has to decide. Phase 3: the
  metric is part of the comparison tables.
- **See:** `eval/metrics.txt`, `sim/engine.txt`.

### DD-015 — One seed, two independent random streams

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Decision:** A scenario has one integer seed. `numpy.random.SeedSequence(seed).spawn(2)` gives two
  independent Generators: `env_rng`, owned by the `Environment` and used only for the hazard (initial
  ignitions and spread), and `agent_rng`, used only to spawn the agents (`sim.scenario.scenario_rngs`).
  The agents and the engine themselves are deterministic and draw nothing. With explicit
  `ignition_edges` no draw is made for the ignition.
- **Why:** This implements DD-005: the same seed gives the identical hazard history whatever the planner,
  the replan flag, the cost weights or the number of agents, and the identical start nodes whatever the
  planner or hazard settings. `spawn` gives statistically independent streams, which `seed` and `seed + 1`
  would not guarantee.
- **Affects:** Phase 2: the evaluation harness can either call `build_scenario` once per method with the
  same seed, or prepare one environment and `copy()` it; both give the same fire. Phase 3: message loss
  and sensor noise need further streams. Add them by spawning MORE children (`spawn(3)`, `spawn(4)`):
  the first two children stay the same, so existing scenarios do not change. Never draw from `env_rng`.
- **See:** `sim/scenario.txt`; `tests/test_scenario.py` (RNG isolation tests).

### DD-016 — Agent interface: sensor / decision / actuator, topology-only graph reference

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Decision:**
  - Every agent subclasses `agents.base.Agent` and implements `perceive(obs)`, `decide()` and
    `act() -> Action`. The engine calls perceive + decide for every AT_NODE or STRANDED agent, then act
    for every AT_NODE agent. An agent never changes the world: it returns an `Action` (`Wait`,
    `Move(target)`) and the engine carries it out or refuses it.
  - The engine writes `agent.node` and the statuses AT_NODE / ON_EDGE / ARRIVED; an agent may only switch
    itself between AT_NODE and STRANDED. The planning counters (`plan_calls`, `replan_events`,
    `replans_by_reason`, `nodes_expanded_total`) live on the base class and are kept by the agent.
  - `Observation(time, node)` and the action set are extended by ADDING: new observation fields must have
    defaults, new actions are new `Action` subclasses.
  - An agent holds a `RoadGraph` reference for **static topology and road lengths only**. Hazard,
    congestion and blocked roads are read only through the agent's `WorldView`. Reading them from the
    graph in agent code is a bug, even though in Phase 1 it would return the same values.
- **Why:** The three methods are the classic agent cycle and give each later phase one obvious place to
  extend (Phase 2: decide / act, Phase 3: perceive) without touching the engine. Keeping the world behind
  the view is what lets Phase 3 replace ground truth by beliefs for agents exactly as DD-006 does for
  the planners.
- **Affects:** Phase 2: the coordinated agent is a subclass that overrides `decide` / `act`; priority
  ordering uses `mobility_class` through `order_key`. Phase 3: adds observation fields and a `Broadcast`
  action (plus the engine code that executes it), and may enforce the topology-only rule by handing
  agents a proxy graph whose `hazard` / `occupancy` / `congestion` raise.
- **See:** `agents/base.txt`, `agents/evacuee.txt`; `tests/test_evacuee.py` (`NoPeekGraph`).

### DD-017 — Phase 1 replanning, stranded agents, and the two baselines that come for free

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Decision:**
  - `EvacueeAgent.needs_replan()` returns the trigger or `None`: `"no_plan"`, `"off_plan"` (current node
    not on the plan) or `"road_blocked"` (the NEXT road of the plan is blocked in the agent's view). A
    full road is not a trigger: the agent queues.
  - A search that finds no route makes the agent STRANDED; it calls the planner again every
    `retry_interval` (default 5) timesteps and continues as soon as a route exists.
  - Counting: `replan_events` is every planner call except the agent's first; the retries of a stranded
    agent are replan events with reason `"no_plan"`.
  - A **wait step** is one agent-timestep in which an AT_NODE agent did not get onto a road (Move refused
    because the road was full or blocked, or the agent returned `Wait`). STRANDED agents are not waiting.
  - **Independent-A\* baseline** = `EvacueeAgent` with `planner=astar, replan=True`
    (`build_scenario(..., planner="astar")`). **Static-route baseline** = `replan=False`: the first
    route is kept for ever, and at a blocked road the agent waits. The BFS and UCS baselines are
    `planner="bfs"` / `"ucs"`.
- **Why:** These are the minimum an agent needs to survive a spreading hazard (DD-008 requires a
  fallback when the search returns no path), and expressing the baselines as flags of one agent class
  guarantees that they differ from each other only in the intended respect.
- **Affects:** Phase 2: the baselines exist already and need no new agent code, only the evaluation
  harness; the proper replanning trigger (any road of the committed path blocked, reservation conflicts)
  extends `needs_replan` in the coordinated agent and should keep reporting a reason string so that
  `replans_by_reason` stays comparable. Phase 3: the triggers read the view, so with a belief view an
  agent replans on what it BELIEVES is blocked.
- **See:** `agents/evacuee.txt`, `sim/scenario.txt`, `eval/metrics.txt`.

### DD-018 — What the visualisation colours mean

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 5)
- **Decision:** The pictures and GIFs produced by `viz/animate.py` use one fixed vocabulary:
  - **Agents** (arrived agents are not drawn; they are counted in the shelter labels and the title):
    **blue = moving** (on a road, drawn along it by `progress`), **orange = waiting** (at a node after
    phase 4, i.e. it did not get onto a road because the road was full or blocked, or it chose
    `Wait`), **red = stranded** (no route to any goal).
  - **Roads:** line width proportional to capacity; colour **grey = no hazard**, then a blend from
    **orange (just above 0) to red (level 1)** for hazardous but passable roads; **black and dashed =
    blocked** (level >= `block_threshold`, no agent can enter).
  - **Nodes:** green square = shelter, labelled with its id and `load/capacity` (red bold when the load
    exceeds the capacity); blue triangle = exit; small grey dot = intersection.
  - The title gives the timestep, the number of agents arrived / on a road / waiting / stranded and
    the number of blocked roads.
- **Why:** The same colour must mean the same state in every figure of the report. Waiting, stranded
  and blocked are the three things a reader needs to see to judge an evacuation, so they get the
  three strongest colours (orange, red, black). Hazard is drawn orange to red rather than as a grey
  ramp so that even a freshly ignited road stands out against the grey network; its level is still
  readable from the colour. Showing `load/capacity` on the shelter makes the capacity violations of
  `city_grid_tight` visible without a table.
- **Affects:** Phase 2: the shelter agent's closed or full shelters and the coordinated agents'
  reserved paths need their own markers added to `viz/animate.py`; do not reuse these colours for
  anything else. Phase 3: belief-based risk (agents' belief versus true hazard) will need a second,
  clearly different encoding (for example transparency or a separate panel), because the colour of a
  road here is always the TRUE hazard.
- **See:** `viz/animate.txt`.

### DD-019 — `eval/quick_compare.py` is the seed of Phase 2's evaluation harness

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 5)
- **Decision:** `python -m eval.quick_compare` runs `bfs`, `ucs`, `astar` (replanning) and `static`
  (`astar` with `replan=False`) on one map for the seeds `0 .. N-1` (default 20) and reports mean and
  sample standard deviation of ten columns. It returns its rows as data (`compare()` ->
  `list[ComparisonRow]` of `Stat(mean, std, n)`), and the table is only a view of them. Every run
  goes through `build_scenario(<map path>, ...)`, so a seed gives the same fire and the same start
  nodes for every method (DD-015), and the result equals `python -m sim.run` with the same options.
- **Why:** Phase 2 has to build a harness that runs the baselines and the coordinated planner on many
  seeds. Writing the simple loop now, with the columns the report will need and a data-first API,
  gives Phase 2 something to extend (more methods, more metrics, sweeps, confidence intervals,
  plots) instead of a script to rewrite, and it already produces the first honest numbers for the
  baselines.
- **Affects:** Phase 2: extend `METHODS` / `COLUMNS` / `ComparisonRow` (or move them to
  `eval/harness.py`), keep the seed convention (seeds `0 .. N-1`, one scenario per method and seed)
  and keep passing the map path or an identical prepared environment (OI-003). Phase 3: the full
  experiments add parameter sweeps on top of the same rows. (Note, step 6: OI-003 is resolved by
  DD-023; a path, a loaded graph and a copied environment now give identical runs.)
- **See:** `eval/quick_compare.txt`, `sim/run.txt`.

### DD-020 — The comparison counts replans without the `no_plan` retries

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 5)
- **Decision:** In `eval/quick_compare.py` the column `replans` is `total_replan_events` minus the
  events with reason `"no_plan"`; the `"no_plan"` retries get their own column. `RunResult` itself is
  unchanged: `total_replan_events` still includes them (DD-017), and `replans_by_reason` still lists
  every reason.
- **Why:** A `"no_plan"` event is the periodic retry of a stranded agent (every `retry_interval = 5`
  timesteps), not a decision to re-route. One agent stranded for the whole run makes 60 of them, so
  in the 20-seed run on `city_grid_tight` the `no_plan` retries (57 per run on average, std 255)
  swamped the real re-routings (3 to 5 per run). A "number of replans" that is mostly a measure of
  how many agents the fire cut off, multiplied by the run length, says nothing about how well a
  method reacts to a changing world. Real re-routing (`road_blocked`, `off_plan`) is what a
  replanning baseline is supposed to be compared on; stranding is already reported by `stranded`.
- **Affects:** Phase 2: keep the two columns separate in the harness, and make sure that any new
  trigger of the coordinated planner (reservation conflict, shelter closed) reports its own reason
  string so that it lands in `replans`, not in `no_plan`. Phase 3: replans caused by a changed
  belief are real re-routings and belong in `replans` too.
- **See:** `eval/quick_compare.txt`, `eval/metrics.txt`, DD-017.

### DD-021 — `peak_congestion` saturates at 1.0; compare methods on waiting and times

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 5)
- **Decision:** `peak_congestion` stays in `RunResult` with its definition (max over roads and
  timesteps of `min(1, occupancy / capacity)`, DD-002), but it is not a column of the comparison
  table and the reports should not use it to rank methods. The informative congestion metrics are
  `total_wait_steps`, `max_waiting_agents`, `mean_congestion`, and the evacuation times.
- **Why:** Capacity is a hard limit (DD-004), so occupancy never exceeds capacity and a road that is
  full even once, in any timestep, scores exactly 1.0. Every sample map has roads of capacity 2, and
  50 to 100 agents fill one of those some time during an evacuation. Measured over 4 methods x seeds
  0-19: peak = 1.00 in 100 % of the 80 runs on `campus`, `city_grid` and `city_grid_tight` and in
  94 % on `tiny`, so the metric is practically a constant. The same runs show what does vary: on
  `city_grid` `total_wait_steps` ranges from 41 to 5917 and `mean_congestion` from 0.24 to 0.36.
  Congestion in a hard-capacity model shows up as queueing, not as occupancy above capacity, so
  waiting is the thing to count.
- **Affects:** Phase 2: report `total_wait_steps` and `max_waiting_agents` (and the evacuation-time
  tail) for the coordinated planner; its reservations should lower waiting, and peak congestion will
  still read 1.0. If a bounded-and-informative congestion figure is wanted, add a fraction-of-time
  metric (share of road-timesteps that are full) rather than a maximum. Phase 3: the experiments'
  "peak congestion" plots would be flat lines; use the waiting metrics there.
- **See:** `eval/metrics.txt`, DD-002, DD-004.

### DD-022 — `city_grid_tight`: Phase 1 dynamics identical to `city_grid`, only the violations differ

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 5)
- **Status:** AMENDED on 2026-10-10 by DD-024 (Phase 1, step 6). The map described here (3 shelters of
  capacity 30, 90 places) is now `maps/city_grid_overfull.json`; the name `city_grid_tight` now means
  a new map with 3 shelters of capacity 35 (105 places). The reasoning about identical dynamics still
  holds for both. The original text is kept below; read "city_grid_tight" in it as "city_grid_overfull".
- **Decision:** `maps/city_grid_tight.json` is `city_grid` (same seed 42: same 100 nodes, 180 roads,
  3 corner shelters, 4 exits, 10 bottleneck roads of capacity 2) with every shelter's capacity
  lowered from 60 to 30. Three shelters hold 90, so 100 agents cannot all fit. It is the stress map
  for shelter admission.
- **Why:** Changing exactly one thing makes the effect of shelter capacity clean to attribute. In
  Phase 1 shelters accept everybody (DD-014), so the dynamics of `city_grid` and `city_grid_tight`
  are identical, run for run, and the maps differ only in `shelter_capacity_violations` (at least 10
  agents beyond capacity whenever all 100 arrive). That is the intended baseline: the number the
  coordinated planner of Phase 2 has to bring to zero.
- **Affects:** Phase 2: with admission enforced (OI-002), 10 agents of a 100-agent run cannot be
  sheltered on this map, so `pct_evacuated` is capped at 90 % there; evaluate it with that in mind
  (or use 80 to 90 agents). Phase 3: use it for experiments on shelter capacity.
- **See:** `env/map_generator.txt`, `tests/test_map_generator.py`.

### DD-023 — `RoadGraph.copy()` preserves node, edge and neighbour order (resolves OI-003)

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 6)
- **Decision:** `RoadGraph.copy()` returns a copy on which `nodes()`, `edges()`, `shelters()`,
  `exits()` and `neighbors(n)` for every node are the same lists, in the same order, as on the
  original; the same holds for a copy of a copy. It is implemented with `copy.deepcopy` of the
  internal networkx graph instead of `networkx.Graph.copy()`. `Environment.copy()` inherits the
  guarantee. Neighbour order is therefore part of what defines a scenario, and it is fixed by the
  order of the `"edges"` list of the map file.
- **Why:** The searches break ties between equal-cost routes by neighbour order. Baselines are run
  on copies, so a copy that reorders neighbours makes "the same scenario" a slightly different
  experiment: `build_scenario(path)` and `build_scenario(graph)` disagreed on `campus` (13 of 30
  nodes had a different neighbour order; 17 of 18 planner x seed cases with 30 agents gave a
  different `RunResult`). Of the two fixes considered in OI-003, keeping the order in `copy()` was
  chosen over sorting the neighbours inside the searches because it changes no existing result: every
  number produced so far came from scenarios built from a map path, and those are untouched. No test
  had to be re-pinned.
- **Affects:** Phase 2: the harness may pass a path, pass a loaded graph, or prepare one environment
  and `Environment.copy()` it for every method; all three give identical runs for the same seed, and
  they may be mixed. Phase 3: the same holds for experiment sweeps. Anyone who replaces the storage
  behind `RoadGraph` must keep this guarantee (`tests/test_graph.py`,
  `test_copy_preserves_node_edge_and_neighbour_order`). The remaining way to change neighbour order
  is a `save_map` / `load_map` round trip of a hand-written map: OI-004.
- **See:** `env/graph.txt`, `sim/scenario.txt`; `tests/test_graph.py`, `tests/test_scenario.py`.

### DD-024 — Two stress maps: `city_grid_tight` (3 x 35) and `city_grid_overfull` (3 x 30)

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 6). Amends DD-022.
- **Decision:** There are two shelter-capacity stress maps, both with the layout of `city_grid` (same
  generator seed 42: the same 100 nodes, 180 roads, 3 corner shelters, 4 exits and 10 bottleneck
  roads); only the shelter capacity and the name differ.
  - `maps/city_grid_tight.json`: every shelter holds **35**, 105 places in total. 100 agents fit
    overall, with 5 places to spare, but any two shelters together hold only 70, so all three must be
    used and the agents cannot all go to the shelter nearest to them. This is the map on which a
    coordinated planner can and should reach **zero** capacity violations with everybody sheltered.
  - `maps/city_grid_overfull.json`: every shelter holds **30**, 90 places in total. 100 agents can
    NOT all be sheltered. This is the map that DD-022 introduced under the name `city_grid_tight`;
    it is kept as the "every shelter fills" edge case.
- **Why:** The old `city_grid_tight` was infeasible for 100 agents: at least 10 could never be
  sheltered, so no admission policy could reach zero violations with full evacuation, and it could
  not show whether coordination works. A stress map needs to be hard but feasible. 35 was chosen as
  a small margin above 100 / 3: measured with independent A* over seeds 0-19 (100 agents), the
  busiest shelter receives 36 to 44 agents in 19 of the 20 seeds, so the nearest shelters overflow in
  19 of 20 runs (`shelter_capacity_violations` 6.2 on average, at most 12) although the map has room
  for everybody. The infeasible map is still useful for testing what happens when every shelter is
  full (queueing outside, refused arrivals), so it is kept under a name that says what it is.
- **Affects:** Phase 1: shelters accept everybody (DD-014), so `city_grid`, `city_grid_tight` and
  `city_grid_overfull` have identical dynamics, run for run; only `shelter_capacity_violations`
  differs (0 / 6.2 / 14.7 on average for independent A*). Phase 2: use `city_grid_tight` with 100
  agents as the target for shelter admission (expected: 0 violations and no loss in the share
  evacuated); on `city_grid_overfull` `pct_evacuated` is capped at 90 % with 100 agents once
  admission is enforced (OI-002), so use it for the full-shelter behaviour, or with 80 to 90 agents.
  Phase 3: both are available for the shelter-capacity experiments.
- **See:** `env/map_generator.txt`, `README.md`; `tests/test_map_generator.py`.

### DD-025 — Space-time A*: a separate function, timing carried by `SpaceTimeResult`

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:**
  - `search/space_time.py` adds `space_time_astar(graph, start, goals, view, params, *,
    reservations, traversal_time, start_time, wait_cost)`. As DD-011 requires, it is a
    separate function and `bfs` / `ucs` / `astar` are unchanged. A state is `(node, t)`.
    A move `(u, t) -> (v, t + T)` is allowed only if the view does not call the road
    blocked (DD-008) and `reservations.can_cross(u, v, t, T)`. That check requires every
    slot `t .. t+T-1` to have room (DD-012). Moves are costed with `edge_cost` (DD-007).
    A wait `(u, t) -> (u, t + 1)` costs `wait_cost >= 0` (DD-026). The heuristic is
    `straight_line_heuristic` to the goals of the search (DD-009). `nodes_expanded` counts
    expanded `(node, t)` states (DD-010).
  - **How the timing travels next to `path`:** the result is a `SpaceTimeResult`, a frozen
    subclass of `SearchResult`. It adds `arrivals[i]` (the clock at which the agent stands
    at `path[i]`), `departures[i]` (the clock at which it enters the road
    `path[i] -> path[i+1]`), `wait_steps`, `start_time` and `search_cost`. `path` never
    repeats a node to express waiting; waiting at `path[i]` is
    `departures[i] - arrivals[i]`. `crossings()` returns `(u, v, start, duration)` for
    every road, which is exactly what the reservation table needs.
  - `cost` keeps its DD-011 meaning: `edge_cost` summed over the roads of the path, the same
    as `path_cost`. The objective that was minimised, including waits, is `search_cost` =
    `cost + wait_cost * wait_steps`.
  - **The state space is finite without a horizon.** Let
    `L = max(start_time, reservations.end_time())`. From `L` on nothing is reserved, and
    the view does not change during a call, so all states `(node, t >= L)` are merged into
    `(node, L)`. The real clock of the cheapest way found to that state is kept. Waits
    are generated only for `t < L`.
- **Why:**
  - A subclass keeps the shared result type, so the metrics and the harness treat every
    planner alike. Separate arrival and departure lists say exactly when the agent stands
    where; with repeated nodes it would take bookkeeping to recover that, and HANDOFF
    warned that repeated nodes break `plan.index`.
  - Keeping `cost` = `path_cost` keeps costs comparable with the Phase 1 planners.
  - The collapse at `L` is exact, not a heuristic cut-off. So "no path" means unreachable
    at any time, and no horizon parameter needs tuning.
  - With an empty table the search is exactly `astar`: the same path and the same
    `nodes_expanded` on every node of `tiny`, `campus` and `city_grid` (tested).
  - An independent Dijkstra over the explicit time-expanded graph confirms optimality on
    random tables (tested).
- **Affects:** Phase 2: `CoordinatedAgent`. Phase 3: unchanged by beliefs. A
  `BeliefWorldView` is passed as `view` like any other.
- **See:** `search/space_time.txt`; `tests/test_space_time.py`.

### DD-026 — The cost of waiting one timestep is the environment's speed

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:** Coordinated agents use `wait_cost = env.speed`: one timestep of waiting
  costs as much as a free road that takes one timestep to cross. `build_scenario(...,
  wait_cost=...)` and `spawn_coordinated_agents(..., wait_cost=...)` can override it.
  Any finite value `>= 0` is valid.
- **Why:** `edge_cost` is in length units and is at least the road length, and a free road
  of length `speed` takes one timestep. With this choice the objective is close to "time
  plus hazard and congestion penalties", so an agent waits for a reserved bottleneck only
  when the detour is longer than the wait. With `wait_cost = 0` agents would wait for ever
  rather than take a slightly longer road. A large `wait_cost` would send them on long
  detours to avoid a one-step wait. Any value `>= 0` keeps the straight-line heuristic
  admissible and consistent.
- **Affects:** Phase 2: the coordinated method's numbers. Phase 3: a candidate parameter
  for the sensitivity experiments, next to `alpha` and `beta`.
- **See:** `search/space_time.txt`, `sim/scenario.txt`.

### DD-027 — Shelter admission: registry in the engine, shelters close on reservations (resolves OI-002)

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:**
  - The methodology's "Shelter / Coordinator" agent is `agents/shelter.py`. There is one
    `ShelterAgent` per shelter, with `reserved + admitted <= capacity`, and a
    `ShelterRegistry` holds them all. Shelter agents do not move. They are not `Agent`
    subclasses and never enter the agent list, because the metrics would count them as
    evacuees.
  - **A shelter closes on reservations.** A coordinated agent reserves a place at its goal
    when it plans. `open_shelters()` offers only shelters with a free place, so later
    agents route to the next-best one (methodology section 4). A reservation is turned
    into a taken place at admission and counted once. It is released when the agent
    replans.
  - **Engine:** `Simulation(..., shelters=None)`. With `None`, the default, the Phase 1
    rule is unchanged: any shelter node ends the journey. With a registry, every `AT_NODE`
    agent standing at a shelter node is considered in the arrivals phase and at
    construction, by ascending id. Such an agent is `ARRIVED` only if
    `registry.admits(id, node)`:
    - admitted where it holds its reservation;
    - **passes through** a shelter where it holds none (it has a place elsewhere);
    - a **walk-in** (no reservation anywhere) is admitted only into a free place.

    A refused agent stays `AT_NODE` (no queue outside). Admission happens in phase 1,
    so an agent that reserves the shelter it stands on is admitted in the next timestep.
  - Agents declare `supports_shelter_admission` (a class attribute: `False` on `Agent` and
    `EvacueeAgent`, `True` on `CoordinatedAgent`). `Simulation` rejects a registry
    combined with an agent that cannot cope with refusal.
  - **The baselines run without a registry.** Shelter admission belongs to the coordinated
    method. For the baselines, `shelter_capacity_violations` keeps measuring how much
    uncoordinated evacuation overfills the shelters.
- **Why:**
  - Closing on reservations rather than on arrivals is what the methodology specifies. It
    also lets an agent know at planning time that its place is safe, so it never has to
    reach a full shelter and turn back.
  - Pass-through is needed because the shortest route to the shelter that still has room
    may cross a full one (tested on a small map in `tests/test_engine.py` and
    `tests/test_coordinated.py`). It is a correctness rule rather than a frequent event:
    on `city_grid_tight` (100 agents, seeds 0-19) no coordinated agent ever stood at a
    shelter without a place there (0 refused admissions measured).
  - A Phase 1 `EvacueeAgent` refused at the end of its plan would wait there for ever with
    no replan reason, so the combination is refused up front. If the baselines were
    given admission, their violations would be 0 by construction and the comparison
    would say nothing.
- **Measured** (`python -m eval.harness`, 100 agents, seeds 0-19, fire):
  - `city_grid_tight`: independent A* has 6.2 violations on average. The coordinated
    method has **0.0**, with 99.4 % evacuated against 99.0 %.
  - `city_grid_overfull`: the coordinated method has 0.0 violations and 89.7 % evacuated.
    90 % is the cap, and the fire strands a few agents.
- **Affects:** Phase 3: experiments that vary the number or capacity of shelters. Shelter
  capacity updates could later travel over the communication bus; today every agent
  reads the registry directly.
- **See:** `agents/shelter.txt`, `sim/engine.txt`; `tests/test_shelter.py`,
  `tests/test_engine.py`, `tests/test_coordinated.py`.

### DD-028 — Coordinated agents: release-then-plan, first-come reservations, replan triggers

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:**
  - The reservation table (`coordination/reservation.py`) holds `(edge_key, t)` slots
    up to the road capacity. It copies the capacities from the map once, so a search never
    reads `graph.capacity`. Nodes are not reserved, because nodes have no capacity
    (DD-004). Both directions share one capacity (DD-001).
  - **Replanning is release, then search, then reserve.** The agent first gives back its
    slots from now on and its shelter place, then searches against everyone else's
    reservations, then reserves every crossing of the new plan and a place at its goal.
  - **First come, first served.** Agents plan in acting order (DD-029), and nothing ever
    takes a slot or a place away from its holder. So the methodology's trigger "a
    higher-priority agent invalidates its reservation" cannot occur, and it is not
    implemented. The trigger "path cost exceeds the original estimate by a margin" is not
    implemented either: plans are already deconflicted, and on the stress maps it would
    only add replanning churn.
  - Implemented triggers, each with its own reason string so that `replans_by_reason`
    stays comparable (DD-017, DD-020):
    - `no_plan`;
    - `off_plan` (a safeguard);
    - `road_blocked`, for ANY remaining road of the plan (the Phase 1 agent looks at the
      next road only);
    - `shelter_closed`, when the agent no longer holds a place at its goal;
    - `off_schedule`, when its departure clock has passed, i.e. it was refused entry.
      That only happens if non-reserving agents share the roads.
  - An attempt that finds every allowed shelter full does not call the planner. It leaves
    `plan_calls`, `replan_events` and `nodes_expanded_total` unchanged, counts in the
    agent's `no_shelter_attempts`, and leaves the agent `STRANDED` until the next retry.
  - The agent tracks its position on the plan with a step index, not `plan.index(node)`.
- **Why:**
  - Releasing first means an agent's own old claims never block its new plan or make its
    own shelter look full.
  - Pre-emption would need a cascade of forced replans for the agents that lose their
    slots, which the methodology does not define. Priority already decides who plans
    first in every timestep, and in particular at clock 0, when everyone plans.
  - Counting no-shelter attempts as planner calls would inflate `plan_calls` and lower
    `mean_nodes_expanded_per_search` without any search having run.
  - **Measured:** in every coordinated run on `city_grid_tight` (seeds 0-5, tested) no
    agent was ever refused entry. Every agent that never replanned arrived exactly at its
    planned arrival time, and the only replans were `road_blocked` ones.
- **Affects:** Phase 3: with beliefs, `road_blocked` fires on believed blockages. A mixed
  population (coordinated plus independent agents) works but produces `off_schedule`
  replans.
- **See:** `agents/coordinated.txt`, `coordination/reservation.txt`;
  `tests/test_coordinated.py`, `tests/test_reservation.py`.

### DD-029 — The coordinated scenario, priority ordering and vulnerable agents

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:**
  - `build_scenario` gains four parameters. All have defaults, and the defaults give
    exactly the Phase 1 scenarios (tested):
    - `order_key=None`;
    - `coordinated=False`;
    - `vulnerable_share=0.0`;
    - `wait_cost=None`.
  - `coordinated=True` builds the coordinated method on the same map, fire and start
    nodes. `spawn_coordinated_agents` shares the single `rng.integers` draw of
    `spawn_agents`. The scenario has:
    - `CoordinatedAgent`s that share one `ReservationTable` and one `ShelterRegistry`;
    - `Simulation(shelters=registry)`;
    - unless `order_key` is given, `coordination.priority.PriorityOrder` as the acting
      order.

    It requires `planner="astar"` and `replan=True`. The `RunResult.planner` label is
    `"coordinated"`, and `PLANNERS` is unchanged.
  - `PriorityOrder` follows the methodology literally: proximity to the hazard first, then
    mobility class, vulnerable first. Proximity is the straight-line distance to the
    nearest end of a road the view reports as hazardous, so the hazard is read through a
    `WorldView`. Ties go to the lower `agent_id` (DD-012). `vulnerable_first` (mobility
    class only) is provided too.
  - `vulnerable_share` marks agents as `mobility_class` 1 using a THIRD random stream,
    `mobility_rng(seed)` = child 2 of `SeedSequence(seed).spawn(3)`. The first two
    children equal `scenario_rngs` (tested), so no existing scenario changes (DD-015).
  - Agents get the road timing as a `TraversalTimes` (a copy of `env.traversal_time` for
    every road), never the `Environment` (DD-016).
- **Why:**
  - A flag keeps one entry point. The CLI (`--coordinated`), the harness and the tests
    build every method the same way, which guarantees identical scenarios.
  - Priority ordering is exactly the `order_key` hook that Phase 1 prepared.
  - Without some vulnerable agents, mobility class could not affect anything.
- **Affects:** Phase 3: further random streams must be children 3, 4, ... of the same
  `SeedSequence` (`spawn(4)` and up), never redraws of the first three.
- **See:** `sim/scenario.txt`, `coordination/priority.txt`; `tests/test_scenario.py`,
  `tests/test_priority.py`.

### DD-030 — The evaluation harness is `eval/harness.py`, extending `quick_compare`

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:** The harness imports `METHODS`, `COLUMNS`, `ComparisonRow`, `Stat`, `_stat`
  and `split_replans` from `eval/quick_compare.py` and extends them, as DD-019 allows ("or
  move them to `eval/harness.py`"):
  - `Method(label, planner, replan, coordinated)` covers the four baselines plus
    `coordinated`;
  - `COLUMNS` is the ten columns, same keys and meanings, plus `exposure`
    (`mean_exposure`) and `mean_cong` (`mean_congestion`);
  - `HarnessRow` subclasses `ComparisonRow`;
  - `run_all` returns the per-seed results;
  - `--methods` selects a subset and `--json` writes the rows.

  `eval/quick_compare.py` itself is unchanged.
- **Why:**
  - The Phase 1 tests pin `quick_compare`'s four methods and ten columns. Extending in a
    new module keeps those tests and the Phase 1 table valid.
  - Reusing the same loop, statistics and column definitions keeps the numbers
    comparable. For the four baselines the ten shared columns equal `quick_compare`'s
    exactly (tested).
  - DD-020 (`replans` without `no_plan`) and DD-021 (no ranking by `peak_congestion`) are
    kept.
- **Affects:** Phase 3: add parameter sweeps on top of `run_all` / `compare`, and new
  methods (for example a belief-based coordinated method) as further `Method`s.
- **See:** `eval/harness.txt`; `tests/test_harness.py`.

### DD-031 — No new `Action` type in Phase 2

- **Date / author:** 2026-10-11, Ratul (Phase 2)
- **Decision:** Phase 2 adds no `Action` subclass. The coordinated agent's whole repertoire
  is `Move` (at the planned departure clock) and a deliberate `Wait` (until then).
  Reserving, releasing and taking a shelter place are bookkeeping on shared coordination
  objects, done in `decide()`. They are not actions on the world. Admission is decided by
  the engine through the shelter registry. Phase 3 of `Simulation.step()` is therefore
  unchanged.
- **Why:** HANDOFF's extension point says how to add an action if one is needed: a frozen
  subclass plus a branch in phase 3 of `step()`. None of the Phase 2 behaviour changes
  the world in a way the engine would have to carry out. An unused action type would add
  an engine branch that nothing exercises.
- **Affects:** Phase 3: `Broadcast` (communication) and `ClearRoad` (responders) remain
  the first new actions. Follow HANDOFF section 5 for them.
### DD-032 — Bayesian uncertainty model and likelihood weighting

- **Date / author:** 2026-10-11, Tarun (Phase 3)
- **Decision:** Implement a transparent Bayesian Network and Likelihood Weighting inference
  in `uncertainty/bayes_net.py` using NumPy without large third-party probabilistic libraries.
  Models prior blockage risk, neighboring hazard spread influences, noisy sensor observations,
  and high-fidelity responder reports. Provides both exact analytical posteriors and particle-based
  likelihood weighting.
- **Why:** Keeps the implementation fast, transparent, reproducible, and self-contained within
  the project virtual environment.
- **Affects:** Phase 3 belief-based planning (`BeliefWorldView`), observation updates, and experiments.
- **See:** `uncertainty/bayes_net.txt`, `tests/test_bayes_net.py`.

### DD-033 — BeliefWorldView satisfies WorldView protocol without hidden-state peeking

- **Date / author:** 2026-10-11, Tarun (Phase 3)
- **Decision:** Implement `BeliefWorldView` adhering to the frozen `WorldView` protocol
  (`risk`, `congestion`, `is_blocked`). `risk(u, v)` returns the posterior probability of blockage,
  `is_blocked(u, v)` evaluates whether risk exceeds `block_threshold`, and `congestion(u, v)` returns
  believed congestion. Queries are strictly canonicalized via `edge_key(u, v)` to guarantee symmetry.
  The view never peeks at hidden environment hazard or occupancy.
- **Why:** Fulfills DD-006: planning algorithms accept a different view without altering search code.
- **Affects:** Planners (`astar`, `space_time_astar`, `bfs`, `ucs`) when run under uncertainty.
- **See:** `search/world_view.txt`, `tests/test_belief_view.py`.

### DD-034 — Observation extended with backward-compatible defaults

- **Date / author:** 2026-10-11, Tarun (Phase 3)
- **Decision:** Add optional fields to `Observation` (`observed_edges`, `sensor_reports`,
  `responder_reports`, `messages`), all defaulted to empty tuples `()`.
- **Why:** Preserves 100% backward compatibility with Phase 1 and Phase 2 constructors
  `Observation(time, node)` while delivering sensing and comms in Phase 3.
- **Affects:** `agents/base.py`, `sim/engine.py`.
- **See:** `agents/base.txt`.

### DD-035 — Communication bus, delivery timing (t -> t+1), and RNG isolation

- **Date / author:** 2026-10-11, Tarun (Phase 3)
- **Decision:** Messages broadcast during timestep `t` are buffered and delivered in agent observations
  at timestep `t + 1`. Transmission is constrained by a local Euclidean communication radius, and
  packet loss is sampled using dedicated RNG child stream 3 (`comms_rng`).
- **Why:** Preserves the DD-012 timestep order (no instantaneous global information leaks) and maintains
  RNG stream independence (DD-005, DD-015, DD-029).
- **Affects:** `comms/bus.py`, `sim/engine.py`, `sim/scenario.py`.
- **See:** `comms/bus.txt`, `tests/test_comms.py`.

### DD-036 — Responder agents and ClearRoad engine dispatch

- **Date / author:** 2026-10-11, Tarun (Phase 3)
- **Decision:** Add frozen `Action` subclasses `ClearRoad(target)` and `Broadcast(message)`.
  The simulation engine executes `ClearRoad` in Phase 3 by calling `HazardModel.clear(graph, u, v)`.
  Responder agents are spawned using independent RNG child stream 4 (`responder_rng`).
- **Why:** Agents never directly mutate the world (DD-016). Hazard clearing is carried out by
  the engine through the verified environment hazard model.
- **Affects:** `agents/responder.py`, `sim/engine.py`, `sim/scenario.py`.
- **See:** `agents/responder.txt`, `tests/test_responder.py`.

### DD-037 — Belief quality evaluation metrics

- **Date / author:** 2026-10-11, Tarun (Phase 3)
- **Decision:** Measure belief accuracy using `evaluate_belief_accuracy` (`eval/belief_metrics.py`),
  calculating true positives, false positives, false negatives, precision, recall, accuracy, and F1
  by comparing `BeliefWorldView.is_blocked` against `Environment.is_blocked`.
- **Why:** Distinguishes evacuation success from belief fidelity.
- **Affects:** `eval/harness.py`, `eval/belief_metrics.py`.
- **See:** `eval/belief_metrics.txt`.

### DD-038 — Responders are not evacuees (bug fix in the engine's accounting)

- **Date / author:** 2026-10-12, Aridhya (Phase 3 addendum)
- **Decision:** `Agent` gets a class attribute `counts_as_evacuee: ClassVar[bool] = True`;
  `ResponderAgent` sets it to `False`. In `Simulation`:
  - `done` waits for the evacuees only (a run that has agents but no evacuee still lasts
    `max_steps`, as before);
  - only an evacuee becomes ARRIVED at a shelter node, at construction, on arrival and
    through a shelter registry;
  - the `MetricsCollector` is built with the evacuees' ids, and exposure and wait steps are
    recorded for evacuees only, so a `RunResult` describes the evacuees;
  - new read-only property `evacuees`. `agents`, `StepSummary` and the trace still contain
    every agent.
- **Why:** This was a measurement bug, found by running the harness before writing the
  experiments. The engine treated the two responders of the `responder` method as evacuees
  that never arrive:
  - `pct_evacuated` was `100 * n / (n + 2)` at best: 98.0 (0.0) with 100 agents on
    `city_grid_tight`, seeds 0-4, where the same evacuees without responders reached 100.0;
  - every run lasted `max_steps` (300) instead of about 20 timesteps;
  - each idle responder added one wait step per timestep: 716.6 wait steps against 116.6
    for the same evacuees without responders (exactly 2 x 300 more);
  - a responder that walked over a shelter node was marked ARRIVED there, took a place in
    `shelter_loads` and stopped working.

  The numbers of the `responder` row said nothing about the evacuation. A class attribute
  follows the precedent of `supports_shelter_admission` (DD-027) and keeps the engine free
  of `isinstance` checks on agent classes.
- **Affects:** Frozen interfaces (rule g): `Agent` (additive attribute), `Simulation.done`,
  `Simulation.result()` and what the engine feeds to the metrics, for runs WITH responders
  only. Runs without responders are bit-for-bit unchanged: the 797 Phase 1 and 153 Phase 2
  tests pass untouched. One Phase 3 test asserted the old count (`n_agents == 6` for 4
  evacuees and 2 responders) and now asserts 4. The harness row `responder` changed: without
  sensors it now equals the `belief` row exactly (the responders have no targets and do
  nothing). Any future non-evacuee agent (a coordinator, a drone) sets the same attribute.
- **See:** `sim/engine.txt`, `agents/base.txt`, `agents/responder.txt`;
  `tests/test_sensing.py` (responders are not evacuees).

### DD-039 — Sensor noise: one keyword, noisy road sensors and a per-road Bayes filter

- **Date / author:** 2026-10-12, Aridhya (Phase 3 addendum)
- **Finding that made it necessary:** Phase 3 delivered the pieces of the uncertainty model
  (`BayesNetParams`, `RoadBeliefNetwork`, `SensorReport`, `BeliefWorldView`,
  `Observation.sensor_reports`) but nothing connected them. No code produced a
  `SensorReport`, no code called `BeliefWorldView.set_risk` and no simulation code
  instantiated `RoadBeliefNetwork`. With `build_scenario(..., belief_view=True)` all agents
  shared one view that stayed at its defaults for the whole run: risk 0.05 on every road,
  nothing blocked. A "belief" agent therefore never replanned and queued at a blocked road
  for ever, like a static-route agent (on `campus`, 150 agents, seed 3: 80 % evacuated and
  8994 wait steps, against 100 % and 94 for independent A*). Sensor noise could not be set
  because there were no sensors.
- **Decision:**
  - **One keyword.** `build_scenario(..., sensor_noise: float | None = None)`. `None` builds
    no sensors and gives exactly the scenario built before (tested for belief, belief with
    responders and belief with coordinated agents). A number needs `belief_view=True`.
  - **Definition of sensor noise:** the probability that a road sensor gives the wrong
    answer, whatever the true state. `sensor_true_positive = 1 - noise` and
    `sensor_false_positive = noise` in `BayesNetParams` (`uncertainty.sensing.noise_params`).
    Range [0, 0.5]: 0 is a perfect sensor, at 0.5 a report carries no information. The same
    rates generate the reports and interpret them (a calibrated model).
  - **Sensors** (`SensorNetwork`): one blocked / not-blocked sensor on every road, read once
    per timestep, independent across roads and timesteps, from the stream `sensor_rng(seed)`
    (child 5 of the scenario's `SeedSequence`).
  - **Belief update** (`BeliefTracker`): a Bayes filter per road. Prior = the larger of the
    previous belief and `RoadBeliefNetwork.prior_prob(k)` with `k` = the neighbouring roads
    believed blocked, clipped to `[prior_blocked, 1 - prior_blocked]`; posterior =
    `RoadBeliefNetwork.likelihood_weighting` (500 particles, stream `inference_rng(seed)`,
    child 6) given the report of this timestep; written with `BeliefWorldView.set_risk`.
  - **One shared belief.** The filter updates the single view that `build_scenario` already
    shared between all agents (a fusion centre).
  - **Engine hook.** `Simulation(sensing: BeliefSensing | None = None)`: `sensing.observe(env)`
    runs at the start of phase 2, before the acting order, and its reports are delivered as
    `Observation.sensor_reports` (the field Phase 3 had prepared; the responder reads it).
- **Why:**
  - Evidence has to accumulate over timesteps. With the prior of 0.05, one "blocked" report
    at noise 0.1 gives a posterior of 0.32: with a memoryless update no road without blocked
    neighbours would ever be believed blocked, and nothing would ever be believed blocked.
  - Old reports must not be treated as evidence about a state that has changed. Pooling all
    reports of a road fails for perfect sensors: a road that becomes blocked has "not
    blocked" and "blocked" reports that contradict each other with certainty. A filter that
    carries the belief forward handles both; the clip keeps the newest report able to move it
    (roads catch fire, responders clear them).
  - The spread term is a floor under the prior (`max`), not an increment added at every
    timestep. Measured on `city_grid_tight`, seeds 0-4, with the increment version: at noise
    0.2 the filter believed 78 to 116 roads blocked after 20 timesteps when 10 to 50 were,
    and at noise 0.3 it believed 150 to 169, on the way to the whole map. With the floor the
    numbers are 34 to 71 and 38 to 83.
  - Likelihood weighting, not the exact posterior, because the methodology names it
    (section 5); it gets its own stream so that it cannot disturb any other (DD-015).
  - A shared belief is what the Phase 3 wiring already had, needs no change to
    `EvacueeAgent` or `CoordinatedAgent` (frozen), and is the limit of the methodology's
    communication model in which every report reaches everybody (the scenario default is an
    unlimited radius and no loss).
- **Affects:** Frozen interfaces (rule g), all additive with defaults: `build_scenario`
  (`sensor_noise`), `Simulation` (`sensing`), `sim.scenario` (`sensor_rng`,
  `inference_rng`). Experiments: the belief-based methods are run with sensors. The harness
  methods `belief` and `responder` are unchanged and still run WITHOUT sensors (OI-005).
  Not modelled, and left for later work: per-agent beliefs, a perception radius, direct
  observation of the road an agent stands at, evidence carried by the communication bus,
  belief about congestion, responder reports in the belief (OI-006).
- **See:** `uncertainty/sensing.txt`, `sim/scenario.txt`, `sim/engine.txt`;
  `tests/test_sensing.py`.

### DD-040 — The four sweeps of the experiments

- **Date / author:** 2026-10-12, Aridhya (Phase 3 addendum)
- **Decision:** `eval/experiments.py` runs four one-factor sweeps around one base scenario
  (`city_grid_tight`, 100 agents, fire, one random ignition, 300 timesteps at most), each
  over the seeds `0 .. N-1` (default 20), with the methods `static`, `astar`, `coordinated`,
  `belief` and `responder` of the harness registry:
  - **agent count:** 50, 100, 150, 200 on `city_grid_tight`;
  - **hazard spread rate:** fire `spread_prob` 0.05, 0.10, 0.15, 0.20; the fire preset with
    only that field replaced, passed as `hazard_params`;
  - **map size:** generated grids 6x6, 8x8, 10x10, 14x14 with one agent per node, three
    shelters of capacity `ceil(1.05 * agents / 3)` each (total capacity about 105 % of the
    agents, never less), and exits and capacity-2 roads in the density of `city_grid`
    (generator seed 42). The maps are written to `<out>/maps/`, never to `maps/`;
  - **sensor noise:** 0.0, 0.1, 0.2, 0.3, 0.4 for `belief` and `responder`; `astar` and
    `coordinated` are run once and repeated as flat reference lines.

  In the first three sweeps the belief-based methods run with sensor noise 0.1. Runs are
  built with the same `build_scenario` call as `harness.run_one` and aggregated with
  `harness.aggregate`. `--quick` is a smoke run and is never published.
- **Why:**
  - The four factors are the ones methodology section 8 lists. One factor at a time keeps
    the full run at about 6 minutes and every plot readable.
  - `city_grid_tight` is the map on which coordination has a measurable effect (DD-024);
    keeping its 105 places while the agent count grows shows what each method does when the
    shelters are too small, which is the point of the 150 and 200 agent runs.
  - The map-size rule keeps the pressure on the shelters constant (about 105 %) so that the
    sweep varies scale and not tightness; at 10x10 it reproduces `city_grid_tight` exactly
    (tested), which ties the sweep to the other three.
  - Without sensors a belief-based method is the stub described in DD-039, so it needs some
    noise level outside the noise sweep. 0.1 is close to the default sensor of
    `BayesNetParams` (0.85 / 0.05) and is a point of the noise sweep, so the same runs
    appear in all four sweeps (agent count 100, spread 0.10, 10x10, noise 0.1) as a check.
  - Results are published by an explicit `--publish`, so that a test, a quick run or a
    partial run cannot overwrite the tracked files in `docs/results/`.
- **Affects:** `docs/results/` (the published numbers and plots). Later experiments: add a
  sweep as one more branch of `build_sweep`; add a method by adding it to the harness
  `REGISTRY` and to `METHOD_LABELS` / `METHOD_STYLE`. Not swept: `alpha` / `beta`,
  `wait_cost`, number of ignitions, hazard type, communication radius and loss, number of
  responders.
- **See:** `eval/experiments.txt`, `docs/results/README.md`; `tests/test_experiments.py`.

### DD-041 — Belief accuracy is scored at the end of the evacuation

- **Date / author:** 2026-10-12, Aridhya (Phase 3 addendum)
- **Decision:** For a belief-based run the experiments report precision, recall and F1 of
  "believed blocked" (`BeliefWorldView.is_blocked`) against "blocked", over all roads, with
  the counts and formulas of `eval/belief_metrics.py`. They are taken once per run, at the
  last timestep in which an evacuee reached a shelter. The belief is the view after that
  timestep's update; the truth is the blocked set at the start of that timestep, which is
  what the sensors measured. The scores are averaged over the evacuee agents (all of which
  share one view today). `score_blocked_beliefs(edges, truly_blocked, view)` was added to
  `eval/belief_metrics.py` for this; `evaluate_belief_accuracy` calls it and is unchanged.
- **Why:**
  - In a run in which everybody arrives, this is the final timestep of the run, the natural
    "end of the run".
  - A run with a stranded agent lasts 300 timesteps. By then the fire has blocked every road
    and every road is believed blocked, so precision, recall and F1 are 1.0 whatever the
    sensor noise (measured: `campus`, 150 agents, seed 3, noise 0.4). Such runs are more
    frequent at high noise, so scoring at the very end would make accuracy seem to improve
    with noise.
  - Scoring against the state after the last hazard step would count every road that became
    blocked in that step as missed: with perfect sensors recall was 0.80 to 0.95 instead of
    1.0 (measured, `city_grid_tight`, seeds 0-4).
- **Affects:** The `belief_*` columns of the experiment files and the F1 plot. If agents get
  their own beliefs later, the per-agent average becomes meaningful without changing the
  definition.
- **See:** `eval/experiments.txt` (THE METRICS), `eval/belief_metrics.txt`;
  `tests/test_experiments.py`.

### DD-042 — The replay website replays recorded runs; it does not simulate in the browser

- **Date / author:** 2026-10-17, Aridhya (after Phase 3, for the presentation)
- **Decision:** The demo website is a static page, `web/index.html`, served from the project
  folder by `python -m web.serve` (standard library only). It shows runs recorded with the
  project's own `build_scenario` and `Simulation.run(record_trace=True)` by
  `web/export_runs.py` and stored in `web/runs.json`: `city_grid_tight`, 50 / 100 / 150
  agents, seeds 3 / 7 / 11, and the methods independent A*, coordinated and belief (sensor noise
  0.1). The browser only draws frames. The 20-seed averages on the page are copied by hand from
  `docs/results/agent_count.csv`, and the plots are the PNG files of `docs/results/`.
- **Why:**
  - A JavaScript copy of the planners would be a second implementation that could disagree with
    the Python one; replaying real traces cannot. Seed 7 with 100 agents shows the same
    numbers as `python -m sim.run` (independent A*: mean 9.1, worst 32, 129 wait steps, 5 over
    capacity; coordinated: mean 5.6, worst 13, 3 wait steps, 0 over).
  - A simulator is seeded, so exporting again gives a byte-identical `runs.json`
    (`tests/test_web.py` checks this for one run), and the page works offline.
  - The server is rooted at the project folder so that the page reads the plots in
    `docs/results/` and no copy can go stale. It is bound to 127.0.0.1.
  - A run is one example. The page says so, shows the averages next to it, and keeps seed 11,
    in which the coordinated method shelters 88 of 100 because the fire closes roads on agents
    still travelling, rather than hiding it.
- **Affects:** Nothing in the simulator or the experiments; `web/` only reads them. If the
  simulator changes, run `python -m web.export_runs` again and run `pytest`; if the experiments
  are run again, copy the new averages into the `AVG` table of `web/index.html`.
- **See:** `web/export_runs.txt`, `web/serve.txt`, `web/README.txt`, `tests/test_web.py`.

## Open items

Status of each item is given in its entry: OI-001, OI-002 and OI-003 are resolved; OI-004,
OI-005 and OI-006 are open.


### OI-001 — Order of "leave" and "enter" within one timestep

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 2)
- **Status:** RESOLVED on 2026-10-10 by DD-012 (Phase 1, step 4). The original text is kept below.
- **Question:** Within one timestep, do all agents that finish a road leave it (`leave_edge`) before any
  agent tries to enter (`enter_edge`), or are leave and enter interleaved agent by agent? With
  leave-then-enter, an agent can take the slot freed in the same timestep and a full road still lets a
  steady stream through; with interleaving, the outcome depends on agent order. The `Environment` applies
  the calls in the order it receives them and takes no position.
- **Related questions to settle at the same time:** whether hazards advance (`Environment.step`) before
  or after agents move in a timestep; whether the timestep in which an agent leaves a road still counts
  toward that road's occupancy; what happens to an agent that is on a road when it becomes blocked.
- **Why it matters / affects:** Phase 1 (simulation engine, congestion metrics). Phase 2: the reservation
  table must reserve exactly the timesteps in which the simulation counts an agent on a road, otherwise
  plans that are valid in the table are refused entry in the simulation (or the reverse). Record the
  outcome here as a new DD entry and update `env/environment.txt`.

### OI-002 — Shelter admission in the engine

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 4)
- **Status:** RESOLVED on 2026-10-11 by DD-027 (Phase 2): shelters close on reservations; with a
  `ShelterRegistry` the engine admits an agent only where it holds its place, lets it pass
  through every other shelter and admits walk-ins only into free places; the baselines keep
  the Phase 1 rule. The original text is kept below.
- **Original status:** open; for Phase 2 (shelter agent).
- **Question:** In Phase 1 arriving at any shelter node ends the journey (DD-014), also at a shelter the
  agent only passes through on its way to another one, which can happen once `goals` is restricted to
  the open shelters. Phase 2 has to decide what the engine does when an agent reaches a full or closed
  shelter (refuse and let it replan, let it pass through, queue outside), and whether a shelter closes
  on arrivals or on reservations.
- **Why it matters / affects:** Phase 2 (shelter agent, `shelter_capacity_violations`), Phase 3
  (experiments that vary the number of shelters).

### OI-003 — `RoadGraph.copy()` does not preserve neighbour order

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 5)
- **Status:** RESOLVED on 2026-10-10 by DD-023 (Phase 1, step 6): `RoadGraph.copy()` now keeps the
  neighbour order (the `copy.deepcopy` fix suggested below), so `build_scenario(path)`,
  `build_scenario(graph)` and a copied environment give identical runs. No pinned result changed. The
  workaround is no longer needed. The original text is kept below.
- **Original status:** open; not fixed in step 5 because `env/graph.py` is a Phase 1 interface that
  other code and tests rely on; found while writing `sim/run.py`.
- **Question:** `RoadGraph.copy()` uses `networkx.Graph.copy()`, which re-inserts the edges and so
  lists the neighbours of some nodes in a different order from the original (13 of 30 nodes on
  `campus.json`). The searches break ties between equal-cost routes by neighbour order, so
  `build_scenario(path, ...)` and `build_scenario(load_map(path), ...)` (which copies the graph) can
  choose different, equally good routes for the same seed: for `campus`, 30 agents, seed 3,
  `mean_congestion` came out 0.2267 versus 0.2257 although every other metric was equal. Both are
  deterministic, but they are not the same experiment. A fix would be to copy with
  `copy.deepcopy(self._g)`, which keeps the order exactly (checked), or to make tie-breaking
  independent of insertion order (for example sorted neighbours in the searches). Either changes some
  existing results, so decide it deliberately.
- **Workaround in use:** `sim/run.py` and `eval/quick_compare.py` always pass the map PATH to
  `build_scenario`, so the CLI, the comparison table and `build_scenario("maps/x.json", ...)` agree.
  Compare numbers only within one way of building scenarios.
- **Why it matters / affects:** Phase 2: the harness must either pass paths or prepare one
  environment and `Environment.copy()` it for every method, but not mix the two; copying an
  environment for each method gives all methods the same neighbour order, which is fine. Phase 3: same.
- **See:** `env/graph.txt`, `sim/scenario.txt`.

### OI-004 — `save_map` -> `load_map` can change the neighbour order of a hand-written map

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 6; found while fixing OI-003)
- **Status:** open; documented, not fixed. Nothing in the project is affected today.
- **Question:** `RoadGraph.edges()` lists the roads grouped by their first endpoint (networkx order),
  which is the order in which the roads were added only for maps produced by `save_map` or by the grid
  generator. `save_map` writes the roads in `edges()` order, so loading the written file re-inserts
  them in a different order from the original whenever the original map file listed its roads in
  another order: the neighbours of 1 of 8 nodes on `tiny` and 13 of 30 on `campus` come out
  reordered. The map content is unchanged (`map_to_dict` is equal), but equal-cost ties can then break
  differently, exactly the effect of OI-003. The grid maps (`city_grid` and its two variants) and any
  map that has been through `save_map` once are fixed points and are not affected. Possible fixes:
  make `save_map` write the roads in an order that reproduces every node's neighbour order (such an
  order always exists and equals `edges()` for the maps that are already stable), or make the
  searches independent of neighbour order (sorted neighbours), which would change existing results.
- **Workaround in use:** do not rewrite `maps/tiny.json` or `maps/campus.json` with `save_map`. To
  hand an identical scenario to several methods, use the map path, `RoadGraph.copy()` or
  `Environment.copy()` (all exact, DD-023), not a saved-and-reloaded file.
- **Why it matters / affects:** Phase 2 and Phase 3 if they save modified versions of the
  hand-written maps (for example a campus variant with other shelter capacities) and expect the runs
  to match the original apart from the intended change. Generated grid maps are safe.
- **See:** `env/graph.txt` (LIMITATIONS).

### OI-005 — The harness methods `belief` and `responder` run without sensors

- **Date / author:** 2026-10-12, Aridhya (Phase 3 addendum; found while checking the harness)
- **Status:** open; documented, not changed.
- **Question:** `eval.harness` builds its `belief` and `responder` methods with
  `belief_view=True` and nothing else, so nothing updates the belief (DD-039): the `belief`
  row is a static-route agent that never sees a blocked road (on `city_grid_tight`, 100
  agents, seeds 0-19: 97.0 % evacuated and 1024 wait steps, against 99.0 % and 133 for
  independent A*), and the responders of the `responder` row have no targets. The harness
  was left as it is so that no existing result changes; `eval.experiments` runs both methods
  with sensors. Should `python -m eval.harness` get a `--sensor-noise` option, or should the
  two methods default to sensors?
- **Why it matters / affects:** Anyone who quotes the harness rows for `belief` or
  `responder` is quoting the behaviour without sensors. Use `docs/results/` for those
  methods.
- **See:** `eval/harness.txt` (LIMITATIONS), DD-039.

### OI-006 — What the belief model and the responders still leave out

- **Date / author:** 2026-10-12, Aridhya (Phase 3 addendum)
- **Status:** open; documented, not changed.
- **Question:** The methodology (sections 2, 5 and 6) describes more than the code does:
  - every agent has its own belief, senses only within a perception radius, and collapses
    its belief when it observes a road directly. The code has one shared belief fed by
    sensors on every road (DD-039);
  - evidence travels by local broadcast with message loss. The bus exists and delivers
    messages, but no evacuee reads them and no evidence is merged from them, so
    `comms_radius` and `comms_loss` change nothing that is measured;
  - responders are meant to resolve blockages and report them. They take every raw
    "blocked" sensor report as a target (false alarms included), their initial target list
    is empty under fire and flood, and their `ResponderReport` broadcast is read by nobody
    (`agents/responder.txt`);
  - `PriorityOrder` treats a road as hazardous when `risk > 0`. With a belief view nearly
    every road has a positive risk, so the order degenerates to agent id for a belief-based
    coordinated scenario; such a method is also not in the harness registry, and a
    coordinated scenario cannot contain responders (no shelter admission support).
- **Why it matters / affects:** The experiments measure the belief-based methods as they
  are. Their results say little about decentralised belief, about communication, or about
  the coordinated planner under uncertainty.
- **See:** `uncertainty/sensing.txt`, `agents/responder.txt`, `eval/experiments.txt`
  (LIMITATIONS).
