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
  blocked above threshold") uses `block_threshold`; the responder agent uses `clear`. Phase 3: the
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

## Open items

### OI-001 — Order of "leave" and "enter" within one timestep

- **Date / author:** 2026-10-10, Aridhya (Phase 1, step 2)
- **Status:** open; to be decided when the simulation step is written (Phase 1, simulation engine).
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
