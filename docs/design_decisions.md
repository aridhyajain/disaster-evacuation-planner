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
