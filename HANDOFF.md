# HANDOFF

One section per phase (AGENTS.md rule h): what works, how to run it, the interfaces, known issues.
Changes to a frozen interface are recorded here and in the affected `.txt` docs (rule g).

## Phase 1

Author: Aridhya. Status: complete (step 6, 2026-10-10). The interfaces listed in section 3 are frozen
from here on.

### 1. What works

- **Road network and maps.** `RoadGraph` (undirected, per-road length, capacity, hazard, occupancy), a
  validated JSON map format with loader and saver, a seeded grid-map generator, and five sample maps:
  `tiny`, `campus`, `city_grid`, `city_grid_tight`, `city_grid_overfull`.
- **Hazard.** A seeded, synchronous spread model with presets for fire, flood and earthquake; a road is
  blocked when its level reaches the block threshold.
- **Environment.** The true world state: clock, traversal times, hard road capacity, enter / leave rules,
  and an exact `copy()` (same hazard future, same neighbour order).
- **Planning.** The cost function `length * (1 + alpha * congestion) * (1 + beta * risk)` and three
  planners with one signature: BFS, UCS and A* (straight-line heuristic to the goals of the search).
  Planning reads the world only through a `WorldView`.
- **Agents.** The `Agent` base class (perceive / decide / act) and the `EvacueeAgent`, which plans,
  follows its route, replans when its next road is blocked, and retries when it is cut off.
- **Simulation.** A deterministic five-phase timestep loop with invariant checks, a scenario builder
  (one seed, two independent random streams) and a trace for the visualiser.
- **Metrics.** A `RunResult` per run: share evacuated, evacuation times, waiting, congestion, shelter
  loads and capacity violations, replans, nodes expanded, hazard exposure.
- **Baselines.** BFS, UCS, independent A* and static routes all run today, as settings of the same agent.
- **Tools.** A command line for one run (`python -m sim.run`: summary, JSON, PNG, GIF, interactive
  animation), a multi-seed comparison (`python -m eval.quick_compare`), and a visualiser.
- **Tests.** 797 pytest tests, deterministic, 10 to 25 seconds on a laptop. They include a check that
  every `.py` file has its `.txt` doc and a check of rules (c) and (d) (no global random state, no
  module-level mutable containers).

### 2. How to run

All commands are run from the repository root with the project virtual environment active. The same
commands, with the full option table, are in [README.md](README.md).

**Setup** (once):

```bash
python -m venv venv
```

Activate it (`venv\Scripts\activate` on Windows, `source venv/bin/activate` on macOS / Linux), then:

```bash
pip install -r requirements.txt
```

Without activating, call the interpreter directly: `venv/Scripts/python.exe` on Windows, `venv/bin/python`
on macOS / Linux.

**Tests:**

```bash
python -m pytest
```

Expect `797 passed` in 10 to 25 seconds and no warnings. Run it twice if in doubt: the suite is
deterministic. No window opens.

**A single run:**

```bash
python -m sim.run --map campus --agents 50 --seed 1
```

Expect a summary that begins with the scenario and ends with the metrics. For this command:

```
Disaster evacuation run
  map        campus  (30 nodes, 49 roads, 2 shelter(s))
  hazard     fire: spread_prob 0.1, growth_rate 0.1, block_threshold 0.7, 1 ignition(s)
  planner    astar, replanning on
  run        seed 1, 50 agents, max 300 steps, cutoff 300
Results
  evacuated              50/50 (100.0 %), before cutoff 100.0 %
  evacuation time        mean 2.9, worst 6  (timesteps)
  stranded at the end    0
  waiting                15 wait steps in total, at most 6 agents at once
  congestion             peak 1.00, mean 0.36
  shelters (load/cap)    shelter_main_gate 25/60  shelter_sports_ground 25/200
  capacity violations    0 agents beyond capacity
  planning               50 planner calls, 0 replans (none)
  search effort          212 nodes expanded, mean 4.2 per search
  hazard exposure        mean 0.06 per agent
  steps run              7
```

The same seed always prints the same numbers. Exit code 0; 2 for bad arguments; 1 if an output file
cannot be written.

**Animation** (the only command that opens a window):

```bash
python -m sim.run --map tiny --agents 10 --animate
```

Expect the summary, then a matplotlib window ("Figure 1") that plays the run; the command returns when
the window is closed.

**GIF, PNG and JSON** (no display needed):

```bash
python -m sim.run --map city_grid_tight --agents 100 --seed 7 --gif outputs/tight_seed7.gif
python -m sim.run --map campus --agents 50 --seed 1 --png outputs/campus_final.png --json outputs/campus.json
python -m sim.run --map city_grid --agents 100 --seed 6 --gif outputs/long_run.gif --gif-step 10
```

Expect the summary followed by one `wrote <path>` line per file. The first command takes about 10
seconds (33 frames) and shows shelter `r9c0` at `40/35` in red: 5 agents beyond capacity. The third is a
run that lasts the full 300 timesteps because the fire cuts some agents off; `--gif-step 10` keeps every
tenth timestep, so it takes about 12 seconds instead of 90.

**Comparison of the methods:**

```bash
python -m eval.quick_compare --map city_grid_tight --agents 100 --seeds 20
```

Expect one header line and a table with one row per method (`bfs`, `ucs`, `astar`, `static`) and ten
columns of `mean (std)` over seeds 0 to 19, in about 6 seconds. These are the numbers the Phase 2
planner has to beat on the stress map:

```
method       %evac     mean_t     worst_t      wait_steps    max_wait   cap_viol     replans       no_plan   stranded    nodes_exp
bfs     98.6 (4.7)  6.3 (0.7)  18.1 (3.4)    134.2 (47.0)  17.8 (4.1)  6.0 (3.8)  5.1 (13.3)  79.4 (268.9)  1.4 (4.7)  4145 (1044)
ucs     99.0 (4.5)  6.3 (0.9)  18.0 (3.7)    132.8 (46.4)  17.6 (4.1)  6.2 (3.5)   3.0 (9.0)  57.0 (254.9)  1.0 (4.5)   4066 (774)
astar   99.0 (4.5)  6.3 (1.0)  18.2 (4.2)    132.7 (46.6)  17.6 (4.1)  6.2 (3.4)  3.7 (11.2)  57.0 (254.9)  1.0 (4.5)   1356 (650)
static  97.9 (5.9)  6.1 (0.8)  17.1 (3.0)  742.5 (1691.5)  18.2 (4.1)  5.7 (3.8)   0.0 (0.0)     0.0 (0.0)  0.0 (0.0)   1162 (101)
```

**From Python:**

```python
from sim.scenario import build_scenario

result = build_scenario("maps/campus.json", n_agents=50, seed=1, planner="astar").run()
print(result.to_dict())
```

### 3. Frozen interfaces

The `.txt` file next to each module is the reference: signatures, parameters, defaults, errors, side
effects. This table only says what exists and where.

| Name | File | Purpose | Reference |
|---|---|---|---|
| `RoadGraph` | `env/graph.py` | The road network: nodes, roads, length, capacity, hazard, occupancy, congestion; `copy()` keeps node, edge and neighbour order | [env/graph.txt](env/graph.txt) |
| `edge_key(u, v)` | `env/graph.py` | The canonical key of a road (the two ids sorted); use it for every dictionary keyed by road | [env/graph.txt](env/graph.txt) |
| `load_map`, `save_map`, `map_from_dict`, `map_to_dict` | `env/graph.py` | The JSON map format, with validation on load (including `length >= straight-line distance`) | [env/graph.txt](env/graph.txt) |
| `generate_grid_map` | `env/map_generator.py` | Seeded grid maps; produced the three `city_grid` maps | [env/map_generator.txt](env/map_generator.txt) |
| `HazardModel`, `HazardParams`, `HazardType` | `env/hazard.py` | Hazard spread, growth, ignition, `clear`, blocked roads; presets per hazard type | [env/hazard.txt](env/hazard.txt) |
| `Environment`, `StepReport`, `EdgeUnavailableError` | `env/environment.py` | The true world state: clock, `step()`, `traversal_time`, `can_enter` / `enter_edge` / `leave_edge`, `copy()`; its Generator is for hazards only | [env/environment.txt](env/environment.txt) |
| `WorldView`, `TrueWorldView` | `search/world_view.py` | The only place where planning reads the world: `risk`, `congestion`, `is_blocked` | [search/world_view.txt](search/world_view.txt) |
| `CostParams`, `edge_cost`, `path_cost`, `path_length` | `search/cost.py` | The cost function and its weights `alpha`, `beta`; `edge_cost >= length` always | [search/cost.txt](search/cost.txt) |
| `bfs`, `ucs`, `astar`, `SearchResult`, `SearchFunction`, `straight_line_heuristic` | `search/algorithms.py` | The planners with the shared signature `fn(graph, start, goals, view, params) -> SearchResult`; one definition of `nodes_expanded` | [search/algorithms.txt](search/algorithms.txt) |
| `Agent`, `AgentStatus`, `Observation`, `Action`, `Wait`, `Move` | `agents/base.py` | The agent cycle `perceive(obs)` -> `decide()` -> `act()`, the statuses and the action types | [agents/base.txt](agents/base.txt) |
| `EvacueeAgent`, `ReplanRecord` | `agents/evacuee.py` | The evacuee: planner, goals, `replan`, `needs_replan()` reasons, retry when stranded | [agents/evacuee.txt](agents/evacuee.txt) |
| `Simulation`, `SimConfig`, `StepSummary`, `StepSnapshot`, `AgentSnapshot` | `sim/engine.py` | The timestep loop (arrivals, decide, act / move, exposure and metrics, hazards), `order_key`, the trace | [sim/engine.txt](sim/engine.txt) |
| `build_scenario`, `spawn_agents`, `scenario_rngs`, `PLANNERS` | `sim/scenario.py` | Map + seed + agents -> a ready `Simulation`; one seed split into a hazard stream and an agent stream | [sim/scenario.txt](sim/scenario.txt) |
| `MetricsCollector`, `RunResult` | `eval/metrics.py` | The numbers of one run and the definition of every field | [eval/metrics.txt](eval/metrics.txt) |
| `python -m sim.run`, `main`, `resolve_map_path` | `sim/run.py` | The command line for one run: options, exit codes, the summary | [sim/run.txt](sim/run.txt) |
| `quick_compare`: `compare`, `ComparisonRow`, `Stat`, `METHODS`, `COLUMNS` | `eval/quick_compare.py` | The multi-seed comparison of `bfs`, `ucs`, `astar`, `static`: ten columns, seeds `0 .. N-1` | [eval/quick_compare.txt](eval/quick_compare.txt) |
| `draw_frame`, `animate`, `save_gif`, `save_frame_png` | `viz/animate.py` | Pictures of a recorded trace; never imports pyplot; fixed colour vocabulary | [viz/animate.txt](viz/animate.txt) |

Rules that go with these interfaces:

- Roads are undirected; capacity is the maximum number of agents on a road at the same time and is a
  hard limit.
- The order of one timestep, the timesteps in which a crossing counts toward occupancy (`t .. t+T-1`)
  and the definition of evacuation time are frozen (DD-012, DD-013).
- Search and agent code read hazard, congestion and blocked roads only through a `WorldView`.
- Nothing but hazard dynamics draws from the environment's Generator.
- Extend by adding: new `Observation` fields need defaults, new actions are new `Action` subclasses, new
  planners are new functions that return a `SearchResult`.

### 4. Extension points for Phase 2 (Ratul)

- **Priority ordering: `Simulation(order_key=...)`.** A sort key evaluated once per timestep after the
  arrivals; ties go to the lower `agent_id`. Example: `order_key=lambda a: -a.mobility_class`. The order
  only matters between agents that want the last slots of the same road in the same timestep.
  `build_scenario` does not take an `order_key`: build the `Simulation` yourself from
  `scenario_rngs`, `Environment`, `spawn_agents` (see the six construction steps in
  [sim/scenario.txt](sim/scenario.txt)) or add a parameter with a default.
- **The coordinated agent: subclass and override `Agent.decide` / `Agent.act`.** `decide()` is where the
  space-time plan and the reservations are made; `act()` returns `Move` or a deliberate `Wait`. Keep the
  four planning counters up to date (the metrics read them from every agent) and keep reporting a reason
  string per replan so that `replans_by_reason` stays comparable. `EvacueeAgent` finds its position with
  `plan.index(node)`, which assumes a plan without repeated nodes; a plan that expresses waiting by
  repeating a node needs its own bookkeeping.
- **New `Action` types.** Add a frozen subclass of `Action`. The engine raises `InvalidActionError` for
  an action type it does not know, so a new action also needs a branch in phase 3 of
  `Simulation.step()`; record that change here and in `sim/engine.txt`.
- **Space-time search.** Add a separate function in `search/` (DD-011); do not add a `reservations`
  parameter to `bfs` / `ucs` / `astar`. It must cost moves with `edge_cost`, read the world through the
  `WorldView`, skip roads the view calls blocked (DD-008) and return a `SearchResult` with
  `nodes_expanded` counted as in DD-010. A move goes from `(u, t)` to
  `(v, t + env.traversal_time(u, v))` and must reserve `(edge_key(u, v), t) ... (edge_key(u, v), t+T-1)`;
  a slot freed at `t+T` can be reserved by someone else for `t+T` (DD-012). `straight_line_heuristic`
  stays admissible as long as waiting costs at least 0. Decide how the timing travels next to
  `SearchResult.path` and log it in the design decisions.
- **Baselines: already available, no new agent code.** Independent A* is
  `build_scenario(..., planner="astar", replan=True)`; static routes are `replan=False`; BFS and UCS are
  `planner="bfs"` / `"ucs"`. `eval/quick_compare.py` runs all four over seeds `0 .. N-1`; extend its
  `METHODS`, `COLUMNS` and `ComparisonRow` into the evaluation harness instead of starting over
  (DD-019), and keep the meaning of the columns (DD-020, DD-021).
- **Identical scenarios for every method.** The same seed gives the same fire and the same start nodes
  whatever the planner (DD-015). A map path, a loaded graph and `Environment.copy()` now all give
  identical runs (DD-023), so the harness can use whichever is convenient.
- **Shelter admission (open item OI-002).** In Phase 1 every shelter accepts everybody and arriving at
  any shelter node ends the journey; `shelter_capacity_violations` only counts. The agent side is ready:
  `EvacueeAgent(goals=...)` and `spawn_agents(goals=...)` restrict the shelters an agent may use, and A*
  then steers by the open shelters only (DD-009). The engine side is undecided: what happens when an
  agent reaches a full or closed shelter, and whether a shelter closes on arrivals or on reservations.
  The target map is `city_grid_tight` with 100 agents: 105 places, violations in 19 of 20 seeds for
  independent A*, so zero violations with nobody left out is achievable. `city_grid_overfull` (90
  places) is the case where it is not.

### 5. Extension points for Phase 3 (Tarun)

- **`BeliefWorldView`.** A new class with the three `WorldView` methods: `risk` = posterior
  P(blocked), `is_blocked` = posterior above a threshold, `congestion` = the agent's estimate. Hand it
  to the agent instead of `TrueWorldView`; no search code changes (DD-006). Its values must be in
  [0, 1] (`edge_cost` raises otherwise, DD-007), symmetric in `(u, v)` and stable during one search
  call. Key belief dictionaries with `edge_key`.
- **New `Observation` fields.** Add fields with defaults (observed roads, received messages);
  `perceive()` merges them into the beliefs. `Observation(time, node)` must keep working. The engine
  builds the observation in phase 2 of `Simulation.step()` with `Observation(time=now, node=agent.node)`;
  delivering more needs a change at that one place (for example an observation-builder argument whose
  default keeps today's behaviour), recorded here and in `sim/engine.txt`.
- **Perception radius.** Phase 1 agents are omniscient through `TrueWorldView`. A local view can be
  computed from static geometry (`RoadGraph.position`, `euclidean`, `neighbors`) and the true state of
  the environment, by the engine or by a view that filters `TrueWorldView` by distance from the agent.
  Sensor noise needs its own Generator: spawn more children from the seed (`SeedSequence(seed).spawn(3)`
  and up); the first two children stay the same, so existing scenarios do not change (DD-015). Never
  draw from `env.rng`.
- **Communication messages as `Action`s.** Add a `Broadcast` action subclass and the engine code that
  carries it out. Messages sent in timestep `t` can be delivered at `t+1` at the earliest, because
  observations are delivered in phase 2; the bus needs its own place in the timestep (suggested: between
  phases 2 and 3, or after phase 4; DD-012). Whether an agent may move and broadcast in the same
  timestep is undecided (one action per agent per timestep today). Message loss needs its own
  Generator.
- **Responder agents.** Subclass `Agent`. Clearing a road is `HazardModel.clear(graph, u, v)`, and an
  agent never changes the world itself, so it needs a new action (for example `ClearRoad`) that the
  engine executes. A cleared road can re-ignite on the next timestep.
- **Enforcing the topology-only graph.** Agents can be handed a proxy graph whose `hazard`, `occupancy`
  and `congestion` raise (DD-016); the tests already run the planners and the evacuee on such a graph.
- **Visualisation.** The colour of a road is always the TRUE hazard (DD-018); beliefs need a second,
  clearly different encoding.

### 6. Known issues and limitations

Open items in the design decisions:

- **OI-002, shelter admission (open, for Phase 2).** Shelters accept everybody; arriving at any shelter
  node ends the journey, also at a shelter the agent was only passing through.
- **OI-004, `save_map` -> `load_map` can change the neighbour order of a hand-written map (open,
  documented, not fixed).** Affects `tiny` and `campus` only if they are rewritten with `save_map`; ties
  between equal-cost routes could then break differently. The grid maps, `RoadGraph.copy()` and
  `Environment.copy()` are not affected.

Metrics:

- **`mean_evacuation_time` and `worst_evacuation_time` cover only the agents that arrived.** A method
  that evacuates fewer agents can show a lower mean. Always read them together with `pct_evacuated`.
- **`peak_congestion` saturates at 1.0.** Capacity is a hard limit, so one road that is full once gives
  the maximum; it is 1.00 in practically every run and cannot rank methods. Use `total_wait_steps`,
  `max_waiting_agents`, `mean_congestion` and the evacuation times (DD-021).
- **Retries of stranded agents are counted as replans with reason `no_plan`.** An agent cut off for a
  whole run adds one every 5 timesteps (60 in 300 timesteps), so `total_replan_events` can be dominated
  by them. `replans_by_reason` separates them, and `quick_compare` reports them in their own column
  (DD-017, DD-020).
- A wait step does not record its cause (road full, road blocked, or the agent's own `Wait`).
- Results are skewed: a few seeds strand many agents, so the standard deviation can exceed the mean
  (see `wait_steps` of `static`). Look at per-seed values for those columns.

Agents and engine:

- **Agents hold a topology-only graph reference that could be misused to read hazards.** In Phase 1 it
  is the true graph of the environment, so `graph.hazard(...)` in agent code would return the truth and
  nothing would look wrong. It is a rule, not a mechanism (DD-016); see the proxy graph in section 5.
- The replanning trigger looks at the NEXT road of the plan only; an agent walks up to a road that
  became blocked behind its plan and only then turns round. No replanning for congestion: an agent
  queues at a full road even if a free detour exists.
- A static agent whose next road is blocked waits there for ever, and every such timestep is a wait
  step.
- Agents never die: crossing a road at hazard 1.0 only adds exposure. An agent on a road that becomes
  blocked finishes the crossing.
- The default acting order favours low agent ids at a nearly full road.
- All agents of a `build_scenario` share one planner, one set of cost weights and one replan flag, have
  `mobility_class` 0 and move at one uniform speed.
- `TrueWorldView` is omniscient, and planning has no notion of time: a plan does not anticipate hazard
  spread or other agents.
- The default cost weights (`alpha` 1.0, `beta` 2.0) and the hazard presets were chosen by hand and have
  not been tuned against experiments.

Tools:

- GIFs take about a third of a second per frame; use `--gif-step` for long runs.
- `tests/test_rules.py` is a static, name-based check; see its limitations in
  [tests/test_rules.txt](tests/test_rules.txt).

Every module's own limitations are listed in the LIMITATIONS section of its `.txt` file.

### 7. Design decisions

The reasons behind all of the above, and what each decision means for Phases 2 and 3, are in
[docs/design_decisions.md](docs/design_decisions.md): decisions DD-001 to DD-024 and open items OI-001
to OI-004 (OI-001 and OI-003 resolved, OI-002 and OI-004 open). Log every new decision that affects a
later phase there (rule j).

## Phase 2

Author: Ratul. Status: complete (2026-10-11), on branch `phase-2`. Phase 1's interfaces are
unchanged. The additions to them are listed in section 3 (rule g).

### 1. What works

- **Space-time A\*** (`search/space_time.py`). This is cooperative A* over `(node, timestep)`
  states, with waiting as an action and a shared reservation table. It returns a
  `SpaceTimeResult`, which is a `SearchResult` that also carries the plan's arrival and
  departure clocks (DD-025).
  - The search is finite without a horizon: every clock after the last reservation is
    merged into one canonical state.
  - With an empty table it is exactly `astar`: the same path and the same
    `nodes_expanded`.
  - Its optimality is checked against an independent brute-force Dijkstra on the
    explicit time-expanded graph.
- **Reservation table** (`coordination/reservation.py`). It holds `(edge_key, t)` slots up
  to the road capacity. A crossing claims exactly the timesteps in which the engine
  counts the agent on the road (DD-012), so plans that fit are never refused entry.
- **Priority ordering** (`coordination/priority.py`). `PriorityOrder` puts the agents
  nearest the hazard first and, at equal distance, vulnerable agents first. The hazard
  is read through a `WorldView`. It plugs into `Simulation(order_key=...)`.
  `vulnerable_first` is also provided.
- **Shelter agents and admission** (`agents/shelter.py` and the engine). Shelters close on
  reservations. An agent is admitted where it holds its place, passes through every
  other shelter, and is admitted as a walk-in only into a free place. This resolves
  OI-002 (DD-027).
- **The coordinated agent** (`agents/coordinated.py`). To replan, it releases what it
  holds, searches, and reserves the road slots and a shelter place. It follows its
  schedule step by step, with deliberate waits. It replans when any remaining road is
  blocked, when it loses its shelter place, or when it is refused entry (DD-028).
- **Replanning.** Every trigger has its own reason string. Stranded agents retry every 5
  timesteps, as in Phase 1. The two Phase 1 baselines (static routes and independent A*)
  are unchanged.
- **Scenario builder.** `build_scenario(..., coordinated=True)` gives the same map, fire and
  start nodes with coordinated agents, as do `order_key=...` and `vulnerable_share=...`.
  Every new parameter has a default that gives exactly the Phase 1 scenario (DD-029).
- **Evaluation harness** (`eval/harness.py`). It runs `bfs`, `ucs`, `astar`, `static` and
  `coordinated` on identical scenarios over seeds `0 .. N-1`. It extends `quick_compare`
  (same columns and meanings, plus exposure and mean congestion) and has subsets of
  methods, a share of vulnerable agents, per-seed results and JSON output (DD-030).
- **Command line.** `python -m sim.run ... --coordinated [--vulnerable P]` and
  `python -m eval.harness`.
- **Tests.** 950 pytest tests (797 from Phase 1, unchanged, plus 153 new), deterministic,
  about 30 seconds on a laptop.

### 2. How to run

Setup is as in Phase 1. All commands run from the repository root with the virtual
environment active.

**Tests:** `python -m pytest`. Expect `950 passed`.

**One coordinated run:**

```bash
python -m sim.run --map city_grid_tight --agents 100 --seed 7 --coordinated
```

Expected output, measured on 2026-10-11. With independent A*, the same scenario puts 40
agents in shelter `r9c0`, whose capacity is 35:

```
Disaster evacuation run
  map        city_grid_tight  (100 nodes, 180 roads, 3 shelter(s))
  hazard     fire: spread_prob 0.1, growth_rate 0.1, block_threshold 0.7, 1 ignition(s)
  planner    coordinated, space-time A*, reservations, shelter admission, priority order
  run        seed 7, 100 agents, max 300 steps, cutoff 300
Results
  evacuated              100/100 (100.0 %), before cutoff 100.0 %
  evacuation time        mean 5.6, worst 13  (timesteps)
  stranded at the end    0
  waiting                3 wait steps in total, at most 2 agents at once
  congestion             peak 1.00, mean 0.24
  shelters (load/cap)    r0c9 35/35  r9c0 35/35  r9c9 30/35
  capacity violations    0 agents beyond capacity
  planning               104 planner calls, 4 replans (road_blocked 4)
  search effort          1865 nodes expanded, mean 17.9 per search
  hazard exposure        mean 0.19 per agent
  steps run              14
```

**The evaluation harness** (about 13 seconds):

```bash
python -m eval.harness --map city_grid_tight --agents 100 --seeds 20
```

```
method            %evac     mean_t     worst_t      wait_steps    max_wait   cap_viol     replans       no_plan   stranded    nodes_exp     exposure    mean_cong
bfs          98.6 (4.7)  6.3 (0.7)  18.1 (3.4)    134.2 (47.0)  17.8 (4.1)  6.0 (3.8)  5.1 (13.3)  79.4 (268.9)  1.4 (4.7)  4145 (1044)  0.05 (0.12)  0.30 (0.02)
ucs          99.0 (4.5)  6.3 (0.9)  18.0 (3.7)    132.8 (46.4)  17.6 (4.1)  6.2 (3.5)   3.0 (9.0)  57.0 (254.9)  1.0 (4.5)   4066 (774)  0.04 (0.11)  0.30 (0.03)
astar        99.0 (4.5)  6.3 (1.0)  18.2 (4.2)    132.7 (46.6)  17.6 (4.1)  6.2 (3.4)  3.7 (11.2)  57.0 (254.9)  1.0 (4.5)   1356 (650)  0.05 (0.14)  0.27 (0.02)
static       97.9 (5.9)  6.1 (0.8)  17.1 (3.0)  742.5 (1691.5)  18.2 (4.1)  5.7 (3.8)   0.0 (0.0)     0.0 (0.0)  0.0 (0.0)   1162 (101)  0.03 (0.06)  0.27 (0.02)
coordinated  99.4 (2.7)  5.3 (0.4)  11.8 (3.2)       2.1 (2.3)   1.1 (0.9)  0.0 (0.0)   2.5 (8.0)  33.6 (150.3)  0.6 (2.7)  2501 (3497)  0.03 (0.05)  0.24 (0.02)
```

The baseline rows are identical to the Phase 1 `quick_compare` table. On the target map
the coordinated method:

- **reaches zero capacity violations** (independent A*: 6.2);
- **evacuates slightly more agents** (99.4 % against 99.0 %);
- **is faster** (mean 5.3 against 6.3 timesteps, worst 11.8 against 18.2);
- **almost eliminates waiting** (2.1 wait steps against 132.7, at most 1.1 agents waiting
  at once against 17.6).

It costs more search effort, 2501 nodes expanded against 1356 for independent A*, because
it expands `(node, timestep)` states.

On `city_grid_overfull` (90 places, 100 agents):

```
python -m eval.harness --map city_grid_overfull --agents 100 --seeds 20 --methods astar,coordinated
astar        99.0 (4.5)  6.3 (1.0)  18.2 (4.2)  132.7 (46.6)  17.6 (4.1)  14.7 (5.3) ...
coordinated  89.7 (1.6)  5.7 (0.4)  13.1 (2.8)     1.2 (1.6)   0.8 (0.9)   0.0 (0.0) ...
```

The coordinated method never overfills a shelter, so at most 90 % can be sheltered. The
other agents are stranded and retry in case a place frees up.

**From Python:**

```python
from sim.scenario import build_scenario
from eval.harness import compare, format_table

result = build_scenario("maps/city_grid_tight.json", 100, 7, coordinated=True).run()
print(format_table(compare("maps/city_grid_tight.json", 100, 20)))
```

### 3. Interfaces

New in Phase 2 (each `.txt` file is the reference):

| Name | File | Purpose | Reference |
|---|---|---|---|
| `ReservationTable`, `ReservationConflictError` | `coordination/reservation.py` | `(edge_key, t)` slots up to capacity; `can_cross`, `reserve_crossing`, `release(agent, from_time)`, `end_time` | [coordination/reservation.txt](coordination/reservation.txt) |
| `PriorityOrder`, `vulnerable_first` | `coordination/priority.py` | Acting-order keys: hazard proximity, then mobility class | [coordination/priority.txt](coordination/priority.txt) |
| `space_time_astar`, `SpaceTimeResult`, `TraversalTimes` | `search/space_time.py` | Cooperative A*; the plan's timing (`arrivals`, `departures`, `crossings()`) | [search/space_time.txt](search/space_time.txt) |
| `ShelterAgent`, `ShelterRegistry`, `ShelterFullError` | `agents/shelter.py` | Shelter places, open shelters, the admission rule | [agents/shelter.txt](agents/shelter.txt) |
| `CoordinatedAgent` | `agents/coordinated.py` | The coordinated evacuee (replan reasons `no_plan`, `off_plan`, `road_blocked`, `shelter_closed`, `off_schedule`) | [agents/coordinated.txt](agents/coordinated.txt) |
| `spawn_coordinated_agents`, `mobility_rng`, `COORDINATED_LABEL` | `sim/scenario.py` | Coordinated agents at the same start nodes; the third random stream | [sim/scenario.txt](sim/scenario.txt) |
| `python -m eval.harness`: `compare`, `run_all`, `run_one`, `aggregate`, `Method`, `METHODS`, `COLUMNS`, `HarnessRow` | `eval/harness.py` | The evaluation harness | [eval/harness.txt](eval/harness.txt) |

Additions to frozen Phase 1 interfaces (rule g). All are additive with defaults, so every
Phase 1 call and every Phase 1 result is unchanged; the 797 Phase 1 tests pass untouched.

| Interface | Change | Recorded in |
|---|---|---|
| `Simulation` | New keyword `shelters: ShelterRegistry \| None = None` and the property `shelters`. With a registry, admission runs in phase 1 (arrivals) and at construction; `None` is the Phase 1 rule. | `sim/engine.txt`, DD-027 |
| `Agent` | New class attribute `supports_shelter_admission: ClassVar[bool] = False`. | `agents/base.txt`, DD-027 |
| `build_scenario` | New keywords `order_key=None`, `coordinated=False`, `vulnerable_share=0.0` and `wait_cost=None`. | `sim/scenario.txt`, DD-029 |
| `python -m sim.run` | New options `--coordinated` and `--vulnerable P`. `format_summary(..., coordinated=False)`. | `sim/run.txt` |

Not changed: `bfs`, `ucs`, `astar`, `SearchResult`, `PLANNERS`, `EvacueeAgent`, `RunResult`,
the timestep order and `eval/quick_compare.py`. Phase 2 also adds no new `Action` type
(DD-031).

Rules that go with these interfaces:

- A crossing that starts at `t` with traversal time `T` reserves `t .. t+T-1`. Nodes are
  never reserved.
- A coordinated agent releases everything it holds before it searches, and then reserves
  every crossing of its plan and a place at its goal.
- Reservations are first come, first served; nothing pre-empts them (DD-028).
- `Simulation(shelters=...)` needs agents with `supports_shelter_admission = True`. The
  baselines never get a registry.
- Further random streams are `SeedSequence(seed).spawn(4)` and up, child 3 onwards.
  Children 0, 1 and 2 are taken by the hazard, the start nodes and the mobility classes.

### 4. Extension points for Phase 3 (Tarun)

- **A belief-based coordinated agent.** Hand `CoordinatedAgent` a `BeliefWorldView`
  instead of `TrueWorldView`; no search code changes. `road_blocked` then fires on
  *believed* blockages. `PriorityOrder` also takes a view, for example the coordinator's
  beliefs.
- **New observation fields and messages.** `CoordinatedAgent.perceive` is the place to
  merge them. Keep the step-index bookkeeping in place: call `super().perceive(obs)` or
  copy its first lines.
- **Shelter capacity over the communication bus.** Today every agent reads the
  `ShelterRegistry` directly ("publish capacity" is instantaneous and lossless). A
  message-based version can wrap `open_shelters()`.
- **Experiments.** Build sweeps (map size, agent count, spread rate, `alpha` and `beta`,
  `wait_cost`, sensor noise) on top of `eval.harness.run_all` / `compare`. Add new
  methods as further `Method`s. `vulnerable_share` is available for the priority
  experiments.
- **Responders and broadcasts** need new `Action` types (DD-031). Follow the Phase 1
  extension points in section 5 above.

### 5. Known issues and limitations

- **Deliberate waits count as wait steps** (DD-017), together with refused moves. On the
  stress map the coordinated method still waits about 2 steps per run, against about 133
  for independent A*.
- **Plans assume the world stays as it is.** Hazard spread is not predicted, and the cost
  of a future move uses today's congestion. A road that becomes blocked later forces a
  replan at the next node.
- **No pre-emption.** An early planner keeps its slots even if a later, higher-priority
  agent would want them. Priority decides only who plans first in each timestep. The
  methodology's "cost exceeds estimate" trigger is not implemented (DD-028).
- **Proximity to the hazard is continuous**, so mobility class only breaks exact ties
  (methodology order taken literally; see `coordination/priority.txt` for the reversed
  key).
- **Search effort.** Space-time A* expands more states than A*. A stranded coordinated
  agent's retry explores every reachable `(node, timestep)` state, which makes
  `city_grid_overfull` runs slower (about 1 s per run).
- **No queue at a full shelter.** An agent without a place passes through, and agents that
  find every shelter full stay stranded and retry.
- **Mixed populations** (coordinated and Phase 1 agents) are not built by
  `build_scenario`. By hand they work, but produce `off_schedule` replans.
- **Visualisation.** Reserved paths and closed shelters have no marker of their own yet
  (DD-018 asks for new markers rather than new meanings of the existing colours). The
  shelter label `load/capacity` already shows that the coordinated runs stay within
  capacity.

### 6. Design decisions

DD-025 to DD-031 in [docs/design_decisions.md](docs/design_decisions.md):

| Decision | Topic |
|---|---|
| DD-025 | Space-time A* and the timing of `SpaceTimeResult` |
| DD-026 | Wait cost = speed |
| DD-027 | Shelter admission; resolves OI-002 |
| DD-028 | Reservations and replan triggers |
| DD-029 | Coordinated scenario, priority and vulnerable agents |
| DD-030 | The harness extends `quick_compare` |
| DD-031 | No new `Action` type |

OI-002 is resolved. OI-004 is still open and does not affect Phase 2: no map was rewritten
with `save_map`.

## Phase 3

Author: Tarun. Status: complete (2026-10-11), on branch `phase-3`.
All Phase 1 and Phase 2 interfaces are preserved and continue to pass identically.

### 1. What works

- **Bayesian uncertainty model** (`uncertainty/bayes_net.py`).
  A transparent, self-contained Bayesian network model and Likelihood Weighting
  inference engine for road blockage estimation under uncertainty.
  - Represents disaster spread factors, noisy sensors (`SensorReport`), and high-fidelity
    responder observations (`ResponderReport`).
  - Computes both exact analytical posteriors and particle-based likelihood weighting estimates.
  - Strictly bound in $[0, 1]$, handles zero-weight edge cases, and uses explicit seeded
    NumPy random generators.
- **BeliefWorldView** (`search/world_view.py`).
  Satisfies the runtime-checkable `WorldView` protocol without peeking at hidden environment
  hazard or occupancy.
  - `risk(u, v)` returns the posterior probability $P(\text{Blocked})$.
  - `is_blocked(u, v)` compares posterior risk to a configurable threshold (`block_threshold`).
  - `congestion(u, v)` returns believed congestion.
  - Queries are canonicalized with `edge_key(u, v)` and symmetric.
  - Supports belief collapse on direct observation (`observe_blocked`, `observe_cleared`).
- **Observation extensions & Action types** (`agents/base.py`).
  - `Observation` extended with optional defaults: `observed_edges`, `sensor_reports`,
    `responder_reports`, and `messages`. All defaulted to `()`, maintaining 100% backward compatibility.
  - Added new frozen `Action` subclasses: `Broadcast` and `ClearRoad`.
- **Communication bus** (`comms/bus.py`).
  - Models local broadcast within a configurable Euclidean communication radius.
  - Stochastic message loss driven by independent child stream 3 (`comms_rng`).
  - Timestep-delayed delivery (messages broadcast at $t$ arrive in observations at $t + 1$),
    preserving DD-012 timestep order.
- **Responder agents & engine execution** (`agents/responder.py` and `sim/engine.py`).
  - `ResponderAgent` identifies blockages, navigates using A*, clears roads via `ClearRoad`,
    and broadcasts clearance reports.
  - Simulation engine executes `ClearRoad` in Phase 3 by calling `HazardModel.clear(graph, u, v)`.
  - Responders spawned via independent child stream 4 (`responder_rng`).
- **Belief quality evaluation metrics** (`eval/belief_metrics.py`).
  - `evaluate_belief_accuracy` compares agent beliefs against ground-truth environment state,
    reporting True/False Positives/Negatives, Accuracy, Precision, Recall, and F1 score.
- **Evaluation harness extension** (`eval/harness.py`).
  - Adds `belief` and `responder` methods to the evaluation suite.
  - Preserves baseline rows and metrics.
- **Tests.** 979 pytest tests passing (797 Phase 1 + 153 Phase 2 + 29 Phase 3), deterministic,
  ~11 seconds on a laptop.

### 2. How to run

Setup is as in Phase 1 and 2, using the project virtual environment.

**Tests:**
```bash
python -m pytest
```
Expect `979 passed` with no warnings or errors.

**Phase 3 evaluation on harness:**
```bash
python -m eval.harness --map campus --agents 30 --seeds 5 --methods astar,coordinated,belief,responder
```

**Belief accuracy evaluation from Python:**
```python
from sim.scenario import build_scenario
from eval.belief_metrics import evaluate_belief_accuracy

sim = build_scenario("maps/campus.json", n_agents=30, seed=1, belief_view=True)
report = evaluate_belief_accuracy(sim.env, sim.agents[0].view)
print(f"Accuracy: {report.accuracy:.2f}, Precision: {report.precision:.2f}, Recall: {report.recall:.2f}")
```

### 3. Interfaces

New in Phase 3:

| Name | File | Purpose | Reference |
|---|---|---|---|
| `RoadBeliefNetwork`, `BayesNetParams`, `SensorReport`, `ResponderReport` | `uncertainty/bayes_net.py` | Bayesian blockage model, exact posterior & likelihood weighting | `uncertainty/bayes_net.txt` |
| `BeliefWorldView` | `search/world_view.py` | Belief-based `WorldView` returning posterior risk | `search/world_view.txt` |
| `CommunicationBus`, `Message` | `comms/bus.py` | Local-radius broadcast bus with packet loss and $t+1$ delivery | `comms/bus.txt` |
| `ResponderAgent` | `agents/responder.py` | Patrol and hazard-clearing emergency responder | `agents/responder.txt` |
| `evaluate_belief_accuracy`, `BeliefAccuracyReport` | `eval/belief_metrics.py` | Precision, recall, and F1 evaluation of blockage beliefs | `eval/belief_metrics.txt` |

Additions to earlier interfaces (all additive with defaults):
- `agents/base.py`: `Observation` gained `observed_edges`, `sensor_reports`, `responder_reports`, `messages`. Added `Broadcast` and `ClearRoad` actions.
- `sim/engine.py`: `Simulation` gained `comms` argument; dispatches `ClearRoad` and `Broadcast` actions.
- `sim/scenario.py`: `build_scenario` gained `belief_view`, `n_responders`, `comms_radius`, `comms_loss`. Added `comms_rng`, `responder_rng`, `spawn_responders`.
- `eval/harness.py`: Added `belief` and `responder` methods to `REGISTRY`; `Method` and `HarnessRow` gained `belief_view` and `n_responders`.

### 4. Known limitations

- Communication radius is Euclidean distance between node coordinates without obstacle occlusion.
- Responders clear one road adjacent to their node per timestep.
- Bayesian network model assumes sensor reports on an edge are conditionally independent.

