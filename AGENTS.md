# AGENTS.md — Multi-Agent Disaster Evacuation Planner

Python 3 university AI project. Full design: `docs/methodology.pdf`. Built sequentially in three phases
(the same split as the phase table in `README.md`):

- Phase 1 (Aridhya): environment, cost function, BFS/UCS/A*, agents, simulation engine, metrics,
  visualisation.
- Phase 2 (Ratul): space-time A*, reservation table, priority ordering, shelter agent, replanning,
  static-route and independent-A* baselines, evaluation harness.
- Phase 3 (Tarun): Bayesian network, likelihood weighting, responders, communication, belief-based world
  view, full experiments.

These rules apply to all AI coding tools and developers working in this repository.

## Python environment

Always use the project virtual environment. Never install packages globally.

- Windows: `venv/Scripts/python.exe`
- Mac/Linux: `venv/bin/python`

Run tests with `<that python> -m pytest`, e.g. `venv/Scripts/python.exe -m pytest` on Windows.

## Project rules

### a) Documentation rule
Every `.py` file (except empty `__init__.py`) must have a `.txt` file with the same name in the same folder
(e.g. `env/graph.py` -> `env/graph.txt`). Create it in the same step as the `.py` file, and update it
whenever the `.py` file changes. Template:

```
FILE / PHASE / AUTHOR
PURPOSE
DEPENDS ON (files this imports) / USED BY (files that import this)
CLASSES AND FUNCTIONS - for each: signature, description, inputs (name, type, meaning, valid range),
    output (type, meaning), raises, side effects
EXAMPLE USAGE (3-5 lines)
LIMITATIONS / KNOWN ISSUES
CHANGELOG (date, author, change)
```

### b) Type hints and docstrings
All public functions and classes have type hints and docstrings.

### c) Reproducible randomness
All randomness goes through a `numpy.random.Generator` passed in explicitly (seeded). Never use the global
random state (`random`, `np.random.seed`, `np.random.rand`, ...), so every run is reproducible.
Enforced by `tests/test_rules.py`.

### d) No global mutable state
No module-level mutable state; pass state explicitly. Enforced by `tests/test_rules.py` (module-level
lists, dicts and sets; ALL_CAPS constants are exempt).

### e) Tests
Every module gets pytest tests in `tests/`. Run the full test suite before every commit.

### f) Dependencies
Any new dependency must be added to `requirements.txt`.

### g) Interface freeze after Phase 1
Once Phase 1 is merged, its public interfaces (planner signature, Agent base class, environment step API,
world-view hook) are fixed. Any change must be recorded in `HANDOFF.md` and in the affected `.txt` docs.

### h) Phase handoff
Each phase ends with a `HANDOFF.md` section: what works, how to run it, interfaces, known issues.

### i) No git commands
AI tools must not run git commands (add, commit, push, branch, checkout, merge) unless the developer
explicitly asks. The developer handles git.

### j) Design decisions log
Any design decision that affects later phases must be logged in `docs/design_decisions.md`.

## Frozen interfaces

Details live in the per-file `.txt` docs; do not duplicate them here.

- `RoadGraph` API (nodes, edges, hazard, occupancy, congestion, copy, map loading/saving): see `env/graph.txt`.
  `copy()` preserves node, edge and neighbour order exactly (DD-023), so a run on a copied graph or a
  copied `Environment` is the same run as on the original.
- Use `edge_key(u, v)` for any dictionary keyed by road (reservation tables, belief dictionaries).
  Never use a raw `(u, v)` tuple.
- Roads are undirected: `(u, v)` and `(v, u)` are the same road; capacity and occupancy are shared by both
  directions.
- Map files must satisfy edge `length >= Euclidean distance` between the endpoints, which keeps the A*
  heuristic admissible and consistent. See the validation list in `env/graph.txt`.
- Edge capacity is the maximum number of agents on the road at the same time, and it is a hard limit.
- Hazard model (`HazardModel`, `HazardParams`): see `env/hazard.txt`. The hazard level lives only in the
  `RoadGraph`.
- `Environment` (true state, clock, `step()`, traversal time, enter/leave rules, `copy()`): see
  `env/environment.txt`. Its random Generator is for hazard dynamics only; agents, planners and the
  simulation engine must never draw from it.
- `WorldView` (protocol: `risk(u, v)`, `congestion(u, v)`, `is_blocked(u, v)`) and `TrueWorldView`: see
  `search/world_view.txt`. This is the single place where planning reads the world. Search and cost code
  must never read hazard, occupancy or congestion from the graph or the environment directly; Phase 3
  swaps in a belief-based view without touching search code.
- `CostParams` (`alpha`, `beta`, both >= 0) and `edge_cost` / `path_cost` / `path_length`: see
  `search/cost.txt`. `edge_cost >= length` always; a view value outside [0, 1] raises, it is not clamped.
- Shared search signature `fn(graph, start, goals, view, params) -> SearchResult` for `bfs`, `ucs` and
  `astar`, the `SearchResult` type (`path`, `cost`, `nodes_expanded`, `goal`) and the definition of
  `nodes_expanded`: see `search/algorithms.txt`. Blocked roads are unusable in planning. Any new planner
  (including Phase 2's space-time A*) reuses `edge_cost` and `WorldView` and returns a `SearchResult`.
- `Agent` base class (`agent_id`, `node`, `status`, `mobility_class`, `view`, the planning counters; the
  cycle `perceive(obs)` -> `decide()` -> `act()`), `AgentStatus`, `Observation` and the action types
  `Action` / `Wait` / `Move`: see `agents/base.txt`. Extend by adding: new `Observation` fields need
  defaults, new actions are new `Action` subclasses. An agent never changes the world; it returns an
  action and the engine carries it out.
- `EvacueeAgent` (planner, goals, `replan`, `retry_interval`, `needs_replan()` reasons, `ReplanRecord`):
  see `agents/evacuee.txt`. Its `RoadGraph` reference is for static topology and road lengths only;
  hazard, congestion and blocked roads come only from its `WorldView`. `planner=astar, replan=True` is
  the independent-A* baseline, `replan=False` the static-route baseline.
- `Simulation` (`step()`, `run(record_trace)`, `result()`, `done`, `trace`, `snapshot()`, `order_key`),
  `SimConfig` (`max_steps`, `cutoff`, labels `seed` / `planner`), `StepSummary`, `StepSnapshot` and the
  order of one timestep (arrivals, decide, act / move, exposure and metrics, hazards): see
  `sim/engine.txt`. The timestep order, the occupancy timesteps of a crossing and the evacuation-time
  definition are frozen (DD-012, DD-013).
- `build_scenario`, `spawn_agents` and `scenario_rngs` (one seed, split with `SeedSequence(seed).spawn(2)`
  into a hazard stream and an agent stream): see `sim/scenario.txt`.
- `RunResult` (field names and their definitions, `to_dict()`) and `MetricsCollector`: see
  `eval/metrics.txt`.
- Command-line entry point `python -m sim.run` (options, exit codes, the summary) and `main(argv) -> int`,
  `resolve_map_path`: see `sim/run.txt`. Its numbers equal `build_scenario("maps/<name>.json", ...)`
  (and `build_scenario` of the loaded graph: OI-003 is resolved). An interactive window opens only with
  `--animate`.
- Visualisation `draw_frame`, `animate`, `save_gif`, `save_frame_png` over a `StepSnapshot` trace: see
  `viz/animate.txt`. The module never imports pyplot and never calls `show()`; the colour vocabulary is
  DD-018. New agent kinds or hazard views need new markers there, not new meanings for existing colours.
- Comparison `python -m eval.quick_compare` and `compare()` -> `ComparisonRow` / `Stat`, the methods
  (`bfs`, `ucs`, `astar`, `static`), the ten columns and the seed convention (seeds `0 .. N-1`): see
  `eval/quick_compare.txt`. It is the seed of the Phase 2 harness (DD-019); extend it, keep the column
  meanings (DD-020: `replans` excludes the `no_plan` retries; DD-021: do not rank by `peak_congestion`).
- Phase 2 (all additive; details in `HANDOFF.md`, Phase 2, section 3):
  - `ReservationTable` (`coordination/reservation.txt`): `(edge_key, t)` slots up to the road
    capacity; a crossing from `t` with traversal time `T` reserves `t .. t+T-1` (DD-012); nodes are
    never reserved; first come, first served (DD-028).
  - `space_time_astar` / `SpaceTimeResult` / `TraversalTimes` (`search/space_time.txt`): a separate
    planner (DD-011); `cost` keeps its DD-011 meaning, the timing is `arrivals` / `departures`, the
    objective with waits is `search_cost` (DD-025); one wait step costs `env.speed` by default
    (DD-026).
  - `ShelterAgent` / `ShelterRegistry` (`agents/shelter.txt`) and `Simulation(shelters=...)`:
    shelters close on reservations; an agent is admitted where it holds its place and passes through
    elsewhere; `None` (default) keeps the Phase 1 rule, which the baselines use (DD-027). Agents
    declare `supports_shelter_admission`.
  - `CoordinatedAgent` (`agents/coordinated.txt`): release, search, reserve; replan reasons
    `no_plan`, `off_plan`, `road_blocked`, `shelter_closed`, `off_schedule` (DD-028).
  - `PriorityOrder`, `vulnerable_first` (`coordination/priority.txt`) through `order_key`.
  - `build_scenario(..., order_key=None, coordinated=False, vulnerable_share=0.0, wait_cost=None)`;
    the defaults give exactly the Phase 1 scenarios; `mobility_rng(seed)` is child 2 of
    `SeedSequence(seed).spawn(3)` (DD-029). Further streams: children 3, 4, ...
  - Evaluation harness `python -m eval.harness` (`eval/harness.txt`): extends `quick_compare` (same
    ten columns and meanings plus `exposure`, `mean_cong`; methods `bfs`, `ucs`, `astar`, `static`,
    `coordinated`); `quick_compare` itself is unchanged (DD-030).
  - No new `Action` type in Phase 2 (DD-031).
- Phase 3 addendum (details in `HANDOFF.md`, Phase 3, section 5):
  - `Agent.counts_as_evacuee` (class attribute, `True`; `False` for `ResponderAgent`): only
    evacuees can be ARRIVED, end a run and appear in a `RunResult` (DD-038). A new kind of agent
    that does not evacuate sets it to `False`.
  - `build_scenario(..., sensor_noise=None)`: `None` gives exactly the scenario without sensors;
    a number in [0, 0.5] means `sensor_true_positive = 1 - noise`, `sensor_false_positive = noise`
    and needs `belief_view=True` (DD-039). Streams `sensor_rng(seed)` = child 5 and
    `inference_rng(seed)` = child 6; further streams: children 7, 8, ...
  - `Simulation(sensing=None)` and `BeliefSensing` / `SensorNetwork` / `BeliefTracker`
    (`uncertainty/sensing.txt`): the sensors are read and the ONE shared belief is updated at the
    start of phase 2; the reports reach the agents as `Observation.sensor_reports`.
  - Experiments `python -m eval.experiments` (`eval/experiments.txt`): the sweeps, their values,
    the metrics and the definition of the belief accuracy (DD-040, DD-041). Results are published
    to `docs/results/` only by `--publish`; do not edit that folder by hand.
- Sample maps `tiny`, `campus`, `city_grid` and the two stress maps on the `city_grid` layout (DD-024):
  `city_grid_tight` (3 shelters of capacity 35 = 105 places: 100 agents fit, but not in the nearest
  shelters) and `city_grid_overfull` (3 x 30 = 90 places: 100 agents cannot all fit). See `README.md` and
  `env/map_generator.txt`.

## Current status

- Phase 1 (Aridhya): **complete; handed over in `HANDOFF.md`. Its interfaces are frozen (rule g).**
  - Done: `env/graph` (road graph and JSON map loader), the grid map generator, the hazard model, the
    `Environment` (hazard spread, movement and congestion rules), the world-view hook, the cost function
    and BFS/UCS/A* (`search/`), the Agent base class and the evacuee agent (`agents/`), the simulation
    engine and the scenario builder (`sim/`), and the metrics (`eval/metrics`). Everything runs headless:
    `build_scenario(...).run()` returns a `RunResult`. Step 5 added the visualisation (`viz/animate`:
    frames, animation, GIF, PNG), the command-line entry point (`python -m sim.run`), the multi-seed
    comparison (`python -m eval.quick_compare`) and the first stress map. Step 6 fixed OI-003
    (`RoadGraph.copy()` keeps the neighbour order, DD-023), split the stress map into `city_grid_tight`
    and `city_grid_overfull` (DD-024), added `--gif-step`, the rules test (`tests/test_rules.py`) and
    `HANDOFF.md`. How to run all of it: `README.md`.
  - Still open: OI-004 (`save_map` -> `load_map` can change the neighbour order of a hand-written
    map; documented, not fixed). OI-002 was resolved in Phase 2 (DD-027). See
    `docs/design_decisions.md`.
- Phase 2 (Ratul): **complete on branch `phase-2`; handed over in `HANDOFF.md` (Phase 2).**
  - Done: space-time A* (`search/space_time`), the reservation table and priority ordering
    (`coordination/`), the shelter agents and shelter admission in the engine (`agents/shelter`,
    `Simulation(shelters=...)`, OI-002 resolved), the coordinated agent with its replanning triggers
    (`agents/coordinated`), `build_scenario(..., coordinated=True)`, the CLI options `--coordinated`
    and `--vulnerable`, and the evaluation harness (`python -m eval.harness`) that runs the four
    baselines (static routes, BFS, UCS, independent A*) and the coordinated method on identical
    scenarios. Decisions DD-025 to DD-031. 950 tests.
  - Result on the target map (`city_grid_tight`, 100 agents, seeds 0-19): 0.0 capacity violations
    (independent A*: 6.2) with 99.4 % evacuated (99.0 %).
- Phase 3 (Tarun): **complete; handed over in `HANDOFF.md` (Phase 3).**
  - Done: the Bayesian network with likelihood weighting (`uncertainty/bayes_net`), the
    `BeliefWorldView` (`search/world_view`), the communication bus (`comms/bus`), the responder
    agent and the `Broadcast` / `ClearRoad` actions (`agents/responder`, `agents/base`), belief
    accuracy metrics (`eval/belief_metrics`) and the harness methods `belief` and `responder`.
    Decisions DD-032 to DD-037.
- Phase 3 addendum, the full experiments (Aridhya): **complete on branch `phase-3-experiments`;
  handed over in `HANDOFF.md` (Phase 3, section 5).**
  - Done: `python -m eval.experiments` (`eval/experiments`): sweeps over agent count, hazard
    spread rate, map size and sensor noise, seeds 0-19, with JSON, CSV and PNG plots; the
    published results in `docs/results/`. Road sensors and the belief update
    (`uncertainty/sensing`), switched on by `build_scenario(..., sensor_noise=x)`: before it
    nothing ever updated a belief view. Bug fix: responders are no longer counted as evacuees
    (DD-038). Decisions DD-038 to DD-041. 1045 tests.
  - Result: coordination removes shelter overfilling and queueing at every scale tested;
    sensor noise lowers belief accuracy (F1 1.00 at noise 0, 0.04 at noise 0.4) but changes the
    share evacuated by less than one standard deviation. Details and limitations:
    `HANDOFF.md` and `docs/results/README.md`.
  - Still open: OI-005 (the harness runs `belief` and `responder` without sensors) and OI-006
    (one shared belief, no perception radius, the bus carries no evidence, responders chase raw
    sensor reports, no belief-based coordinated method). OI-004 is unchanged.

## Architecture summary (methodology section 9)

Layered design, top to bottom:

1. **Simulation Engine** (`sim/`) — discrete timestep loop and scheduler; drives everything below.
2. **Environment Layer** (`env/`) — road graph G = (V, E) with length, capacity and hazard per edge; hazard
   spread model; congestion state recomputed from agent occupancy.
   **Agent Layer** (`agents/`) — evacuee (model-based goal agent with belief over road passability), shelter /
   coordinator, and emergency responder agents.
3. **Reasoning Layer** (`search/`, `coordination/`, `uncertainty/`) — A* and space-time A*, reservation table,
   Bayesian belief network (likelihood weighting) producing `risk(e)` (delivered to the planners through
   a `WorldView`), and the replanning trigger.
4. **Communication Bus** (`comms/`) — local-radius broadcast with message loss; agents merge incoming
   evidence into their beliefs.
5. **Visualisation & Metrics Collection** (`viz/`, `eval/`) — live plots and metrics, plus the baseline
   comparison harness (static routes, BFS, UCS, independent A*).

Cost function: `cost(e) = d(e) * (1 + alpha * congestion(e)) * (1 + beta * risk(e))`; heuristic is Euclidean
distance to the nearest goal of the search, by default the nearest shelter (admissible and consistent).
