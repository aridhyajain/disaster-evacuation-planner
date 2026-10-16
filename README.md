# Multi-Agent Disaster Evacuation Planner

A simulation-based AI system (BCSE306L, Artificial Intelligence) in which multiple autonomous evacuee agents plan and continually revise routes to shelters across a disaster-affected road network. Hazards spread probabilistically, road blockages are reported through noisy channels, and agents act on partial information. The system combines cost-aware route search (A*), coordinated space-time planning with a shared reservation table, and Bayesian reasoning under uncertainty, and is evaluated against four baselines (static routes, BFS, UCS, independent A*). The full design is in [docs/methodology.pdf](docs/methodology.pdf).

## Setup

```bash
python -m venv venv
```

Activate the environment:

- Windows: `venv\Scripts\activate`
- macOS / Linux: `source venv/bin/activate`

Then install dependencies:

```bash
pip install -r requirements.txt
```

## Folder overview

| Folder | Contents |
|---|---|
| `env/` | Road graph, map loader, hazard spread, congestion |
| `search/` | World-view hook, cost function, BFS, UCS, A*, space-time A* (Phase 2) |
| `agents/` | Agent base class, evacuee, coordinated evacuee and shelter agents (Phase 2), responder (Phase 3) |
| `coordination/` | Reservation table, priority ordering (Phase 2) |
| `uncertainty/` | Bayesian network, likelihood weighting, road sensors and the belief update |
| `comms/` | Local broadcast bus |
| `sim/` | Simulation engine (timestep loop), scenario builder, command-line entry point |
| `eval/` | Metrics, quick comparison of the Phase 1 methods, evaluation harness (Phase 2), belief accuracy and the experiments (Phase 3) |
| `viz/` | Visualisation (frames, animation, GIF, PNG) |
| `web/` | Replay website: recorded runs shown in the browser, with a local server and the exporter |
| `tests/` | pytest test suite |
| `maps/` | Map JSON files |
| `outputs/` | Generated plots and results (gitignored) |
| `docs/` | Methodology, the design decisions log and the published experiment results (`docs/results/`) |

Every `.py` file has a `.txt` file of the same name next to it with its full reference documentation.
The project rules are in [AGENTS.md](AGENTS.md), the handoff notes of each phase (what works, the frozen
interfaces, extension points, known issues) in [HANDOFF.md](HANDOFF.md), and the design decisions and
open items in [docs/design_decisions.md](docs/design_decisions.md).

## Phases

| Phase | Owner | Scope | Status |
|---|---|---|---|
| 1 | Aridhya | Environment, cost function, BFS/UCS/A*, agents, simulation engine, metrics, visualisation | complete |
| 2 | Ratul | Space-time A*, reservation table, priority ordering, shelter agent, replanning, static-route and independent-A* baselines, evaluation harness | complete (branch `phase-2`) |
| 3 | Tarun | Bayesian network, likelihood weighting, responders, communication, belief-based world view | complete (branch `phase-3`) |
| 3 addendum | Aridhya | Road sensors and belief update, full experiments (sweeps, plots, results) | complete (branch `phase-3-experiments`) |

## How to run

All commands are run from the repository root. Use the project virtual environment: activate it
(see Setup) and type `python`, or call the interpreter directly: `venv/Scripts/python.exe` on
Windows, `venv/bin/python` on macOS / Linux. The examples below use `python`.

### Run the tests

```bash
python -m pytest
```

Expect `1045 passed` in about 30 seconds. The suite is deterministic and opens no window.

### A single run

```bash
python -m sim.run --map campus --agents 50 --seed 1
```

This builds the scenario (map, one fire, 50 evacuees at random start nodes), runs it, and prints the
metrics: percentage evacuated, mean and worst evacuation time, waiting, shelter loads against capacity,
capacity violations, replans and nodes expanded. The same seed always gives the same run.

| Option | Meaning |
|---|---|
| `--map NAME\|PATH` | a map in `maps/` without `.json`, or a path (default `campus`) |
| `--agents N`, `--seed S` | number of evacuees (default 50), scenario seed (default 0) |
| `--planner bfs\|ucs\|astar` | route planner (default `astar`) |
| `--static` | static-route baseline: agents never replan |
| `--coordinated` | the coordinated method (Phase 2): space-time A* with a shared reservation table, shelter admission and priority ordering; needs `--planner astar` (the default) and no `--static` |
| `--vulnerable P` | share of vulnerable agents (mobility class 1), 0 to 1 (default 0); only the coordinated method uses it (its priority order plans them first); a baseline run is unchanged by it |
| `--hazard fire\|flood\|earthquake` | hazard preset (default `fire`) |
| `--ignitions K` | roads set on fire at the start (default 1) |
| `--spread P`, `--growth G` | override the preset's spread probability / growth rate (0 to 1) |
| `--max-steps N`, `--cutoff N` | run length (default 300); cutoff of the "evacuated before cutoff" metric |
| `--animate` | open an interactive animation window |
| `--gif PATH`, `--png PATH`, `--json PATH` | write a GIF, the final frame as PNG, the metrics as JSON |
| `--gif-step N` | with `--gif`: use every Nth timestep as a frame (default 1); the last timestep is always included |

### The coordinated method (Phase 2)

```bash
python -m sim.run --map city_grid_tight --agents 100 --seed 7 --coordinated
```

The same map, fire and start nodes as the baselines, but every agent plans with **space-time A\***
over `(node, timestep)` states, with waiting as an action.

- **Road slots.** Each agent claims the `(road, timestep)` slots of its route in a shared
  **reservation table**, and later agents treat full slots as blocked. A plan that fits the
  table is never refused entry.
- **Shelter places.** Each agent reserves a place at its shelter. A shelter **closes** when
  every place is reserved, so later agents route to the next one. The engine admits an agent
  only where it holds its place, and lets it pass through every other shelter.
- **Priority.** Agents plan in **priority order**: nearest to the hazard first and, at equal
  distance, vulnerable agents first.
- **Replanning.** An agent replans when any road still ahead of it is blocked, when it loses
  its shelter place, or when it misses its departure time.

In this example independent A* puts 40 agents in shelter `r9c0` (capacity 35); the
coordinated run evacuates all 100 with no shelter over capacity, a mean evacuation time of
5.6 and 3 wait steps in total.

The baselines keep the Phase 1 rule (every shelter accepts everybody), so their
`capacity violations` measure how much uncoordinated evacuation overfills the shelters.

### Animation, GIF and pictures

```bash
python -m sim.run --map tiny --agents 10 --animate
python -m sim.run --map city_grid_tight --agents 100 --seed 7 --gif outputs/tight_seed7.gif
python -m sim.run --map campus --agents 50 --seed 1 --png outputs/campus_final.png --json outputs/campus.json
python -m sim.run --map city_grid --agents 100 --seed 6 --gif outputs/long_run.gif --gif-step 10
python -m sim.run --map city_grid_tight --agents 100 --seed 7 --coordinated --gif outputs/tight_seed7_coordinated.gif
```

An interactive window opens only with `--animate`; the GIF, PNG and JSON options work without a display.
Files go wherever you point them; `outputs/` is the conventional place (it is not tracked by git). Making
a GIF takes about a third of a second per frame, so a run that lasts the full 300 timesteps (some agents
stranded, as in the last example) takes a minute and a half; `--gif-step 10` keeps every tenth timestep
and brings that down to about ten seconds.

What the picture shows: green squares are shelters (labelled with `load/capacity`, red when over
capacity), blue triangles exits, grey dots intersections. Road width is proportional to capacity; roads
turn from grey through orange to red as the hazard grows, and blocked roads are black and dashed.
Agents are dots: blue = moving, orange = waiting, red = stranded; agents that have arrived are not drawn.

### Quick comparison of the methods

```bash
python -m eval.quick_compare --map city_grid_tight --agents 100 --seeds 20
```

Runs `bfs`, `ucs`, `astar` and `static` (astar without replanning) on seeds 0 to 19 (the same fire and
start nodes for every method on a given seed) and prints mean and standard deviation of: percentage
evacuated, mean and worst evacuation time, wait steps, most agents waiting at once, shelter capacity
violations, replans (the `no_plan` retries of stranded agents are a separate column), stranded agents
and nodes expanded. These are the Phase 1 methods only; the evaluation harness below adds the
coordinated method.

### Evaluation harness (Phase 2)

```bash
python -m eval.harness --map city_grid_tight --agents 100 --seeds 20
```

Runs the four baselines (`bfs`, `ucs`, `astar` = independent A\*, `static`) and `coordinated`
on seeds 0 to 19. For a given seed every method faces the same fire and the same start nodes.
The table has the same ten columns as the quick comparison, with the same meanings, plus
`exposure` (mean cumulative hazard per agent) and `mean_cong` (mean congestion of the roads in
use). It takes about 13 seconds. Excerpt, mean (std) over the 20 seeds:

| method | %evac | mean_t | worst_t | wait_steps | max_wait | cap_viol | nodes_exp |
|---|---|---|---|---|---|---|---|
| bfs | 98.6 (4.7) | 6.3 (0.7) | 18.1 (3.4) | 134.2 (47.0) | 17.8 (4.1) | 6.0 (3.8) | 4145 (1044) |
| ucs | 99.0 (4.5) | 6.3 (0.9) | 18.0 (3.7) | 132.8 (46.4) | 17.6 (4.1) | 6.2 (3.5) | 4066 (774) |
| astar | 99.0 (4.5) | 6.3 (1.0) | 18.2 (4.2) | 132.7 (46.6) | 17.6 (4.1) | 6.2 (3.4) | 1356 (650) |
| static | 97.9 (5.9) | 6.1 (0.8) | 17.1 (3.0) | 742.5 (1691.5) | 18.2 (4.1) | 5.7 (3.8) | 1162 (101) |
| **coordinated** | **99.4 (2.7)** | **5.3 (0.4)** | **11.8 (3.2)** | **2.1 (2.3)** | **1.1 (0.9)** | **0.0 (0.0)** | 2501 (3497) |

On the stress map the coordinated method:

- has **no capacity violations** (independent A\* averages 6.2);
- **evacuates slightly more agents** (99.4 % against 99.0 %);
- **is faster** (mean 5.3 against 6.3 timesteps, worst 11.8 against 18.2);
- **almost never waits** (2.1 wait steps per run against 132.7).

Its price is search effort: it expands `(node, timestep)` states, 2501 against 1356. On
`city_grid_overfull` it stays at 0 violations and shelters 89.7 % of the agents (at most 90 %
fit), while independent A\* overfills the shelters by 14.7 agents.

| Option | Meaning |
|---|---|
| `--map`, `--agents`, `--seeds`, `--hazard`, `--ignitions`, `--max-steps`, `--cutoff` | as for the quick comparison |
| `--methods a,b,...` | only these methods, in this order (default: all five) |
| `--vulnerable P` | share of vulnerable agents in every run; it changes only the coordinated row (priority order), the baselines ignore mobility class |
| `--json PATH` | also write the rows (mean, std, n per column) as JSON |

From Python: `eval.harness.compare(...)` returns the rows, and `run_all(...)` returns the
per-seed `RunResult`s of every method.

### Experiments (Phase 3)

```bash
python -m eval.experiments --quick
```

A smoke run of about 5 seconds (3 seeds, two points per sweep, 20 agents) that writes to
`outputs/experiments_quick/`.

```bash
python -m eval.experiments
```

The full experiments of the methodology: four sweeps, each over seeds 0 to 19, with the methods
`static`, `astar` (independent A\*), `coordinated`, `belief` (independent A\* that plans on a
belief fed by noisy road sensors) and `responder` (the same with two responders). It takes about
6 minutes, prints its progress per sweep point and the expected total duration after the first
point, and writes a JSON file, a CSV file and PNG line plots per sweep to `outputs/experiments/`.

| Sweep | Values | Fixed |
|---|---|---|
| `agent_count` | 50, 100, 150, 200 agents | `city_grid_tight` (105 shelter places), fire |
| `spread` | fire spread probability 0.05, 0.10, 0.15, 0.20 | `city_grid_tight`, 100 agents |
| `map_size` | generated grids 6x6, 8x8, 10x10, 14x14 | one agent per node, shelter capacity about 105 % of the agents |
| `noise` | sensor noise 0.0, 0.1, 0.2, 0.3, 0.4 | `city_grid_tight`, 100 agents; `astar` and `coordinated` as true-state reference lines |

```bash
python -m eval.experiments --publish
```

The same run, and it also copies the result files to `docs/results/` (tracked by git) and
rewrites [docs/results/README.md](docs/results/README.md), which lists every file, the command
that produced it and the headline numbers. The findings and the limitations of the experiments
are in [HANDOFF.md](HANDOFF.md) (Phase 3, section 5).

| Option | Meaning |
|---|---|
| `--sweeps a,b,...` | only these sweeps (default: all four) |
| `--seeds N` | seeds 0 to N-1 (default 20; 3 with `--quick`) |
| `--quick` | the smoke run |
| `--out PATH` | output folder (default `outputs/experiments`) |
| `--publish [DIR]` | also copy the results to `DIR` (default `docs/results`); not allowed with `--quick` |

Sensor noise is the probability that a road sensor reports the wrong state. From Python it is one
keyword of the scenario builder; without it a belief-based agent gets no sensor reports at all:

```python
from sim.scenario import build_scenario

result = build_scenario("maps/city_grid_tight.json", 100, 7, belief_view=True, sensor_noise=0.2).run()
```

### Replay website

A one-page website that replays recorded runs of the simulator side by side: choose 50, 100 or 150
agents, one of three fires (seeds 3, 7 and 11) and a method for each pane (independent A*,
coordinated, or belief with sensor noise 0.1), then press Play or drag the timeline. Under the
replay are the 20-seed averages and the result plots of `docs/results/`. It needs no extra packages.

```
python -m web.serve                 # opens http://localhost:8000/web/index.html
python -m web.serve --port 9000 --no-browser
python -m web.export_runs           # record the runs again (only if the simulator changes)
```

Open the page through the server; double-clicking `web/index.html` shows a message instead, because
a browser does not let a file page read `web/runs.json`. The page replays frames recorded with the
project's own simulator and does not simulate anything in the browser. The 20-seed averages are
copied from `docs/results/agent_count.csv` into the page by hand. See `web/export_runs.txt`,
`web/serve.txt` and DD-042.

### Sample maps

| Map | Size | What it is for |
|---|---|---|
| `tiny` | 8 nodes, 10 roads, 1 shelter (capacity 20), 1 exit | hand-checkable toy network with one bottleneck road (capacity 2) and one longer road; used by most tests and for a first look |
| `campus` | 30 nodes, 49 roads, 2 shelters (60 and 200), 2 exits | a small named campus (admin, library, hostels, lab block, gym, ...) with a main-gate shelter and a large sports-ground shelter; evacuations finish in about 5 timesteps, so the fire rarely matters: an easy case |
| `city_grid` | 10 x 10 grid, 180 roads, 3 corner shelters (60 each), 4 exits | medium city; 10 bottleneck roads of capacity 2 among roads of capacity 10; evacuations take about 20 timesteps and the fire interferes in roughly one seed in six |
| `city_grid_tight` | same layout as `city_grid`, shelters of capacity 35 | stress map for shelter admission: 3 x 35 = 105 places, so 100 agents fit overall, but the nearest shelters overflow when every agent routes for itself (capacity violations in 19 of 20 seeds); the coordinated method reaches zero in every seed |
| `city_grid_overfull` | same layout as `city_grid`, shelters of capacity 30 | edge case "every shelter fills": 3 x 30 = 90 places for 100 agents, so at least 10 can never be sheltered (with the coordinated method they stay stranded and retry) |

The three `city_grid` maps differ only in shelter capacity. For the baselines (shelters accept
everybody) a run is identical on all three and only the capacity violations differ. The
coordinated method enforces the capacities, so its runs differ.

Maps are JSON files in `maps/`; the format is described in `env/graph.txt` and the grid maps are made
with `env/map_generator.py`.
