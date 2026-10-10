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
| `search/` | World-view hook, cost function, BFS, UCS, A*, space-time A* |
| `agents/` | Agent base class, evacuee, shelter, responder |
| `coordination/` | Reservation table, priority ordering |
| `uncertainty/` | Bayesian network, likelihood weighting |
| `comms/` | Local broadcast bus |
| `sim/` | Simulation engine (timestep loop), scenario builder, command-line entry point |
| `eval/` | Metrics, quick comparison (the start of the evaluation harness), baselines |
| `viz/` | Visualisation (frames, animation, GIF, PNG) |
| `tests/` | pytest test suite |
| `maps/` | Map JSON files |
| `outputs/` | Generated plots and results (gitignored) |
| `docs/` | Methodology and the design decisions log |

Every `.py` file has a `.txt` file of the same name next to it with its full reference documentation.
The project rules are in [AGENTS.md](AGENTS.md), the handoff notes of each phase (what works, the frozen
interfaces, extension points, known issues) in [HANDOFF.md](HANDOFF.md), and the design decisions and
open items in [docs/design_decisions.md](docs/design_decisions.md).

## Phases

| Phase | Owner | Scope |
|---|---|---|
| 1 | Aridhya | Environment, cost function, BFS/UCS/A*, agents, simulation engine, metrics, visualisation |
| 2 | Ratul | Space-time A*, reservation table, priority ordering, shelter agent, replanning, static-route and independent-A* baselines, evaluation harness |
| 3 | Tarun | Bayesian network, likelihood weighting, responders, communication, belief-based world view, full experiments |

## How to run

All commands are run from the repository root. Use the project virtual environment: activate it
(see Setup) and type `python`, or call the interpreter directly: `venv/Scripts/python.exe` on
Windows, `venv/bin/python` on macOS / Linux. The examples below use `python`.

### Run the tests

```bash
python -m pytest
```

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
| `--hazard fire\|flood\|earthquake` | hazard preset (default `fire`) |
| `--ignitions K` | roads set on fire at the start (default 1) |
| `--spread P`, `--growth G` | override the preset's spread probability / growth rate (0 to 1) |
| `--max-steps N`, `--cutoff N` | run length (default 300); cutoff of the "evacuated before cutoff" metric |
| `--animate` | open an interactive animation window |
| `--gif PATH`, `--png PATH`, `--json PATH` | write a GIF, the final frame as PNG, the metrics as JSON |
| `--gif-step N` | with `--gif`: use every Nth timestep as a frame (default 1); the last timestep is always included |

### Animation, GIF and pictures

```bash
python -m sim.run --map tiny --agents 10 --animate
python -m sim.run --map city_grid_tight --agents 100 --seed 7 --gif outputs/tight_seed7.gif
python -m sim.run --map campus --agents 50 --seed 1 --png outputs/campus_final.png --json outputs/campus.json
python -m sim.run --map city_grid --agents 100 --seed 6 --gif outputs/long_run.gif --gif-step 10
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
and nodes expanded. This is the starting point of the Phase 2 evaluation harness.

### Sample maps

| Map | Size | What it is for |
|---|---|---|
| `tiny` | 8 nodes, 10 roads, 1 shelter (capacity 20), 1 exit | hand-checkable toy network with one bottleneck road (capacity 2) and one longer road; used by most tests and for a first look |
| `campus` | 30 nodes, 49 roads, 2 shelters (60 and 200), 2 exits | a small named campus (admin, library, hostels, lab block, gym, ...) with a main-gate shelter and a large sports-ground shelter; evacuations finish in about 5 timesteps, so the fire rarely matters: an easy case |
| `city_grid` | 10 x 10 grid, 180 roads, 3 corner shelters (60 each), 4 exits | medium city; 10 bottleneck roads of capacity 2 among roads of capacity 10; evacuations take about 20 timesteps and the fire interferes in roughly one seed in six |
| `city_grid_tight` | same layout as `city_grid`, shelters of capacity 35 | stress map for shelter admission: 3 x 35 = 105 places, so 100 agents fit overall, but the nearest shelters overflow when every agent routes for itself (capacity violations in 19 of 20 seeds); a coordinated planner should reach zero |
| `city_grid_overfull` | same layout as `city_grid`, shelters of capacity 30 | edge case "every shelter fills": 3 x 30 = 90 places for 100 agents, so at least 10 can never be sheltered |

The three `city_grid` maps differ only in shelter capacity. While shelters accept everybody (Phase 1) a
run is identical on all three; only the capacity violations differ.

Maps are JSON files in `maps/`; the format is described in `env/graph.txt` and the grid maps are made
with `env/map_generator.py`.
