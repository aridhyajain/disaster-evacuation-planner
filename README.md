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
| `sim/` | Simulation engine (timestep loop) |
| `eval/` | Metrics, evaluation harness, baselines |
| `viz/` | Visualisation |
| `tests/` | pytest test suite |
| `maps/` | Map JSON files |
| `outputs/` | Generated plots and results (gitignored) |
| `docs/` | Methodology and project documentation |

## Phases

| Phase | Owner | Scope |
|---|---|---|
| 1 | Aridhya | Environment, cost function, BFS/UCS/A*, agents, simulation engine, metrics, visualisation |
| 2 | Ratul | Space-time A*, reservation table, priority ordering, shelter agent, replanning, static-route and independent-A* baselines, evaluation harness |
| 3 | Tarun | Bayesian network, likelihood weighting, responders, communication, belief-based world view, full experiments |

## How to run

TBD — will be filled in as each phase is completed (see `HANDOFF.md`).
