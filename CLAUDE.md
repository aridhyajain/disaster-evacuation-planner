# CLAUDE.md — Multi-Agent Disaster Evacuation Planner

Python 3 university AI project. Full design: `docs/methodology.pdf`. Built sequentially in three phases:
Phase 1 (Aridhya: environment, search, simulation core), Phase 2 (Ratul: coordination and replanning),
Phase 3 (Tarun: Bayesian uncertainty, communication, final evaluation).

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

### d) No global mutable state
No module-level mutable state; pass state explicitly.

### e) Tests
Every module gets pytest tests in `tests/`. Run `pytest` before every commit.

### f) Dependencies
Any new dependency must be added to `requirements.txt`.

### g) Interface freeze after Phase 1
Once Phase 1 is merged, its public interfaces (planner signature, Agent base class, environment step API,
risk provider hook) are fixed. Any change must be recorded in `HANDOFF.md` and in the affected `.txt` docs.

### h) Phase handoff
Each phase ends with a `HANDOFF.md` section: what works, how to run it, interfaces, known issues.

### i) No git commands
Never run git commands (add, commit, push, branch, checkout, merge). The developer handles all git
operations manually.

## Architecture summary (methodology section 9)

Layered design, top to bottom:

1. **Simulation Engine** (`sim/`) — discrete timestep loop and scheduler; drives everything below.
2. **Environment Layer** (`env/`) — road graph G = (V, E) with length, capacity and hazard per edge; hazard
   spread model; congestion state recomputed from agent occupancy.
   **Agent Layer** (`agents/`) — evacuee (model-based goal agent with belief over road passability), shelter /
   coordinator, and emergency responder agents.
3. **Reasoning Layer** (`search/`, `coordination/`, `uncertainty/`) — A* and space-time A*, reservation table,
   Bayesian belief network (likelihood weighting) producing `risk(e)`, and the replanning trigger.
4. **Communication Bus** (`comms/`) — local-radius broadcast with message loss; agents merge incoming
   evidence into their beliefs.
5. **Visualisation & Metrics Collection** (`viz/`, `eval/`) — live plots and metrics, plus the baseline
   comparison harness (static routes, BFS, UCS, independent A*).

Cost function: `cost(e) = d(e) * (1 + alpha * congestion(e)) * (1 + beta * risk(e))`; heuristic is Euclidean
distance to the nearest shelter (admissible and consistent).
