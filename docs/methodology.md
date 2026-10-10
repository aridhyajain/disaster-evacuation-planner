# Multi-Agent Disaster Evacuation Planner: Methodology

Course: BCSE306L, Artificial Intelligence

> Plain-text copy of `docs/methodology.pdf`, for tools that cannot read PDFs. The PDF is the source of truth. Team member names and IDs are omitted. The work division in section 10 is the original four-member plan; the actual three-phase split (Phase 1, Phase 2, Phase 3) is described in `README.md` and `HANDOFF.md`.

## Abstract

Disasters such as floods, earthquakes, and urban fires demand evacuation decisions that are both fast and revisable. Conventional evacuation plans rely on fixed, precomputed routes and signage, which degrade badly once conditions deviate from the plan. Roads become impassable, hazards spread into corridors that were assumed safe, and bottlenecks form when large numbers of people are directed onto the same route.

The Multi-Agent Disaster Evacuation Planner is a simulation-based AI system in which multiple autonomous evacuee agents plan and continually revise routes toward shelters within a disaster-affected road network. The environment is partially observable, stochastic, dynamic, sequential, and multi-agent: hazards spread probabilistically, road blockages are reported through noisy channels, and the actions of one agent alter the travel cost experienced by others.

The system addresses three coupled problems.

1. **Route planning.** Each agent searches for a minimum-risk path using A* over a graph whose edge costs combine physical distance, current congestion, and hazard exposure.
2. **Coordination.** Agents plan in priority order over a time-expanded graph using a shared reservation table, so that routes are deconflicted in space and time rather than converging onto a single shortest path and producing the congestion the system is meant to avoid.
3. **Reasoning under uncertainty.** A Bayesian belief network fuses noisy sensor and responder reports into a posterior probability that each road segment is blocked, allowing agents to plan against expected cost rather than assumed ground truth.

Performance is measured against four baselines (static precomputed routes, BFS, Uniform Cost Search, and uncoordinated independent A*) on total and worst-case evacuation time, peak congestion, shelter capacity violations, and the proportion of agents reaching safety before hazard cutoff.

## Proposed Methodology

### 1. Environment Model

The disaster area is modelled as a weighted graph G = (V, E). Vertices represent intersections, building exits, and shelters; edges represent road segments annotated with length, capacity (persons per timestep), and a hazard level. Simulation advances in discrete timesteps. At each step, hazards spread to adjacent edges with a defined transition probability, and edge congestion is recomputed from agent occupancy.

Environment classification (Module 1): partially observable, stochastic, sequential, dynamic, discrete, multi-agent.

### 2. Agent Design

Three agent types are implemented, each specified using the PEAS framework:

| Agent | Performance measure | Environment | Actuators | Sensors |
|---|---|---|---|---|
| Evacuee | Time to reach shelter; cumulative hazard exposure; arrival before cutoff | Road graph, other agents, hazards | Move along edge, wait, replan, broadcast observation | Local edge state within perception radius, incoming broadcasts |
| Shelter / Coordinator | Occupancy within capacity; balanced load across shelters | Shelter set, inbound agents | Accept or refuse admission, publish capacity | Current occupancy, inbound reservations |
| Emergency Responder | Blockages resolved; coverage of unobserved regions | Road graph | Traverse edges, clear blockage, broadcast report | Direct observation of visited edges |

Evacuee agents are implemented as model-based goal agents maintaining an internal belief state over road passability.

### 3. Cost Function and Heuristic

For an edge e of length d(e):

```
cost(e) = d(e) × (1 + α · congestion(e)) × (1 + β · risk(e))
```

where congestion(e) ∈ [0,1] is current occupancy over capacity, risk(e) ∈ [0,1] is the posterior hazard probability, and α, β are tunable weights explored during evaluation.

The heuristic h(n) is the straight-line (Euclidean) distance from node n to the nearest shelter. Because both multipliers are ≥ 1, no edge can ever cost less than its physical length, so h never overestimates true cost. The heuristic is therefore admissible. Being derived from a metric distance, it is also consistent, guaranteeing that A* returns optimal paths without reopening closed nodes.

### 4. Multi-Agent Coordination (Cooperative A*)

Independent per-agent A* is insufficient: all agents observe the same graph and converge on the same optimal path, producing exactly the bottleneck the system aims to prevent. Coordination is therefore implemented as follows:

1. Agents are ordered by priority (proximity to hazard, then mobility class, with vulnerable agents given precedence).
2. Each agent searches over a time-expanded state space, where a state is a (node, timestep) pair and wait is a legal action.
3. A shared reservation table records the (node, timestep) and (edge, timestep) pairs claimed by already-planned agents. These are treated as blocked during subsequent searches, preventing collisions and enforcing edge capacity.
4. Shelter capacity is enforced by reserving a slot at admission time; when a shelter fills, its goal node is closed and later agents route to the next-best shelter.

This yields deconflicted, capacity-respecting plans and makes the coordination benefit directly measurable against the uncoordinated baseline.

### 5. Reasoning Under Uncertainty (Bayesian Belief Network)

Agents do not observe true road state. A Bayesian network models:

```
HazardType → HazardSpread(region) → RoadBlocked(e) → SensorReport(e)
→ ResponderReport(e)
```

Given accumulated reports, agents infer P(RoadBlocked(e) | evidence) using likelihood weighting, an approximate inference method appropriate given the network size and the need for per-timestep updates. The resulting posterior feeds the risk(e) term in the cost function, so agents plan against expected cost. When an agent physically observes an edge, the posterior collapses to the observed value and is broadcast to nearby agents.

### 6. Communication Protocol

Agents communicate by local broadcast within a fixed radius, subject to message loss. Messages carry: observed blockages, observed congestion, hazard sightings, and shelter capacity updates. Receiving agents merge incoming evidence into their belief network. Limiting communication range keeps the problem genuinely decentralised and makes information propagation itself an object of study.

### 7. Dynamic Replanning

An agent triggers replanning when any of the following occur:

- an edge on its committed path is observed or inferred blocked above threshold;
- its target shelter reaches capacity;
- its current path cost exceeds the original estimate by a set margin;
- or a higher-priority agent invalidates its reservation.

Replanning reuses the existing A* implementation from the agent's current node, so no separate mechanism is required.

### 8. Evaluation Plan

The coordinated system is compared against four baselines on identical scenarios:

| Baseline | Purpose |
|---|---|
| Static precomputed routes | Represents conventional signage-based evacuation |
| BFS | Optimal on hop count only; ignores cost entirely |
| Uniform Cost Search | Optimal but uninformed; isolates the value of the heuristic |
| Independent A* (no reservation) | Isolates the value of coordination |

Metrics: mean and worst-case evacuation time; percentage evacuated before hazard cutoff; peak and mean edge congestion; shelter capacity violations; nodes expanded per search (search efficiency); total replanning events.

Test scenarios: varying map size, agent count, hazard spread rate, and sensor noise level. Each configuration is run over multiple random seeds and results reported with means and variance.

### 9. System Architecture

```
┌───────────────────────────────────────────────────────┐
│ Simulation Engine                                     │
│ (discrete timestep loop, scheduler)                   │
└───────────────┬───────────────────────┬───────────────┘
                │                       │
    ┌───────────▼──────────┐  ┌─────────▼─────────────┐
    │ Environment Layer    │  │ Agent Layer           │
    │ • Road graph (G)     │  │ • Evacuee agents      │
    │ • Hazard model       │  │ • Shelter agents      │
    │ • Congestion state   │  │ • Responder agents    │
    └───────────┬──────────┘  └─────────┬─────────────┘
                │                       │
    ┌───────────▼───────────────────────▼─────────────┐
    │ Reasoning Layer                                 │
    │ • A* / space-time A*   • Reservation table      │
    │ • Bayesian belief net  • Replanning trigger     │
    └───────────┬─────────────────────────────────────┘
                │
    ┌───────────▼─────────────────────────────────────┐
    │ Communication Bus (local broadcast)             │
    └───────────┬─────────────────────────────────────┘
                │
    ┌───────────▼─────────────────────────────────────┐
    │ Visualisation & Metrics Collection              │
    └─────────────────────────────────────────────────┘
```

### 10. Implementation Plan

Stack: Python 3; NetworkX for graph representation; NumPy for state arrays; pgmpy (or a hand-rolled likelihood-weighting sampler) for Bayesian inference; Matplotlib or Pygame for visualisation.

Deliverable: a working prototype that loads a map, runs the simulation with live visualisation of agent movement and hazard spread, and outputs a comparison table across all baselines.

Work division (original plan, 4 members):

| Member | Responsibility |
|---|---|
| 1 | Environment: graph construction, hazard spread model, congestion dynamics, map loader |
| 2 | Search: A*, space-time A*, reservation table, BFS/UCS baselines |
| 3 | Uncertainty & communication: Bayesian network, likelihood weighting, broadcast protocol, belief merging |
| 4 | Agents, visualisation, evaluation harness, metrics collection, report |

### 11. Assumptions and Scope

- Agents move at uniform speed; individual mobility differences are abstracted into priority class only.
- The map is static in topology; only edge traversability and cost change.
- Agent count is bounded (order of hundreds), since the system models coordinated evacuation rather than city-scale crowd physics.
- Communication is unreliable but not adversarial.

### 12. Mapping to Course Modules

| Module | Concept applied |
|---|---|
| 1. Introduction | Intelligent agent structure, PEAS, environment classification |
| 2. Searching | BFS, UCS, A*, admissible and consistent heuristics |
| 5. Uncertainty | Bayesian belief network, approximate inference via likelihood weighting |
| 6. Planning | Planning as state-space search, multi-agent planning, acting in nondeterministic domains |
| 7. Perceiving & Acting | Perception under noise, inter-agent communication |
