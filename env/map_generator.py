"""Seeded generator for rectangular grid maps (Phase 1, step 1).

Used to create ``maps/city_grid.json`` and, later, maps of different sizes for the
evaluation experiments. Full reference documentation: ``env/map_generator.txt``.
"""

from __future__ import annotations

import math

import numpy as np

from env.graph import InvalidValueError, NodeType, RoadGraph


def _require_int(name: str, value: object, minimum: int) -> None:
    """Raise ``InvalidValueError`` unless ``value`` is an int >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise InvalidValueError(f"{name} must be an int >= {minimum}, got {value!r}")


def generate_grid_map(
    rows: int,
    cols: int,
    shelters: int,
    seed: int | np.random.Generator,
    *,
    exits: int = 0,
    spacing: float = 1.0,
    road_capacity: int = 10,
    low_capacity_roads: int = 0,
    low_capacity: int = 2,
    shelter_capacity: int = 50,
    name: str | None = None,
) -> RoadGraph:
    """Generate a ``rows`` x ``cols`` grid road map with uniform road lengths.

    Node ``r{row}c{col}`` sits at ``(col * spacing, row * spacing)`` and is joined to its
    horizontal and vertical neighbours by roads of length ``spacing``. Shelters are placed
    on the boundary, corners first; exits and low-capacity roads are chosen uniformly at
    random. The same arguments (including ``seed``) always produce the same map.

    Args:
        rows, cols: Grid size (each >= 1, at least 2 nodes in total).
        shelters: Number of shelter nodes (1 .. number of boundary nodes).
        seed: Integer seed, or an existing ``numpy.random.Generator`` to draw from.
        exits: Number of EXIT nodes, chosen among the non-shelter nodes.
        spacing: Distance between adjacent nodes, i.e. the length of every road (> 0).
        road_capacity: Capacity of a normal road (max agents on it at the same time, >= 1).
        low_capacity_roads: How many roads get ``low_capacity`` instead.
        low_capacity: Capacity of a low-capacity (bottleneck) road (>= 1).
        shelter_capacity: Capacity of every shelter (>= 1).
        name: Map name; defaults to ``"grid_{rows}x{cols}"``.

    Returns:
        A validated ``RoadGraph`` (every node can reach a shelter).

    Raises:
        InvalidValueError: If any argument is out of range.
    """
    _require_int("rows", rows, 1)
    _require_int("cols", cols, 1)
    if rows * cols < 2:
        raise InvalidValueError("the grid needs at least 2 nodes (rows * cols >= 2)")
    if isinstance(spacing, bool) or not isinstance(spacing, (int, float)) or not (
        math.isfinite(spacing) and spacing > 0
    ):
        raise InvalidValueError(f"spacing must be a finite number > 0, got {spacing!r}")
    _require_int("road_capacity", road_capacity, 1)
    _require_int("low_capacity", low_capacity, 1)
    _require_int("shelter_capacity", shelter_capacity, 1)

    cells = [(r, c) for r in range(rows) for c in range(cols)]
    corners = list(dict.fromkeys([(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)]))
    other_boundary = [
        (r, c)
        for r, c in cells
        if (r in (0, rows - 1) or c in (0, cols - 1)) and (r, c) not in corners
    ]
    roads = [
        ((r, c), neighbour)
        for r, c in cells
        for neighbour in ((r, c + 1), (r + 1, c))
        if neighbour[0] < rows and neighbour[1] < cols
    ]

    boundary_count = len(corners) + len(other_boundary)
    _require_int("shelters", shelters, 1)
    if shelters > boundary_count:
        raise InvalidValueError(
            f"shelters must be <= {boundary_count} (the number of boundary nodes), got {shelters}"
        )
    _require_int("exits", exits, 0)
    if exits > len(cells) - shelters:
        raise InvalidValueError(
            f"exits must be <= {len(cells) - shelters} (the non-shelter nodes), got {exits}"
        )
    _require_int("low_capacity_roads", low_capacity_roads, 0)
    if low_capacity_roads > len(roads):
        raise InvalidValueError(
            f"low_capacity_roads must be <= {len(roads)} (the number of roads), "
            f"got {low_capacity_roads}"
        )

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    # Draw order is fixed (shelters, exits, low-capacity roads) so maps are reproducible.
    shelter_order = [corners[i] for i in rng.permutation(len(corners))]
    shelter_order += [other_boundary[i] for i in rng.permutation(len(other_boundary))]
    shelter_cells = set(shelter_order[:shelters])
    free_cells = [cell for cell in cells if cell not in shelter_cells]
    exit_cells = {free_cells[i] for i in rng.permutation(len(free_cells))[:exits]}
    low_roads = {int(i) for i in rng.permutation(len(roads))[:low_capacity_roads]}

    graph = RoadGraph(name if name is not None else f"grid_{rows}x{cols}")
    for r, c in cells:
        if (r, c) in shelter_cells:
            graph.add_node(f"r{r}c{c}", c * spacing, r * spacing, NodeType.SHELTER, shelter_capacity)
        else:
            node_type = NodeType.EXIT if (r, c) in exit_cells else NodeType.INTERSECTION
            graph.add_node(f"r{r}c{c}", c * spacing, r * spacing, node_type)
    for index, ((r1, c1), (r2, c2)) in enumerate(roads):
        graph.add_edge(
            f"r{r1}c{c1}",
            f"r{r2}c{c2}",
            capacity=low_capacity if index in low_roads else road_capacity,
            length=float(spacing),
        )
    graph.validate()
    return graph
