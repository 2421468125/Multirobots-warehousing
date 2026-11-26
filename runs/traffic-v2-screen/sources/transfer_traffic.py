"""Traffic-v2 observations, team potentials, and legal short-first-order starts."""

from collections import Counter
from math import inf

import numpy as np

from transfer_features import (
    OBS_DIM as BASE_OBS_DIM, _DISTANCE_SCALE, _FORWARD, _NO_BLOCKS, _OFFSETS,
    _distances, _geometry,
)


OBS_DIM = 94
CLEARANCE_ROWS = 4
RAY_ORDER = ("front", "right", "back", "left")
PICK_WEIGHT = 0.45
FLOW_WEIGHT = 0.12
WARM_START_STEPS = 50_000
WARM_START_CANDIDATES = 4


def _layout(env):
    return _geometry(env.grid_size, env.layout_rows, frozenset(env.walls), frozenset(env.goals))


def _shelf_cells(env):
    carried = {a.carrying_shelf.id for a in env.agents if a.carrying_shelf is not None}
    shelves, standing = set(), set()
    for shelf in env.shelfs:
        cell = shelf.x, shelf.y
        shelves.add(cell)
        if shelf.id not in carried:
            standing.add(cell)
    return shelves, frozenset(standing), carried


def _available_shelves(env, carried):
    return sorted((s.id, (s.x, s.y)) for s in env.request_queue if s.id not in carried)


def _forward_candidate(start, heading, loaded, size, walls, standing):
    x, y = start[0] + heading[0], start[1] + heading[1]
    target = x, y
    if not (0 <= x < size[1] and 0 <= y < size[0]) or target in walls or (
        loaded and target in standing
    ):
        return start
    return target


def possible_forwards(env):
    """One static candidate cell per agent; use its start for illegal forwards."""
    _, standing, _ = _shelf_cells(env)
    walls = getattr(env, "walls", _NO_BLOCKS)
    return [_forward_candidate((a.x, a.y), _FORWARD[a.dir.name], a.carrying_shelf is not None,
                               env.grid_size, walls, standing) for a in env.agents]


def _ray(start, direction, heading, right, floor, agents, shelves):
    x, y = start
    dx, dy = direction
    fx, fy = heading
    rx, ry = right
    distance = 1
    while True:
        x, y = x + dx, y + dy
        cell = x, y
        if cell not in floor:
            return 1 / distance, 1, 0, 0, 0, 0
        other = agents.get(cell)
        if other is not None:
            hx, hy = other
            return 1 / distance, 0, 0, 1, hx * fx + hy * fy, hx * rx + hy * ry
        if cell in shelves:
            return 1 / distance, 0, 1, 0, 0, 0
        distance += 1


def _clearance(start, heading, side, floor, standing):
    x, y = start
    fx, fy = heading
    sx, sy = side
    for row in range(CLEARANCE_ROWS):
        center, parallel = (x, y), (x + sx, y + sy)
        if center not in floor or parallel not in floor or center in standing or parallel in standing:
            return row
        x, y = x + fx, y + fy
    return CLEARANCE_ROWS


def _target_fields(geometry, candidates, blocked):
    return [(shelf_id, cell, _distances(geometry, cell, blocked)) for shelf_id, cell in candidates]


def _best_target(start, heading, candidates, exclude=()):
    """Select by the original BFS distance, front preference, and right preference."""
    x, y = start
    fx, fy = heading
    best_key = best = None
    for shelf_id, cell, field in candidates:
        if shelf_id in exclude:
            continue
        distance = field.get(start)
        if distance is None:
            continue
        dx, dy = cell[0] - x, cell[1] - y
        key = distance, -(dx * fx + dy * fy), dx * fy - dy * fx
        if best_key is None or key < best_key:
            best_key = key
            best = shelf_id, cell, field
    return best, best_key


def _relative_target(key):
    if key is None:
        return 0, 0, 0
    _, minus_front, minus_right = key
    return (1, -minus_front / (_DISTANCE_SCALE + abs(minus_front)),
            -minus_right / (_DISTANCE_SCALE + abs(minus_right)))


def _max_pick_weight(distances_by_shelf, n_empty):
    """Exact partial matching; rows ordered by shelf ID, columns by robot index."""
    dp = [0.0] + [-inf] * ((1 << n_empty) - 1)
    for row in distances_by_shelf:
        edges = [(1 << i, PICK_WEIGHT * _DISTANCE_SCALE / (_DISTANCE_SCALE + d))
                 for i, d in enumerate(row) if d is not None]
        next_dp = dp.copy()
        for mask, score in enumerate(dp):
            if score == -inf:
                continue
            for bit, weight in edges:
                if not mask & bit:
                    updated = mask | bit
                    value = score + weight
                    if value > next_dp[updated]:
                        next_dp[updated] = value
        dp = next_dp
    return max(dp)


def coord_features(env, *, potentials=True, diagnostics=True):
    """Build the 94-wide policy input and metadata from one warehouse snapshot.

    Set potentials=False to skip matching and legacy potential aggregates. Set
    both flags False for inference-only mode; omitted computations are None in
    the metadata, and observations are identical in all modes.
    """
    geometry = _layout(env)
    floor = geometry.neighbors
    shelves, standing, carried = _shelf_cells(env)
    requested = {(s.x, s.y) for s in env.request_queue}
    positions = [(a.x, a.y) for a in env.agents]
    headings = [_FORWARD[a.dir.name] for a in env.agents]
    agents = dict(zip(positions, headings))
    phases = ["seek" if a.carrying_shelf is None else "deliver" if p in requested else "return"
              for a, p in zip(env.agents, positions)]
    empty_positions = [p for p, phase in zip(positions, phases) if phase == "seek"]
    empty_fields = (_target_fields(geometry, _available_shelves(env, carried), _NO_BLOCKS)
                    if empty_positions else ())
    delivery_fields = (_target_fields(geometry, ((None, g) for g in geometry.goals), standing)
                       if "deliver" in phases else ())
    storage_fields = None

    n = len(positions)
    obs = np.zeros((n, OBS_DIM), dtype=np.float32)
    phi = np.empty(n, dtype=np.float32) if potentials else None
    primary_ids, primary_cells = [None] * n, [None] * n
    alternate_ids, alternate_cells = [None] * n, [None] * n
    share_primary = np.zeros(n, dtype=bool)
    downhill = [set() for _ in positions] if potentials or diagnostics else None
    blocked_path = np.zeros(n, dtype=bool) if downhill is not None else None
    for i, (start, heading, phase) in enumerate(zip(positions, headings, phases)):
        x, y = start
        fx, fy = heading
        right, left = (-fy, fx), (fy, -fx)
        loaded = phase != "seek"
        local = []
        for front, side in _OFFSETS:
            cell = x + front * fx - side * fy, y + front * fy + side * fx
            local.extend((cell not in floor, cell != start and cell in agents,
                          cell in shelves, cell in requested, cell in geometry.goals,
                          cell in geometry.storage))
        if phase == "seek":
            candidates = empty_fields
        elif phase == "deliver":
            candidates = delivery_fields
        elif start in geometry.storage:
            # The robot's own shelf does not prevent unloading at this cell.
            candidates = [(None, start, _distances(geometry, start, standing))]
        else:
            if storage_fields is None:
                vacant = ((None, s) for s in geometry.storage - shelves)
                storage_fields = _target_fields(geometry, vacant, standing)
            candidates = storage_fields
        target, key = _best_target(start, heading, candidates)
        if target is not None:
            primary_ids[i], primary_cells[i], field = target
            distance = key[0]
            if downhill is not None and distance > 0:
                steps = downhill[i] = {p for p in floor[start] if field.get(p) == distance - 1}
                blocked_path[i] = bool(steps) and all(p in agents for p in steps)
        if phi is not None:
            closeness = 0.0 if key is None else _DISTANCE_SCALE / (_DISTANCE_SCALE + key[0])
            if phase == "seek":
                phi[i] = PICK_WEIGHT * closeness
            elif phase == "deliver":
                phi[i] = 0.45 + 0.55 * closeness if target is not None else 0.0
            else:
                phi[i] = -0.20 + 0.20 * closeness
        local.extend((phase == "seek", phase == "deliver", phase == "return"))
        local.extend(_relative_target(key))
        obs[i, :BASE_OBS_DIM] = local
        rays = (heading, right, (-fx, -fy), left)
        obs[i, 60:84] = [value for ray in rays
                         for value in _ray(start, ray, heading, right, floor, agents, shelves)]
        obs[i, 84:86] = [_clearance(start, heading, side, floor, standing) / CLEARANCE_ROWS
                         for side in (left, right)]
        obs[i, 90:92] = start
        obs[i, 92:94] = _forward_candidate(start, heading, loaded, env.grid_size, env.walls, standing)

    counts = Counter(shelf_id for shelf_id in primary_ids if shelf_id is not None)
    for i, shelf_id in enumerate(primary_ids):
        if counts[shelf_id] > 1:
            share_primary[i] = True
            alternate, key = _best_target(positions[i], headings[i], empty_fields, counts)
            if alternate is not None:
                alternate_ids[i], alternate_cells[i], _ = alternate
            obs[i, 86:90] = (1, *_relative_target(key))

    flow = FLOW_WEIGHT * (1 - int(blocked_path.sum()) / n) if blocked_path is not None else None
    phi0 = phi1 = pick = None
    if phi is not None:
        pick = _max_pick_weight(([field.get(p) for p in empty_positions]
                                 for _, _, field in empty_fields), len(empty_positions))
        phi0 = phi.sum(dtype=np.float64)
        loaded_phi = sum(float(value) for value, phase in zip(phi, phases) if phase != "seek")
        phi1 = loaded_phi + pick + flow
    return obs, dict(n=n, phi0=phi0, phi1=phi1, pick=pick, flow=flow, blocked_path=blocked_path,
                     phi_individual=phi, phase=phases, primary_ids=primary_ids, alternate_ids=alternate_ids,
                     primary_cells=primary_cells, alternate_cells=alternate_cells, downhill=downhill,
                     share_primary=share_primary)


def team_shaped_reward(raw, phi_now, phi_next, done, weight=1.0, gamma=0.99):
    """Distribute the float64 team PBRS difference, zeroing only true terminal potential."""
    raw = np.asarray(raw, dtype=np.float64)
    next_value = 0.0 if done else float(phi_next)
    return raw + (weight * (gamma * next_value - float(phi_now))) / len(raw)


def _estimate_first_steps(env, geometry):
    _, standing, carried = _shelf_cells(env)
    empty = [(a.x, a.y) for a in env.agents if a.carrying_shelf is None]
    # In the graph with j removed from the obstacles, a shortest path from j
    # leaves via a neighbor and never reenters j. Share one standing-shelf BFS
    # per goal and reconstruct this outgoing edge for each requested j.
    goal_fields = [(g, _distances(geometry, g, standing)) for g in geometry.goals]
    best = inf
    for _, cell in _available_shelves(env, carried):
        field = _distances(geometry, cell, _NO_BLOCKS)
        empty_steps = min((field.get(p, inf) for p in empty), default=inf)
        if empty_steps == inf:
            continue
        loaded_steps = min((0 if g == cell else 1 + min(
            (field.get(neighbor, inf) for neighbor in geometry.neighbors[cell]), default=inf
        ) for g, field in goal_fields), default=inf)
        best = min(best, empty_steps + loaded_steps + 1)
    return best


def choose_start(env, base_seed, screen):
    """Reset to the best of four legal starts, or to the natural start unscreened."""
    base_seed = int(base_seed)
    if not screen:
        env.reset(seed=base_seed)
        return dict(selected_seed=base_seed, candidate_index=0, estimated_steps=None)
    seeds = [base_seed] + [int(np.random.SeedSequence([base_seed, 7301, k]).generate_state(1)[0])
                           for k in range(1, WARM_START_CANDIDATES)]
    geometry = _layout(env)
    best_index, best_score = 0, inf
    for index, seed in enumerate(seeds):
        env.reset(seed=seed)
        score = _estimate_first_steps(env, geometry)
        if score < best_score:
            best_index, best_score = index, score
    selected_seed = seeds[best_index]
    env.reset(seed=selected_seed)
    return dict(selected_seed=selected_seed, candidate_index=best_index, estimated_steps=best_score)
