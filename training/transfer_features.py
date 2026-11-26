"""Map-relative policy observations and potential-based reward shaping for RWARE.

The observation adds dispatcher information: current global orders and map geometry
select a reachable target, but the policy receives only its relative displacement,
not a route, oracle action, absolute coordinates, or entity IDs. Evaluation needs
that same dispatcher information; it does not need to apply reward shaping.
"""
from collections import deque
from functools import lru_cache

import numpy as np


_FORWARD = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
_OFFSETS = tuple((forward, right) for forward in (1, 0, -1) for right in (-1, 0, 1))
_NEIGHBORS = tuple(_FORWARD.values())
_DISTANCE_SCALE = 8.0  # fixed in cells, independent of map dimensions
_NO_BLOCKS = frozenset()
OBS_DIM = len(_OFFSETS) * 6 + 3 + 3


class _Geometry:
    def __init__(self, size, rows, walls, goals):
        height, width = size
        floor = {(x, y) for y in range(height) for x in range(width)} - walls
        self.storage = frozenset((x, y) for x, y in floor if rows[y][x].lower() == "x")
        self.goals = goals
        self.neighbors = {
            (x, y): tuple((x + dx, y + dy) for dx, dy in _NEIGHBORS if (x + dx, y + dy) in floor)
            for x, y in floor
        }


_geometry = lru_cache(maxsize=32)(_Geometry)


@lru_cache(maxsize=1024)
def _distances(geometry, target, blocked):
    """Reverse BFS, cached by layout, target, and stationary shelf positions."""
    if target in blocked or target not in geometry.neighbors:
        return {}
    distances = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        distance = distances[cell] + 1
        for neighbor in geometry.neighbors[cell]:
            if neighbor not in distances and neighbor not in blocked:
                distances[neighbor] = distance
                queue.append(neighbor)
    return distances


def _target(geometry, start, candidates, blocked, fx, fy):
    x, y = start
    best = None
    for target in candidates:
        distance = _distances(geometry, target, blocked).get(start)
        if distance is None:
            continue
        dx, dy = target[0] - x, target[1] - y
        # Break ties in the robot's frame, not by x/y or request list order.
        key = distance, -(dx * fx + dy * fy), dx * fy - dy * fx
        if best is None or key < best:
            best = key
    if best is None:
        return (0, 0, 0), 0.0
    distance, minus_forward, minus_right = best
    forward = -minus_forward / (_DISTANCE_SCALE + abs(minus_forward))
    right = -minus_right / (_DISTANCE_SCALE + abs(minus_right))
    return (1, forward, right), _DISTANCE_SCALE / (_DISTANCE_SCALE + distance)


def features(env):
    """Return float32 observations [agents, OBS_DIM] and potentials [agents].

    Layout: 3x3 around the robot, front row first, then left to right. Cell
    channels are wall/border, other agent, shelf, requested shelf, goal,
    storage. Then one-hot phase (seek, deliver, return) and target (present,
    forward, right). Standing shelves obstruct loaded moves but not empty ones.
    Other robots are treated as transient obstacles and appear in the local view.
    """
    geometry = _geometry(env.grid_size, env.layout_rows, frozenset(env.walls), frozenset(env.goals))
    agents = {(a.x, a.y) for a in env.agents}
    carried = {(a.x, a.y) for a in env.agents if a.carrying_shelf is not None}
    shelves = {(s.x, s.y) for s in env.shelfs}
    requested = {(s.x, s.y) for s in env.request_queue}
    available = requested - carried
    standing = frozenset(shelves - carried)
    empty_storage = geometry.storage - shelves

    obs = np.empty((len(env.agents), OBS_DIM), dtype=np.float32)
    phi = np.empty(len(env.agents), dtype=np.float32)
    for i, agent in enumerate(env.agents):
        x, y = start = agent.x, agent.y
        fx, fy = _FORWARD[agent.dir.name]
        local = []
        for front, right in _OFFSETS:
            cell = x + front * fx - right * fy, y + front * fy + right * fx
            local.extend((cell not in geometry.neighbors, cell != start and cell in agents,
                          cell in shelves, cell in requested, cell in geometry.goals,
                          cell in geometry.storage))
        if agent.carrying_shelf is None:
            phase = (1, 0, 0)
            target, closeness = _target(geometry, start, available, _NO_BLOCKS, fx, fy)
            potential = 0.45 * closeness
        elif start in requested:
            phase = (0, 1, 0)
            target, closeness = _target(geometry, start, geometry.goals, standing, fx, fy)
            potential = 0.45 + 0.55 * closeness if target[0] else 0.0
        else:
            phase = (0, 0, 1)
            # The current cell is a valid unload location if it is storage:
            # the shelf on it is our own load, not a standing shelf.
            storage = empty_storage | {start} if start in geometry.storage else empty_storage
            target, closeness = _target(geometry, start, storage, standing, fx, fy)
            potential = -0.20 + 0.20 * closeness
        # Bands favor picking up a requested shelf with a reachable goal, not
        # arbitrary toggles: the unwanted-load potential is never positive.
        local.extend(phase)
        local.extend(target)
        obs[i] = local
        phi[i] = potential
    return obs, phi


def shaped_reward(raw, phi_old, phi_new, done, weight, gamma=0.99):
    """Apply w*(gamma*Phi(next)-Phi(now)) with zero terminal potential.

    Use the learner's discount. ``done`` marks an absorbing boundary, not a
    rollout cut that bootstraps. It must broadcast to the per-agent potentials
    (e.g. use ``done[..., None]`` for batched environment flags).
    """
    return np.asarray(raw) + weight * (gamma * np.where(done, 0.0, phi_new) - phi_old)
