"""RWARE v2 map splits and native warehouse dynamics with solid walls.

Rows use '.' for corridors, 'x' for storage, 'g' for delivery goals, and '#'
for walls. Positions are (x, y), while grid_size is (height, width). The
fixed transfer comparator uses train map 0; the original registered RWARE
benchmark remains unchanged and is not part of these splits.
"""

from functools import lru_cache
from random import Random
from threading import Lock

from gymnasium import Env
from rware.warehouse import Agent, Direction, RewardType, Shelf, Warehouse


_SPLIT_SIZES = {"train": 32, "validation": 8, "test": 12, "stress": 4, "confirmation": 8}
_RESET_LOCK = Lock()  # RWARE uses shared counters to assign shelf and robot IDs.


def _neighbors(cell):
    x, y = cell
    return ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))


def _accessible(floor, storage):
    if any(floor.isdisjoint(_neighbors(cell)) for cell in storage):
        return False
    remaining = floor.copy()
    frontier = [remaining.pop()]
    while frontier:
        for neighbor in _neighbors(frontier.pop()):
            if neighbor in remaining:
                remaining.remove(neighbor)
                frontier.append(neighbor)
    return not remaining


@lru_cache(maxsize=sum(_SPLIT_SIZES.values()))
def make_layout(split: str, index: int) -> tuple[str, ...]:
    """Return a deterministic layout from one of the finite map splits (confirmation is reserved for follow-up, never training)."""
    if split not in _SPLIT_SIZES:
        raise ValueError(f"Unknown map split: {split!r}")
    if not 0 <= index < _SPLIT_SIZES[split]:
        raise ValueError(f"Map index out of range for {split}: {index}")

    # Map randomness is namespaced and never shares the episode's NumPy stream.
    rng = Random(f"rware-transfer-v2/{split}/{index}")
    height, width = (rng.randint(16, 21), rng.randint(15, 19)) if split == "stress" else (
        rng.randint(10, 13), rng.randint(10, 13)
    )
    cells = [(x, y) for y in range(height) for x in range(width)]
    all_cells = set(cells)
    n_storage = len(cells) // 5
    n_walls = rng.randint(len(cells) // 18, len(cells) // 10)

    while True:
        occupied = rng.sample(cells, n_storage + n_walls)
        storage = set(occupied[:n_storage])
        walls = set(occupied[n_storage:])
        floor = all_cells - storage - walls
        if _accessible(floor, storage):
            break

    # Vary the delivery locations while keeping them directly on the aisle network.
    perimeter = [cell for cell in cells if cell in floor and (
        cell[0] in (0, width - 1) or cell[1] in (0, height - 1)
    )]
    goals = set(rng.sample(perimeter, 2))
    tiles = {cell: char for group, char in ((storage, "x"), (walls, "#"), (goals, "g"))
             for cell in group}
    return tuple("".join(tiles.get((x, y), ".") for x in range(width)) for y in range(height))


class _WallAgent(Agent):
    def __init__(self, x, y, direction, msg_bits, walls):
        super().__init__(x, y, direction, msg_bits)
        self._walls = walls

    def req_location(self, grid_size):
        target = super().req_location(grid_size)
        # A wall acts like the outside boundary. Native step sees a stationary
        # robot in the collision graph, including when another robot is behind it.
        return (self.x, self.y) if target in self._walls else target


class TransferWarehouse(Warehouse):
    def __init__(self, rows, n_agents, max_steps):
        self.layout_rows = tuple(rows)
        if not self.layout_rows or not self.layout_rows[0] or any(
            len(row) != len(self.layout_rows[0]) for row in self.layout_rows
        ):
            raise ValueError("Layout must be a nonempty rectangle")
        layout = "\n".join(self.layout_rows).lower()
        if set(layout) - set(".xg#\n") or any("\n" in row for row in self.layout_rows):
            raise ValueError("Layout cells must be '.', 'x', 'g', or '#'")

        self.walls = set()
        self._storage = []
        self._spawnable = []
        for y, row in enumerate(self.layout_rows):
            for x, char in enumerate(row.lower()):
                if char == "#":
                    self.walls.add((x, y))
                else:
                    self._spawnable.append((x, y))
                    if char == "x":
                        self._storage.append((x, y))
        if not self._storage or "g" not in layout:
            raise ValueError("Layout needs at least one storage cell and one goal")
        if not 1 <= n_agents <= len(self._spawnable):
            raise ValueError("Number of robots must be between one and the number of nonwall cells")

        super().__init__(
            shelf_columns=0, column_height=0, shelf_rows=0, n_agents=n_agents,
            msg_bits=0, sensor_range=1, request_queue_size=min(n_agents, len(self._storage) - 1),
            max_inactivity_steps=None, max_steps=max_steps, reward_type=RewardType.INDIVIDUAL,
            layout=layout.replace("#", "."),
        )
        for x, y in self.walls:
            self.highways[y, x] = 0

    def reset(self, *, seed=None, options=None):
        Env.reset(self, seed=seed, options=options)
        self._cur_inactive_steps = self._cur_steps = 0
        # Match native reset, except walls are not shelf or spawn candidates.
        starts = self.np_random.choice(len(self._spawnable), self.n_agents, replace=False)
        directions = self.np_random.choice(list(Direction), self.n_agents)
        with _RESET_LOCK:
            Shelf.counter = Agent.counter = 0
            self.shelfs = [Shelf(x, y) for x, y in self._storage]
            self.agents = [
                _WallAgent(*self._spawnable[i], direction, self.msg_bits, self.walls)
                for i, direction in zip(starts, directions)
            ]
        self._recalc_grid()
        self.request_queue = list(self.np_random.choice(
            self.shelfs, self.request_queue_size, replace=False
        ))
        return tuple(self._make_obs(agent) for agent in self.agents), self._get_info()


def make_env(rows, n_agents, max_steps=500) -> TransferWarehouse:
    """Build an unwrapped RWARE v2 environment with native actions and rewards."""
    return TransferWarehouse(rows, n_agents, max_steps)
