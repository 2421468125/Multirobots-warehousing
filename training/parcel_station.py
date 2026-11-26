"""Independent parcel station with timed orders and designated storage slots."""

from collections.abc import Mapping
from itertools import chain, islice
from numbers import Integral
from typing import NamedTuple

from rware.warehouse import Action

if __package__:
    from .transfer_env import TransferWarehouse
else:
    from transfer_env import TransferWarehouse


class _Order(NamedTuple):
    id: str
    step: int
    shelf_at_start: tuple[int, int]


def _is_int(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


class ParcelStation(TransferWarehouse):
    """Run one external order schedule per episode using native robot actions.

    Each order's ``shelf_at_start`` identifies the shelf by its initial (x, y)
    position, even if that shelf is later returned to a different ``x`` slot.
    Orders for step 0 are visible on reset; step t arrivals are visible to the
    next decision, after step t has executed. An active slot opens on delivery,
    but the same shelf cannot be requested again until it has been unloaded.
    """

    def __init__(self, rows, n_agents, orders, max_active=6, max_steps=500):
        super().__init__(rows, n_agents, max_steps)
        if not _is_int(max_active) or max_active < 1:
            raise ValueError("max_active must be a positive integer")
        self.max_active = int(max_active)
        self.request_queue_size = 0  # Disable the legacy random reset queue.
        self._storage_cells = frozenset(self._storage)
        self._goal_cells = frozenset(self.goals)
        self._schedule = self._validate_orders(orders)

    def _validate_orders(self, orders):
        if not isinstance(orders, (list, tuple)):
            raise ValueError("orders must be a list of order records")
        schedule, ids = [], set()
        last_step = 0
        for index, record in enumerate(orders):
            if not isinstance(record, Mapping):
                raise ValueError(f"orders[{index}] must be an order record")
            order_id = record.get("id")
            step = record.get("step")
            cell = record.get("shelf_at_start")
            if not isinstance(order_id, str) or not order_id.strip() or order_id in ids:
                raise ValueError(f"orders[{index}].id must be a unique nonempty string")
            if not _is_int(step) or step < last_step:
                raise ValueError(f"orders[{index}].step must be a nonnegative integer in sorted order")
            if (not isinstance(cell, (list, tuple)) or len(cell) != 2
                    or not all(map(_is_int, cell)) or tuple(cell) not in self._storage_cells):
                raise ValueError(f"orders[{index}].shelf_at_start must identify an x storage cell")
            schedule.append(_Order(order_id, int(step), tuple(map(int, cell))))
            ids.add(order_id)
            last_step = step
        return tuple(schedule)

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        self._shelf_at_start = {(shelf.x, shelf.y): shelf for shelf in self.shelfs}
        self._waiting, self._active, self._returning = [], {}, {}
        self._arrived = self._returned = self._latency_total = 0
        self._advance_orders()
        return tuple(self._make_obs(agent) for agent in self.agents), info

    def _advance_orders(self):
        while self._arrived < len(self._schedule):
            order = self._schedule[self._arrived]
            if order.step > self._cur_steps:
                break
            self._waiting.append(order)
            self._arrived += 1

        if self._waiting and len(self._active) < self.max_active:
            carried = {agent.carrying_shelf for agent in self.agents}
            still_waiting = []
            for order in self._waiting:
                shelf = self._shelf_at_start[order.shelf_at_start]
                if (len(self._active) < self.max_active and shelf not in self._active
                        and shelf not in self._returning and shelf not in carried
                        and (shelf.x, shelf.y) in self._storage_cells):
                    self._active[shelf] = order
                else:
                    still_waiting.append(order)
            self._waiting = still_waiting
        self.request_queue = list(self._active)

    def step(self, actions):
        actions = list(actions)
        before = [(agent.x, agent.y, agent.carrying_shelf) for agent in self.agents]
        pickup_cells = {(shelf.x, shelf.y) for shelf in self._active}
        for i, ((x, y, load), action) in enumerate(zip(before, actions)):
            if Action(action) == Action.TOGGLE_LOAD:
                allowed = self._storage_cells if load is not None else pickup_cells
                if (x, y) not in allowed:
                    actions[i] = Action.NOOP.value

        # Native step resolves movement, collisions and legal toggles. Hide the
        # request queue to suppress native delivery scoring and random replacement.
        queue = self.request_queue
        self.request_queue = []
        try:
            _, rewards, done, truncated, info = super().step(actions)
        finally:
            self.request_queue = queue

        for i, (agent, (old_x, old_y, old_load)) in enumerate(zip(self.agents, before)):
            shelf = agent.carrying_shelf
            cell = agent.x, agent.y
            if shelf is None and old_load in self._returning:
                del self._returning[old_load]
                self._returned += 1
            elif cell != (old_x, old_y) and cell in self._goal_cells and shelf in self._active:
                order = self._active.pop(shelf)
                self._returning[shelf] = order
                self._latency_total += self._cur_steps - order.step
                self._cur_inactive_steps = 0
                agent.has_delivered = True
                rewards[i] = 1.0

        self._advance_orders()
        return tuple(self._make_obs(agent) for agent in self.agents), rewards, done, truncated, info

    def station_status(self):
        """Return JSON-ready counts and a small preview after reset or step."""
        delivered = self._returned + len(self._returning)
        # Keep the head of the waiting line visible even when all carriers are busy.
        live_orders = chain(
            ((order, "waiting") for order in self._waiting),
            ((order, "active") for order in self._active.values()),
            ((order, "returning") for order in self._returning.values()),
        )
        return {
            "arrived": self._arrived,
            "waiting": len(self._waiting),
            "active": len(self._active),
            "delivered": delivered,
            "returned": self._returned,
            "returning": len(self._returning),
            "mean_delivery_latency": self._latency_total / delivered if delivered else None,
            "next_arrival_step": (self._schedule[self._arrived].step
                                  if self._arrived < len(self._schedule) else None),
            "queue_preview": [
                {"id": order.id, "status": status, "age": self._cur_steps - order.step,
                 "step": order.step, "shelf_at_start": list(order.shelf_at_start)}
                for order, status in islice(live_orders, 8)
            ],
        }
