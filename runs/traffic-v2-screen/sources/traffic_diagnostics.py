"""Action/state diagnostics shared by traffic training and frozen evaluation."""
from collections import Counter, deque
from dataclasses import dataclass
import json

from rware.warehouse import Action


FORWARD, NOOP = Action.FORWARD.value, Action.NOOP.value
TURN = (Action.LEFT.value, Action.RIGHT.value)
LOAD = Action.TOGGLE_LOAD.value
REPEAT_WINDOW = 3
PICKUP_WINDOW = 25
WIDTHS = ("0", "1", "2_3", "4")
WIDTH_FOR_ROWS = ("0", "1", "2_3", "2_3", "4")
WIDTH_COUNTERS = ("robot_steps", "eligible", "blocked", "noop", "wait_candidates", "wait_success")
COUNTERS = (
    "deliveries", "robot_steps", "forward", "eligible", "blocked", "repeat", "noop", "turn", "toggle_load",
    "intent_opportunities", "intent_forward", "distant_visible", "distant_blocked", "wait_candidates",
    "wait_success", "pickup_target_steps", "shared_pickup_target_steps", "pickup_events",
)


def _cells(rows):
    return tuple((int(x), int(y)) for x, y in rows)


def motion_events(p, q, chosen, after, recent):
    """Return per-robot forward/eligible/blocked/repeat flags; advance three-tick histories."""
    forward, eligible, blocked, repeat = [], [], [], []
    for start, dest, action, end, history in zip(_cells(p), _cells(q), chosen, after, recent):
        attempted = action == FORWARD
        can_advance = attempted and start != dest
        moved = tuple(end) != start
        failed = can_advance and not moved
        edge = (start, dest) if failed else None
        forward.append(attempted)
        eligible.append(can_advance)
        blocked.append(failed)
        repeat.append(failed and edge in history)
        if moved:
            history.clear()
        else:
            history.append(edge)
    return forward, eligible, blocked, repeat


def _conflict(pi, qi, pj, qj):
    return qi == qj or (qi == pj and qj == pi)


def _shelf_id(agent):
    return agent.carrying_shelf.id if agent.carrying_shelf is not None else None


@dataclass(frozen=True)
class StepBefore:
    p: tuple
    q: tuple
    chosen: tuple
    widths: tuple
    distant_visible: tuple
    pickup_target: tuple
    shared_pickup_target: tuple
    intent: tuple
    waits: tuple
    carried: tuple
    requested: frozenset


def lock_step(env, obs, info, actions):
    """Lock candidate pairs, partner progress targets and order IDs before env.step mutates them."""
    p, q = _cells(obs[:, 90:92]), _cells(obs[:, 92:94])
    chosen = tuple(actions)
    intents, waits, destinations = [], [], []
    for i, ((x, y), dest, action) in enumerate(zip(p, q, chosen)):
        intents.append(p[i] != dest and any(
            intended == dest or (p[j] == dest and intended == p[i])
            for j, intended in enumerate(destinations)
        ))
        destinations.append(dest if action == FORWARD else p[i])
        if p[i] == dest:
            continue
        for j in range(i):
            if (q[j] == p[j] or abs(x - p[j][0]) + abs(y - p[j][1]) > 2
                    or not _conflict(p[i], dest, p[j], q[j])
                    or (action == NOOP) == (chosen[j] == NOOP)):
                continue
            waiter, partner = (i, j) if action == NOOP else (j, i)
            waits.append((waiter, partner, frozenset(info["downhill"][partner])))

    widths = tuple(WIDTH_FOR_ROWS[int(max(left, right) * 4)] for left, right in obs[:, 84:86])
    rays = obs[:, 60:84].reshape(len(p), 4, 6)
    robot_ray = (rays[:, :, 3] == 1) & (rays[:, :, 0] > 0) & (rays[:, :, 0] <= .5)
    distant = (~obs[:, 1:54:6].any(axis=1)) & robot_ray.any(axis=1)
    pickup = (obs[:, 54] == 1) & (obs[:, 57] == 1)
    shared = pickup & (obs[:, 86] == 1)
    return StepBefore(p, q, chosen, widths, tuple(distant.tolist()), tuple(pickup.tolist()),
                      tuple(shared.tolist()), tuple(intents), tuple(waits),
                      tuple(_shelf_id(agent) for agent in env.agents),
                      frozenset(shelf.id for shelf in env.request_queue))


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


class EpisodeDiagnostics:
    def __init__(self, n):
        self.steps = 0
        self.first_delivery = None
        self.counts = Counter()
        self.widths = {width: Counter() for width in WIDTHS}
        self.recent = [deque(maxlen=REPEAT_WINDOW) for _ in range(n)]
        self.pickup_windows = []
        self.pickup_robots, self.pickup_shelves = set(), set()

    def update(self, before, env, raw):
        self.steps += 1
        deliveries = int(sum(raw))
        self.counts["deliveries"] += deliveries
        if deliveries and self.first_delivery is None:
            self.first_delivery = self.steps
        post = tuple((agent.x, agent.y) for agent in env.agents)
        forward, eligible, blocked, repeat = motion_events(before.p, before.q, before.chosen, post, self.recent)
        for i, (agent, action, width) in enumerate(zip(env.agents, before.chosen, before.widths)):
            width_counts = self.widths[width]
            for key, flag in (("robot_steps", 1), ("eligible", eligible[i]), ("blocked", blocked[i]),
                              ("noop", action == NOOP)):
                if flag:
                    self.counts[key] += 1
                    width_counts[key] += 1
            for key, flag in (("forward", forward[i]), ("repeat", repeat[i]), ("turn", action in TURN),
                              ("toggle_load", action == LOAD), ("intent_opportunities", before.intent[i]),
                              ("intent_forward", before.intent[i] and forward[i]),
                              ("distant_visible", before.distant_visible[i]),
                              ("distant_blocked", before.distant_visible[i] and blocked[i]),
                              ("pickup_target_steps", before.pickup_target[i]),
                              ("shared_pickup_target_steps", before.shared_pickup_target[i])):
                if flag:
                    self.counts[key] += 1
            shelf_id = _shelf_id(agent)
            if before.carried[i] is None and shelf_id in before.requested:
                self.counts["pickup_events"] += 1
                self.pickup_robots.add(i)
                self.pickup_shelves.add(shelf_id)
        for waiter, partner, downhill in before.waits:
            width_counts = self.widths[before.widths[waiter]]
            self.counts["wait_candidates"] += 1
            width_counts["wait_candidates"] += 1
            if post[partner] != before.p[partner] and post[partner] in downhill:
                self.counts["wait_success"] += 1
                width_counts["wait_success"] += 1
        if self.steps % PICKUP_WINDOW == 0:
            self.pickup_windows.append((len(self.pickup_robots), len(self.pickup_shelves)))
            self.pickup_robots.clear()
            self.pickup_shelves.clear()

    def row(self):
        c = self.counts
        windows = list(self.pickup_windows)
        if self.steps % PICKUP_WINDOW:
            windows.append((len(self.pickup_robots), len(self.pickup_shelves)))
        row = {key: c[key] for key in COUNTERS}
        n = len(self.recent)
        row.update(
            steps=self.steps, first_delivery_step=self.first_delivery,
            first_delivery_censored=int(self.first_delivery is None),
            first_delivery_observed_steps=self.first_delivery or self.steps,
            deliveries_per_robot=_ratio(c["deliveries"], n),
            conflict_rate=_ratio(c["blocked"], c["forward"]),
            blocked_per_eligible=_ratio(c["blocked"], c["eligible"]),
            repeat_per_100_robot_steps=_ratio(100 * c["repeat"], c["robot_steps"]),
            noop_rate=_ratio(c["noop"], c["robot_steps"]),
            forward_rate=_ratio(c["forward"], c["robot_steps"]),
            intent_forward_rate=_ratio(c["intent_forward"], c["intent_opportunities"]),
            distant_visible_rate=_ratio(c["distant_visible"], c["robot_steps"]),
            distant_blocked_rate=_ratio(c["distant_blocked"], c["distant_visible"]),
            useful_wait_rate=_ratio(c["wait_success"], c["wait_candidates"]),
            shared_pickup_target_rate=_ratio(c["shared_pickup_target_steps"], c["pickup_target_steps"]),
            pickup_robot_window_sum=sum(robots for robots, _ in windows),
            pickup_shelf_window_sum=sum(shelves for _, shelves in windows),
            pickup_window_count=len(windows), pickup_windows=json.dumps(windows, separators=(",", ":")),
            pickup_last_window_steps=(self.steps % PICKUP_WINDOW or PICKUP_WINDOW) if windows else 0,
        )
        for width, counts in self.widths.items():
            row.update({f"width_{width}_{key}": counts[key] for key in WIDTH_COUNTERS})
        return row
