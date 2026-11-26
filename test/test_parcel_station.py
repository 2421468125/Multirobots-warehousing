import json
from pathlib import Path
import sys
import unittest

from rware.warehouse import Action, Direction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from parcel_station import ParcelStation
from transfer_env import make_env
from transfer_features import features
from transfer_traffic import coord_features


ROWS = ("........", ".x.g.x#.", "........", ".#......")
A, B, GOAL, WALL = (1, 1), (5, 1), (3, 1), (6, 1)
WAIT, GO, LEFT, TOGGLE = (action.value for action in (
    Action.NOOP, Action.FORWARD, Action.LEFT, Action.TOGGLE_LOAD,
))


def order(id_, step, cell):
    return {"id": id_, "step": step, "shelf_at_start": list(cell)}


def place(env, *starts):
    for agent, (cell, direction) in zip(env.agents, starts):
        agent.x, agent.y = cell
        agent.dir = direction
        if agent.carrying_shelf is not None:
            agent.carrying_shelf.x, agent.carrying_shelf.y = cell
    env._recalc_grid()


class ParcelStationTests(unittest.TestCase):
    def status(self, env, **expected):
        status = env.station_status()
        self.assertEqual(status["arrived"], status["waiting"] + status["active"] + status["delivered"])
        self.assertEqual(status["delivered"], status["returned"] + status["returning"])
        self.assertEqual(status["active"], len(set(env.request_queue)))
        for key, value in expected.items():
            self.assertEqual(status[key], value, key)
        return status

    def drive(self, env, *actions, rewards=None):
        outcome = env.step(actions)
        self.assertEqual(outcome[1], rewards if rewards is not None else [0] * len(actions))
        self.status(env)
        return outcome

    def test_timed_arrivals_cap_and_updated_observation(self):
        env = ParcelStation(ROWS, 1, [order("first", 2, A), order("second", 2, B)], max_active=1)
        env.reset(seed=31)
        place(env, (A, Direction.RIGHT))
        self.status(env, arrived=0, active=0, next_arrival_step=2, mean_delivery_latency=None)
        self.drive(env, TOGGLE)
        self.status(env, arrived=0)
        obs, *_ = self.drive(env, TOGGLE)
        # Arrival occurs after step 2: the pickup was blocked, but the new observation flags the shelf.
        self.assertIsNone(env.agents[0].carrying_shelf)
        self.assertEqual(obs[0][42], 1)
        local, _ = features(env)
        traffic, _ = coord_features(env, potentials=False, diagnostics=False)
        self.assertEqual(tuple(local[0, 54:]), (1, 0, 0, 1, 0, 0))
        self.assertTrue((traffic[0, :60] == local[0]).all())
        self.status(env, arrived=2, active=1, waiting=1, next_arrival_step=None)
        self.assertEqual(env.request_queue, [env.shelfs[0]])

        self.drive(env, TOGGLE)
        self.drive(env, GO)
        self.drive(env, GO, rewards=[1])
        self.assertEqual(env.request_queue, [env.shelfs[1]])
        self.status(env, active=1, waiting=0, delivered=1, returning=1, mean_delivery_latency=3)
        self.drive(env, WAIT)
        self.status(env, arrived=2, delivered=1, returning=1)

    def test_repeat_waits_and_shelf_can_return_to_another_original_slot(self):
        schedule = [order("A1", 0, A), order("A2", 0, A), order("B1", 0, B),
                    order("A3", 3, A), order("B2", 3, B)]
        env = ParcelStation(ROWS, 2, schedule, max_active=2)
        initial_obs, _ = env.reset(seed=177)
        initial_status = self.status(env, arrived=3, waiting=1, active=2, next_arrival_step=3)
        self.assertEqual(initial_status['queue_preview'][0]['id'], 'A2')  # Oldest waiting order first.
        a_shelf, b_shelf = env.shelfs
        robot_a, robot_b = env.agents
        place(env, (A, Direction.RIGHT), (B, Direction.DOWN))
        self.assertEqual(env.request_queue, [a_shelf, b_shelf])

        self.drive(env, TOGGLE, TOGGLE)
        self.drive(env, GO, GO)
        self.drive(env, GO, WAIT, rewards=[1, 0])
        self.status(env, arrived=5, waiting=3, active=1, returning=1, mean_delivery_latency=3)
        self.drive(env, TOGGLE, TOGGLE)  # A is on g; B is on a corridor.
        self.assertIs(robot_a.carrying_shelf, a_shelf)
        self.assertIs(robot_b.carrying_shelf, b_shelf)
        self.drive(env, GO, WAIT)
        self.drive(env, TOGGLE, WAIT)  # A is now on a corridor.
        self.assertIs(robot_a.carrying_shelf, a_shelf)
        self.drive(env, GO, WAIT)
        self.drive(env, GO, WAIT)  # Native wall blocking keeps A at B's original slot.
        self.assertEqual((robot_a.x, robot_a.y), B)
        self.drive(env, TOGGLE, WAIT)
        self.assertIsNone(robot_a.carrying_shelf)
        self.assertEqual((a_shelf.x, a_shelf.y), B)
        status = self.status(env, active=2, waiting=2, delivered=1, returning=0, returned=1)
        self.assertEqual(env.request_queue, [b_shelf, a_shelf])
        self.assertIn({"id": "A2", "status": "active", "age": 9, "step": 0,
                       "shelf_at_start": list(A)}, status["queue_preview"])
        json.dumps(status)

        # The next request follows the shelf, not its original coordinate.
        self.drive(env, TOGGLE, WAIT)
        self.assertIs(robot_a.carrying_shelf, a_shelf)
        for action in (LEFT, LEFT, GO):
            self.drive(env, action, WAIT)
        self.drive(env, GO, WAIT, rewards=[1, 0])
        self.status(env, delivered=2, returned=1, returning=1, mean_delivery_latency=8.5)

        obs, _ = env.reset(seed=177)
        self.assertEqual(self.status(env), initial_status)
        self.assertEqual(env.request_queue, env.shelfs)
        self.assertIsNot(env.shelfs[0], a_shelf)
        self.assertEqual([(s.x, s.y) for s in env.shelfs], [A, B])
        self.assertTrue(all((old == new).all() for old, new in zip(initial_obs, obs)))

    def test_native_occupancy_conflict_prevents_delivery_until_real_arrival(self):
        env = ParcelStation(ROWS, 2, [order("first", 0, A)], max_steps=4)
        env.reset(seed=313)
        place(env, (A, Direction.RIGHT), (GOAL, Direction.RIGHT))
        self.drive(env, TOGGLE, WAIT)
        self.drive(env, GO, WAIT)
        self.drive(env, GO, WAIT)
        self.status(env, delivered=0)
        outcome = self.drive(env, GO, GO, rewards=[1, 0])
        self.assertEqual(outcome[2:4], (True, False))
        self.status(env, delivered=1)

    def test_defensive_wall_drop_and_no_scoring_without_motion(self):
        env = ParcelStation(ROWS, 1, [order("first", 0, A)])
        env.reset(seed=55)
        place(env, (A, Direction.RIGHT))
        self.drive(env, TOGGLE)
        # Inject positions that cannot normally occur with an undelivered load.
        place(env, (WALL, Direction.LEFT))
        self.drive(env, TOGGLE)
        self.assertIs(env.agents[0].carrying_shelf, env.shelfs[0])
        place(env, (GOAL, Direction.LEFT))
        self.drive(env, WAIT)
        self.status(env, delivered=0, active=1)

    def test_validate_invalid_schedules_and_capacity(self):
        valid = order("one", 0, A)
        for schedule in (None, [None], [{}], [valid, valid], [order("", 0, A)],
                         [order("one", -1, A)], [order("one", True, A)],
                         [order("later", 3, A), valid], [order("one", 0, GOAL)],
                         [order("one", 0, WALL)], [order("one", 0, (1.0, 1))]):
            with self.subTest(schedule=schedule), self.assertRaises(ValueError):
                ParcelStation(ROWS, 1, schedule)
        for cap in (0, -1, 1.5, True):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                ParcelStation(ROWS, 1, [valid], max_active=cap)

    def test_legacy_transfer_still_allows_unrequested_pickup_and_random_replacement(self):
        station = ParcelStation(ROWS, 1, [])
        station.reset(seed=63)
        place(station, (A, Direction.RIGHT))
        self.drive(station, TOGGLE)
        self.assertIsNone(station.agents[0].carrying_shelf)

        legacy = make_env(ROWS, 1)
        legacy.reset(seed=63)
        first = legacy.request_queue[0]
        other = next(s for s in legacy.shelfs if s is not first)
        place(legacy, ((other.x, other.y), Direction.RIGHT))
        legacy.step((TOGGLE,))
        self.assertIs(legacy.agents[0].carrying_shelf, other)
        legacy.step((TOGGLE,))

        start = first.x, first.y
        place(legacy, (start, Direction.RIGHT if start == A else Direction.LEFT))
        self.assertEqual(legacy.step((TOGGLE,))[1], [0])
        self.assertEqual(legacy.step((GO,))[1], [0])
        self.assertEqual(legacy.step((GO,))[1], [1])
        self.assertEqual(legacy.request_queue, [other])


if __name__ == "__main__":
    unittest.main()
