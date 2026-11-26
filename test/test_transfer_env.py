import hashlib
from pathlib import Path
import sys
import unittest

import networkx as nx
import numpy as np
from rware.warehouse import Action, Direction, RewardType, Warehouse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from transfer_env import make_env, make_layout


class TransferEnvTests(unittest.TestCase):
    splits = {"train": 32, "validation": 8, "test": 12, "stress": 4}

    def test_map_fingerprints_reproduce_and_do_not_overlap(self):
        keys = [(split, i) for split, size in self.splits.items() for i in range(size)]

        def fingerprint(rows):
            self.assertIsInstance(rows, tuple)
            return hashlib.sha256("\n".join(rows).encode("ascii")).hexdigest()

        fingerprints = {key: fingerprint(make_layout(*key)) for key in keys}
        self.assertEqual(len(set(fingerprints.values())), 56)
        env = make_env(make_layout("train", 0), 4)
        env.reset(seed=100)
        env.reset()
        make_layout.cache_clear()
        self.assertEqual({key: fingerprint(make_layout(*key)) for key in reversed(keys)}, fingerprints)
        for split, size in self.splits.items():
            with self.assertRaises(ValueError):
                make_layout(split, size)
        with self.assertRaises(ValueError):
            make_layout("train", -1)
        with self.assertRaises(ValueError):
            make_layout("unknown", 0)

    def test_generated_map_connectivity_spawns_and_queue(self):
        areas = {split: [] for split in self.splits}
        for split, size in self.splits.items():
            for index in range(size):
                with self.subTest(split=split, index=index):
                    rows = make_layout(split, index)
                    height, width = len(rows), len(rows[0])
                    areas[split].append(height * width)
                    self.assertTrue(all(len(row) == width for row in rows))
                    cells = {(x, y): c for y, row in enumerate(rows) for x, c in enumerate(row)}
                    self.assertEqual(set(cells.values()), set(".xg#"))
                    floor = {p for p, c in cells.items() if c in ".g"}
                    storage = {p for p, c in cells.items() if c == "x"}
                    goals = {p for p, c in cells.items() if c == "g"}
                    walls = {p for p, c in cells.items() if c == "#"}
                    graph = nx.grid_2d_graph(width, height)
                    self.assertTrue(nx.is_connected(graph.subgraph(floor)))
                    self.assertTrue(all(not floor.isdisjoint(graph[s]) for s in storage))
                    self.assertGreaterEqual(len(storage), 6)
                    self.assertGreaterEqual(len(goals), 1)

                    for n in range(2, 7):
                        env = make_env(rows, n)
                        obs, info = env.reset(seed=100 * index + n)
                        self.assertEqual(env.grid_size, (height, width))
                        self.assertEqual(env.layout_rows, rows)
                        self.assertEqual(env.walls, walls)
                        self.assertEqual(set(env.goals), goals)
                        self.assertEqual({(s.x, s.y) for s in env.shelfs}, storage)
                        positions = {(a.x, a.y) for a in env.agents}
                        self.assertEqual(len(positions), n)
                        self.assertTrue(positions <= (floor | storage))
                        self.assertEqual(len(set(env.request_queue)), min(n, len(storage) - 1))
                        self.assertEqual(info, {})
                        self.assertIsInstance(obs, tuple)
                        self.assertTrue(env.observation_space.contains(obs))
                        self.assertTrue(all(o.shape == (71,) and o.dtype == np.float32 for o in obs))
        self.assertGreater(min(areas.pop("stress")), max(a for values in areas.values() for a in values))

    def test_walls_block_loaded_unloaded_and_queued_robots_then_deliver(self):
        # Seed puts both robots heading right next to the wall, with robot 1
        # already under the requested shelf. No simulator state is edited.
        rows = ("......", ".x#..g", "......", "...Xg.")
        env = make_env(rows, 2)
        env.reset(seed=10871)
        lead, follower = env.agents
        shelf = env.request_queue[0]
        self.assertEqual(env.walls, {(2, 1)})
        self.assertEqual((shelf.x, shelf.y), (1, 1))
        self.assertEqual((lead.x, lead.y, lead.dir), (1, 1, Direction.RIGHT))
        self.assertEqual((follower.x, follower.y, follower.dir), (0, 1, Direction.RIGHT))

        def drive(first, second=Action.NOOP):
            return env.step((first.value, second.value))[1]

        for loaded in (False, True):
            if loaded:
                self.assertEqual(drive(Action.TOGGLE_LOAD), [0, 0])
                self.assertIs(lead.carrying_shelf, shelf)
            self.assertEqual(drive(Action.FORWARD, Action.FORWARD), [0, 0])
            self.assertEqual((lead.x, lead.y), (1, 1))
            self.assertEqual((follower.x, follower.y), (0, 1))
            self.assertEqual((shelf.x, shelf.y), (1, 1))

        detour = [Action.RIGHT, Action.FORWARD, Action.LEFT] + [Action.FORWARD] * 4 + [Action.LEFT]
        for action in detour:
            self.assertEqual(drive(action), [0, 0])
        self.assertEqual(drive(Action.FORWARD), [1, 0])
        self.assertEqual((shelf.x, shelf.y), (5, 1))
        self.assertIs(lead.carrying_shelf, shelf)
        self.assertEqual(env.request_queue, [env.shelfs[1]])
        self.assertEqual(drive(Action.NOOP), [0, 0])

    def test_wall_free_custom_layout_matches_native_warehouse(self):
        rows = (".....", ".x.x.", ".g.g.", ".x.x.")
        kwargs = dict(shelf_columns=0, column_height=0, shelf_rows=0, n_agents=2,
                      msg_bits=0, sensor_range=1, request_queue_size=2, max_steps=20,
                      max_inactivity_steps=None, reward_type=RewardType.INDIVIDUAL)
        native = Warehouse(**kwargs, layout="\n".join(rows))
        transfer = make_env(rows, 2, max_steps=20)
        np.testing.assert_array_equal(transfer.reset(seed=41)[0], native.reset(seed=41)[0])
        for step, actions in enumerate(np.random.default_rng(92).integers(5, size=(20, 2)), 1):
            expected = native.step(actions)
            actual = transfer.step(actions)
            np.testing.assert_array_equal(actual[0], expected[0])
            self.assertEqual(actual[1:], expected[1:])
            self.assertEqual(actual[2:4], (step == 20, False))

    def test_invalid_custom_rows(self):
        for rows in ((), ("",), ("xg", "."), ("xgz",), ("x..",), ("g.#",), ("x\ng",)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                make_env(rows, 1)
        with self.assertRaises(ValueError):
            make_env(("xg##",), 3)


if __name__ == "__main__":
    unittest.main()
