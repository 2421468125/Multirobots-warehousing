"""CPU tests of the map-relative observation and shaping contract."""
from math import isqrt
from pathlib import Path
import sys
import unittest

import numpy as np
from rware.warehouse import Action, Direction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from transfer_env import make_env
from transfer_features import OBS_DIM, features, shaped_reward


def _state(cells, robots, orders, width=9, height=9):
    rows = tuple(''.join(cells.get((x, y), '.') for x in range(width)) for y in range(height))
    env = make_env(rows, n_agents=len(robots))
    env.reset(seed=7)
    for agent, ((x, y), direction) in zip(env.agents, robots):
        agent.x, agent.y, agent.dir = x, y, direction
    env.request_queue = [shelf for shelf in env.shelfs if (shelf.x, shelf.y) in orders]
    env._recalc_grid()
    return env


def _load(env, robot, position):
    shelf = next(s for s in env.shelfs if (s.x, s.y) == position)
    robot.carrying_shelf = shelf
    shelf.x, shelf.y = robot.x, robot.y
    env._recalc_grid()


class TransferFeaturesTest(unittest.TestCase):
    def test_translation_and_rotation_including_tied_orders(self):
        cells = {(1, 2): 'x', (5, 2): 'x', (4, 5): '#', (6, 4): 'g', (6, 6): 'x'}
        robots = [((3, 4), Direction.UP), ((4, 3), Direction.LEFT)]
        orders = [(1, 2), (5, 2)]
        expected_obs, expected_phi = features(_state(cells, robots, orders))
        self.assertEqual(expected_obs.shape, (2, OBS_DIM))
        self.assertEqual(expected_phi.shape, (2,))
        self.assertEqual(expected_obs.dtype, np.float32)
        self.assertEqual(expected_phi.dtype, np.float32)
        self.assertEqual(expected_obs[0, -3], 1)
        self.assertGreater(expected_obs[0, -2], 0)
        self.assertNotEqual(expected_obs[0, -1], 0)

        translate = lambda p: (p[0] + 1, p[1] + 1)
        rotate = lambda p: (8 - p[1], p[0])
        clockwise = {Direction.UP: Direction.RIGHT, Direction.LEFT: Direction.UP}
        for move, directions in [(translate, {}), (rotate, clockwise)]:
            with self.subTest(move=move):
                env = _state({move(p): c for p, c in cells.items()},
                             [(move(p), directions.get(d, d)) for p, d in robots],
                             [move(p) for p in orders])
                obs, phi = features(env)
                np.testing.assert_array_equal(obs, expected_obs)
                np.testing.assert_array_equal(phi, expected_phi)

    def test_wall_and_boundary_are_visible_and_distance_follows_detour(self):
        cells = {(3, y): '#' for y in range(5)}
        cells.update({(4, 1): 'x', (5, 1): 'g', (6, 2): 'x'})
        env = _state(cells, [((2, 0), Direction.DOWN)], [(4, 1)])
        obs, old = features(env)
        patch_width = isqrt((OBS_DIM - 6) // 6)
        center = patch_width // 2
        walls = obs[0, :-6].reshape(patch_width, patch_width, 6)[:, :, 0]
        self.assertEqual(walls[center, center - 1], 1)  # solid wall on the robot's left
        self.assertEqual(walls[center + 1, center], 1)  # beyond map edge behind robot
        self.assertEqual(walls[center - 1, center], 0)
        # At y=1 the Manhattan distance is minimal, but the true path goes down
        # to y=5 to bypass the wall. Both legal forward steps make progress.
        first_obs, _, terminated, truncated, _ = env.step([Action.FORWARD.value])
        del first_obs
        self.assertFalse(terminated or truncated)
        _, closer = features(env)
        env.step([Action.FORWARD.value])
        _, closest = features(env)
        self.assertGreater(closer[0], old[0])
        self.assertGreater(closest[0], closer[0])

    def test_return_target_is_empty_and_reachable(self):
        cells = {(3, y): '#' for y in range(6)}
        cells.update({(2, 4): 'x', (4, 2): 'x', (0, 5): 'x', (6, 4): 'g'})
        env = _state(cells, [((2, 2), Direction.DOWN), ((1, 0), Direction.RIGHT)],
                     [(2, 4)], width=8, height=6)
        a, b = env.agents
        _load(env, a, (4, 2))
        _load(env, b, (0, 5))
        obs, _ = features(env)
        np.testing.assert_array_equal(obs[0, -6:-3], [0, 0, 1])
        self.assertEqual(obs[0, -3], 1)
        self.assertGreater(obs[0, -2], 0)
        self.assertGreater(obs[0, -1], 0)
        # Vacancy on the far side of the solid wall cannot replace this target.
        b.carrying_shelf.x, b.carrying_shelf.y = (0, 5)
        b.carrying_shelf = None
        env._recalc_grid()
        obs, _ = features(env)
        np.testing.assert_array_equal(obs[0, -3:], [0, 0, 0])

    def test_standing_shelf_changes_loaded_route_and_cache(self):
        cells = {(x, y): '#' for x, y in [(2, 0), (2, 1), (2, 3), (3, 3), (2, 4)]}
        cells.update({(1, 1): 'g', (2, 2): 'x', (3, 2): 'x'})
        env = _state(cells, [((1, 2), Direction.RIGHT), ((4, 2), Direction.LEFT)], [],
                     width=5, height=5)
        a, b = env.agents
        _load(env, a, (3, 2))
        obs, _ = features(env)
        np.testing.assert_array_equal(obs[0, -6:], [0, 0, 1, 0, 0, 0])

        _load(env, b, (2, 2))
        obs, _ = features(env)
        np.testing.assert_allclose(obs[0, -6:], [0, 0, 1, 1, 1 / 9, 0])

        b.carrying_shelf.x, b.carrying_shelf.y = 2, 2
        b.carrying_shelf = None
        env._recalc_grid()
        obs, _ = features(env)
        self.assertEqual(obs[0, -3], 0)

    def test_order_status_switches_without_targeting_carried_shelf(self):
        cells = {(2, 2): 'x', (2, 4): 'x', (6, 3): 'g'}
        env = _state(cells, [((1, 2), Direction.RIGHT), ((2, 2), Direction.RIGHT)], [(2, 2)])
        a, b = env.agents
        obs, initial = features(env)
        self.assertEqual(obs[0, -3], 1)
        _load(env, b, (2, 2))
        obs, loaded = features(env)
        np.testing.assert_array_equal(obs[0, -6:], [1, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(obs[1, -6:-3], [0, 1, 0])
        self.assertEqual(obs[1, -3], 1)
        self.assertGreater(obs[1, -2], 0)
        self.assertTrue(np.all(np.abs(loaded) <= 1))
        # Unordered pickup cannot collect a positive shaping bonus.
        a.x, a.y = 2, 4
        _, before = features(env)
        _load(env, a, (2, 4))
        _, after = features(env)
        self.assertLessEqual(shaped_reward([0, 0], before, after, False, 1)[0], 0)
        self.assertTrue(np.all(np.abs([initial, before, after]) <= 1))

    def test_discounted_shaping_telescopes_to_initial_potential(self):
        gamma, weight = 0.99, 0.4
        raw = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        phi = np.array([[0.2, 0.3], [0.4, -0.1], [0.7, 0.9], [0.6, -0.2]], dtype=np.float32)
        rewards = [shaped_reward(r, p, q, i == 2, weight, gamma)
                   for i, (r, p, q) in enumerate(zip(raw, phi, phi[1:]))]
        np.testing.assert_allclose(rewards[-1], raw[-1] - weight * phi[2])
        discounted_difference = ((rewards - raw) * (gamma ** np.arange(3))[:, None]).sum(axis=0)
        np.testing.assert_allclose(discounted_difference, -weight * phi[0], atol=1e-7)
        np.testing.assert_array_equal(shaped_reward(raw[0], phi[0], phi[1], False, 0), raw[0])
        masked = shaped_reward(raw[0], phi[0], phi[1], [True, False], weight)
        expected = weight * np.array([-phi[0, 0], gamma * phi[1, 1] - phi[0, 1]])
        np.testing.assert_allclose(masked, expected, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
