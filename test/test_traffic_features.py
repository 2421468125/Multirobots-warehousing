"""CPU acceptance tests for traffic-v2 observations, PBRS, and cold starts."""
from itertools import product
from math import inf
import unittest

import numpy as np
from rware.warehouse import Action, Direction

if __package__:
    from .test_transfer_features import _load, _state
else:
    from test_transfer_features import _load, _state

from transfer_env import make_env, make_layout
from transfer_features import _distances, features, shaped_reward
from transfer_traffic import (
    _layout, _max_pick_weight, choose_start, coord_features, possible_forwards, team_shaped_reward,
)


def _move(env, index, x, y):
    a = env.agents[index]
    a.x, a.y = x, y
    if a.carrying_shelf is not None:
        a.carrying_shelf.x, a.carrying_shelf.y = x, y
    env._recalc_grid()


def _reset_signature(env):
    return ([(a.x, a.y, a.dir.name) for a in env.agents],
            [s.id for s in env.request_queue], env.np_random.bit_generator.state)


class TrafficFeaturesTest(unittest.TestCase):
    def test_rotation_and_frozen_obs_match_with_alternate(self):
        cells = {(3, 2): 'x', (6, 1): 'x', (3, 0): '#', (7, 5): 'g'}
        robots = [((3, 4), Direction.UP), ((4, 3), Direction.LEFT)]
        orders = [(3, 2), (6, 1)]
        env = _state(cells, robots, orders)
        obs, info = coord_features(env)
        self.assertEqual(obs.shape, (2, 94))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(info['n'], 2)
        self.assertTrue(np.all(obs[:, 86:88] == 1))
        legacy, legacy_phi = features(env)
        np.testing.assert_array_equal(obs[:, :60], legacy)
        np.testing.assert_array_equal(info['phi_individual'], legacy_phi)
        frozen, metadata = coord_features(env, potentials=False, diagnostics=False)
        np.testing.assert_array_equal(frozen, obs)
        self.assertIsNone(metadata['downhill'])
        self.assertIsNone(metadata['phi1'])
        np.testing.assert_array_equal(metadata['share_primary'], info['share_primary'])

        def rotate(p):
            return 8 - p[1], p[0]

        clockwise = {Direction.UP: Direction.RIGHT, Direction.LEFT: Direction.UP}
        turned = _state({rotate(p): c for p, c in cells.items()},
                        [(rotate(p), clockwise[d]) for p, d in robots], [rotate(p) for p in orders])
        rotated_obs, rotated_info = coord_features(turned)
        np.testing.assert_array_equal(rotated_obs[:, :90], obs[:, :90])
        self.assertEqual(rotated_info['pick'], info['pick'])
        for new, old in zip(rotated_obs[:, 90:].astype(int), obs[:, 90:].astype(int)):
            self.assertEqual(tuple(new[:2]), rotate(old[:2]))
            self.assertEqual(tuple(new[2:]), rotate(old[2:]))

    def test_ray_occlusion_heading_and_static_candidate_rules(self):
        cells = {(3, 2): 'x', (6, 6): 'x', (7, 6): 'x', (4, 3): 'g', (1, 3): '#'}
        env = _state(cells, [((3, 3), Direction.UP), ((3, 1), Direction.DOWN)], [(3, 2)])
        obs, _ = coord_features(env)
        np.testing.assert_array_equal(obs[0, 60:66], [1, 0, 1, 0, 0, 0])
        np.testing.assert_allclose(obs[0, 66:72], [1 / 6, 1, 0, 0, 0, 0])  # bare goal transparent
        np.testing.assert_array_equal(obs[0, 78:84], [.5, 1, 0, 0, 0, 0])
        self.assertEqual(possible_forwards(env)[0], (3, 2))
        _move(env, 1, 3, 2)  # robot occludes shelf even before pickup
        obs, _ = coord_features(env)
        np.testing.assert_array_equal(obs[0, 60:66], [1, 0, 0, 1, -1, 0])
        a, b = env.agents
        _load(env, a, (6, 6))
        obs, _ = coord_features(env)
        np.testing.assert_array_equal(obs[0, 90:94], [3, 3, 3, 3])
        self.assertEqual(possible_forwards(env)[0], (3, 3))
        _load(env, b, (3, 2))
        b.dir = Direction.LEFT
        obs, _ = coord_features(env)
        np.testing.assert_array_equal(obs[0, 60:66], [1, 0, 0, 1, 0, -1])
        np.testing.assert_array_equal(obs[0, 90:94], [3, 3, 3, 2])
        self.assertEqual(possible_forwards(env)[0], (3, 2))
        _move(env, 0, 3, 0)
        obs, _ = coord_features(env)
        np.testing.assert_array_equal(obs[0, 60:66], [1, 1, 0, 0, 0, 0])
        self.assertEqual(possible_forwards(env)[0], (3, 0))
        _move(env, 0, 2, 3)
        a.dir = Direction.LEFT
        self.assertEqual(possible_forwards(env)[0], (2, 3))

    def test_clearance_uses_stationary_shelves_not_robot_occupancy(self):
        fixed = {(2, y): '#' for y in range(2, 6)}
        fixed.update({(6, 7): 'x', (6, 6): 'g'})
        for width_rows in (0, 1, 2, 4):
            cells = fixed | {(4, 5 - row): '#' for row in range(width_rows, 4)}
            env = _state(cells, [((3, 5), Direction.UP), ((6, 4), Direction.DOWN)], [])
            obs, _ = coord_features(env)
            np.testing.assert_array_equal(obs[0, 84:86], [0, width_rows / 4])
        _move(env, 1, 4, 4)
        blocker = env.agents[1]
        _load(env, blocker, (6, 7))
        carrying, _ = coord_features(env)
        self.assertEqual(carrying[0, 84:86].tolist(), [0, 1])
        self.assertNotEqual(carrying[0, 13], obs[0, 13])  # 3x3 front-right vehicle channel
        blocker.carrying_shelf = None  # parked shelf still blocks cargo, even under a robot
        still, _ = coord_features(env)
        self.assertEqual(still[0, 84:86].tolist(), [0, 0.25])
        self.assertEqual(still[1, 84:86].tolist(), [0, 0])
        _move(env, 1, 6, 4)
        empty, _ = coord_features(env)
        self.assertEqual(empty[0, 84:86].tolist(), [0, 0.25])

    def test_alternate_excludes_every_primary_id(self):
        a, b, c = (3, 3), (6, 3), (7, 7)
        cells = {a: 'x', b: 'x', c: 'x', (8, 8): 'g'}
        env = _state(cells, [((3, 2), Direction.DOWN), ((3, 4), Direction.UP),
                             ((6, 4), Direction.UP)], [a, b, c])
        shelf_id = {(s.x, s.y): s.id for s in env.shelfs}
        obs, info = coord_features(env)
        self.assertEqual(info['primary_ids'], [shelf_id[a], shelf_id[a], shelf_id[b]])
        self.assertEqual(info['alternate_ids'], [shelf_id[c], shelf_id[c], None])
        self.assertEqual(info['alternate_cells'], [c, c, None])
        np.testing.assert_allclose(obs[0, 86:90], [1, 1, 5 / 13, -4 / 12])
        np.testing.assert_array_equal(obs[2, 86:90], [0, 0, 0, 0])
        env.request_queue.reverse()
        np.testing.assert_array_equal(coord_features(env)[0], obs)
        env.request_queue = [s for s in env.shelfs if s.id == shelf_id[a]]
        obs, info = coord_features(env)
        np.testing.assert_array_equal(obs[:, 86:90], [[1, 0, 0, 0]] * 3)
        self.assertEqual(info['alternate_ids'], [None] * 3)
        env.request_queue = list(env.shelfs)
        _move(env, 1, *c)
        obs, info = coord_features(env)
        self.assertEqual(info['primary_ids'], [shelf_id[a], shelf_id[c], shelf_id[b]])
        np.testing.assert_array_equal(obs[:, 86:90], np.zeros((3, 4)))

    def test_exact_partial_matching_against_exhaustive_reference(self):
        self.assertAlmostEqual(_max_pick_weight([[1, 1], [5, 5]], 2), 0.45 * (8 / 9 + 8 / 13))
        self.assertAlmostEqual(_max_pick_weight([[1, 2], [5, 4]], 2), 0.45 * (8 / 9 + 8 / 12))
        rng = np.random.default_rng(927)
        for cars, shelves in product(range(7), range(5)):
            rows = [[None if d < 0 else d for d in row]
                    for row in rng.integers(-3, 13, size=(shelves, cars)).tolist()]
            best = 0.0
            for choices in product(range(-1, cars), repeat=shelves):
                used = [car for car in choices if car >= 0]
                if len(used) != len(set(used)):
                    continue
                distances = [row[car] for row, car in zip(rows, choices) if car >= 0]
                if None not in distances:
                    best = max(best, sum(.45 * 8 / (8 + d) for d in distances))
            self.assertAlmostEqual(_max_pick_weight(rows, cars), best)

        cells = {(2, 3): 'x', (4, 3): 'x', (6, 0): 'g'}
        env = _state(cells, [((3, 3), Direction.LEFT), ((2, 2), Direction.DOWN)], [(2, 3), (4, 3)])
        _, before = coord_features(env)
        env.agents[0].dir = Direction.RIGHT
        _, after = coord_features(env)
        self.assertNotEqual(before['primary_ids'], after['primary_ids'])
        self.assertEqual(before['pick'], after['pick'])

    def test_flow_flags_all_downhill_alternatives(self):
        walls = {(x, y): '#' for x in range(1, 7) for y in (2, 4)}
        robots = [((3, 3), Direction.RIGHT), ((4, 3), Direction.LEFT)]
        env = _state(walls | {(6, 3): 'x', (7, 3): 'g'}, robots, [(6, 3)])
        _, before = coord_features(env, potentials=False)
        self.assertEqual(before['downhill'][0], {(4, 3)})
        np.testing.assert_array_equal(before['blocked_path'], [True, False])
        self.assertIsNone(before['pick'])
        _move(env, 1, 5, 3)
        _, after = coord_features(env)
        np.testing.assert_array_equal(after['blocked_path'], [False, False])
        self.assertAlmostEqual(after['flow'] - before['flow'], .06)
        env = _state({(5, 2): 'x', (7, 3): 'g'}, robots, [(5, 2)])
        _, wide = coord_features(env)
        self.assertEqual(wide['downhill'][0], {(4, 3), (3, 2)})
        self.assertFalse(wide['blocked_path'][0])
        _move(env, 0, 5, 2)
        _, arrived = coord_features(env)
        self.assertEqual(arrived['downhill'][0], set())
        self.assertFalse(arrived['blocked_path'][0])

    def test_team_shaping_telescopes_through_real_pick_delivery_and_drop(self):
        cells = {(3, 3): 'x', (3, 5): 'x', (5, 3): 'g'}
        env = _state(cells, [((1, 3), Direction.RIGHT), ((2, 3), Direction.UP)], [(3, 3)])
        F, W, T, R = Action.FORWARD, Action.NOOP, Action.TOGGLE_LOAD, Action.RIGHT
        actions = [(W, W), (F, W), (W, F), (F, W), (F, W), (T, W), (F, W),
                   (F, W), (R, W), (R, W), (F, W), (F, W), (T, W)]
        env.max_steps = len(actions)
        _, prev = coord_features(env)
        snapshots = [prev]
        increments = {'phi0': [], 'phi1': []}
        deliveries = []
        for i, pair in enumerate(actions):
            _, raw, term, trunc, _ = env.step([action.value for action in pair])
            done = term or trunc
            self.assertEqual(done, i == len(actions) - 1)
            obs, nxt = coord_features(env)
            base, legacy = features(env)
            np.testing.assert_array_equal(obs[:, :60], base)
            np.testing.assert_array_equal(nxt['phi_individual'], legacy)
            deliveries.append(sum(raw))
            for key in increments:
                reward = team_shaped_reward(raw, prev[key], nxt[key], done)
                self.assertEqual(reward.dtype, np.float64)
                increments[key].append(reward.sum() - sum(raw))
                if key == 'phi0':
                    old = shaped_reward(raw, prev['phi_individual'], legacy, done, 1.)
                    self.assertAlmostEqual(reward.sum(), old.sum(), delta=1e-7)
            snapshots.append(nxt)
            prev = nxt
        self.assertEqual(deliveries, [0.] * 7 + [1.] + [0.] * 5)
        self.assertTrue(snapshots[2]['blocked_path'][0])
        self.assertFalse(snapshots[3]['blocked_path'][0])
        self.assertEqual([snapshots[i]['phase'][0] for i in (5, 6, 8, 13)],
                         ['seek', 'deliver', 'return', 'seek'])
        gamma = .99
        cut = 7
        for key, deltas in increments.items():
            discounts = gamma ** np.arange(len(deltas), dtype=np.float64)
            self.assertAlmostEqual(np.dot(discounts, deltas), -snapshots[0][key], delta=1e-12)
            self.assertAlmostEqual(np.dot(discounts[:cut], deltas[:cut]),
                                   -snapshots[0][key] + gamma**cut * snapshots[cut][key], delta=1e-12)

    def test_short_first_order_seed_screen_matches_brute_force_and_restores_rng(self):
        rows = make_layout('train', 7)
        env = make_env(rows, 4)
        base = 4_023_123_456
        geometry = _layout(env)
        candidates = [base] + [int(np.random.SeedSequence([base, 7301, k]).generate_state(1)[0])
                               for k in range(1, 4)]
        scores = []
        for seed in candidates:
            env.reset(seed=seed)
            standing = frozenset((s.x, s.y) for s in env.shelfs)
            scores.append(min(_distances(geometry, j, frozenset()).get((a.x, a.y), inf)
                              + _distances(geometry, g, standing - {j}).get(j, inf) + 1
                              for a, s, g in product(env.agents, env.request_queue, env.goals)
                              for j in [(s.x, s.y)]))
        expected = min(range(4), key=scores.__getitem__)
        outcome = choose_start(env, base, screen=True)
        self.assertEqual(outcome, dict(selected_seed=candidates[expected], candidate_index=expected,
                                       estimated_steps=scores[expected]))
        self.assertEqual(env._cur_steps, 0)
        chosen = _reset_signature(env)
        env.reset(seed=candidates[expected])
        self.assertEqual(_reset_signature(env), chosen)
        choose_start(env, base, screen=False)
        natural = _reset_signature(env)
        env.reset(seed=base)
        self.assertEqual(_reset_signature(env), natural)

    def test_start_screen_tie_and_unreachable_fallback(self):
        # Every cell has a robot and both shelves are adjacent to the only goal.
        env = make_env(('xg', '.x'), 4)
        self.assertEqual(choose_start(env, 10, screen=True),
                         dict(selected_seed=10, candidate_index=0, estimated_steps=2))
        env = make_env(('xx#g', '..#.'), 2)
        self.assertEqual(choose_start(env, 10, screen=True),
                         dict(selected_seed=10, candidate_index=0, estimated_steps=inf))


if __name__ == '__main__':
    unittest.main()
