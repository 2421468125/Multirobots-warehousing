"""Run with uv run --python .venv/Scripts/python.exe python -m unittest discover -s test -p test_paper_env.py."""

from pathlib import Path
import pickle
import subprocess
import sys
import unittest
from unittest.mock import patch
import warnings

import gymnasium as gym
import numpy as np

TRAINING = Path(__file__).resolve().parents[1] / 'training'
sys.path.insert(0, str(TRAINING))
import paper_env


TINY = "rware-tiny-4ag-v1"
SMALL = "rware-small-4ag-v1"
# With seed 22, agent 1 starts on a requested shelf and can reach the goal.
DELIVERY = [(0, a, 0, 0) for a in (4, 1, 2, 1, 1, 3, 1)]


def make(env_id):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*out of date.*")
        return gym.make(env_id)


def request_ids(env):
    return tuple(s.id for s in env.unwrapped.native.request_queue)


class PaperWarehouseTests(unittest.TestCase):
    def assert_obs_equal(self, actual, expected):
        self.assertEqual(len(actual), 4)
        self.assertEqual(len(expected), 4)
        for a, b in zip(actual, expected):
            self.assertEqual(a.shape, (71,))
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_array_equal(a, b)

    def assert_step_equal(self, actual, expected):
        self.assert_obs_equal(actual[0], expected[0])
        self.assertEqual(actual[1:], expected[1:])

    def test_original_presets_and_full_episodes(self):
        state = np.random.get_state()
        self.addCleanup(np.random.set_state, state)
        # No load actions: the two episodes are comparable even after 500 steps
        # because direct upstream and adapter can order new requests differently.
        moves = np.random.RandomState(9).randint(4, size=(500, 4)).tolist()
        for env_id, grid in ((TINY, (11, 10)), (SMALL, (20, 10))):
            with self.subTest(env_id=env_id):
                env = make(env_id)
                self.addCleanup(env.close)
                raw = paper_env._old_gym.make(env_id)
                self.assertEqual(paper_env._old_gym.__version__, "0.18.0")
                self.assertIs(type(env.unwrapped.native), type(raw))
                self.assertIs(env.unwrapped.reward_type, paper_env.RewardType.INDIVIDUAL)
                self.assertEqual(env.unwrapped.native.grid_size, grid)
                self.assertEqual(env.unwrapped.native.request_queue_size, 4)
                self.assertEqual([space.n for space in env.action_space], [5] * 4)
                self.assertEqual([gym.spaces.flatdim(s) for s in env.observation_space], [71] * 4)
                np.random.seed(123)
                with patch.object(paper_env._legacy, "np", np):
                    expected = raw.reset()
                obs, info = env.reset(seed=123)
                self.assertEqual(info, {})
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(expected[0].dtype, np.float64)
                self.assert_obs_equal(obs, expected)
                for step, actions in enumerate(moves, 1):
                    with patch.object(paper_env._legacy, "np", np):
                        obs, rewards, dones, info = raw.step(actions)
                    actual = env.step(actions)
                    self.assert_step_equal(actual, (obs, rewards, all(dones), False, info))
                    self.assertEqual(actual[2], step == 500)

    def test_delivery_and_rng_isolation(self):
        original_state = np.random.get_state()
        self.addCleanup(np.random.set_state, original_state)
        a, b, control = (make(TINY) for _ in range(3))
        for env in (a, b, control):
            self.addCleanup(env.close)
        self.assert_obs_equal(a.reset(seed=22)[0], control.reset(seed=22)[0])
        b.reset(seed=201)
        for actions in DELIVERY:
            b.step(actions)
            actual = a.step(actions)
            self.assert_step_equal(actual, control.step(actions))
        self.assertEqual(actual[1], [0, 1, 0, 0])
        self.assertEqual(request_ids(a), request_ids(control))
        self.assert_obs_equal(a.reset()[0], control.reset()[0])
        np.testing.assert_equal(np.random.get_state(), original_state)

        # Verify the untouched original also pays the same reward on that move.
        raw = paper_env._old_gym.make(TINY)
        np.random.seed(22)
        with patch.object(paper_env._legacy, "np", np):
            raw.reset()
            for actions in DELIVERY:
                _, rewards, _, _ = raw.step(actions)
        self.assertEqual(rewards, actual[1])

    def test_pickle_resume_through_delivery_in_fresh_process(self):
        env = make(TINY)
        self.addCleanup(env.close)
        env.reset(seed=22)
        for actions in DELIVERY[:-1]:
            env.step(actions)
        checkpoint = pickle.dumps((env, DELIVERY[-1]))
        expected = env.step(DELIVERY[-1]), request_ids(env), env.reset()
        self.assertEqual(expected[0][1], [0, 1, 0, 0])
        # Do not preimport paper_env in the child: unpickling must load it and
        # its vendored packages as needed in a clean interpreter.
        child = subprocess.run(
            [sys.executable, "-c", """
import pickle, sys
env, action = pickle.load(sys.stdin.buffer)
out = env.step(action), tuple(s.id for s in env.unwrapped.native.request_queue), env.reset()
pickle.dump(out, sys.stdout.buffer)
env.close()
"""],
            cwd=TRAINING, input=checkpoint, capture_output=True,
            check=True, timeout=30,
        )
        actual = pickle.loads(child.stdout)
        self.assert_step_equal(actual[0], expected[0])
        self.assertEqual(actual[1], expected[1])
        self.assert_obs_equal(actual[2][0], expected[2][0])
        self.assertEqual(actual[2][1], expected[2][1])


if __name__ == "__main__":
    unittest.main()
