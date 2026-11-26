"""Checks for exact budgets, reset boundaries and transfer checkpoint compatibility."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
import train_transfer as trainer
from transfer_models import make_model


class TrainingTest(unittest.TestCase):
    def test_layout_schedule(self):
        multi = list(islice(trainer.layout_schedule('multi', 5), 64))
        self.assertEqual(multi, list(islice(trainer.layout_schedule('multi', 5), 64)))
        self.assertEqual(set(multi[:32]), set(range(32)))
        self.assertEqual(set(multi[32:]), set(range(32)))
        self.assertEqual(list(islice(trainer.layout_schedule('fixed', 5), 40)), [0] * 40)

    def test_partial_team_batch_preserves_terminal_mask_and_live_bootstrap(self):
        class Env:
            def __init__(self, terminal):
                self.terminal = terminal
                self.steps = 0

            def step(self, actions):
                self.steps += 1
                return None, [1.0, 0.0], False, self.terminal, {}

        class Model:
            def act(self, obs):
                if obs.shape != (2, 2, 3):
                    raise AssertionError(obs.shape)
                zeros = torch.zeros((2, 2))
                return zeros.long(), zeros, zeros

        phi = np.array([0.5, 0.25], dtype=np.float32)
        obs = np.ones((2, 3), dtype=np.float32)
        episodes = [trainer.Episode(Env(done), i, 2, obs, phi)
                    for i, done in enumerate((True, False))]
        weight = 0.5
        next_phi = phi + 0.5
        window = trainer.Window()
        with patch.object(trainer, 'features', return_value=(2 * obs, next_phi)):
            batch, ended = trainer.collect(Model(), episodes, 10, torch.device('cpu'), weight, window)
        self.assertEqual(ended, [True, False])
        self.assertEqual([ep.env.steps for ep in episodes], [1, 1])
        self.assertEqual(batch[0].shape, (1, 2, 2, 3))
        self.assertEqual(batch[4].dtype, torch.bool)
        self.assertEqual(batch[4].tolist(), [[True, False]])
        torch.testing.assert_close(batch[5][1], torch.from_numpy(2 * obs))
        raw = torch.tensor([1.0, 0.0])
        torch.testing.assert_close(batch[3][0, 0], raw - weight * torch.from_numpy(phi))
        torch.testing.assert_close(batch[3][0, 1], raw + weight * torch.from_numpy(trainer.GAMMA * next_phi - phi))
        self.assertEqual(window.deliveries, 2.0)
        self.assertNotEqual(window.shaped_return, window.deliveries)

    def test_exact_checkpoint_and_episode_budgets_for_both_models(self):
        for algo, target, envs, save, maps, weight, team_steps in (
            ('seac', 1003, 1, 501, 'multi', 0, {'2': 500, '3': 500, '4': 3}),
            ('acppo', 13, 3, 5, 'fixed', 1, {'4': 13}),
        ):
            with self.subTest(algo=algo), TemporaryDirectory() as temp:
                out = Path(temp) / 'run'
                flags = ['--algo', algo, '--out', str(out), '--device', 'cpu', '--steps', str(target),
                         '--num-envs', str(envs), '--save-every', str(save), '--maps', maps,
                         '--rollout', '20', '--log-every', str(save), '--shaping', str(weight),
                         '--train-counts', '4' if maps == 'fixed' else '2,3,4']
                with redirect_stdout(StringIO()):
                    trainer.main(flags)
                checkpoints = {'baseline': 0, 'final': target}
                checkpoints.update({f'step_{step}': step for step in range(save, target + 1, save)})
                self.assertEqual({p.stem for p in out.glob('*.pt')}, set(checkpoints))
                for name, step in checkpoints.items():
                    ck = torch.load(out / f'{name}.pt', weights_only=True, map_location='cpu')
                    self.assertEqual((ck['algo'], ck['obs_dim'], ck['steps']), (algo, trainer.OBS_DIM, step))
                    make_model(algo, ck['obs_dim']).load_state_dict(ck['model'])
                log = out / 'metrics.jsonl'
                before = log.read_bytes()
                start, *progress = [json.loads(line) for line in before.splitlines()]
                self.assertEqual(start['event'], 'start')
                self.assertEqual((progress[-1]['event'], progress[-1]['steps']), ('complete', target))
                observed = {}
                for row in progress:
                    self.assertEqual(row['window_steps'], sum(row['window_map_steps'].values()))
                    for key, value in row['window_team_size_steps'].items():
                        observed[key] = observed.get(key, 0) + value
                    if maps == 'fixed':
                        self.assertEqual(set(row['window_map_steps']), {'0'})
                    else:
                        self.assertTrue(all(0 <= int(index) < 32 for index in row['window_map_steps']))
                    if not weight:
                        self.assertEqual(row['shaped_return'], row['deliveries'])
                self.assertEqual(observed, team_steps)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as rejected:
                    trainer.main(flags)
                self.assertEqual(rejected.exception.code, 2)
                self.assertEqual(log.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
