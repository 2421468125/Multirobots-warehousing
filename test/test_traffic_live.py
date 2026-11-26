"""Verify traffic-v2 live playback without running training."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'visualization'))
from warehouse_live import Action, LiveWarehouse
from transfer_env import TransferWarehouse, make_env
from transfer_models import make_checkpoint_model, make_model
from transfer_traffic import coord_features


class TrafficLiveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def fixture(self, **config):
        checkpoint = self.directory / 'traffic.pt'
        metadata = dict(algo='acppo', obs_dim=94, policy_version='acppo-traffic-v2',
                        modules='111', steps=100_000, seed=7, warm_start_steps=50_000)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(7)
            model = make_model('acppo', 94, modules='111')
            # Exercise nonzero view/alternate-target/intent projections without training.
            for parameter in model.parameters():
                if not torch.count_nonzero(parameter):
                    parameter.normal_(std=0.07)
        torch.save(metadata | {'model': model.state_dict()}, checkpoint)
        path = checkpoint.with_suffix('.json')
        path.write_text(json.dumps(config | {'checkpoint': checkpoint.name}), encoding='utf-8')
        return path, checkpoint

    @torch.inference_mode()
    def test_preset_matches_frozen_eval_distributions_and_sampling(self):
        preset = json.loads((ROOT / 'configs/traffic-v2.json').read_text(encoding='utf-8'))
        self.assertEqual(preset.pop('checkpoint'), '../runs/traffic-v2-screen/seed-7/111/final.pt')
        path, checkpoint = self.fixture(**(preset | {'max_steps': 12}))

        with patch.object(TransferWarehouse, 'reset', autospec=True,
                          side_effect=TransferWarehouse.reset) as reset:
            sim = LiveWarehouse(path)
        self.addCleanup(sim.close)
        reset.assert_called_once_with(sim._warehouse, seed=preset['seed'])
        initial = sim.state()
        self.assertEqual(initial['policy_input'], 'traffic_v2')
        self.assertEqual(initial['policy_version'], 'acppo-traffic-v2')
        self.assertEqual(initial['modules'], '111')
        self.assertEqual(initial['checkpoint_steps'], 100_000)

        ref_env = make_env(preset['layout'], preset['n_agents'], max_steps=12)
        self.addCleanup(ref_env.close)
        ref_env.reset(seed=preset['seed'])
        frames = []
        with torch.random.fork_rng(devices=[]):
            ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
            reference = make_checkpoint_model(ck).eval()
            torch.manual_seed(preset['seed'])  # Match live's action seed, not eval's episode offset.
            for _ in range(12):
                feat, _ = coord_features(ref_env)
                ref_obs = torch.from_numpy(feat).unsqueeze(0)
                expected = reference._chain(ref_obs)
                live_chain = sim._model._chain

                def checked_chain(obs):
                    torch.testing.assert_close(obs, ref_obs, rtol=0, atol=0)
                    result = live_chain(obs)
                    for actual, value in zip(result, expected):
                        torch.testing.assert_close(actual, value, rtol=0, atol=0)
                    return result

                rng = torch.get_rng_state()
                with patch.object(sim._model, '_chain', side_effect=checked_chain) as chain:
                    frame = sim.step()
                chain.assert_called_once()
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                ref_env.step(expected[0][0].tolist())
                self.assertEqual([(r['x'], r['y'], r['dir']) for r in frame['robots']],
                                 [(a.x, a.y, a.dir.name) for a in ref_env.agents])
                frames.append(frame)

        self.assertTrue(frames[-1]['done'])
        self.assertEqual(sim.reset(), initial)
        self.assertEqual([sim.step() for _ in range(12)], frames)

    def test_static_eligibility_has_its_own_denominator(self):
        path, _ = self.fixture(
            layout=['.....', '.#...', '..xxg'], n_agents=3,
            initial_robots=[
                {'x': 0, 'y': 1, 'dir': 'RIGHT'},  # Static wall: attempted but not eligible.
                {'x': 2, 'y': 0, 'dir': 'RIGHT'},  # Both remaining cars target (3, 0).
                {'x': 4, 'y': 0, 'dir': 'LEFT'},
            ],
        )
        sim = LiveWarehouse(path)
        self.addCleanup(sim.close)
        self.assertIsNone(sim.state()['blocked_per_eligible'])
        forward, noop = Action.FORWARD.value, Action.NOOP.value
        with patch.object(sim, '_sample_actions', side_effect=[[forward, noop, noop], [forward] * 3]):
            static_only = sim.step()
            mixed = sim.step()
        self.assertEqual(static_only['conflict_rate'], 0.0)
        self.assertIsNone(static_only['blocked_per_eligible'])
        self.assertEqual(mixed['conflict_rate'], 100 / 4)
        self.assertEqual(mixed['blocked_per_eligible'], 100 / 2)


if __name__ == '__main__':
    unittest.main()
