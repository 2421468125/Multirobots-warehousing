"""Exercise cross-map playback with temporary checkpoints, without training."""

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'visualization'))
from warehouse_dashboard import create_server
from warehouse_live import Action, LiveWarehouse
from transfer_env import make_layout
from transfer_features import OBS_DIM
from transfer_models import make_model

ROWS = ['.....', '.#...', '..xxg']


class TransferLiveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def config(self, checkpoint_algo='seac', checkpoint_overrides=None, **config):
        checkpoint = self.directory / f'{checkpoint_algo}.pt'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(22)
            model = make_model(checkpoint_algo, OBS_DIM)
        torch.save(dict(algo=checkpoint_algo, obs_dim=OBS_DIM, model=model.state_dict(), steps=128,
                        seed=22) | (checkpoint_overrides or {}), checkpoint)
        path = checkpoint.with_suffix('.json')
        path.write_text(json.dumps(config | {'checkpoint': checkpoint.name}), encoding='utf-8')
        return path

    def test_presets_play_and_repeat_without_disturbing_torch_rng(self):
        expected_inputs = {
            'seac': 'relative_features_and_pooled_teammates',
            'acppo': 'relative_features_and_communicated_prefix',
        }
        for algo, policy_input in expected_inputs.items():
            with self.subTest(algo=algo), torch.random.fork_rng(devices=[]):
                preset = json.loads((ROOT / f'configs/transfer-{algo}.json').read_text(encoding='utf-8'))
                self.assertEqual(preset.pop('checkpoint'), f'../runs/transfer-final/{algo}/final.pt')
                self.assertEqual(preset['algo'], algo)
                preset['max_steps'] = 12
                path = self.config(algo, **preset)
                rng = torch.get_rng_state()
                sim = LiveWarehouse(path)
                self.addCleanup(sim.close)
                initial = sim.state()
                self.assertEqual(initial['algo'], algo)
                self.assertEqual(initial['policy_input'], policy_input)
                self.assertEqual(initial['checkpoint_steps'], 128)
                self.assertEqual(initial['env_id'], 'transfer-validation-0')
                rows = make_layout('validation', 0)
                self.assertEqual(set(map(tuple, initial['walls'])), {
                    (x, y) for y, row in enumerate(rows) for x, tile in enumerate(row) if tile == '#'
                })
                frames = [sim.step() for _ in range(12)]
                self.assertTrue(frames[-1]['done'])
                self.assertEqual(sim.step(), frames[-1])
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                torch.rand(17)
                self.assertEqual(sim.reset(), initial)
                self.assertEqual([sim.step() for _ in range(12)], frames)

    def test_wall_blocks_motion_without_counting_as_robot_conflict(self):
        path = self.config(
            layout=ROWS, n_agents=3, initial_robots=[
                {'x': 0, 'y': 1, 'dir': 'RIGHT'},  # blocked by the wall
                {'x': 2, 'y': 0, 'dir': 'RIGHT'},  # contend for (3, 0)
                {'x': 4, 'y': 0, 'dir': 'LEFT'},
            ],
        )
        sim = LiveWarehouse(path)
        self.addCleanup(sim.close)
        initial = sim.state()
        self.assertEqual(initial['walls'], [[1, 1]])
        self.assertNotIn([1, 1], initial['storage_cells'])
        self.assertEqual(len(initial['shelves']), 2)
        with patch.object(sim, '_sample_actions', return_value=[Action.FORWARD.value] * 3):
            state = sim.step()
        self.assertEqual(state['robots'][0], initial['robots'][0])
        self.assertAlmostEqual(state['conflict_rate'], 100 / 3)
        self.assertAlmostEqual(state['avg_speed'], 1 / 3)

    def test_invalid_transfer_configs_and_weights(self):
        for config, message in [
            ({'layout': ROWS, 'algo': 'acppo'}, 'algo must match'),
            ({'layout': ROWS, 'map_index': 0}, 'not both'),
            ({'layout': ROWS, 'n_agents': 15}, 'n_agents'),
            ({'layout': ROWS, 'n_agents': 1, 'initial_robots': [
                {'x': 1, 'y': 1, 'dir': 'UP'}]}, 'inside a wall'),
            ({'layout': ROWS, 'initial_requests': [[1, 1]]}, 'shelf cells'),
            ({'map_split': 'validation', 'map_index': 100}, 'index'),
        ]:
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, message):
                LiveWarehouse(self.config(**config))
        with self.assertRaisesRegex(ValueError, 'obs_dim.*does not match'):
            LiveWarehouse(self.config(checkpoint_overrides={'obs_dim': OBS_DIM + 1}, layout=ROWS))
        with self.assertRaisesRegex(ValueError, 'Invalid transfer model weights'):
            LiveWarehouse(self.config(checkpoint_overrides={'model': {}}, layout=ROWS))

    def test_http_csv_keeps_unshaped_metrics_and_schema(self):
        path = self.config(
            'acppo', layout=ROWS, n_agents=2, max_steps=2, initial_requests=[[3, 2]],
            initial_robots=[{'x': 3, 'y': 2, 'dir': 'RIGHT'}, {'x': 0, 'y': 0, 'dir': 'UP'}],
        )
        server, sim = create_server(path, 0)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(sim.close)
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)

        def fetch(route, post=False):
            request = Request(f'http://127.0.0.1:{server.server_port}/api/{route}',
                              method='POST' if post else 'GET')
            with urlopen(request, timeout=5) as response:
                return response.read()

        initial = json.loads(fetch('state'))
        actions = [[Action.TOGGLE_LOAD.value, Action.NOOP.value], [Action.FORWARD.value, Action.NOOP.value]]
        with patch.object(sim, '_sample_actions', side_effect=actions):
            self.assertEqual(json.loads(fetch('step', post=True))['deliveries'], 0)
            final = json.loads(fetch('step', post=True))
        self.assertEqual(final['deliveries'], 1)
        self.assertEqual(final['avg_latency'], 2.0)
        self.assertEqual(final['avg_speed'], 0.25)
        self.assertEqual(final['rolling_rate'], 50.0)
        csv_text = fetch('csv').decode('utf-8-sig')
        self.assertEqual(csv_text.splitlines()[0],
                         'seed,env_id,step,deliveries,rate,rolling_rate,avg_latency,avg_speed,conflict_rate')
        rows = list(csv.DictReader(csv_text.splitlines()))
        self.assertEqual([row['deliveries'] for row in rows], ['0', '0', '1'])
        self.assertEqual(rows[-1]['avg_latency'], '2.0')
        self.assertEqual(json.loads(fetch('reset', post=True)), initial)
        self.assertEqual(len(fetch('csv').decode('utf-8-sig').splitlines()), 2)


if __name__ == '__main__':
    unittest.main()
