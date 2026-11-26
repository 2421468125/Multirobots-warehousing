"""Exercise scheduled arrivals, playback, reset and export without training."""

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
from warehouse_dashboard import FIELDS, create_server
from warehouse_live import Action, LiveWarehouse
from parcel_station import ParcelStation
from transfer_features import OBS_DIM
from transfer_models import make_model


class StationLiveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        self.checkpoint = self.directory / 'policy.pt'
        with torch.random.fork_rng(devices=[]):
            model = make_model('acppo', OBS_DIM)
        torch.save(dict(algo='acppo', obs_dim=OBS_DIM, model=model.state_dict(), steps=10), self.checkpoint)

    def config(self, rows, orders, **overrides):
        assets = self.directory / 'station'
        assets.mkdir(exist_ok=True)
        (assets / 'layout.txt').write_text('\n'.join(rows) + '\n', encoding='utf-8')
        (assets / 'orders.json').write_text(json.dumps(orders, ensure_ascii=False), encoding='utf-8')
        path = self.directory / 'scenario.json'
        path.write_text(json.dumps(dict(
            scenario='parcel_station', checkpoint=self.checkpoint.name, algo='acppo',
            layout_file='station/layout.txt', orders_file='station/orders.json', n_agents=1,
            seed=12, max_active=1, max_steps=7,
        ) | overrides), encoding='utf-8')
        return path

    def test_station_api_steps_queue_and_csv_then_resets(self):
        order_id = '<b>订单&1</b>'
        path = self.config(['xxg..', '.....', '..#..'], [
            {'id': order_id, 'step': 1, 'shelf_at_start': [1, 0]},
            {'id': 'B', 'step': 2, 'shelf_at_start': [0, 0]},
            {'id': 'A-repeat', 'step': 3, 'shelf_at_start': [1, 0]},
            {'id': 'Later', 'step': 99, 'shelf_at_start': [0, 0]},
        ], initial_robots=[{'x': 1, 'y': 0, 'dir': 'RIGHT'}])
        server, sim = create_server(path, 0)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(sim.close)
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)

        def fetch(route, post=False):
            request = Request(f'http://127.0.0.1:{server.server_port}{route}',
                              method='POST' if post else 'GET')
            with urlopen(request, timeout=5) as response:
                return response.read()

        def state(action='state'):
            return json.loads(fetch(f'/api/{action}', post=action != 'state'))

        initial = state()
        self.assertIsInstance(sim._warehouse, ParcelStation)
        self.assertIs(type(sim._warehouse.request_queue), list)
        self.assertEqual(initial['scenario'], 'parcel_station')
        self.assertEqual(initial['env_id'], 'parcel_station-layout')
        self.assertNotIn('queue_size', initial)
        self.assertEqual(initial['walls'], [[2, 2]])
        self.assertEqual(initial['station']['arrived'], 0)
        self.assertEqual(initial['station']['next_arrival_step'], 1)
        self.assertIsNone(initial['avg_latency'])
        self.assertIn('驿站订单', fetch('/').decode('utf-8'))
        actions = [Action.NOOP, Action.TOGGLE_LOAD, Action.FORWARD, Action.LEFT, Action.LEFT,
                   Action.FORWARD, Action.TOGGLE_LOAD]
        with patch.object(sim, '_sample_actions', side_effect=[[a.value] for a in actions]):
            frames = [state('step') for _ in actions]
        self.assertEqual(frames[0]['station']['queue_preview'][0],
                         {'id': order_id, 'status': 'active', 'age': 0, 'step': 1, 'shelf_at_start': [1, 0]})
        self.assertEqual(frames[1]['station']['arrived'], 2)
        self.assertEqual(frames[1]['station']['waiting'], 1)
        self.assertEqual(frames[1]['deliveries'], 0)
        delivered = frames[2]
        self.assertEqual(delivered['station']['delivered'], 1)
        self.assertEqual(delivered['deliveries'], 1)
        self.assertEqual(delivered['station']['returning'], 1)
        self.assertEqual(delivered['station']['active'], 1)
        self.assertEqual(delivered['station']['max_active'], 1)
        self.assertEqual(delivered['avg_latency'], 2.0)
        self.assertAlmostEqual(delivered['rolling_rate'], 100 / 3)
        final = frames[-1]
        self.assertTrue(final['done'])
        self.assertEqual(final['station']['returned'], 1)
        self.assertEqual(final['station']['returning'], 0)
        self.assertEqual(final['station']['next_arrival_step'], 99)
        self.assertEqual(state('step'), final)

        export = fetch('/api/csv').decode('utf-8-sig')
        reader = csv.DictReader(export.splitlines())
        self.assertEqual(tuple(reader.fieldnames), FIELDS + (
            'station_arrived', 'station_waiting', 'station_active', 'station_returned',
            'station_returning', 'station_next_arrival_step', 'station_max_active',
        ))
        rows = list(reader)
        self.assertEqual([int(row['step']) for row in rows], list(range(8)))
        self.assertEqual([row['station_waiting'] for row in rows[:4]], ['0', '0', '1', '1'])
        self.assertEqual(rows[3]['avg_latency'], '2.0')
        self.assertEqual(rows[-1]['station_returned'], '1')
        self.assertNotIn(order_id, export)
        self.assertEqual(state('reset'), initial)
        self.assertIs(type(sim._warehouse.request_queue), list)
        self.assertEqual(len(fetch('/api/csv').decode('utf-8-sig').splitlines()), 2)

    def test_station_supports_large_maps_without_native_queue_minimum(self):
        # More than one active slot is valid even with only one shelf.
        rows = ['#' * 25] + ['#' + '.' * 23 + '#'] * 22 + ['#xg' + '.' * 21 + '#', '#' * 25]
        orders = [{'id': 'now', 'step': 0, 'shelf_at_start': [1, 23]}]
        sim = LiveWarehouse(self.config(rows, orders, max_active=6, n_agents=5, max_steps=3))
        self.addCleanup(sim.close)
        initial = sim.state()
        self.assertEqual((initial['width'], initial['height']), (25, 25))
        self.assertEqual(len(initial['robots']), 5)
        self.assertEqual(initial['station']['active'], 1)
        frames = [sim.step() for _ in range(3)]
        self.assertTrue(frames[-1]['done'])
        self.assertEqual(sim.reset(), initial)
        self.assertEqual([sim.step() for _ in range(3)], frames)

    def test_station_rejects_conflicting_native_settings_and_bad_assets(self):
        for overrides, error in [
            ({'initial_requests': []}, 'initial_requests'), ({'queue_size': 1}, 'queue_size'),
            ({'layout': ['xg']}, 'layout'), ({'map_split': 'test'}, 'map_split'),
            ({'map_index': 0}, 'map_index'), ({'env_id': 'rware'}, 'env_id'),
            ({'orders_file': 'missing.json'}, 'orders_file'),
            ({'layout_file': str(self.directory / 'absolute.txt')}, 'relative'),
        ]:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, error):
                LiveWarehouse(self.config(['xg'], [], **overrides))


if __name__ == '__main__':
    unittest.main()
