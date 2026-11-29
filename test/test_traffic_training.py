"""Small CPU checks for the ACPPO traffic training protocol."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from rware.warehouse import Action

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train_transfer as trainer
from transfer_models import make_model


class TrafficTrainingTest(unittest.TestCase):
    def test_cli_opt_in_and_validation(self):
        base = ["--steps", "1", "--out", "unused"]
        _, legacy = trainer.parse_args([*base, "--algo", "acppo"])
        _, traffic = trainer.parse_args([*base, "--algo", "acppo", "--acppo-modules", "001"])
        self.assertEqual((legacy.acppo_modules, legacy.shaping), (None, 0))
        self.assertEqual((traffic.acppo_modules, traffic.shaping), ("001", 1))
        for algo, bits, extra in (("acppo", "01", []), ("acppo", "0100", []),
                                  ("acppo", "012", []), ("seac", "000", []),
                                  ("acppo", "111", ["--shaping", "0"])):
            with self.subTest(algo=algo, bits=bits, extra=extra), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    trainer.parse_args([*base, "--algo", algo, "--acppo-modules", bits, *extra])

    def test_warm_start_applies_to_even_creations_strictly_below_cutoff(self):
        rows = {0: trainer.make_layout("train", 0)}
        rng_before = torch.random.get_rng_state()
        with patch.object(trainer, "choose_start", wraps=trainer.choose_start) as choose:
            for index, steps, screened in ((0, 0, True), (1, 0, False), (2, 49_999, True),
                                            (4, 50_000, False), (6, 50_001, False)):
                episode = trainer.start_episode(rows, 0, 2, 123, modules="000",
                                                creation_index=index, env_steps=steps)
                try:
                    choose.assert_called_with(episode.env, 123, screened)
                    provenance = episode.traffic.provenance
                    self.assertEqual(provenance["screened"], screened)
                    self.assertEqual(episode.env._cur_steps, 0)
                    if screened:
                        k = provenance["candidate_index"]
                        self.assertIn(k, range(4))
                        expected = 123 if not k else int(np.random.SeedSequence([123, 7301, k]).generate_state(1)[0])
                        self.assertEqual(provenance["selected_seed"], expected)
                    else:
                        self.assertEqual(provenance["selected_seed"], 123)
                        self.assertIsNone(provenance["estimated_steps"])
                finally:
                    episode.env.close()
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))

    def test_demo_continuation_preserves_all_weights_and_counts_only_new_steps(self):
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            parent = root / 'parent.pt'
            model = make_model('acppo', 94, modules='111')
            with torch.no_grad():
                model.view_projection.weight.fill_(.012)
            torch.save(dict(algo='acppo', policy_version='acppo-traffic-v2', modules='111',
                            obs_dim=94, seed=17, steps=80000, parent_training_steps=2000000,
                            model=model.state_dict()), parent)
            layout = ['.xx.g', '.....', 'g.xx.']
            cfg = root / 'demo.json'
            cfg.write_text(json.dumps(dict(layout=layout, n_agents=5)), encoding='utf-8')
            flags = ['--algo','acppo','--init-from-traffic',str(parent),'--demo-config',str(cfg),
                     '--steps','32','--num-envs','2','--device','cpu']
            trainer.main([*flags,'--acppo-modules','111','--out',str(root/'ok')])
            initial, final = [torch.load(root/'ok'/p, weights_only=True) for p in ('baseline.pt','final.pt')]
            self.assertEqual((final['parent_training_steps'], final['parent_stage_steps'], final['steps']), (2080000,80000,32))
            self.assertEqual((final['train_layout'],final['train_counts'],final['warm_start_steps']), (layout,[5],0))
            self.assertTrue(all(torch.equal(t,initial['model'][k]) for k,t in model.state_dict().items()))
            self.assertTrue(any(not torch.equal(t,final['model'][k]) for k,t in model.state_dict().items()))
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                trainer.main([*flags,'--acppo-modules','000','--out',str(root/'mismatch')])

    def test_team_shaping_across_rollout_cuts_and_terminal_delivery(self):
        class Env:
            def __init__(self):
                self.t = 0
                self.agents = [SimpleNamespace(x=0, y=0), SimpleNamespace(x=5, y=0)]
                self.request_queue_size = 2

            def step(self, _):
                self.t += 1
                if self.t == 3:
                    self.agents[0].x += 1
                return None, [int(self.t >= 3), 0], False, self.t == 4, {}

            def close(self):
                pass

        class Model:
            def act(self, obs):
                actions = torch.tensor([[Action.FORWARD.value, Action.NOOP.value]])
                zeros = torch.zeros_like(actions, dtype=torch.float32)
                return actions, zeros, zeros

        individual = np.array([[.5, .2], [.55, .1], [.8, 0], [0, .4]], dtype=np.float32)
        loaded = [.2, .4, .65, -.1]
        pick = [.2, .1, .05, .3]
        flow = [.12, .06, 0, .12]

        def encode(env, **_):
            t = env.t
            obs = np.zeros((2, 94), dtype=np.float32)
            x = env.agents[0].x
            obs[:, 90:94] = ((x, 0, x + 1, 0), (5, 0, 4, 0))
            return obs, {"phi_individual": individual[t], "phi0": individual[t].sum(dtype=np.float64),
                         "phi1": loaded[t] + pick[t] + flow[t], "pick": pick[t], "flow": flow[t]}

        for bits in ("000", "001"):
            with self.subTest(bits=bits):
                env = Env()
                start = {"selected_seed": 7, "candidate_index": 0, "estimated_steps": None}
                with patch.object(trainer, "make_env", return_value=env), \
                     patch.object(trainer, "choose_start", return_value=start), \
                     patch.object(trainer, "coord_features", side_effect=encode) as encode_mock:
                    episode = trainer.start_episode({0: ()}, 0, 2, 7, modules=bits)
                    device, window = torch.device("cpu"), trainer.Window()
                    first, ended = trainer.collect(Model(), [episode], 2, device, 1, window)
                    self.assertEqual(ended, [False])
                    self.assertTrue(torch.any(first[-1]))
                    partial = episode.traffic.record(2, completed=False)
                    second, ended = trainer.collect(Model(), [episode], 10, device, 1, window)
                    self.assertEqual(ended, [True])
                    self.assertFalse(torch.any(second[-1]))
                    self.assertEqual(encode_mock.call_count, 4)  # reset + nonterminal physical states only

                gamma = trainer.GAMMA
                raw = np.array([[0, 0], [0, 0], [1, 0], [1, 0]])
                phi = (individual.sum(axis=-1, dtype=np.float64) if bits == "000"
                       else np.array(loaded) + pick + flow)
                delta = gamma * np.r_[phi[1:], 0] - phi
                rewards = torch.cat((first[3], second[3]))[:, 0].numpy()
                np.testing.assert_allclose(rewards, raw + delta[:, None] / 2, atol=1e-7)
                if bits == "000":
                    legacy = [trainer.shaped_reward(r.astype(np.float32), p, q, i == 3, 1).sum()
                              for i, (r, p, q) in enumerate(zip(raw, individual, np.vstack((individual[1:], [0, 0]))))]
                    np.testing.assert_allclose(rewards.sum(axis=-1), legacy, atol=1e-7)
                self.assertAlmostEqual(partial["discounted_shaped_return"], -phi[0] + gamma**2 * phi[2])
                self.assertTrue(partial["first_delivery_censored"])
                row = episode.traffic.record(4, completed=True)
                self.assertEqual((row["first_delivery_step"], row["first_delivery_censored"]), (3, False))
                self.assertEqual((row["raw_deliveries"], row["eligible"], row["blocked"], row["repeat"]), (2, 4, 3, 1))
                self.assertAlmostEqual(row["discounted_raw_return"], gamma**2 + gamma**3)
                self.assertAlmostEqual(row["discounted_shaped_return"] - row["discounted_raw_return"], -phi[0])
                for name, initial in row["initial_components"].items():
                    self.assertAlmostEqual(row["potential_delta"][name], -initial)
                    self.assertAlmostEqual(row["discounted_pbrs"][name], -initial)

    def test_tiny_real_runs_pair_starts_and_save_exact_traffic_checkpoints(self):
        with TemporaryDirectory() as temp, patch.object(trainer, "MAX_EPISODE_STEPS", 3):
            provenance = []
            for bits in ("000", "111"):
                out = Path(temp) / bits
                flags = ["--algo", "acppo", "--out", str(out), "--acppo-modules", bits,
                         "--device", "cpu", "--maps", "multi", "--steps", "17",
                         "--num-envs", "3", "--save-every", "5", "--seed", "7"]
                with redirect_stdout(StringIO()):
                    trainer.main(flags)
                for name, steps in (("baseline", 0), ("step_5", 5), ("step_10", 10),
                                    ("step_15", 15), ("final", 17)):
                    ck = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)
                    expected = {"steps": steps, "policy_version": "acppo-traffic-v2", "obs_dim": 94,
                                "modules": bits, "clearance_rows": 4, "flow_weight": .12, "pick_weight": .45,
                                "ray_order": ["front", "right", "back", "left"], "repeat_window": 3,
                                "warm_start_steps": 50_000, "warm_start_candidates": 4}
                    self.assertEqual({k: ck[k] for k in expected}, expected)
                    make_model("acppo", 94, modules=bits).load_state_dict(ck["model"])
                log = (out / "training_episodes.jsonl").read_text(encoding="utf-8").splitlines()
                rows = sorted(map(json.loads, log), key=lambda row: row["creation_index"])
                self.assertEqual(sum(row["episode_steps"] for row in rows), 17)
                self.assertEqual([row["creation_index"] for row in rows], list(range(len(rows))))
                self.assertEqual([row["screened"] for row in rows], [i % 2 == 0 for i in range(len(rows))])
                self.assertTrue(any(row["completed"] for row in rows))
                self.assertTrue(any(not row["completed"] for row in rows))
                keys = ("creation_index", "start_env_steps", "base_seed", "selected_seed", "candidate_index",
                        "estimated_steps", "layout_index", "team_size", "request_queue_size")
                provenance.append([tuple(row[k] for k in keys) for row in rows])
            self.assertEqual(*provenance)


if __name__ == "__main__":
    unittest.main()
