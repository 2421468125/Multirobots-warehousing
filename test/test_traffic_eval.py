from collections import deque
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from rware.warehouse import Action, Direction
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from eval_traffic import SUITES, corridor_layout, reset_corridor, run, score, seeds
from traffic_diagnostics import EpisodeDiagnostics, FORWARD, NOOP, lock_step, motion_events
from transfer_env import make_env
from transfer_models import TRAFFIC_POLICY_VERSION, make_model
from transfer_traffic import coord_features


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.agents = [SimpleNamespace(x=0, y=0, carrying_shelf=None),
                       SimpleNamespace(x=2, y=0, carrying_shelf=None)]
        self.env = SimpleNamespace(agents=self.agents, request_queue=[])
        self.obs = np.zeros((2, 94), dtype=np.float32)
        self.obs[:, 90:94] = ((0, 0, 1, 0), (2, 0, 1, 0))
        self.info = {"downhill": [{(1, 0)}, {(1, 0)}]}
        self.stats = EpisodeDiagnostics(2)

    def lock(self, first, second):
        return lock_step(self.env, self.obs, self.info, (first, second))

    def test_wait_is_attributed_to_waiter_width_and_uses_locked_target(self):
        self.obs[:, 84:86] = ((.25, 0), (0, 1))
        before = self.lock(NOOP, FORWARD)
        self.info["downhill"][1].clear()
        self.agents[1].x = 1
        self.stats.update(before, self.env, (0, 0))
        row = self.stats.row()
        self.assertEqual((row["wait_candidates"], row["wait_success"]), (1, 1))
        self.assertEqual((row["width_1_wait_candidates"], row["width_1_wait_success"]), (1, 1))
        self.assertEqual(row["width_4_wait_candidates"], 0)
        self.assertEqual((row["eligible"], row["blocked"], row["forward"], row["noop"]), (1, 0, 1, 1))
        self.assertEqual(row["intent_opportunities"], 0)  # Stationary waiter is not in the destination.

    def test_wait_candidate_swap_but_no_success_without_movement(self):
        self.obs[:, 90:94] = ((0, 0, 1, 0), (1, 0, 0, 0))
        self.agents[1].x = 1
        self.info["downhill"][1] = {(0, 0)}
        self.stats.update(self.lock(NOOP, FORWARD), self.env, (0, 0))
        row = self.stats.row()
        self.assertEqual((row["wait_candidates"], row["wait_success"]), (1, 0))
        self.assertEqual((row["intent_opportunities"], row["intent_forward"]), (1, 1))
        self.assertEqual((row["eligible"], row["blocked"]), (1, 1))

    def test_one_way_follow_is_not_a_wait_candidate(self):
        self.obs[:, 90:94] = ((0, 0, 1, 0), (1, 0, 2, 0))
        self.assertEqual(self.lock(FORWARD, NOOP).waits, ())
        self.assertEqual(self.lock(NOOP, FORWARD).waits, ())
        self.assertEqual(self.lock(FORWARD, FORWARD).intent, (False, False))
        self.obs[:, 90:94] = ((1, 0, 2, 0), (0, 0, 1, 0))
        self.assertEqual(self.lock(NOOP, FORWARD).intent, (False, True))

    def test_repeat_last_three_physical_ticks_and_successful_movement_clears(self):
        history = [deque(maxlen=3)]
        p, q = ((0, 0),), ((1, 0),)

        def tick(action, after=p, dest=q):
            return tuple(flags[0] for flags in motion_events(p, dest, (action,), after, history))

        self.assertEqual(tick(FORWARD, dest=p), (True, False, False, False))
        self.assertEqual(tick(FORWARD), (True, True, True, False))
        tick(NOOP)
        tick(Action.LEFT.value)
        self.assertEqual(tick(FORWARD), (True, True, True, True))
        for _ in range(3):
            tick(NOOP)
        self.assertEqual(tick(FORWARD), (True, True, True, False))
        self.assertEqual(tick(FORWARD, dest=((0, 1),)), (True, True, True, False))
        self.assertEqual(tick(FORWARD, after=q), (True, True, False, False))
        self.assertEqual(tick(FORWARD), (True, True, True, False))

    def test_distant_first_ray_hit_and_width_partition(self):
        self.obs[:, 60:66] = ((.5, 0, 0, 1, -1, 0), (.5, 0, 0, 1, -1, 0))
        self.obs[0, 1] = 1  # A diagonal other robot suppresses the first-visible condition.
        self.obs[:, 84:86] = ((0, 0), (.5, .75))
        self.stats.update(self.lock(FORWARD, FORWARD), self.env, (0, 0))
        self.obs[:, 60] = 1  # Even if the local channel is empty, distance one does not count.
        self.obs[:, 84:86] = ((.25, 0), (0, 1))
        self.stats.update(self.lock(NOOP, NOOP), self.env, (0, 0))
        row = self.stats.row()
        self.assertEqual((row["distant_visible"], row["distant_blocked"]), (1, 1))
        self.assertEqual([row[f"width_{w}_robot_steps"] for w in ("0", "1", "2_3", "4")], [1] * 4)
        self.assertEqual((row["width_2_3_eligible"], row["width_2_3_blocked"], row["width_4_noop"]), (1, 1, 1))

    def test_pickup_windows_use_prestep_orders_and_distinct_ids(self):
        a, b, d = [SimpleNamespace(id=i) for i in (31, 42, 57)]
        self.obs[:, (54, 57, 86)] = 1
        for step in range(1, 27):
            self.env.request_queue = [a, b]
            lifting = (Action.TOGGLE_LOAD.value, Action.TOGGLE_LOAD.value)
            before = self.lock(*lifting)
            self.env.request_queue = [d]  # Same-tick queue changes cannot alter pickup attribution.
            self.agents[0].carrying_shelf = {1: a, 3: a, 4: None, 26: a}.get(step)
            self.agents[1].carrying_shelf = {1: d, 25: b}.get(step)
            self.stats.update(before, self.env, (0, int(step == 25)))
        row = self.stats.row()
        self.assertEqual(row["pickup_events"], 4)
        self.assertEqual(json.loads(row["pickup_windows"]), [[2, 2], [1, 1]])
        self.assertEqual((row["pickup_robot_window_sum"], row["pickup_shelf_window_sum"]), (3, 3))
        self.assertEqual(row["pickup_window_count"], 2)
        self.assertEqual((row["first_delivery_step"], row["first_delivery_censored"]), (25, 0))
        self.assertEqual(row["shared_pickup_target_steps"], 52)
        self.assertIsNone(row["blocked_per_eligible"])
        self.assertEqual(EpisodeDiagnostics(2).row()["first_delivery_censored"], 1)


class CorridorTests(unittest.TestCase):
    def test_fixture_holds_orders_and_carrying_coordinates_in_both_maps(self):
        single, double = (corridor_layout(is_double) for is_double in (False, True))
        self.assertEqual({(x, y) for y in range(7) for x in range(11)
                          if single[y][x] != double[y][x]}, {(4, 2), (5, 2), (6, 2)})
        for rows in (single, double):
            env = make_env(rows, 2, max_steps=80)
            try:
                env.request_queue_size = 2
                reset_corridor(env, 15)
                loaded, empty = env.agents
                a, b = env.request_queue
                self.assertEqual([(s.x, s.y) for s in (a, b)], [(2, 3), (1, 2)])
                self.assertIn((9, 4), {(s.x, s.y) for s in env.shelfs})
                self.assertEqual((loaded.x, loaded.y, loaded.dir), (2, 3, Direction.RIGHT))
                self.assertEqual((empty.x, empty.y, empty.dir), (8, 3, Direction.LEFT))
                self.assertIs(loaded.carrying_shelf, a)
                self.assertFalse(loaded.has_delivered)
                self.assertFalse(env._is_highway(1, 4))
                obs, _ = coord_features(env)
                self.assertEqual(obs.shape, (2, 94))
                self.assertEqual(tuple(obs[0, 54:57]), (0, 1, 0))
                self.assertEqual(tuple(obs[1, 54:57]), (1, 0, 0))
            finally:
                env.close()

    def test_scripted_double_width_passage_and_real_delivery(self):
        f, r, l = FORWARD, Action.RIGHT.value, Action.LEFT.value

        class Scripted:
            actions = iter([(f, f), (f, r), (f, f), (f, l), (f, f), (f, f), (f, f), (NOOP, f)])

            def act(self, obs):
                return (torch.tensor([next(self.actions)]),)

        env = make_env(corridor_layout(True), 2, max_steps=80)
        try:
            row, trajectory = score(env, Scripted(), 94, *seeds("corridor", 1, 0), corridor=True)
        finally:
            env.close()
        self.assertEqual((row["corridor_robot0_exit_step"], row["corridor_robot1_exit_step"],
                          row["corridor_both_exit_step"]), (5, 8, 8))
        self.assertEqual((row["steps"], row["corridor_complete"], len(trajectory)), (8, 1, 9))
        self.assertEqual((row["deliveries"], row["first_delivery_step"], row["blocked"]), (1, 7, 0))
        self.assertEqual(trajectory[3]["positions"][1], (7, 2))

    def test_evaluator_preserves_pairing_and_explicit_subset_metadata(self):
        self.assertEqual(seeds("validation", 1, 2), (1730319, 1746446))
        self.assertEqual(seeds("test", 1, 2)[0], 2740319)
        self.assertEqual(seeds("stress", 1, 2)[0], 2750319)
        self.assertEqual(seeds("corridor", 0, 15), seeds("corridor", 1, 15))
        self.assertEqual(seeds("corridor", 1, 15)[1], 3810015)
        self.assertEqual(SUITES["test"][1], ((4, 4), (2, 2), (2, 4), (4, 2)))
        self.assertEqual(SUITES["stress"][1], ((4, 4), (6, 4)))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            model = make_model("acppo", 94, modules="011")
            torch.save(dict(algo="acppo", obs_dim=94, seed=7, steps=123, model=model.state_dict(),
                            modules="011", policy_version=TRAFFIC_POLICY_VERSION), checkpoint)
            out = root / "corridor"
            manifest = run(checkpoint, "corridor", out, episodes=1)
            self.assertEqual((manifest["map_count"], manifest["total_episodes"], manifest["sampled"]), (2, 2, False))
            with (out / "episodes.csv").open(newline="", encoding="utf-8") as file:
                single, double = list(csv.DictReader(file))
            self.assertEqual(single["action_seed"], double["action_seed"])
            self.assertEqual(single["episode_seed"], double["episode_seed"])
            self.assertEqual(single["modules"], "011")
            self.assertNotEqual(single["layout_sha256"], double["layout_sha256"])
            lines = (out / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["trajectory"][0]["positions"], [[2, 3], [8, 3]])
            with self.assertRaisesRegex(ValueError, "both paired widths"):
                run(checkpoint, "corridor", root / "subset", episodes=1, maps=1)
            sampled = run(checkpoint, "validation", root / "subset", episodes=1, maps=1)
            self.assertEqual((sampled["map_count"], sampled["suite_map_count"], sampled["sampled"]), (1, 8, True))
            with (root / "subset" / "episodes.csv").open(newline="", encoding="utf-8") as file:
                natural, = list(csv.DictReader(file))
            self.assertEqual((natural["N"], natural["Q"], natural["steps"], natural["episode_seed"]),
                             ("4", "4", "500", "1730000"))
            self.assertEqual(natural["pickup_window_count"], "20")

    def test_v2_selected_test_condition_and_censoring(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "traffic.pt"
            model = make_model("acppo", 94, modules="011")
            with torch.no_grad():
                for param in model.parameters():
                    param.zero_()
                model.actor[-1].bias[NOOP] = 100.0
            torch.save(dict(algo="acppo", obs_dim=94, seed=17, steps=50_000, modules="011",
                            policy_version=TRAFFIC_POLICY_VERSION, model=model.state_dict()), checkpoint)
            out = root / "low"
            manifest = run(checkpoint, "test", out, episodes=1, maps=1, conditions=[(2, 4)])
            self.assertEqual(manifest["conditions"], ((2, 4),))
            self.assertTrue(manifest["sampled_conditions"])
            with (out / "episodes.csv").open(newline="", encoding="utf-8") as file:
                row, = list(csv.DictReader(file))
            self.assertEqual((row["training_seed"], row["training_steps"], row["modules"], row["split"],
                              row["map"], row["N"], row["Q"]), ("17", "50000", "011", "test", "0", "2", "4"))
            self.assertEqual((row["first_delivery_step"], row["first_delivery_censored"],
                              row["first_delivery_observed_steps"]), ("", "1", "500"))
            self.assertEqual((row["forward"], row["noop"], row["blocked_per_eligible"]), ("0", "1000", ""))
            for invalid in ([(6, 4)], [(2, 4), (2, 4)], []):
                with self.assertRaisesRegex(ValueError, "conditions for test"):
                    run(checkpoint, "test", root / "bad", conditions=invalid)


if __name__ == "__main__":
    unittest.main()
