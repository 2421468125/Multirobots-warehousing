"""Exercise the traffic summarizer with paired evaluator-shaped CSVs; no training."""
import csv
from pathlib import Path
from statistics import stdev
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from traffic_results import summarize


def write_episodes(directory, rows):
    directory.mkdir(parents=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (directory / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return directory


def read_csv(directory, name):
    with (directory / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def episode(bits="000", seed=7, map_id=0, replicate=0, deliveries=0, **fields):
    return {
        "training_steps": 1_000_000, "training_seed": seed, "modules": bits, "split": "test",
        "map": map_id, "layout_sha256": f"layout-{map_id}", "N": 4, "Q": 4,
        "episode_seed": 2_740_000 + 317 * map_id + replicate,
        "action_seed": 2_756_127 + 317 * map_id + replicate,
        "steps": 500, "deliveries": deliveries, "robot_steps": 2_000,
        "first_delivery_step": 30 if deliveries else None, "first_delivery_censored": int(not deliveries),
        **fields,
    }


class TrafficResultsTest(unittest.TestCase):
    def test_counts_ratios_censoring_widths_and_leading_zeros(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "results"
            rows = [
                episode(deliveries=3, forward=4, blocked=1, eligible=2, repeat=1, noop=10,
                        width_1_robot_steps=20, width_1_eligible=2, width_1_blocked=1, width_1_noop=1,
                        width_0_eligible=0, width_0_blocked=0, wait_success=0, wait_candidates=0,
                        pickup_robot_window_sum=2, pickup_shelf_window_sum=3, pickup_window_count=20,
                        blocked_per_eligible=0.5),
                episode(replicate=1, forward=16, blocked=2, eligible=8, repeat=0, noop=0,
                        width_1_robot_steps=30, width_1_eligible=8, width_1_blocked=2, width_1_noop=2,
                        width_0_eligible=0, width_0_blocked=0, wait_success=0, wait_candidates=0,
                        pickup_robot_window_sum=0, pickup_shelf_window_sum=0, pickup_window_count=20,
                        blocked_per_eligible=0.25),
            ]
            directory = write_episodes(Path(temp) / "input", rows)
            summarize(out, [("primary-test", directory)])
            episodes = read_csv(out, "episodes.csv")
            self.assertEqual([r["modules"] for r in episodes], ["000", "000"])
            self.assertEqual((episodes[1]["first_delivery_step"], episodes[1]["first_delivery_censored"]), ("", "1"))
            row, = read_csv(out, "summary.csv")
            self.assertEqual((row["deliveries"], row["robot_steps"], row["blocked"]), ("3", "4000", "3"))
            for key, expected in {
                "deliveries_per_500": 1.5, "deliveries_per_robot": 3 / 8,
                "blocked_per_eligible": .3, "conflict_rate": .15,
                "repeat_per_100_robot_steps": .025, "width_1_blocked_per_eligible": .3,
                "width_1_noop_rate": .06, "mean_pickup_robots_per_window": .05,
                "mean_pickup_shelves_per_window": .075, "nonzero_delivery_episode_rate": .5,
                "first_delivery_step_mean_observed": 30,
            }.items():
                self.assertAlmostEqual(float(row[key]), expected, msg=key)
            self.assertEqual(row["first_delivery_censored_episodes"], "1")
            self.assertEqual((row["width_0_eligible"], row["width_0_blocked_per_eligible"]), ("0", ""))
            self.assertEqual((row["wait_candidates"], row["useful_wait_rate"]), ("0", ""))
            self.assertEqual(read_csv(out, "paired_effects.csv"), [])
            self.assertEqual(read_csv(out, "corridor_summary.csv"), [])
            self.assertIn("不是旧稀疏奖励模型", (out / "RESULTS.md").read_text(encoding="utf-8"))

    def test_all_factorial_effects_are_equal_map_then_equal_seed(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "results"
            rows = []
            for seed, scale in [(7, 1), (17, 2)]:
                for group in range(8):
                    bits = f"{group:03b}"
                    v, i, c = map(int, bits)
                    model = 2*v + 3*i - c + 4*v*i + 5*v*c + 7*i*c + 11*v*i*c
                    for map_id, n_replicates in [(0, 2), (1, 1)]:
                        for replicate in range(n_replicates):
                            rows.append(episode(
                                bits, seed, map_id, replicate, 10 + scale * (1 + 2*map_id) * model,
                                eligible=100, blocked=10-c, repeat=20*(1-c), noop=40+20*c,
                                wait_candidates=10, wait_success=2+c,
                                pickup_target_steps=10, shared_pickup_target_steps=5-c,
                                pickup_window_count=20, pickup_robot_window_sum=30+c,
                                pickup_shelf_window_sum=25+2*c, intent_opportunities=10, intent_forward=6-i,
                                distant_visible=20+10*v, distant_blocked=2,
                                width_1_robot_steps=100*map_id, width_1_eligible=20*map_id,
                                width_1_noop=(3+v)*map_id, width_1_blocked=2*map_id,
                            ))
            primary = write_episodes(Path(temp) / "primary", rows)
            low = write_episodes(Path(temp) / "low", [episode(N=2, Q=2, deliveries=99)])
            summarize(out, [("low-NQ", low), ("primary-test", primary)])
            effects = read_csv(out, "paired_effects.csv")
            indexed = {(r["effect"], r["metric"], r["training_seed"]): r for r in effects}
            for name, seed7 in {
                "full_vs_000": 62, "V_independent": 4, "V_removed_from_full": 44, "V_main": 18.5,
                "I_independent": 6, "I_removed_from_full": 50, "I_main": 22.5,
                "C_independent": -2, "C_removed_from_full": 44, "C_main": 15.5, "VxI_C0": 8, "VxI_C1": 30,
            }.items():
                for seed, expected in (("7", seed7), ("17", 2*seed7)):
                    row = indexed[name, "deliveries_per_500", seed]
                    self.assertEqual((row["maps_used"], row["maps_total"], row["paired_episodes"]), ("2", "2", "3"))
                    self.assertAlmostEqual(float(row["mean"]), expected, msg=f"{name}, seed {seed}")
                across = indexed[name, "deliveries_per_500", ""]
                self.assertAlmostEqual(float(across["mean"]), 1.5*seed7)
                self.assertAlmostEqual(float(across["sample_sd"]), stdev([seed7, 2*seed7]))
            for name, metric, expected in (
                ("C_main", "repeat_per_100_robot_steps", -1), ("C_main", "noop_rate", .01),
                ("C_main", "useful_wait_rate", .1), ("C_main", "shared_pickup_target_rate", -.1),
                ("C_main", "mean_pickup_robots_per_window", .05), ("C_main", "mean_pickup_shelves_per_window", .1),
                ("I_main", "intent_forward_rate", -.1), ("V_main", "distant_visible_rate", .005),
            ):
                self.assertAlmostEqual(float(indexed[name, metric, ""]["mean"]), expected)
            width = indexed["V_main", "width_1_noop_rate", "7"]
            self.assertEqual((width["maps_used"], width["maps_total"]), ("1", "2"))
            self.assertAlmostEqual(float(width["mean"]), .01)
            missing = indexed["V_main", "width_0_noop_rate", ""]
            self.assertEqual((missing["mean"], missing["sample_sd"], missing["seeds_used"]), ("", "", "0"))
            report = (out / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("低车数与低订单诊断", report)
            self.assertNotIn("在三个训练种子上均有提升", report)

    def test_one_seed_subset_and_throughput_tradeoff(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "results"
            rows = [episode(deliveries=4, repeat=20, eligible=30, blocked=20),
                    episode("111", deliveries=2, repeat=0, eligible=30, blocked=0)]
            directory = write_episodes(Path(temp) / "primary", rows)
            summarize(out, [("primary-test", directory)])
            effects = read_csv(out, "paired_effects.csv")
            self.assertEqual({r["effect"] for r in effects}, {"full_vs_000"})
            across, = [r for r in effects if r["scope"] == "across_seeds" and r["metric"] == "deliveries_per_500"]
            self.assertEqual((float(across["mean"]), across["sample_sd"], across["seeds_used"]), (-2, "", "1"))
            report = (out / "RESULTS.md").read_text(encoding="utf-8")
            self.assertIn("减少重试，付出了吞吐代价", report)
            self.assertIn("以下配对效应未估计", report)

    def test_three_seed_claim_requires_all_positive(self):
        for last in (0, 1):
            with self.subTest(last=last), TemporaryDirectory() as temp:
                out = Path(temp) / "results"
                rows = [row for seed, delta in ((7, 1), (17, 1), (27, last)) for row in
                        (episode(seed=seed), episode("111", seed=seed, deliveries=delta))]
                primary = write_episodes(Path(temp) / "primary", rows)
                warm = write_episodes(Path(temp) / "warm", [episode(split="validation", training_steps=50000)])
                intermediate = write_episodes(Path(temp) / "intermediate",
                                              [episode(split="validation", training_steps=300000)])
                summarize(out, [("primary-test", primary), ("warm-validation", warm),
                                ("validation-300000", intermediate)])
                report = (out / "RESULTS.md").read_text(encoding="utf-8")
                self.assertEqual("在三个训练种子上均有提升" in report, bool(last))
                self.assertIn("使用未筛选的 validation 初态", report)
                self.assertIn("中间权重验证（300000 步）", report)

    def test_rejects_unpaired_coverage_and_inconsistent_module_sets(self):
        for name, rows, error in (
            ("missing episode", [episode(), episode(replicate=1), episode("111")], "coverage"),
            ("different map", [episode(), episode("111", map_id=1)], "coverage"),
            ("different layout", [episode(), episode("111", layout_sha256="other")], "layout hash"),
            ("different reset seed", [episode(), episode("111", episode_seed=99)], "coverage"),
            ("different action seed", [episode(), episode("111", action_seed=99)], "coverage"),
            ("duplicate", [episode(), episode()], "duplicate"),
            ("module missing in one seed", [episode(), episode("111"), episode(seed=17)], "module coverage"),
        ):
            with self.subTest(name=name), TemporaryDirectory() as temp:
                directory = write_episodes(Path(temp) / "input", rows)
                out = Path(temp) / "results"
                with self.assertRaisesRegex(ValueError, error):
                    summarize(out, [("primary-test", directory)])
                self.assertFalse(out.exists())

    def test_corridor_summary_keeps_failed_counts_and_links_trajectory(self):
        with TemporaryDirectory() as temp:
            out = Path(temp) / "results"
            rows = [episode(map_id=width-1, replicate=rep, split="corridor", N=2, Q=2,
                            corridor_width=width, episode_seed=3_810_000-16_127+rep, action_seed=3_810_000+rep,
                            steps=12 if complete else 80, forward=11, blocked=rep+1, noop=3+rep,
                            corridor_complete=int(complete), corridor_robot0_exit_step=7+rep,
                            corridor_robot1_exit_step=12 if complete else None,
                            corridor_both_exit_step=12 if complete else None)
                    for width in (1, 2) for rep in (0, 1) for complete in (width == 1 and rep == 0,)]
            directory = write_episodes(out / "eval" / "corridor", rows)
            trace = directory / "trajectories.jsonl"
            trace.write_text('{"trajectory":[]}\n', encoding="utf-8")
            summarize(out, [("corridor", directory)])
            narrow, wide = read_csv(out, "corridor_summary.csv")
            self.assertEqual([r["corridor_width"] for r in (narrow, wide)], ["1", "2"])
            self.assertEqual((narrow["blocked"], narrow["noop"], narrow["deliveries_per_500"]), ("3", "7", ""))
            self.assertEqual(float(narrow["corridor_completion_rate"]), .5)
            self.assertEqual(float(narrow["corridor_both_exit_step_mean_completed"]), 12)
            self.assertEqual(float(narrow["corridor_robot0_exit_step_mean_completed"]), 7)
            self.assertEqual((wide["corridor_completed_episodes"], wide["corridor_both_exit_step_mean_completed"]),
                             ("0", ""))
            self.assertTrue(all(r["trajectory_file"] == "eval/corridor/trajectories.jsonl"
                                for r in read_csv(out, "episodes.csv")))
            self.assertEqual(read_csv(out, "summary.csv"), [])
            self.assertIn("单宽与双宽会车片段", (out / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
