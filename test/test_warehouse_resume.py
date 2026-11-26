"""CPU integration tests for trainer checkpoint boundaries and exact continuation."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / 'training'
sys.path.insert(0, str(ROOT))
from warehouse_train import atomic_save


INJECT_STOP = """
import os, signal, sys
import warehouse_train as train
mode, limit = sys.argv[1], int(sys.argv[2])
sys.argv = [train.__file__, *sys.argv[3:]]
original = train.update
count = 0
def update(*args):
    global count
    count += 1
    if count == limit and mode == 'interrupt':
        signal.raise_signal(signal.SIGINT)
    original(*args)
    if count == limit and mode == 'kill':
        os._exit(19)
train.update = update
sys.exit(train.main())
"""


class ResumeTest(unittest.TestCase):
    def invoke(self, out, steps, *flags, stop=None, status=0):
        entry = [str(ROOT / "warehouse_train.py")] if stop is None else [
            "-c", INJECT_STOP, stop[0], str(stop[1])
        ]
        result = subprocess.run(
            [sys.executable, *entry, "--device", "cpu", "--num-envs", "2", "--steps", str(steps),
             "--out", str(out), "--resume-every", "100", "--log-every", "10", *map(str, flags)],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=90,
        )
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result

    def state(self, out):
        # These fixtures are generated locally by the subprocess under test.
        return torch.load(out / "resume.pt", map_location="cpu", weights_only=False)

    def rows(self, out):
        return [json.loads(s) for s in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]

    def assert_state_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_state_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_state_equal(x, y)
        else:
            self.assertEqual(a, b)

    def assert_continuation_equal(self, a, b):
        for key in ("steps", "updates", "deliveries", "episodes", "agents", "optimizers",
                    "observations", "torch_rng", "numpy_rng"):
            self.assert_state_equal(a[key], b[key])
        for first, second in zip(a["envs"], b["envs"]):
            self.assert_state_equal(first.unwrapped.np_random.bit_generator.state,
                                    second.unwrapped.np_random.bit_generator.state)
            for i in range(10):
                actions = [(i + j) % 5 for j in range(4)]
                self.assert_state_equal(first.step(actions), second.step(actions))

    def test_graceful_and_hard_stop_match_continuous(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = 1020  # Crosses the first reset of both 500-step environments.
            reference = root / "continuous"
            self.invoke(reference, target)
            expected = self.state(reference)
            self.assertEqual(expected["episodes"], 2)
            for mode, stop_update, status, saved in (("interrupt", 51, 130, 510), ("kill", 52, 19, 500)):
                with self.subTest(mode=mode):
                    out = root / mode
                    self.invoke(out, target, stop=(mode, stop_update), status=status)
                    self.assertFalse((out / "final.pt").exists())
                    self.assertEqual(self.state(out)["steps"], saved)
                    self.assertEqual(self.rows(out)[-1]["steps"], 510)
                    baseline = (out / "baseline.pt").read_bytes()
                    self.invoke(out, target, "--resume", out / "resume.pt")
                    self.assertEqual((out / "baseline.pt").read_bytes(), baseline)
                    self.assert_continuation_equal(self.state(reference), self.state(out))
                    rows = self.rows(out)
                    progress = [row["steps"] for row in rows if row["event"] == "progress"]
                    self.assertEqual(progress, list(range(10, target, 10)))
                    self.assertEqual(rows[-1]["event"], "complete")
                    self.assertTrue(self.state(out)["complete"])
                    final = torch.load(out / "final.pt", weights_only=True)
                    self.assertEqual(set(final), {"agents", "env_id", "seed", "steps", "activation", "method"})
                    self.assertEqual(final["steps"], target)

    def test_failed_replace_leaves_previous_checkpoint(self):
        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "resume.pt"
            atomic_save({"steps": 10}, checkpoint)
            with patch("warehouse_train.os.replace", side_effect=OSError("simulated replace failure")):
                with self.assertRaises(OSError):
                    atomic_save({"steps": 20}, checkpoint)
            self.assertEqual(torch.load(checkpoint, weights_only=True), {"steps": 10})
            self.assertEqual(list(checkpoint.parent.iterdir()), [checkpoint])

    def test_partial_rollout_can_resume_same_target_but_not_extend(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            out, reference = root / "split", root / "continuous"
            self.invoke(reference, 13)
            self.invoke(out, 13, stop=("interrupt", 2), status=130)
            self.assertEqual(self.state(out)["steps"], 12)
            self.invoke(out, 13, "--resume", out / "resume.pt")
            self.assert_continuation_equal(self.state(reference), self.state(out))
            before = (out / "metrics.jsonl").read_bytes()
            self.assertIn("shortened rollout", self.invoke(
                out, 20, "--resume", out / "resume.pt", status=2).stderr)
            metrics = out / "metrics.jsonl"
            self.assertEqual(metrics.read_bytes(), before)
            with metrics.open("ab") as handle:
                handle.write(b'{"event":"progress","steps":20}\n')
            self.assertIn("already complete", self.invoke(out, 13, "--resume", out / "resume.pt").stdout)
            self.assertEqual(metrics.read_bytes(), before)
            self.assertIn("new or empty", self.invoke(out, 13, status=2).stderr)


if __name__ == "__main__":
    unittest.main()
