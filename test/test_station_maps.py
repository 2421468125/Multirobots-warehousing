"""Geometry and generator checks for the independent parcel-station maps."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from training.generate_station import generate_layout


ROOT = Path(__file__).resolve().parents[1]
MAPS = ROOT / "configs" / "station" / "maps"
GENERATOR = ROOT / "training" / "generate_station.py"


def _cells(rows, chars):
    return {(x, y) for y, row in enumerate(rows) for x, tile in enumerate(row) if tile in chars}


def _neighbors(cell):
    x, y = cell
    return ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))


def _reachable(cells, start):
    reached = {start}
    pending = [start]
    while pending:
        for neighbor in _neighbors(pending.pop()):
            if neighbor in cells and neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    return reached


class StationMapsTest(unittest.TestCase):
    def test_fixtures_reproduce_seed_zero(self):
        for difficulty in ("easy", "hard"):
            with self.subTest(difficulty=difficulty):
                fixture = (MAPS / f"{difficulty}.txt").read_text(encoding="ascii")
                self.assertEqual(fixture, generate_layout(difficulty, 0))

    def test_seeds_vary_banks_without_breaking_capacity_or_access(self):
        for difficulty in ("easy", "hard"):
            layouts = set()
            for seed in range(12):
                with self.subTest(difficulty=difficulty, seed=seed):
                    layout = generate_layout(difficulty, seed)
                    self.assertEqual(layout, generate_layout(difficulty, seed))
                    rows = layout.splitlines()
                    self.assertEqual({len(row) for row in rows}, {28})
                    self.assertFalse(set("".join(rows)) - set(".xg#"))
                    shelves = _cells(rows, "x")
                    goals = _cells(rows, "g")
                    aisles = _cells(rows, ".g")
                    self.assertGreaterEqual(len(shelves | aisles), 400)
                    self.assertGreaterEqual(len(shelves), 100)
                    self.assertEqual(len(goals), 4)
                    self.assertEqual(_reachable(goals, min(goals)), goals)
                    self.assertGreaterEqual(min(abs(x - gx) + abs(y - gy)
                                                for x, y in shelves for gx, gy in goals), 4)
                    self.assertEqual(_reachable(aisles, min(goals)), aisles)
                    self.assertTrue(all(not aisles.isdisjoint(_neighbors(shelf)) for shelf in shelves))
                    layouts.add(frozenset(shelves))
            self.assertGreater(len(layouts), 1)

    def test_easy_aisles_have_no_single_cell_cut(self):
        rows = (MAPS / "easy.txt").read_text(encoding="ascii").splitlines()
        aisles = _cells(rows, ".g")
        for removed in aisles:
            remaining = aisles - {removed}
            self.assertEqual(_reachable(remaining, min(remaining)), remaining, removed)

    def test_hard_doorway_has_no_bypass_even_through_storage(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                rows = generate_layout("hard", seed).splitlines()
                self.assertLess(rows[0].count("."), rows[1].count("."))
                shelves = _cells(rows, "x")
                goals = _cells(rows, "g")
                nonwalls = _cells(rows, ".xg")
                doorway = {cell for cell in nonwalls if cell[1] == 17}
                self.assertEqual(len(doorway), 1)
                self.assertEqual(rows[17].count("."), 1)
                beyond_doorway = _reachable(nonwalls - doorway, min(goals))
                self.assertLessEqual(goals, beyond_doorway)
                self.assertTrue(beyond_doorway.isdisjoint(shelves))

    def test_cli_writes_new_file_but_never_overwrites(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / "new-map.txt"
            command = [sys.executable, str(GENERATOR), "--output", str(target),
                       "--difficulty", "hard", "--seed"]
            subprocess.run([*command, "123"], check=True, capture_output=True)
            expected = generate_layout("hard", 123).encode("ascii")
            self.assertEqual(target.read_bytes(), expected)
            repeated = subprocess.run([*command, "456"], capture_output=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(target.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
