import argparse
import csv
import unittest
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from hive_xyz import Frame, frames
from silicon_order import analyze, sites


def sample(t=0):
    pos = np.array([[0.0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [3, 0, 0]]) % 10
    return Frame(t, float(t), np.full(3, 10.0), np.arange(6), np.array(["Si"] * 6), {"pos": pos})


class SiliconTests(unittest.TestCase):
    def test_ideal_periodic_tetrahedron_and_strict_cutoff(self):
        center, q, fourth, shell = next(sites(sample(), "Si", 3))
        self.assertEqual(center, 0)
        self.assertAlmostEqual(q, 1)
        self.assertAlmostEqual(fourth, np.sqrt(3))
        self.assertEqual(shell, {1, 2, 3, 4})

    def test_exchange_at_fixed_coordination(self):
        a, b = sample(), sample(1)
        b.vectors["pos"][[1, 5]] = b.vectors["pos"][[5, 1]]
        args = argparse.Namespace(species="Si", cutoff=2.8, per_site=True)
        first, second = [r for r in analyze([a, b], args) if r["id"] == 0]
        self.assertIsNone(first["gained"])
        self.assertEqual(second["coordination"], first["coordination"])
        self.assertEqual((second["gained"], second["lost"]), (1, 1))

    def test_invalid_geometry(self):
        frame = sample()
        frame.vectors["pos"][1] = [10, 0, 0]
        with self.assertRaisesRegex(ValueError, "coincident"):
            list(sites(frame, "Si", 2.8))
        frame.box = frame.box[:2]
        with self.assertRaisesRegex(ValueError, "3D"):
            list(sites(frame, "Si", 2.8))
        frame = sample()
        frame.species[:2] = "X"
        with self.assertRaisesRegex(ValueError, "four"):
            list(sites(frame, "Si", 2.8))

    def test_gallery_all_stages(self):
        gallery = Path(__file__).resolve().parents[2] / "docs/phase-gallery"
        trajectory = frames(gallery / "frames/silicon-cycle.xyz.gz", ("pos",))
        args = argparse.Namespace(species="Si", cutoff=2.8, per_site=False)
        rows = list(analyze(trajectory, args))
        with (gallery / "measurements.csv").open(encoding="utf-8") as source:
            expected = [r for r in csv.DictReader(source) if r["model"] == "silicon-cycle"]
        self.assertEqual(len(rows), 3)
        for actual, reference in zip(rows, expected, strict=True):
            self.assertEqual(actual["step"], int(reference["step"]))
            for key in ("mean_tetrahedral_q", "mean_coordination", "four_neighbors_fraction"):
                self.assertAlmostEqual(actual[key], float(reference[key]), places=10)
            self.assertAlmostEqual(sum(actual[k] for k in actual if k.endswith("_fraction")), 1)
        for a, b in zip(rows, rows[1:]):
            self.assertAlmostEqual(
                b["mean_gained"] - b["mean_lost"], b["mean_coordination"] - a["mean_coordination"]
            )


if __name__ == "__main__":
    unittest.main()
