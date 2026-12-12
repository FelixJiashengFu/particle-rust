import argparse
import csv
import unittest
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from hive_xyz import frames
from tracer_dynamics import analyze, dynamics


class DynamicsTests(unittest.TestCase):
    def test_ballistic_film_with_zero_bulk_velocity(self):
        v = np.array([[[2.0, 0], [-2, 0]]] * 3)
        t = np.array([0.0, 0.5, 1.0])
        rows = list(dynamics(t[:, None, None] * v, v, t))
        self.assertEqual([r["origins"] for r in rows], [3, 2, 1])
        self.assertEqual([r["msd"] for r in rows], [0, 1, 4])
        self.assertIsNone(rows[0]["alpha2"])
        self.assertIsNone(rows[0]["diffusion_msd_lag"])
        self.assertEqual(rows[2]["alpha2"], -0.5)
        self.assertEqual(rows[2]["vacf"], 4)
        self.assertEqual(rows[2]["normalized_vacf"], 1)
        self.assertEqual(rows[2]["diffusion_vacf_running"], 2)
        self.assertEqual(rows[2]["diffusion_msd_lag"], 1)

    def test_reversal_and_zero_speed(self):
        v = np.array([[[0.0, 0, 1]], [[0.0, 0, -1]]])
        p = np.zeros_like(v)
        _, end = dynamics(p, v, [0, 1])
        self.assertEqual(end["normalized_vacf"], -1)
        self.assertEqual(end["diffusion_vacf_running"], 0)
        self.assertIsNone(end["alpha2"])
        self.assertIsNone(next(dynamics(p, p, [0, 1]))["normalized_vacf"])

    def test_heterogeneous_bulk_motion(self):
        p = np.zeros((2, 3, 3))
        p[1, 0, 2] = 3
        _, end = dynamics(p, p, [0, 1])
        self.assertEqual(end["msd"], 3)
        self.assertEqual(end["fourth_moment"], 27)
        self.assertAlmostEqual(end["alpha2"], 0.8)
        self.assertEqual(end["diffusion_msd_lag"], 0.5)

    def test_archived_silicon_zero_lag_matches_kinetic_temperature(self):
        gallery = Path(__file__).resolve().parents[2] / "docs/phase-gallery"
        trajectory = frames(gallery / "frames/silicon-cycle.xyz.gz", ("velo", "unwrapped_pos"))
        rows = list(analyze(trajectory, argparse.Namespace(species="Si", max_lag=2)))
        with (gallery / "measurements.csv").open(encoding="utf-8") as source:
            temperatures = [
                float(row["temperature"]) for row in csv.DictReader(source) if row["model"] == "silicon-cycle"
            ]
        # Unit particle mass, all three velocity components retained.
        self.assertAlmostEqual(rows[0]["vacf"], 3 * np.mean(temperatures), places=9)
        self.assertEqual(rows[0]["particles"], 512)


if __name__ == "__main__":
    unittest.main()
