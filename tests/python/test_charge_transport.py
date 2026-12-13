import argparse
import unittest

import numpy as np

import _paths  # noqa: F401
from charge_transport import analyze, charges_for, curve
from hive_xyz import Frame


class ChargeTests(unittest.TestCase):
    def test_neutral_rigid_translation_cancels(self):
        positions = np.array([[[0.0, 0], [1, 0]], [[2, 0], [3, 0]]])
        (row,) = curve(positions, np.array([1.0, -1]), 100, 0.5, [0, 2])
        self.assertEqual(row["collective_msd"], 0)
        self.assertEqual(row["self_msd"], 8)
        self.assertEqual(row["distinct_msd"], -8)
        self.assertEqual(row["collective_over_self"], 0)
        self.assertAlmostEqual(row["sigma_self_lag"], 0.02)

    def test_orthogonal_motion_in_3d_across_periodic_face(self):
        def frame(t):
            return Frame(
                t,
                t / 2,
                np.full(3, 10.0),
                np.arange(3),
                np.array(["A", "B", "S"]),
                {"unwrapped_pos": np.array([[9.5 + t, 0, 0], [0, 0, -t], [100 * t, 0, 0]], dtype=float)},
            )

        args = argparse.Namespace(kbt=0.5, charge=["A=2", "B=-2", "S=0"], max_lag=2)
        one, two = analyze(map(frame, range(3)), args)
        self.assertEqual(one["origins"], 2)
        self.assertEqual(one["self_msd"], 8)
        self.assertEqual(two["collective_msd"], 32)
        self.assertAlmostEqual(two["sigma_collective_lag"], 32 / 3000)
        self.assertEqual(two["collective_over_self"], 1)

    def test_opposite_displacements_and_static_limit(self):
        p = np.zeros((3, 2, 2))
        p[2, :, 0] = [1, -1]
        one, two = curve(p, np.array([1.0, -1]), 100, 1, [0, 1, 2])
        self.assertEqual(one["collective_msd"], 2)
        self.assertEqual(two["collective_over_self"], 2)
        (zero,) = curve(p[:2], np.array([1.0, -1]), 100, 1, [0, 1])
        self.assertIsNone(zero["collective_over_self"])

    def test_missing_non_neutral_or_ambiguous_charges(self):
        for entries in [
            ["A=1"],
            ["A=1", "B=0"],
            ["A=0", "B=0"],
            ["A=nan", "B=1"],
            ["A=1", "A=2", "B=-1"],
            ["A=1", "B=-1", "C=0"],
        ]:
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                charges_for(np.array(["A", "B"]), entries)


if __name__ == "__main__":
    unittest.main()
