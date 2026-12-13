import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from qm_raman import calculate, command, invariants

FIX = Path(__file__).resolve().parents[2] / "tests/fixtures"


class RamanTests(unittest.TestCase):
    def test_invariants(self):
        self.assertEqual(invariants(np.eye(3)), (45.0, 0.0))
        self.assertEqual(invariants(np.zeros((3, 3))), (0.0, None))
        t = np.diag([-1.0, 0.0, 1.0])
        u, _ = np.linalg.qr([[1.0, 2.0, 3.0], [0.0, 5.0, 1.0], [2.0, 3.0, 0.0]])
        np.testing.assert_allclose(invariants(u @ t @ u.T), [21.0, 0.75])

    @unittest.skipUnless(find_spec("pyscf"), "needs PySCF")
    def test_water_against_cphf(self):
        with TemporaryDirectory() as d:
            csv = Path(d) / "profile.csv"
            args = command().parse_args(
                [str(FIX / "qm-water-rhf-min.xyz"), "--basis", "sto-3g", "--csv", str(csv)]
            )
            lines = calculate(args)["lines"]
            # RHF CPHF polarizabilities at +/-0.002 angstrom sqrt(u) using pyscf-properties.
            np.testing.assert_allclose(
                [r["activity_angstrom4_per_u"] for r in lines], [9.265216, 47.811843, 21.551085], atol=0.001
            )
            grid = np.loadtxt(csv, delimiter=",", skiprows=1)
            self.assertAlmostEqual(grid[:, 1].max(), 1.0)
            self.assertAlmostEqual(grid[grid[:, 1].argmax(), 0], 4140.0, delta=1.0)

    @unittest.skipUnless(find_spec("pyscf"), "needs PySCF")
    def test_mass_and_step_scaling(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "h2.xyz"
            path.write_text("2\nH2\nH 0 0 0\nH 0 0 0.712229854\n")
            args = command().parse_args([str(path), "--basis", "sto-3g"])
            h2 = calculate(args)
            args.mass = [f"{i}={2 * m}" for i, m in enumerate(h2["masses_u"])]
            args.dq /= 2
            args.field /= 2
            heavy = calculate(args)["lines"][0]
            activity = h2["lines"][0]["activity_angstrom4_per_u"]
            self.assertGreater(activity, 20)
            self.assertAlmostEqual(2 * heavy["activity_angstrom4_per_u"], activity, delta=0.002)


if __name__ == "__main__":
    unittest.main()
