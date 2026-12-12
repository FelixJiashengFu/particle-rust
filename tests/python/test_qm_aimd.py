import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from qm_aimd import advance, calculate, command, initial_velocity

FIX = Path(__file__).resolve().parents[2] / "tests/fixtures"


def options(path, dt, n):
    return command().parse_args(
        [
            str(FIX / "qm-h2-stretched.xyz"),
            "--basis",
            "sto-3g",
            "--temperature",
            "0",
            "--out",
            str(path),
            "--steps",
            str(n),
            "--dt-fs",
            str(dt),
        ]
    )


class DynamicsTests(unittest.TestCase):
    def test_thermal_initialization(self):
        m = np.array([[12.0], [1.0], [16.0]])
        v = initial_velocity(m, 0.001, 73)
        np.testing.assert_array_equal(v, initial_velocity(m, 0.001, 73))
        np.testing.assert_allclose((m * v).sum(axis=0), 0, atol=1e-14)
        self.assertAlmostEqual(np.sum(m * v**2), 0.006)

    def test_time_reversal(self):
        def harmonic(x):
            return 0.5 * (x**2).sum(), -x

        x, v = np.array([1.0]), np.array([-0.25])
        y, w, f, _ = advance(x, v, -x, 3.0, 0.2, harmonic)
        z, u, _, _ = advance(y, -w, f, 3.0, 0.2, harmonic)
        np.testing.assert_allclose(z, x)
        np.testing.assert_allclose(u, -v)

    @unittest.skipUnless(find_spec("pyscf"), "needs PySCF")
    def test_energy_convergence_and_trajectory(self):
        with TemporaryDirectory() as d:
            errors = []
            for dt, n in [(0.2, 20), (0.1, 40)]:
                path = Path(d) / f"run{n}.xyz"
                r = calculate(options(path, dt, n))
                errors.append(r["max_abs_drift_eh"])
                self.assertEqual(r["scf_calls"], n + 1)
                self.assertEqual(len(path.read_text().splitlines()), 4 * (n + 1))
                np.testing.assert_allclose(r["records"][-1]["momentum_au"], 0, atol=1e-9)
                if find_spec("ase"):
                    from ase.io import read

                    frames = read(str(path), index=":")
                    self.assertEqual(len(frames), n + 1)
                    self.assertFalse(frames[-1].pbc.any())
                    self.assertAlmostEqual(frames[0].get_forces()[0, 2], 3.79407, places=4)
            self.assertLess(errors[1], 2e-5)
            self.assertAlmostEqual(errors[0] / errors[1], 4.0, delta=0.1)

    @unittest.skipUnless(find_spec("pyscf"), "needs PySCF")
    def test_drift_abort(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "run.xyz"
            opts = options(path, 0.2, 5)
            opts.max_drift = 1e-10
            with self.assertRaisesRegex(RuntimeError, "drift"):
                calculate(opts)
            self.assertFalse(path.exists())
            path.write_text("previous")
            with self.assertRaisesRegex(ValueError, "fresh"):
                calculate(opts)
            self.assertEqual(path.read_text(), "previous")


if __name__ == "__main__":
    unittest.main()
