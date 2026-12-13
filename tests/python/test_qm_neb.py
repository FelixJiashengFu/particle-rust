import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from qm_neb import calculate, calculator, command, endpoints

FIX = Path(__file__).resolve().parents[2] / "tests/fixtures"


def options(*flags):
    return command().parse_args(
        [str(FIX / "qm-nh3-a.xyz"), str(FIX / "qm-nh3-b.xyz"), "--basis", "sto-3g", "--images", "5", *flags]
    )


class BandTests(unittest.TestCase):
    def test_bad_mapping(self):
        opts = options()
        opts.product = opts.input
        with self.assertRaisesRegex(ValueError, "rigid"):
            endpoints(opts)
        opts.product = FIX / "qm-water.xyz"
        with self.assertRaisesRegex(ValueError, "ordered"):
            endpoints(opts)

    @unittest.skipUnless(find_spec("ase"), "needs ASE")
    def test_ase_units(self):
        from ase import Atoms

        class Fake:
            def point(self, symbols, xyz):
                return 1.0, -np.ones_like(xyz)

        atom = Atoms("He", calculator=calculator(Fake()))
        self.assertAlmostEqual(atom.get_potential_energy(), 27.21139, places=4)
        self.assertAlmostEqual(atom.get_forces()[0, 1], -51.42207, places=4)

    @unittest.skipUnless(find_spec("ase") and find_spec("pyscf"), "needs PySCF and ASE")
    def test_inversion(self):
        with TemporaryDirectory() as d:
            peak = Path(d) / "peak.xyz"
            with self.assertRaisesRegex(RuntimeError, "converge"):
                calculate(options("--steps", "1", "--peak", str(peak)))
            self.assertFalse(peak.exists())
            r = calculate(options("--peak", str(peak)))
            self.assertTrue(peak.exists())
            self.assertEqual(r["peak_index"], 2)
            self.assertLess(np.ptp(np.array(r["xyz_angstrom"])[2, :, 2]), 0.002)
            self.assertAlmostEqual(r["forward_barrier_ev"], 0.48312, delta=0.0001)
            self.assertAlmostEqual(r["forward_barrier_ev"], r["reverse_barrier_ev"], places=6)


if __name__ == "__main__":
    unittest.main()
