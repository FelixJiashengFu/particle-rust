import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
import molecular_qm
from qm_relax import calculate, command

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"
HAVE_OPT = find_spec("pyscf") and find_spec("geometric")


class RelaxationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.args = command().parse_args(
            [str(FIXTURES / "qm-water.xyz"), "--basis", "sto-3g", "--out", str(self.root / "relaxed.xyz")]
        )

    def test_output_guard_and_positive_step_limit(self):
        self.args.max_steps = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            calculate(self.args)
        self.args.max_steps = 2
        self.args.out.write_text("existing")
        with self.assertRaisesRegex(ValueError, "fresh"):
            calculate(self.args)
        self.assertEqual(self.args.out.read_text(), "existing")

    @unittest.skipUnless(HAVE_OPT, "requires PySCF and geomeTRIC")
    def test_diatomic_equilibrium_and_mode_round_trip(self):
        self.args.input = self.root / "h2.xyz"
        self.args.input.write_text("2\nstretched H2\nH 0 0 0\nH 0 0 1.05\n")
        report = calculate(self.args)
        self.assertLess(report["energy_change_eh"], 0)
        a, b = np.array(report["xyz_angstrom"])
        self.assertAlmostEqual(np.linalg.norm(b - a), 0.71223, delta=0.0002)
        opts = molecular_qm.parser().parse_args([str(self.args.out), "--modes", "--basis", "sto-3g"])
        (mode,) = molecular_qm.calculate(opts)["modes"]
        self.assertAlmostEqual(mode["wavenumber_cm_inverse"], 5481, delta=6)

    @unittest.skipUnless(HAVE_OPT, "requires PySCF and geomeTRIC")
    def test_water_energy_force_and_history(self):
        result = calculate(self.args)
        self.assertEqual(result["ids"], [0, 1, 2])
        self.assertLess(result["max_force_eh_per_bohr"], 3e-4)
        self.assertAlmostEqual(result["total_energy_eh"], -74.96590119, places=6)
        self.assertGreater(len(result["gradient_evaluations"]), 1)
        self.assertAlmostEqual(
            result["gradient_evaluations"][0]["energy_eh"], result["initial_energy_eh"], places=8
        )

    @unittest.skipUnless(HAVE_OPT, "requires PySCF and geomeTRIC")
    def test_nonconvergence_leaves_no_structure(self):
        self.args.max_steps = 1
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            calculate(self.args)
        self.assertFalse(self.args.out.exists())


if __name__ == "__main__":
    unittest.main()
