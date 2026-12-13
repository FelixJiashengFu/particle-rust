import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from qm_ir import calculate, command, masses_for

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"


class InfraredTests(unittest.TestCase):
    def test_substitute_by_id_only(self):
        masses = masses_for([91, 22], [16, 1], ["22=2.0141"])
        np.testing.assert_allclose(masses, [16, 2.0141])
        for entries in (["1=2"], ["22=2", "22=3"], ["91=nan"], ["22=0"]):
            with self.assertRaises(ValueError):
                masses_for([91, 22], [16, 1], entries)

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_water_vs_analytic_dipole_derivatives(self):
        args = command().parse_args([str(FIXTURES / "qm-water-rhf-min.xyz"), "--basis", "sto-3g"])
        # Independent PySCF properties RHF analytic dipole derivatives.
        analytic = [7.23640, 44.27899, 29.96661]
        for dq in [0.002, 0.001]:
            args.dq = dq
            lines = calculate(args)["lines"]
            np.testing.assert_allclose([line["intensity_km_mol"] for line in lines], analytic, atol=0.01)

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_homonuclear_silence_and_mass_law(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "h2.xyz"
            path.write_text("2\nH2\nH 0 0 0\nH 0 0 0.712229854\n")
            args = command().parse_args([str(path), "--basis", "sto-3g"])
            light = calculate(args)
            args.mass = [f"{i}={2 * m}" for i, m in enumerate(light["masses_u"])]
            heavy = calculate(args)
            self.assertAlmostEqual(light["total_energy_eh"], heavy["total_energy_eh"])
            self.assertLess(heavy["lines"][0]["intensity_km_mol"], 1e-10)
            self.assertAlmostEqual(
                heavy["lines"][0]["wavenumber_cm_inverse"] * np.sqrt(2),
                light["lines"][0]["wavenumber_cm_inverse"],
                places=6,
            )

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_stationarity_guard(self):
        args = command().parse_args([str(FIXTURES / "qm-water.xyz"), "--basis", "sto-3g"])
        with self.assertRaisesRegex(ValueError, "optimize"):
            calculate(args)


if __name__ == "__main__":
    unittest.main()
