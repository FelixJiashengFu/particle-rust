import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from hive_xyz import frames
from periodic_xtb import analyze, atom_numbers, evaluate, parser

FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/qm-si8.xyz"


class PeriodicTests(unittest.TestCase):
    def setUp(self):
        self.args = parser().parse_args(
            [str(FIXTURE), "--steps", "0", "1", "--atomic-number", "Si=14", "--angstrom-per-unit", "1"]
        )

    def test_missing_step_or_force_column(self):
        self.args.steps = [2]
        with self.assertRaisesRegex(ValueError, "missing"):
            analyze(self.args)
        self.args.ev_per_energy_unit = 1
        with self.assertRaisesRegex(ValueError, "force"):
            analyze(self.args)

    def test_ambiguous_species_and_spin(self):
        for mapping in [["A=0"], ["B=2"], ["A=14", "A=16"], ["A=1"]]:
            with self.assertRaises(ValueError):
                atom_numbers(np.array(["A"]), mapping)

    @unittest.skipUnless(find_spec("tblite"), "install tblite for periodic calculations")
    def test_displaced_diamond_cell(self):
        ref, moved = analyze(self.args)
        self.assertEqual(len(ref["pairs"]), 16)
        self.assertAlmostEqual(sum(atom["charge_e"] for atom in moved["atoms"]), 0, places=6)
        self.assertAlmostEqual(moved["delta_ev_from_first"], 0.011633, delta=2e-4)
        forces = np.array([a["force_ev_per_angstrom"] for a in moved["atoms"]])
        np.testing.assert_allclose(forces.sum(axis=0), 0, atol=1e-5)
        self.assertLess(forces[0, 0], 0)

    @unittest.skipUnless(find_spec("tblite"), "install tblite for periodic calculations")
    def test_gfn1_force_matches_its_own_energy_curve(self):
        self.args.method = "GFN1-xTB"
        ref, moved = analyze(self.args)
        self.assertLess(moved["energy_ev"], ref["energy_ev"])
        f = next(frames(FIXTURE, ("pos",), 1))
        energies = []
        for x in (0.0395, 0.0405):
            f.vectors["pos"][0, 0] = x
            energies.append(evaluate(f, self.args)["energy_ev"])
        force = moved["atoms"][0]["force_ev_per_angstrom"][0]
        self.assertAlmostEqual(force, (energies[0] - energies[1]) / 0.001, delta=0.002)

    @unittest.skipUnless(find_spec("tblite"), "install tblite for periodic calculations")
    def test_force_derivative_and_unit_scaling(self):
        f = next(frames(FIXTURE, ("pos",), 1))
        h = 0.0005
        energies = []
        for x in [0.04 - h, 0.04 + h]:
            f.vectors["pos"][0, 0] = x
            energies.append(evaluate(f, self.args)["energy_ev"])
        f.vectors["pos"][0, 0] = 0.04
        f.vectors["pos"] /= 2
        f.box = f.box / 2
        self.args.angstrom_per_unit = 2
        self.args.ev_per_energy_unit = 4
        f.vectors["force"] = np.ones_like(f.vectors["pos"])
        row = evaluate(f, self.args)
        forces = np.array([a["force_ev_per_angstrom"] for a in row["atoms"]])
        self.assertAlmostEqual(forces[0, 0], (energies[0] - energies[1]) / (2 * h), delta=0.001)
        self.assertAlmostEqual(
            row["force_component_rmse_ev_per_angstrom"], np.sqrt(np.mean((forces - 2) ** 2))
        )


if __name__ == "__main__":
    unittest.main()
