import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from molecular_qm import geometry
from qm_embedding import calculate, command, environment

ROOT = Path(__file__).resolve().parents[2]
WATER = ROOT / "tests/fixtures/qm-water.xyz"


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.file = Path(temp.name) / "charges.csv"
        self.args = command().parse_args([str(WATER), "--basis", "sto-3g", "--charges", str(self.file)])

    def set_field(self, q=0.2, z=3.0):
        self.file.write_text(
            f"id,charge_e,x_angstrom,y_angstrom,z_angstrom\n10,{q},0,0,{z}\n11,{-q},0,0,-3\n"
        )

    def test_invalid_sites(self):
        ids, _, xyz = geometry(self.args)
        for text in ["0,0.3,0,0,3", "9,nan,0,0,3", "9,1,0,0,0", "9,1,0,0,3\n9,1,0,0,-3"]:
            self.file.write_text("id,charge_e,x_angstrom,y_angstrom,z_angstrom\n" + text)
            with self.assertRaises(ValueError):
                environment(self.args, ids, xyz)

    def test_hive_ids_and_images(self):
        path = ROOT / "docs/phase-gallery/frames/ionic-film.xyz.gz"
        args = command().parse_args(
            [
                str(path),
                "--ids",
                "0",
                "227",
                "--element",
                "Cl=Cl",
                "--element",
                "Na=Na",
                "--step",
                "50000",
                "--angstrom-per-unit",
                "1",
                "--charges",
                str(self.file),
            ]
        )
        ids, _, xyz = geometry(args)
        self.file.write_text("id,charge_e\n253,1\n107,-1\n")
        ext, pos, *_ = environment(args, ids, xyz)
        self.assertEqual(ext, [253, 107])
        np.testing.assert_allclose(pos[0], [-1.230175, 1.751438, 0], atol=1e-6)
        self.file.write_text("id,charge_e\n227,1\n")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            environment(args, ids, xyz)

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_zero_field(self):
        self.set_field(q=0)
        result = calculate(self.args)
        self.assertAlmostEqual(result["delta_energy_eh"], 0, places=9)
        np.testing.assert_allclose(result["induced_dipole_debye"], 0, atol=1e-8)

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_energy_gradient_and_force_balance(self):
        self.set_field()
        result = calculate(self.args)
        np.testing.assert_allclose(result["net_force_eh_per_bohr"], 0, atol=1e-7)
        self.assertAlmostEqual(sum(a["delta_mulliken_e"] for a in result["qm_sites"]), 0)
        h = 0.0001
        energies = []
        for z in (3 - h, 3 + h):
            self.set_field(z=z)
            energies.append(calculate(self.args)["total_energy_eh"])
        f = 0.5291772109 * (energies[0] - energies[1]) / (2 * h)
        self.assertAlmostEqual(f, result["external_sites"][0]["force_eh_per_bohr"][2], places=7)


if __name__ == "__main__":
    unittest.main()
