import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import _paths  # noqa: F401
from quantum_morse import fit, h2_scan, morse, report


@unittest.skipUnless(find_spec("scipy"), "install SciPy for Morse fitting")
class MorseTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(r_angstrom=x, interaction_ev=morse(x, 3.2, 1.4, 1.15)) for x in np.linspace(0.7, 3.4, 19)
        ]

    def test_recover_scaled_hive_params_from_csv(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.csv"
            path.write_text(
                "r_angstrom,interaction_ev\n"
                + "".join(f"{r['r_angstrom']},{r['interaction_ev']}\n" for r in reversed(self.rows))
            )
            result = report(
                SimpleNamespace(csv=path, pair="A-B", angstrom_per_unit=2, ev_per_energy_unit=0.5)
            )
        pair = result["hive_fragment"]["interactions"]["morse"]["A-B"]
        np.testing.assert_allclose([pair["De"], pair["a"], pair["re"]], [6.4, 2.8, 0.575])
        self.assertLess(result["fit"]["holdout_rmse_ev"], 1e-8)

    def test_held_out_point_cannot_change_the_fit(self):
        before, _, _ = fit(self.rows, 1, 1)
        self.rows[1]["interaction_ev"] += 1
        after, summary, _ = fit(self.rows, 1, 1)
        self.assertEqual(before, after)
        self.assertAlmostEqual(summary["holdout_rmse_ev"], 1 / np.sqrt(6))

    def test_reject_bad_curve_or_scale(self):
        for data in [
            self.rows[:7],
            self.rows[6:],
            self.rows + self.rows[:1],
            self.rows + [dict(r_angstrom=5.0, interaction_ev=np.nan)],
        ]:
            with self.assertRaises(ValueError):
                fit(data, 1, 1)
        with self.assertRaises(ValueError):
            fit(self.rows, 0, 1)

    @unittest.skipUnless(find_spec("pyscf"), "install PySCF to run singlet FCI")
    def test_singlet_h2_reference_and_dissociation(self):
        meta, (near, far) = h2_scan("sto-3g", [0.74, 4.0])
        self.assertAlmostEqual(near["fci_eh"], -1.1372838345, places=8)
        self.assertLess(near["fci_eh"], near["rhf_eh"])
        self.assertLess(abs(far["fci_eh"] - meta["separated_eh"]), 1e-5)
        self.assertGreater(far["rhf_eh"] - meta["separated_eh"], 0.2)


if __name__ == "__main__":
    unittest.main()
