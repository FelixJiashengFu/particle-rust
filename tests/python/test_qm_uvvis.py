import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from qm_uvvis import calculate, command, spectrum

WATER = Path(__file__).resolve().parents[2] / "tests/fixtures/qm-water.xyz"


class SpectrumTests(unittest.TestCase):
    def test_area_and_width(self):
        rows = [dict(energy_ev=3.0, oscillator_strength=0.4), dict(energy_ev=4.0, oscillator_strength=0.2)]
        for width in (0.05, 0.2):
            x, y = spectrum(rows, width)
            self.assertAlmostEqual(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2), 0.6, places=9)
            self.assertAlmostEqual(x[np.argmax(y)], 3, delta=0.005)
            self.assertAlmostEqual(np.interp(3 + width / 2, x, y) / max(y), 0.5, delta=0.002)

    def test_invalid_width_or_spin(self):
        for width in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                spectrum([], width)
        with self.assertRaisesRegex(ValueError, "singlet"):
            calculate(command().parse_args([str(WATER), "--multiplicity", "3"]))

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_tdhf_transition_identity_and_dark_state(self):
        args = command().parse_args([str(WATER), "--basis", "sto-3g", "--states", "3"])
        rows = calculate(args)["transitions"]
        self.assertAlmostEqual(rows[0]["energy_ev"] / 27.211386, 0.48325639, places=6)
        self.assertLess(rows[1]["oscillator_strength"], 1e-9)
        for row in rows:
            mu = np.array(row["transition_dipole_au"])
            f = 2 / 3 * row["energy_ev"] / 27.211386 * (mu @ mu)
            self.assertAlmostEqual(f, row["oscillator_strength"], places=7)
            self.assertAlmostEqual(row["energy_ev"] * row["wavelength_nm"], 1239.841984, places=5)
        args.states = 11
        with self.assertRaisesRegex(ValueError, "roots"):
            calculate(args)

    @unittest.skipUnless(find_spec("pyscf"), "requires PySCF")
    def test_tddft_and_tda_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "absorption.csv"
            args = command().parse_args(
                [
                    str(WATER),
                    "--method",
                    "pbe",
                    "--basis",
                    "sto-3g",
                    "--states",
                    "3",
                    "--spectrum-csv",
                    str(path),
                ]
            )
            report = calculate(args)
            self.assertEqual(report["response"], "TDDFT")
            self.assertEqual(len(path.read_text().splitlines()), 1 + report["profile_points"])
            with self.assertRaisesRegex(ValueError, "new spectrum"):
                calculate(args)
            args.tda = True
            args.spectrum_csv = None
            self.assertGreater(
                calculate(args)["transitions"][0]["energy_ev"], report["transitions"][0]["energy_ev"]
            )


if __name__ == "__main__":
    unittest.main()
