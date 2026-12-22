"""Independent checks of unbinned harmonic reweighting, uncertainty and WHAM comparison."""

import hashlib
import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr, ndtri

import _paths
from umbrella_reference import HEADER, analyze, main


@unittest.skipUnless(find_spec("pymbar"), "install PyMBAR to test umbrella reweighting")
class UmbrellaReferenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.path = folder / "windows.csv"
        self.native = folder / "profile.json"
        self.thin = folder / "thinned.csv"
        self.output = folder / "check.json"

    def write(self, windows):
        with self.path.open("w", encoding="ascii") as stream:
            print(HEADER, file=stream)
            for i, (center, kappa, samples) in enumerate(windows):
                for step, x in enumerate(samples):
                    print(f"w{i},{step * 7},{x},{center},{kappa}", file=stream)

    def test_harmonic_oscillator_with_unequal_counts_and_springs(self):
        # Physical U(x) = x²/2. Each restrained equilibrium is a known Gaussian.
        windows = []
        for center, kappa, count in [(-2, 3, 4096), (0, 1, 6144), (2, 2, 8192)]:
            q = (np.arange(count) + 0.5) / count
            x = kappa * center / (1 + kappa) + ndtri(q) / np.sqrt(1 + kappa)
            windows.append((center, kappa, x))
        self.write(windows)
        report = analyze(self.path, -5, 5, 20)
        expected = np.diff(ndtr(np.linspace(-5, 5, 21)))
        p = np.array([b["probability"] for b in report["bins"]])
        self.assertLess(np.sum(abs(p - expected)), 0.008)
        self.assertAlmostEqual(p.sum(), 1)
        self.assertAlmostEqual(min(b["free_energy_kbt"] for b in report["bins"] if b["count"]), 0)
        self.assertTrue(all(b["se_kbt"] is None for b in report["bins"]))
        self.assertIsNone(report["bins"][0]["free_energy_kbt"])
        self.assertGreater(report["overlap"]["spectral_gap"], 0)
        self.assertEqual(report["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        json.dumps(report, allow_nan=False)

    def test_bin_errors_against_full_pymbar_covariance(self):
        from pymbar import MBAR

        xs = np.array([-2.0, -1, -0.8, 0.1, -0.9, 0, 0.8, 1, 2])
        self.write([(-0.5, 2, xs[:4]), (0.5, 1, xs[4:])])
        report = analyze(self.path, -2, 2, 4, assume_independent=True)
        bins = report["bins"]
        self.assertEqual([b["count"] for b in bins], [1, 3, 3, 2])
        model = MBAR(np.array([(xs + 0.5) ** 2, 0.5 * (xs - 0.5) ** 2]), [4, 5])
        # An unsampled state confined to each bin. This dense construction
        # serves only as a small-system oracle for the low-rank algorithm.
        index = np.searchsorted([-1, 0, 1], xs, side="right")
        energies = np.where(index == np.arange(4)[:, None], 0, np.inf)
        reference = model.compute_perturbed_free_energies(energies)
        peak = np.argmin(reference["Delta_f"][0])
        np.testing.assert_allclose(
            [b["free_energy_kbt"] for b in bins], reference["Delta_f"][peak], atol=1e-7
        )
        np.testing.assert_allclose([b["se_kbt"] for b in bins], reference["dDelta_f"][peak], atol=1e-7)
        self.assertAlmostEqual(bins[0]["kish_ess"], 1)

    def test_thinning_is_reproducible_preserves_steps_and_uses_same_data(self):
        rng = np.random.default_rng(713)
        windows = [(c, 1, np.repeat(rng.normal(c / 2, 0.7, 500), 5)) for c in (-0.5, 0.5)]
        self.write(windows)
        ref = analyze(self.path, -5, 5, 20, decorrelate=self.thin)
        again = analyze(self.thin, -5, 5, 20, assume_independent=True)
        self.assertEqual(ref["sha256"], again["sha256"])
        self.assertNotEqual(ref["source_sha256"], ref["sha256"])
        self.assertEqual(ref["bins"], again["bins"])
        self.assertTrue(all(w["stride"] > 1 and 2 <= w["count"] < 2500 for w in ref["windows"]))
        self.assertEqual(
            int(self.thin.read_text().splitlines()[2].split(",")[1]), ref["windows"][0]["stride"] * 7
        )
        with self.assertRaises(FileExistsError):
            analyze(self.path, -5, 5, 20, decorrelate=self.thin)
        with self.assertRaisesRegex(ValueError, "separate"):
            analyze(self.path, -5, 5, 20, decorrelate=self.thin, native=self.native)

    def test_comparison_rejects_data_and_grid_mismatch(self):
        self.write([(-1, 1, [-1, 0]), (1, 1, [0, 1])])
        fixture = analyze(self.path, -2, 2, 8)
        fixture["schema"] = "particle-umbrella/1"
        self.native.write_text(json.dumps(fixture))
        comparison = analyze(self.path, -2, 2, 8, native=self.native, max_rmse=1e-10)["comparison"]
        self.assertTrue(comparison["passed"])
        self.assertEqual(comparison["occupied_bins"], 3)
        with self.assertRaisesRegex(ValueError, "grid"):
            analyze(self.path, -2, 2, 4, native=self.native)
        self.write([(-1, 1, [-1.1, 0]), (1, 1, [0, 1])])
        with self.assertRaisesRegex(ValueError, "digest"):
            analyze(self.path, -2, 2, 8, native=self.native)

    def test_cli_writes_failed_threshold_report_and_returns_one(self):
        self.write([(-1, 1, [-1, 0]), (1, 1, [0, 1])])
        fixture = analyze(self.path, -2, 2, 8)
        fixture["schema"] = "particle-umbrella/1"
        fixture["bins"][2]["free_energy_kbt"] += 1
        self.native.write_text(json.dumps(fixture))
        argv = [
            str(_paths.TOOLS_DIR / "umbrella_reference.py"),
            str(self.path),
            "--min",
            "-2",
            "--max",
            "2",
            "--bins",
            "8",
            "--native",
            str(self.native),
            "--max-rmse",
            "0.01",
            "--output",
            str(self.output),
        ]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as exc:
            main()
        self.assertEqual(exc.exception.code, 1)
        comparison = json.loads(self.output.read_text())["comparison"]
        self.assertFalse(comparison["passed"])
        self.assertAlmostEqual(comparison["rmse_kbt"], 1 / np.sqrt(3))

    def test_weak_tail_does_not_change_threshold_population(self):
        self.write([(-1, 1, [-1, 0] * 30), (1, 1, [0, 1] * 30 + [6])])
        fixture = analyze(self.path, -2, 7, 9)
        self.assertTrue(any("zero of free energy" in msg for msg in fixture["warnings"]))
        fixture["schema"] = "particle-umbrella/1"
        for row in fixture["bins"]:
            if row["count"] >= 20:
                row["free_energy_kbt"] += 0.5
        self.native.write_text(json.dumps(fixture))
        check = analyze(self.path, -2, 7, 9, native=self.native, max_rmse=0.1)["comparison"]
        self.assertFalse(check["passed"])
        self.assertEqual(check["occupied_bins"], 4)
        self.assertEqual(check["supported"]["bins"], 3)
        self.assertLess(check["supported"]["shifted_rmse_kbt"], 1e-10)
        self.assertLess(check["supported"]["mbar_mass"], 0.01)

    def test_invalid_inputs(self):
        valid = "a,0,-1,-1,1\na,1,0,-1,1\nb,0,0,1,1\nb,1,1,1,1\n"
        bad = [
            valid.replace("a,0", ".a,0"),
            valid.replace("a,1", "a,0"),
            valid.replace("a,0", "a,-1"),
            valid.replace("a,0", f"a,{2**64}"),
            valid.replace("a,1,0", "a,1,nan"),
            valid.replace("a,1,0", "a,1,5"),
            valid.replace("a,1,0,-1,1", "a,1,0,-1,2"),
            valid.replace("a,1,0,-1,1", "a,1,0,-1,0"),
            valid.replace("b,0", "a,3,0,-1,1\nb,0"),
            valid + "a,2,0,-1,1\n",
            valid.replace(",1,1\n", ",-2,1\n"),
            valid.replace("a,1,0", "a,1,-1"),
        ]
        for text in bad:
            self.path.write_text(HEADER + "\n" + text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                analyze(self.path, -2, 2, 8)
        self.write([(-1, 1, [0, 0]), (1, 1, [0, 0])])
        with self.assertRaisesRegex(ValueError, "occupied"):
            analyze(self.path, -2, 2, 8)
        with self.assertRaisesRegex(ValueError, "nonconstant"):
            analyze(self.path, -2, 2, 8, decorrelate=self.thin)
        with self.assertRaisesRegex(ValueError, "threshold"):
            analyze(self.path, -2, 2, 8, max_tv=0.1)
