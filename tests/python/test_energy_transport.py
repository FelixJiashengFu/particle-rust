"""Closed-form and malformed native charge-transport series."""

import csv
import json
import math
import os
import subprocess
import unittest
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths
from energy_lab.transport import analyze


def _rows(collective: Sequence[float], independent: Sequence[float]):
    """A 2D cell with 2d × area × kBT = 4."""
    rows = []
    for lag, (c, s) in enumerate(zip(collective, independent, strict=True), start=1):
        rows.append(
            {
                "lag_frames": str(lag),
                "lag_time": str(lag),
                "origins": str(len(collective) + 1 - lag),
                "dimensions": "2",
                "cell_measure": "2",
                "kbt": "0.5",
                "charged_particles": "2",
                "collective_msd": str(c),
                "self_msd": str(s),
                "distinct_msd": str(c - s),
                "collective_over_self": str(c / s) if s else "",
                "sigma_collective_lag": str(c / (4 * lag)),
                "sigma_self_lag": str(s / (4 * lag)),
            }
        )
    return rows


class TransportTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("HIVE_BIN"), "set HIVE_BIN to the built particle-hive-rs")
    def test_native_csv_unwrapped_opposite_motion(self):
        # Opposite unit displacements give quadratic C = 4t² and S = 2t², even across a periodic face.
        with TemporaryDirectory() as d:
            xyz = Path(d) / "opposite.xyz"
            with xyz.open("w", encoding="utf-8") as stream:
                for t in range(8):
                    print(2, file=stream)
                    print(
                        'Lattice="10 0 0 0 10 0 0 0 1" pbc="T T F" '
                        f"Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3 Step={t} Time={t}",
                        file=stream,
                    )
                    print(f"1 A {(9 + t) % 10} 0 0 {9 + t} 0 0", file=stream)
                    print(f"2 B {(1 - t) % 10} 1 0 {1 - t} 1 0", file=stream)
            output = subprocess.check_output(
                [
                    os.environ["HIVE_BIN"],
                    "trajectory",
                    "charge-transport",
                    str(xyz),
                    "--charge",
                    "A=1",
                    "--charge",
                    "B=-1",
                    "--kbt",
                    "0.5",
                    "--max-lag",
                    "5",
                ],
                text=True,
                timeout=30,
            )
        report = analyze(list(csv.DictReader(output.splitlines())), start=1, stop=5)
        collective, independent = report["fits"]
        self.assertAlmostEqual(collective["slope"], 24)
        self.assertAlmostEqual(collective["sigma"], 24 / 200)
        self.assertAlmostEqual(independent["slope"], 12)
        self.assertAlmostEqual(report["haven_ratio"], 0.5)

    def test_affine_msd_slope_differs_from_lag_quotients(self):
        path = _paths.TOOLS_DIR / "examples" / "energy" / "transport.csv"
        with path.open(encoding="utf-8", newline="") as f:
            report = analyze(list(csv.DictReader(f)), start=1, stop=4)
        json.dumps(report, allow_nan=False)
        collective, independent = report["fits"]
        self.assertEqual(collective["component"], "collective")
        self.assertEqual(collective["n_lags"], 7)
        self.assertEqual(collective["min_origins"], 23)
        self.assertAlmostEqual(collective["slope"], 12)
        self.assertAlmostEqual(collective["intercept"], 3)
        self.assertAlmostEqual(collective["r_squared"], 1)
        self.assertAlmostEqual(collective["sigma"], 0.4)
        self.assertAlmostEqual(collective["sigma_trim_start"], 0.4)
        self.assertAlmostEqual(collective["sigma_trim_end"], 0.4)
        self.assertAlmostEqual(collective["sensitivity_pct"], 0)
        self.assertAlmostEqual(independent["sigma"], 0.8)
        self.assertAlmostEqual(report["haven_ratio"], 2)
        self.assertIsNone(collective["series"][0]["fitted_msd"])
        self.assertEqual(collective["series"][1]["fitted_msd"], 15)
        self.assertIsNone(collective["series"][-1]["fitted_msd"])
        self.assertGreater(collective["series"][-1]["sigma_lag"], collective["sigma"])

    def test_sheet_and_cancelled_charge(self):
        rows = _rows([0] * 5, [2, 4, 6, 8, 10])
        report = analyze(rows, start=0, stop=5)
        collective, independent = report["fits"]
        self.assertEqual(collective["sigma"], 0)
        self.assertIsNone(collective["r_squared"])
        self.assertIsNone(collective["sensitivity_pct"])
        self.assertIsNone(report["haven_ratio"])
        self.assertAlmostEqual(independent["sigma"], 0.5)
        self.assertTrue(any("origins" in message for message in report["warnings"]))

    def test_static_and_negative_slope(self):
        rows = _rows([0] * 4, [0] * 4)
        report = analyze(rows, start=1, stop=4)
        self.assertIsNone(report["haven_ratio"])
        rows = _rows([5, 4, 3, 2, 1], [3, 4, 5, 6, 7])
        collective = analyze(rows, start=1, stop=5)["fits"][0]
        self.assertEqual(collective["slope"], -1)
        self.assertIsNone(collective["sigma"])

    def test_sensitive_window(self):
        rows = _rows([1, 2, 3, 4, 5, 6, 7, 16], [1, 2, 3, 4, 5, 6, 7, 8])
        report = analyze(rows, start=1, stop=8)
        fit = report["fits"][0]
        self.assertAlmostEqual(fit["sigma_trim_end"], 0.25)
        self.assertGreater(fit["sensitivity_pct"], 20)
        self.assertTrue(any("20%" in message for message in report["warnings"]))
        shorter = analyze(rows, start=1, stop=7)
        self.assertAlmostEqual(shorter["fits"][0]["sigma"], 0.25)

    def test_reject_invalid_window(self):
        rows = _rows([1] * 5, [1] * 5)
        for start, stop in [(-1, 4), (1, 1), (1, 3), (math.nan, 4), (0, math.inf), (True, 5)]:
            with self.subTest(start=start, stop=stop), self.assertRaises(ValueError):
                analyze(rows, start=start, stop=stop)
        with self.assertRaises(ValueError):
            analyze([], start=1, stop=5)

    def test_validate_full_native_grid_even_outside_window(self):
        for key, invalid in [
            ("origins", "4"),
            ("dimensions", "1"),
            ("cell_measure", "0"),
            ("kbt", "-1"),
            ("charged_particles", "3"),
            ("lag_frames", "5.0"),
            ("lag_time", "nan"),
            ("collective_msd", "-1"),
            ("self_msd", "inf"),
            ("distinct_msd", "1"),
            ("collective_over_self", ""),
            ("sigma_collective_lag", "3"),
            ("sigma_self_lag", "4"),
            ("extra", "0"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = _rows([1] * 5, [1] * 5)
                rows[-1][key] = invalid
                analyze(rows, start=1, stop=4)
        with self.assertRaisesRegex(ValueError, "exceeds charged_particles"):
            analyze(_rows([3] * 4, [1] * 4), start=1, stop=4)
        with self.assertRaisesRegex(ValueError, "lag_time grid"):
            rows = _rows([0] * 5, [0] * 5)
            rows[-1]["lag_time"] = "4.5"
            analyze(rows, start=1, stop=5)
