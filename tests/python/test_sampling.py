"""Tests for correlation-aware diagnostics on native HIVE time grids."""

import json
import math
import os
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from sampling import diagnose

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(find_spec("pymbar"), "install PyMBAR to test sampling diagnostics")
class SamplingTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name)
        self.rng = np.random.default_rng(717)

    def write(self, values, name="seed1.csv", stride=5, dt=0.043333333):
        path = self.folder / name
        with path.open("w", encoding="utf-8") as f:
            print("# provenance\nstep,time,potential_energy,pressure", file=f)
            for i, value in enumerate(values):
                print(f"{stride * i},{i * dt:.8f},{value},{i}", file=f)
        return path

    def test_autocorrelation_inflates_uncertainty(self):
        x = np.repeat(self.rng.normal(size=500), 4)
        result = diagnose([self.write(x)], detect=False)
        (run,) = result["runs"]
        self.assertIsNone(result["replicas"])
        self.assertEqual((run["retained"], run["t0_step"]), (2000, 0))
        self.assertAlmostEqual(run["mean"], x.mean())
        # A process formed by holding iid draws over 4 observations has g ≈ 4.
        self.assertAlmostEqual(run["g"], 4, delta=1.2)
        self.assertAlmostEqual(run["n_eff"], len(x) / run["g"])
        self.assertAlmostEqual(run["sem"], x.std(ddof=1) / math.sqrt(run["n_eff"]))
        self.assertGreater(run["sem"], run["naive_sem"])

    def test_heuristic_finds_initial_transient(self):
        x = np.r_[np.full(100, 100.0), self.rng.normal(size=500)]
        (run,) = diagnose([self.write(x)])["runs"]
        self.assertGreaterEqual(run["t0_index"], 100)
        self.assertGreater(run["retained"], 400)
        self.assertEqual(run["t0_step"], run["t0_index"] * 5)
        self.assertAlmostEqual(run["mean"], x[run["t0_index"] :].mean())
        self.assertLessEqual(run["n_eff"], run["retained"])

    def test_short_or_flat_series_dont_report_precise_estimates(self):
        for x, warning in [(np.arange(100), "short_tail"), (np.full(64, 0.1), "constant")]:
            (run,) = diagnose([self.write(x)])["runs"]
            self.assertIn(warning, run["warnings"])
            self.assertTrue(all(run[k] is None for k in ("sem", "g", "n_eff")))
            json.dumps(run, allow_nan=False)

    def test_large_initial_energy_and_flat_suffix(self):
        x = np.r_[1e6, self.rng.normal(size=100)]
        (run,) = diagnose([self.write(x)], detect=False)["runs"]
        self.assertIn("extreme_excursion", run["warnings"])
        (run,) = diagnose([self.write(np.r_[1.0, np.zeros(100)])])["runs"]
        self.assertIn("flat_second_half", run["warnings"])
        self.assertIsNone(run["sem"])

    def test_window_and_grid_validation(self):
        file = self.write(np.arange(16))
        with file.open("a") as f:
            print("76,0.65866666,0,0", file=f)
        with self.assertRaisesRegex(ValueError, "uneven"):
            diagnose([file])
        (run,) = diagnose([file], "pressure", start_step=25, stop_step=75, detect=False)["runs"]
        self.assertEqual((run["n"], run["t0_step"], run["mean"]), (11, 25, 10))
        self.assertIn("low_effective_count", run["warnings"])
        with self.assertRaisesRegex(ValueError, "at least"):
            diagnose([file], start_step=70)
        with self.assertRaisesRegex(ValueError, "grids"):
            diagnose([file, self.write(np.arange(16), "other.csv", dt=0.01)], stop_step=75)
        with self.assertRaisesRegex(ValueError, "increasing"):
            diagnose([self.write(np.arange(16), stride=0)])
        file = self.write(np.arange(16))
        file.write_text(file.read_text().replace("0.04333333", "0.01111111"))
        with self.assertRaisesRegex(ValueError, "uneven"):
            diagnose([file])

    def test_bad_data(self):
        file = self.write(np.r_[self.rng.normal(size=32), np.nan])
        with self.assertRaisesRegex(ValueError, "finite"):
            diagnose([file])
        with self.assertRaisesRegex(ValueError, "unique"):
            diagnose([file], "unknown")
        with self.assertRaisesRegex(ValueError, "observable"):
            diagnose([file], "time")
        file.write_text(file.read_text().replace("pressure", "potential_energy"))
        with self.assertRaisesRegex(ValueError, "unique"):
            diagnose([file])

    def test_replica_location_and_scale_disagreement(self):
        x = self.rng.normal(size=(2, 1001))
        a = self.write(x[0])
        for y, key in [(x[1] + 5, "rhat_bulk"), (x[1] * 10, "rhat_folded")]:
            b = self.write(y, "b.csv")
            check = diagnose([a, b], detect=False)["replicas"]
            self.assertGreater(check[key], 1.1)
            self.assertEqual(check["rhat"], max(check["rhat_bulk"], check["rhat_folded"]))
            self.assertIn("check_replica_agreement", check["warnings"])
        b = self.write(x[1], "b.csv")
        self.assertAlmostEqual(diagnose([a, b], detect=False)["replicas"]["rhat"], 1, delta=0.01)

    def test_common_suffix_and_degenerate_split(self):
        initial = self.write(np.r_[np.full(100, 1e4), self.rng.normal(size=500)])
        second = self.write(self.rng.normal(size=600), "second.csv")
        result = diagnose([initial, second])
        common = result["replicas"]
        self.assertEqual(common["common_start_step"], max(r["t0_step"] for r in result["runs"]))
        self.assertEqual(common["common_n"], min(r["retained"] for r in result["runs"]))
        a = self.write([1] * 6 + [2] * 6)
        b = self.write([2] * 6 + [3] * 6, "b.csv")
        check = diagnose([a, b], detect=False)["replicas"]
        self.assertIsNone(check["rhat"])
        self.assertIn("zero_within_variance", check["warnings"])

    def test_tied_ranks_and_duplicate_data(self):
        a = self.write([1, 1, 2, 2] * 2)
        b = self.write([2, 2, 3, 3] * 2, "b.csv")
        check = diagnose([a, b], detect=False)["replicas"]
        # Symmetric ranks give equal-magnitude outer scores and zero center.
        self.assertAlmostEqual(check["rhat_bulk"], math.sqrt(7 / 4))
        with self.assertRaisesRegex(ValueError, "repeated"):
            diagnose([a, a])
        b.write_bytes(a.read_bytes())
        check = diagnose([a, b], detect=False)["replicas"]
        self.assertIsNone(check["rhat"])
        self.assertIn("identical_series", check["warnings"])

    @unittest.skipUnless(os.getenv("HIVE_BIN"), "set HIVE_BIN for native CSV integration")
    def test_cli_round_trip(self):
        csv = self.folder / "thermo.csv"
        subprocess.run(
            [
                os.environ["HIVE_BIN"],
                "run",
                str(ROOT / "presets/17_dynamic_ion_traps.yml"),
                "--steps",
                "64",
                "--thermo-every",
                "4",
                "--seed",
                "17",
                "--backend",
                "cpu",
                "--out-csv",
                csv,
            ],
            check=True,
            capture_output=True,
        )
        data = subprocess.check_output(
            [sys.executable, str(ROOT / "tools/sampling.py"), csv, "--column", "temperature", "--no-detect"]
        )
        (run,) = json.loads(data)["runs"]
        self.assertEqual((run["n"], run["first_step"], run["last_step"]), (17, 0, 64))
        self.assertGreater(run["sem"], 0)


if __name__ == "__main__":
    unittest.main()
