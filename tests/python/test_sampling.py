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

import _paths
from sampling import diagnose, diagnose_bundle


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
                str(_paths.REPO_ROOT / "presets/17_dynamic_ion_traps.yml"),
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
            [
                sys.executable,
                str(_paths.TOOLS_DIR / "sampling.py"),
                csv,
                "--column",
                "temperature",
                "--no-detect",
            ]
        )
        (run,) = json.loads(data)["runs"]
        self.assertEqual((run["n"], run["first_step"], run["last_step"]), (17, 0, 64))
        self.assertGreater(run["sem"], 0)

    def _write_thermo(self, name, n=64, stride=4, dt=0.008):
        path = self.folder / name
        with path.open("w", encoding="utf-8") as f:
            print("step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure", file=f)
            pe = self.rng.normal(-2.0, 0.2, size=n)
            temp = self.rng.normal(0.8, 0.05, size=n)
            press = self.rng.normal(0.5, 0.1, size=n)
            ke = 1.5 * temp
            for i in range(n):
                print(
                    f"{stride * i},{i * dt:.8f},{ke[i]},{pe[i]},{ke[i] + pe[i]},{temp[i]},1.0,{press[i]}",
                    file=f,
                )
        return path

    def _write_order(self, name, dim=3, n=12, stride=16, dt=0.032, missing_idx=None):
        path = self.folder / name
        with path.open("w", encoding="utf-8") as f:
            if dim == 2:
                print(
                    "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
                    "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6",
                    file=f,
                )
            else:
                print(
                    "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
                    "qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6",
                    file=f,
                )
            vals = self.rng.uniform(0.3, 0.6, size=(n, 2))
            for i in range(n):
                if missing_idx is not None and i == missing_idx:
                    if dim == 2:
                        print(f"{stride * i},{i * dt:.8f},2,64,1.7,3,0,0.0,0.5,,", file=f)
                    else:
                        print(f"{stride * i},{i * dt:.8f},3,64,1.7,3,0,0.0,0.5,,,,", file=f)
                else:
                    qf = 0.9 + 0.1 * (i / max(1, n - 1))
                    if dim == 2:
                        print(
                            f"{stride * i},{i * dt:.8f},2,64,1.7,3,60,{qf:.4f},5.5,{vals[i, 0]},{vals[i, 1]}",
                            file=f,
                        )
                    else:
                        print(
                            f"{stride * i},{i * dt:.8f},3,64,1.7,3,60,{qf:.4f},11.0,0.1,0.05,{vals[i, 0]},{vals[i, 1]}",
                            file=f,
                        )
        return path

    def test_diagnose_bundle_3d_and_2d_observables(self):
        t1 = self._write_thermo("seed-1.csv")
        t2 = self._write_thermo("seed-2.csv")
        o1 = self._write_order("seed-1-order.csv", dim=3, n=16)
        o2 = self._write_order("seed-2-order.csv", dim=3, n=16)
        bundle = diagnose_bundle([t1, t2], [o1, o2])
        self.assertEqual(bundle["column"], "potential_energy")
        self.assertEqual(bundle["runs"], bundle["observables"]["potential_energy"]["runs"])
        self.assertEqual(bundle["ensemble_mean"], bundle["observables"]["potential_energy"]["ensemble_mean"])
        self.assertEqual(bundle["ensemble_sem"], bundle["observables"]["potential_energy"]["ensemble_sem"])
        self.assertEqual(
            bundle["within_chain_sem"], bundle["observables"]["potential_energy"]["within_chain_sem"]
        )
        for col in ("potential_energy", "temperature", "pressure", "kinetic_energy", "mean_q6", "global_q6"):
            self.assertIn(col, bundle["observables"])
            obs = bundle["observables"][col]
            self.assertIsNotNone(obs["replicas"]["rhat"])
            self.assertIsNotNone(obs["ensemble_mean"])
            self.assertIsNotNone(obs["ensemble_sem"])
            self.assertIsNotNone(obs["within_chain_sem"])
            means = [r["mean"] for r in obs["runs"]]
            sems = [r["sem"] for r in obs["runs"]]
            self.assertAlmostEqual(obs["ensemble_mean"], float(np.mean(means)))
            self.assertAlmostEqual(obs["ensemble_sem"], float(np.std(means, ddof=1) / math.sqrt(len(means))))
            self.assertAlmostEqual(obs["within_chain_sem"], math.hypot(*sems) / len(sems))
        q6 = bundle["observables"]["mean_q6"]
        self.assertEqual(q6["dimensions"], 3)
        self.assertGreaterEqual(q6["qualified_fraction_min"], 0.9)
        self.assertLessEqual(q6["qualified_fraction_max"], 1.0)
        json.dumps(bundle, allow_nan=False)

        # 2D short order trajectory with a missing frame should not crash
        o2d_1 = self._write_order("seed-1-2d-order.csv", dim=2, n=5, missing_idx=0)
        o2d_2 = self._write_order("seed-2-2d-order.csv", dim=2, n=5, missing_idx=0)
        bundle_2d = diagnose_bundle([t1, t2], [o2d_1, o2d_2])
        self.assertIn("mean_abs_psi6", bundle_2d["observables"])
        self.assertIn("global_psi6", bundle_2d["observables"])
        psi6 = bundle_2d["observables"]["mean_abs_psi6"]
        self.assertEqual(psi6["dimensions"], 2)
        self.assertIn("missing_values", psi6["runs"][0]["warnings"])
        self.assertIn("short_tail", psi6["runs"][0]["warnings"])
        self.assertEqual(psi6["qualified_fraction_min"], 0.0)
        self.assertIsNotNone(psi6["ensemble_mean"])
        self.assertIsNotNone(psi6["ensemble_sem"])
        self.assertIsNone(psi6["within_chain_sem"])
        json.dumps(bundle_2d, allow_nan=False)

    def test_ensemble_and_within_chain_sem_single_trapped_and_missing(self):
        # Single replica: ensemble_sem is None, within_chain_sem equals runs[0]["sem"]
        t1 = self._write_thermo("single-1.csv")
        o1 = self._write_order("single-1-order.csv", dim=3, n=16)
        single = diagnose([t1], detect=False)
        self.assertAlmostEqual(single["ensemble_mean"], single["runs"][0]["mean"])
        self.assertIsNone(single["ensemble_sem"])
        self.assertAlmostEqual(single["within_chain_sem"], single["runs"][0]["sem"])

        single_bundle = diagnose_bundle([t1], [o1], detect=False)
        self.assertIsNone(single_bundle["ensemble_sem"])
        self.assertAlmostEqual(single_bundle["within_chain_sem"], single_bundle["runs"][0]["sem"])
        q6_single = single_bundle["observables"]["mean_q6"]
        self.assertIsNone(q6_single["ensemble_sem"])
        self.assertAlmostEqual(q6_single["within_chain_sem"], q6_single["runs"][0]["sem"])
        json.dumps(single_bundle, allow_nan=False)

        # Trapped replicas: means differ by 2.0 while within-chain noise is tiny
        noise = self.rng.normal(0.0, 0.05, size=200)
        noise -= noise.mean()
        a = self.write(-1.0 + noise, "trap-a.csv")
        b = self.write(1.0 + noise, "trap-b.csv")
        trapped = diagnose([a, b], detect=False)
        self.assertAlmostEqual(trapped["ensemble_mean"], 0.0)
        self.assertAlmostEqual(trapped["ensemble_sem"], 1.0)
        expected_within = math.hypot(trapped["runs"][0]["sem"], trapped["runs"][1]["sem"]) / 2
        self.assertAlmostEqual(trapped["within_chain_sem"], expected_within)
        self.assertGreater(trapped["ensemble_sem"], 50 * trapped["within_chain_sem"])

        # One constant replica (sem=None): ensemble_sem still defined, within_chain_sem is None
        c = self.write(np.full(200, 1.0), "const-c.csv")
        mixed = diagnose([a, c], detect=False)
        self.assertAlmostEqual(mixed["ensemble_sem"], 1.0)
        self.assertIsNone(mixed["within_chain_sem"])
        json.dumps(mixed, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
