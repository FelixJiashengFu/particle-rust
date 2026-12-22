"""Coverage statistics, fixed protocol and optional release-binary replay."""

import csv
import hashlib
import json
import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import _paths as _paths
import landscape_coverage as coverage


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_wilson_score_interval(self):
        low, high = coverage._wilson(19, 20)
        self.assertAlmostEqual(low, 0.76386880655)
        self.assertAlmostEqual(high, 0.99111855119)
        self.assertEqual(coverage._wilson(0, 20)[0], 0.0)
        self.assertEqual(coverage._wilson(20, 20)[1], 1.0)
        with self.assertRaises(ValueError):
            coverage._wilson(2, 1)

    def test_direct_draw_provenance_and_seam_mass(self):
        path = self.root / "sample.csv"
        digest = coverage._write_samples(path, 1729, 36_000)
        meta = json.loads((self.root / "sample.csv.json").read_bytes())
        self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(meta["time_kind"], "index")
        self.assertIsNone(meta["trajectory_sha256"])
        self.assertIsNone(meta["topology_sha256"])
        draws = np.loadtxt(path, delimiter=",", skiprows=1)
        counts = np.histogram2d(draws[:, 3], draws[:, 2], bins=np.linspace(-180, 180, 37))[0]
        measured = coverage._populations(counts / len(draws), np.arange(-175, 180, 10))
        self.assertAlmostEqual(measured["expected_a"], 6465 / 36000)
        self.assertAlmostEqual(measured["expected_b"], 4641 / 36000)
        self.assertAlmostEqual(measured["expected_delta_f_kbt"], math.log(6465 / 4641))

    def test_missing_interval_and_failed_tv_remain_in_cohort(self):
        protocol = dict(draw_seeds=[1729, 1730], frames=1000, bootstrap=50, expected_delta_f_kbt=0.5)
        trial: dict = dict(
            version="test",
            regions=dict(
                comparison=dict(
                    a=dict(count=3),
                    b=dict(count=2),
                    delta_f_kbt=0.25,
                    interval=dict(requested=50, valid=50, lower_kbt=0.0, upper_kbt=0.5),
                )
            ),
        )
        check = dict(
            seed=1729, total_variation=0.2, passed=False, csv_sha256="a" * 64, profile_sha256="b" * 64
        )
        first = coverage._record(trial, check, protocol)
        self.assertTrue(first["covered"])
        trial["regions"]["comparison"].update(
            delta_f_kbt=1.0, interval=dict(requested=50, valid=0, lower_kbt=None, upper_kbt=None)
        )
        second = coverage._record(trial, dict(check, seed=1730), protocol)
        self.assertFalse(second["covered"])
        result = coverage._summary(protocol, [first, second])
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["valid_intervals"], 1)
        self.assertEqual(result["tv_passes"], 0)
        self.assertAlmostEqual(result["bias_kbt"], 0.125)
        self.assertAlmostEqual(result["rmse_kbt"], math.sqrt((0.25**2 + 0.5**2) / 2))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            coverage._summary(protocol, [first])
        with self.assertRaisesRegex(ValueError, "reordered"):
            coverage._summary(protocol, [second, first])

    def test_invalid_parameters_and_native_failure_do_not_publish(self):
        path = Path(__file__)
        for seeds, frames, bootstrap in [
            (0, 1000, 50),
            (101, 1000, 50),
            (2, 999, 50),
            (1, 1000, 49),
            (1, 1000, 1001),
        ]:
            with self.subTest(seeds=seeds, frames=frames, bootstrap=bootstrap), self.assertRaises(ValueError):
                coverage._protocol(path, seeds, frames, bootstrap)
        out = self.root / "coverage"
        with (
            patch.object(coverage, "_trial", side_effect=ValueError("native failed")),
            self.assertRaisesRegex(ValueError, "native failed"),
        ):
            coverage.run_study(path, out, seeds=2)
        self.assertFalse(out.exists())
        out.mkdir()
        with self.assertRaises(FileExistsError):
            coverage.run_study(path, out, seeds=2)

    @unittest.skipUnless(os.environ.get("HIVE_BIN"), "set HIVE_BIN to the native binary")
    def test_native_two_seed_cli(self):
        out = self.root / "native"
        coverage.main(
            [
                "--binary",
                os.environ["HIVE_BIN"],
                "--out",
                str(out),
                "--seeds",
                "2",
                "--frames",
                "36000",
                "--bootstrap",
                "200",
            ]
        )
        doc = json.loads((out / "coverage.json").read_bytes())
        with (out / "seeds.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["seed"]) for row in rows], [1729, 1730])
        self.assertEqual(
            doc["seeds_csv_sha256"], hashlib.sha256((out / "seeds.csv").read_bytes()).hexdigest()
        )
        self.assertEqual(
            doc["protocol_sha256"], hashlib.sha256((out / "protocol.json").read_bytes()).hexdigest()
        )
        self.assertAlmostEqual(doc["expected_delta_f_kbt"], 0.287711662627665)
        self.assertAlmostEqual(doc["records"][0]["delta_f_kbt"], 0.3314731519647811)
        self.assertEqual(doc["records"][0]["valid_draws"], 200)
        self.assertAlmostEqual(doc["records"][0]["total_variation"], 0.0607523381056184)
