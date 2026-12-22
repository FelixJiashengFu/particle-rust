"""End-to-end checks for the native solver against unbinned PyMBAR and actual OpenMM files."""

import hashlib
import json
import os
import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths as _paths
from umbrella_benchmark import benchmark
from umbrella_reference import analyze
from umbrella_windows import openmm_windows, save_windows


@unittest.skipUnless(os.getenv("HIVE_BIN"), "set HIVE_BIN to a built particle-hive-rs")
class NativeUmbrellaTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "windows.csv"
        self.out = self.root / "profile"
        self.profile = self.out / "profile.json"

    def run_native(self, lo, hi, bins, *args):
        return subprocess.run(
            [
                os.environ["HIVE_BIN"],
                "umbrella",
                str(self.csv),
                "--min",
                str(lo),
                "--max",
                str(hi),
                "--bins",
                str(bins),
                "--unit",
                "nm",
                "--out",
                str(self.out),
                *args,
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )

    @unittest.skipUnless(find_spec("pymbar"), "needs PyMBAR")
    def test_point_masses_no_discretization_bias(self):
        # All samples lie exactly on bin centers. The two estimators must agree.
        lines = ["window,step,cv,center,kappa"]
        for i, counts in enumerate([[15, 7, 1], [5, 18, 5], [1, 11, 20]]):
            step = 0
            for j, count in enumerate(counts):
                for _ in range(count):
                    lines.append(f"w{i},{step},{j - 1},{i - 1},{1 + i}")
                    step += 1
        self.csv.write_bytes(("\n".join(lines) + "\n").encode())
        completed = self.run_native(-1.5, 1.5, 3, "--bootstrap", "50", "--block-size", "2")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        mbar = analyze(self.csv, -1.5, 1.5, 3, native=self.profile, max_rmse=1e-7, max_tv=1e-7)
        self.assertTrue(mbar["comparison"]["passed"])
        self.assertEqual(json.loads(self.profile.read_bytes())["bootstrap"]["requested"], 50)
        sums = (self.out / "SHA256SUMS.txt").read_text().splitlines()
        self.assertEqual(len(sums), 4)
        for line in sums:
            digest, filename = line.split("  ")
            self.assertEqual(hashlib.sha256((self.out / filename).read_bytes()).hexdigest(), digest)
        before = self.profile.read_bytes()
        self.assertNotEqual(self.run_native(-1.5, 1.5, 3).returncode, 0)
        self.assertEqual(self.profile.read_bytes(), before)

    @unittest.skipUnless(find_spec("openmm"), "needs OpenMM Reference")
    def test_openmm_analytic_consistency(self):
        windows, provenance = openmm_windows(1729, 1000, 2500, 100)
        save_windows(self.csv, windows, provenance)
        completed = self.run_native(-2, 2, 40)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = benchmark(self.profile, Path(f"{self.csv}.json"))
        self.assertTrue(report["passed"], report["failures"])

    def test_disconnected_input_does_not_publish(self):
        self.csv.write_bytes(b"window,step,cv,center,kappa\na,1,0,0,3\na,2,0,0,3\nb,1,1,1,3\nb,2,1,1,3\n")
        completed = self.run_native(0, 1, 2)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("disconnected", completed.stderr)
        self.assertFalse(self.out.exists())
