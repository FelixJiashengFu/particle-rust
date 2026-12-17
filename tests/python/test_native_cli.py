"""Cross-check the shipped Rust CLI against independent Python calculations."""

import csv
import io
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths
from paired_sweep import compare

ROOT = Path(__file__).resolve().parents[2]
BIN = os.environ.get("HIVE_BIN")
GALLERY = ROOT / "docs/phase-gallery/frames"


@unittest.skipUnless(BIN, "set HIVE_BIN to the built particle-hive-rs executable")
class NativeCliTests(unittest.TestCase):
    def check_curve(self, name, *args):
        def rows(cmd, **kwargs):
            text = subprocess.check_output([*cmd, *args], text=True, **kwargs)
            return list(csv.DictReader(io.StringIO(text)))

        native = rows([BIN, "trajectory", name])
        expected = rows(
            [sys.executable, str(_paths.REFERENCE_DIR / (name.replace("-", "_") + ".py"))],
            env=_paths.subprocess_env(),
        )
        self.assertTrue(native)
        for actual, reference in zip(native, expected, strict=True):
            self.assertEqual(list(actual), list(reference))
            for key, value in reference.items():
                if value == "":
                    self.assertEqual(actual[key], "")
                else:
                    self.assertTrue(
                        math.isclose(float(actual[key]), float(value), rel_tol=1e-9, abs_tol=1e-11),
                        (key, actual[key], value),
                    )

    def test_gallery(self):
        path = GALLERY / "silicon-cycle.xyz.gz"
        self.check_curve("silicon-order", path)
        self.check_curve("silicon-order", path, "--per-site", "--start-step", "4000")
        self.check_curve("tracer-dynamics", path, "--species", "Si", "--max-lag", "2")

    def test_contact_and_charge(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ions.xyz"
            with path.open("w") as stream:
                for t in range(3):
                    print("2", file=stream)
                    print(
                        'Lattice="10 0 0 0 10 0 0 0 1" pbc="T T F"',
                        "Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3",
                        f"Step={t} Time={t / 2}",
                        file=stream,
                    )
                    rows = [f"9 A {9.5 - t % 2} 0 0 {9.5 - t % 2} 0 0", "2 B 0.5 0 0 0.5 0 0"]
                    print(*(rows[::-1] if t == 1 else rows), sep="\n", file=stream)
            self.check_curve(
                "contact-survival", path, "--tracer", "A", "--site", "B", "--cutoff", "1", "--max-lag", "2"
            )
            self.check_curve(
                "charge-transport",
                path,
                "--charge",
                "A=1",
                "--charge",
                "B=-1",
                "--kbt",
                "0.5",
                "--max-lag",
                "2",
            )
            path.write_text(path.read_text().replace("unwrapped_pos", "other"))
            self.assertNotEqual(
                subprocess.run(
                    [
                        BIN,
                        "trajectory",
                        "charge-transport",
                        path,
                        "--charge",
                        "A=1",
                        "--charge",
                        "B=-1",
                        "--kbt",
                        "0.5",
                    ],
                    capture_output=True,
                ).returncode,
                0,
            )

    def test_paired_sweep(self):
        with TemporaryDirectory() as folder:
            subprocess.run(
                [
                    BIN,
                    "sweep",
                    str(ROOT / "presets/17_dynamic_ion_traps.yml"),
                    "--param",
                    "interactions.morse.Li-Site.De=0,6",
                    "--seeds",
                    "73,17,42",
                    "--steps",
                    "20",
                    "--out-dir",
                    folder,
                ],
                check=True,
                capture_output=True,
            )
            metric = "statistics.thermo.potential.mean"
            cmd = [BIN, "paired-sweep", folder, "--baseline", "0", "--candidate", "1", "--metric", metric]
            actual = json.loads(subprocess.check_output(cmd))
            self.assertEqual(actual["schema_version"], 2)
            self.assertEqual(actual["comparison_count"], 1)
            comp = actual["comparisons"][0]
            expected = compare(Path(folder), 0, 1, metric)
            for a, b in zip(comp["pairs"], expected["pairs"], strict=True):
                self.assertEqual(a["seed"], b["seed"])
                self.assertAlmostEqual(a["delta"], b["delta"], places=8)
            for key, value in expected["summary"].items():
                self.assertAlmostEqual(comp["summary"][key], value, places=8)
            run = Path(folder) / "run_c001_s17.json"
            data = json.loads(run.read_text())
            data["provenance"]["seed"] = 88
            run.write_text(json.dumps(data))
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
