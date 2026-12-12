"""End-to-end checks for the native materials lab and its data contract."""

import csv
import json
import math
import os
import subprocess
import unittest
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

BIN = os.environ.get("HIVE_BIN")


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@unittest.skipUnless(BIN, "set HIVE_BIN to a built particle-hive-rs")
class LabTests(unittest.TestCase):
    def test_edited_cell_can_be_reopened_without_overwriting(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "vacancy.yml"
            cmd = [
                BIN,
                "crystal",
                "--preset",
                "21",
                "--from",
                "C",
                "--edits",
                "1",
                "--strain=2,0,0",
                "--out",
                model,
            ]
            subprocess.check_call(cmd)
            original = model.read_bytes()
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(model.read_bytes(), original)
            out = Path(tmp) / "study"
            subprocess.check_call(
                [BIN, "lab", model, "--steps", "4", "--samples", "2", "--seeds", "42", "--out", out]
            )
            data = rows(out / "sites.csv")
            self.assertEqual(len(data), 391)
            self.assertEqual(sum(r["coordination"] == "2" for r in data), 3)
            self.assertEqual(sum(not r["d2_min"] for r in data), 3)
            self.assertTrue(all(not r["sem"] for r in rows(out / "summary.csv")))

    def test_paired_sem_uses_seed_means_and_last_map_matches_saved_frame(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            cmd = [
                BIN,
                "lab",
                "--preset",
                "21",
                "--values",
                "4,65",
                "--steps",
                "24",
                "--discard",
                "8",
                "--samples",
                "4",
                "--order",
                "8",
                "--out",
                out,
            ]
            subprocess.check_call(cmd)
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            samples = rows(out / "samples.csv")
            self.assertEqual(len(samples), 24)
            self.assertEqual({r["step"] for r in samples}, {"12", "16", "20", "24"})
            study = json.loads((out / "study.json").read_bytes())
            metric = "angle_rms_deg"
            summary = [r for r in rows(out / "summary.csv") if r["metric"] == metric]
            grouped = [
                [
                    mean(
                        float(r[metric]) for r in samples if r["seed"] == str(s) and r["condition"] == str(i)
                    )
                    for s in study["plan"]["seeds"]
                ]
                for i in (0, 1)
            ]
            differences = [b - a for a, b in zip(*grouped, strict=True)]
            self.assertAlmostEqual(float(summary[1]["paired_delta_vs_0"]), mean(differences))
            self.assertAlmostEqual(float(summary[1]["paired_sem"]), stdev(differences) / math.sqrt(3))
            self.assertEqual(len(rows(out / "modes.csv")), 2 * 144)
            for i, c in enumerate(study["conditions"]):
                self.assertEqual(c["example"]["map"]["step"], 24)
                self.assertEqual(c["example"]["map"]["stats"], c["trials"][0]["readings"][-1]["shell"])
                self.assertEqual((out / f"condition-{i:02}.yml").read_text(encoding="utf-8"), c["yaml"])
                subprocess.check_output([BIN, "validate", out / f"condition-{i:02}.yml"])

    def test_invalid_parameter_does_not_create_a_partial_folder(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            cmd = [BIN, "lab", "--preset", "21", "--values", "-9,800", "--out", out]
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertFalse(out.exists())
