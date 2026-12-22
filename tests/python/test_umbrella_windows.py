"""Cross-check the OpenMM sampler and the PLUMED PRINT import contract."""

import csv
import hashlib
import json
import math
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import _paths
import umbrella_windows as uw


class WindowTests(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.folder = Path(td.name)
        self.manifest = self.folder / "manifest.json"
        self.csv = self.folder / "prepared.csv"
        self.sidecar = Path(f"{self.csv}.json")
        self.spec: dict[str, Any] = dict(
            cv="d",
            cv_unit="nm",
            time_unit="ps",
            dt=0.002,
            temperature_k=300,
            energy_unit="kJ/mol",
            bias="restraint.bias",
            discard=1,
            windows=[
                dict(label="w0", file="A", center=0.30, kappa=1000),
                dict(label="w1", file="B", center=0.35, kappa=1000),
            ],
        )
        self.header = "#! FIELDS time other d restraint.bias\n"
        self.first = self.folder / "A"
        self.raw = (
            self.header + "0.02 3 0.310000 0.050000\n"
            "0.040000 1 0.320000 0.200000\n"
            "#! FIELDS time other d restraint.bias\n"
            "0.060000 2 0.330000 0.450000\n"
        )
        self.first.write_text(self.raw, encoding="utf-8")
        # Reordered fields and printed x rounded to six decimals (actual 0.32000042).
        (self.folder / "B").write_text(
            "#! FIELDS time restraint.bias d\n"
            "0 0.000000 0.35\n"
            "0.02 0.449987 0.320000\n"
            "0.04 0.050000 0.340000\n",
            encoding="utf-8",
        )
        self.write_manifest()

    def write_manifest(self, **changes):
        self.manifest.write_text(json.dumps({**self.spec, **changes}), encoding="utf-8")

    def test_cli_help_on_legacy_windows_stream(self):
        for source in ("openmm", "dimer", "plumed"):
            result = subprocess.run(
                [sys.executable, str(_paths.TOOLS_DIR / "umbrella_windows.py"), source, "--help"],
                env={**_paths.subprocess_env(), "PYTHONIOENCODING": "gbk"},
                capture_output=True,
                check=True,
            )
            self.assertIn(b"--output", result.stdout)

    def test_plumed_cli_preserves_step_and_reduces_energy(self):
        subprocess.run(
            [
                sys.executable,
                str(_paths.TOOLS_DIR / "umbrella_windows.py"),
                "plumed",
                str(self.manifest),
                "--output",
                str(self.csv),
            ],
            capture_output=True,
            check=True,
        )
        with self.csv.open(encoding="ascii") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], ["window", "step", "cv", "center", "kappa"])
        self.assertEqual([r[1] for r in rows[1:]], ["20", "30", "10", "20"])
        self.assertEqual(rows[1][:4], ["w0", "20", "0.32", "0.3"])
        self.assertEqual(rows[3][:4], ["w1", "10", "0.32", "0.35"])
        self.assertAlmostEqual(float(rows[1][4]), 1000 / 2.494338785445972)
        report = json.loads(self.sidecar.read_text(encoding="utf-8"))
        self.assertTrue(report["bias_checked"])
        self.assertEqual(report["windows"][0]["sha256"], hashlib.sha256(self.first.read_bytes()).hexdigest())
        self.assertEqual(report["csv_sha256"], hashlib.sha256(self.csv.read_bytes()).hexdigest())
        self.assertAlmostEqual(report["windows"][0]["mean"], 0.325)

    def test_reduced_and_kcal_inputs_without_bias_check(self):
        self.spec.pop("bias")
        self.spec.pop("discard")
        for unit, expected in (("kcal/mol", 1000 * 4.184 / 2.494338785445972), ("kBT", 1000)):
            with self.subTest(unit=unit):
                self.write_manifest(energy_unit=unit)
                windows, report = uw.plumed_windows(self.manifest)
                self.assertFalse(report["bias_checked"])
                self.assertAlmostEqual(windows[0].kappa, expected)
                self.assertEqual(windows[0].values, [0.31, 0.32, 0.33])

    def test_bad_colvar(self):
        for text, error in (
            (self.raw.replace("0.050000", "0.050500"), "harmonic bias"),
            (self.raw.replace("0.310000", "NaN"), "non-finite"),
            (self.raw.replace("0.310000", "inf"), "non-finite"),
            (self.raw.replace("0.310000", "0.3_1"), "invalid numeric field"),
            (self.raw.replace("0.040000", "0.041000"), "grid"),
            (self.raw.replace("0.040000", "0.020000"), "increasing"),
            (self.raw.replace("0.060000", "0.080000"), "uniform"),
            (self.raw.replace("time other", "time time"), "unique FIELDS"),
            (self.raw.replace("other d", "other x"), "unique FIELDS"),
            (self.raw.replace(self.header, ""), "do not match"),
            (self.raw + "#! FIELDS time d restraint.bias\n", "changed FIELDS"),
            (self.raw + "#! SET min_d -pi\n", "periodic CV"),
            (self.raw + "0.08 3 0.3\n", "do not match"),
            (self.raw + "1" * (1024**2 + 1), "1 MiB"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                self.first.write_text(text, encoding="utf-8")
                uw.plumed_windows(self.manifest)

    def test_bad_manifest(self):
        changes: dict[str, Any]
        for changes in (
            dict(energy_unit="kJ"),
            dict(cv_unit="radians"),
            dict(time_unit="ns"),
            dict(dt=False),
            dict(dt=0),
            dict(discard=2),
            dict(discard=-1),
            dict(discard=0.5),
            dict(temperature_k=math.nan),
            dict(temperature_k=0),
            dict(cv="time"),
            dict(bias="d"),
            dict(unknown=1),
            dict(windows=[]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.write_manifest(**changes)
                uw.plumed_windows(self.manifest)
        self.manifest.write_text('{"dt":0.002,"dt":0.003}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            uw.plumed_windows(self.manifest)

    def test_window_identity_and_order(self):
        self.spec.pop("bias")
        a, b = self.spec["windows"]
        for changes in (
            dict(label=a["label"]),
            dict(file=a["file"]),
            dict(file=str(self.first.resolve())),
            dict(file="../escape"),
            dict(label="comma,"),
            dict(label="=formula"),
            dict(center=a["center"]),
            dict(center=-1),
            dict(center=math.inf),
            dict(kappa=0),
            dict(slope=2),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.write_manifest(windows=[a, {**b, **changes}])
                uw.plumed_windows(self.manifest)

    def test_refuses_overwrite_and_cleans_up_failed_writes(self):
        windows, metadata = uw.plumed_windows(self.manifest)
        with patch.object(uw, "CSV_LIMIT", 1), self.assertRaisesRegex(ValueError, "64 MiB"):
            uw.save_windows(self.csv, windows, metadata)
        self.assertFalse(self.csv.exists())
        self.assertFalse(self.sidecar.exists())
        self.sidecar.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            uw.save_windows(self.csv, windows, metadata)
        self.assertFalse(self.csv.exists())
        self.assertEqual(self.sidecar.read_bytes(), b"keep")
        self.csv.write_bytes(b"data")
        with self.assertRaises(FileExistsError):
            uw.save_windows(self.csv, windows, metadata)
        self.assertEqual(self.csv.read_bytes(), b"data")

    def test_openmm_argument_validation(self):
        for args in ((0, 2, 1, 1), (2**31 - 25, 2, 1, 1), (1, 1, 1, 1), (1, 2, 0, 1), (1, 2, 2, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                uw.openmm_windows(*args)

    @unittest.skipUnless(find_spec("openmm"), "install OpenMM to test Reference sampling")
    def test_openmm_reference_matches_biased_quadrature(self):
        windows, report = uw.openmm_windows(1729, 200, 1000, 100)
        self.assertEqual(len(windows), 13)
        self.assertEqual(report["analytic_barrier_kbt"], 3.0)
        self.assertEqual(report["platform"], "Reference")
        self.assertEqual([w.center for w in windows], [i / 5 for i in range(-6, 7)])
        seeds = [w.source[k] for w in windows for k in ("integrator_seed", "velocity_seed")]
        self.assertEqual(seeds, list(range(1729, 1755)))
        self.assertAlmostEqual(windows[6].source["expected_mean"], 0.0)
        for w in windows:
            self.assertEqual((w.first_step, w.stride, len(w.values)), (1100, 100, 200))
            self.assertTrue(all(math.isfinite(x) for x in w.values))
            self.assertLess(abs(w.source["mean_error"]), 0.15)


if __name__ == "__main__":
    unittest.main()
