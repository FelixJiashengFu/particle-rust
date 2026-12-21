"""Cross-check the Studio analysis engine through its native energy command."""

import json
import math
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import _paths
from energy_lab.cli import study, verify

EXAMPLES = _paths.TOOLS_DIR / "examples" / "energy"


@unittest.skipUnless(os.environ.get("HIVE_BIN"), "set HIVE_BIN to the built particle-hive-rs")
class NativeEnergyTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _run(self, mode: str, src: Path, out: Path, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [os.environ["HIVE_BIN"], "energy", mode, str(src), "--out", str(out), *extra],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )

    def _compare(self, actual: Any, expected: Any, path: str = "$") -> None:
        if isinstance(expected, dict):
            self.assertIsInstance(actual, dict, path)
            self.assertEqual(set(actual), set(expected), path)
            for key, value in expected.items():
                self._compare(actual[key], value, f"{path}.{key}")
        elif isinstance(expected, list):
            self.assertIsInstance(actual, list, path)
            self.assertEqual(len(actual), len(expected), path)
            if path.endswith((".warnings", ".flags")):
                # Compare presence and counts without tying the UI to exact English wording.
                self.assertTrue(all(isinstance(item, str) and item for item in actual), path)
                return
            for i, value in enumerate(expected):
                self._compare(actual[i], value, f"{path}[{i}]")
        elif isinstance(expected, float):
            self.assertIn(type(actual), (float, int), path)
            self.assertTrue(
                math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-11),
                f"{path}: native {actual!r} != reference {expected!r}",
            )
        else:
            self.assertIs(type(actual), type(expected), path)
            self.assertEqual(actual, expected, path)

    def _parity(self, mode: str, src: Path, switches: list[str], **options: Any) -> dict[str, Any]:
        out = self.root / f"native-{src.stem}"
        run = self._run(mode, src, out, *switches)
        self.assertEqual(run.returncode, 0, run.stderr)
        verify(out, src)
        reference = study(mode, src, self.root / f"python-{src.stem}", **options)
        native = json.loads((out / "results.json").read_text(encoding="utf-8"))
        self._compare(native, reference)
        return native

    def test_all_bundled_examples(self) -> None:
        cases: list[tuple[str, list[str], dict[str, Any]]] = [
            ("hydrogen", ["--cells", "1"], {"cells": 1}),
            ("battery", ["--project"], {"project": True, "eol_pct": 80.0}),
            ("her", [], {}),
            ("transport", ["--start", "1", "--stop", "4"], {"start": 1.0, "stop": 4.0}),
        ]
        for mode, switches, options in cases:
            with self.subTest(mode=mode):
                result = self._parity(mode, EXAMPLES / f"{mode}.csv", switches, **options)
                self.assertTrue(result["synthetic"])

    def test_missing_gas_and_mixed_censoring(self) -> None:
        gas = self.root / "stack.csv"
        gas.write_text(
            "condition,run_id,time_s,current_a,stack_voltage_v\nA,x,0,1,5\nA,x,1800,2,5\n",
            encoding="utf-8",
        )
        result = self._parity("hydrogen", gas, ["--cells", "3"], cells=3)
        self.assertFalse(result["synthetic"])
        self.assertIsNone(result["runs"][0]["faradaic_efficiency_pct"])
        battery = self.root / "循环记录.csv"
        battery.write_text(
            "condition,cell_id,cycle,discharge_ah\n"
            '"电芯,对照",X,10,1\n"电芯,对照",Y,10,2\n'
            '"电芯,对照",X,20,0.85\n"电芯,对照",Y,20,1.95\n'
            '"电芯,对照",X,30,0.92\n',
            encoding="utf-8-sig",
            newline="\r\n",
        )
        result = self._parity("battery", battery, ["--eol-pct", "85"], eol_pct=85.0, project=False)
        self.assertEqual(result["conditions"][0]["km_median_detection_cycle"], 20)
        self.assertIsNone(result["cells"][1]["eol_cycle"])

    def test_charge_provenance_and_trimmed_window(self) -> None:
        source = self.root / "ions.csv"
        source.write_bytes(b"# charge-transport\n# seed 42\n" + (EXAMPLES / "transport.csv").read_bytes())
        self._parity("transport", source, ["--start", "0.5", "--stop", "2"], start=0.5, stop=2.0)

    def test_invalid_inputs_leave_no_partial_bundle(self) -> None:
        header = "condition,cell_id,cycle,discharge_ah\n"
        gas = "condition,run_id,time_s,current_a,stack_voltage_v,cumulative_h2_mmol\n"
        for mode, contents in (
            ("battery", header + "A,1,1,1\nA,1,2\n"),
            ("battery", header + "A,1,1,1\nA,1,1,0.9\n"),
            ("battery", header + "A,1,1,1\nA,1,2,nan\n"),
            ("battery", header.strip() + ",cycle\nA,1,1,1,1\nA,1,2,1,2\n"),
            ("hydrogen", gas + "A,x,0,1,2,\nA,x,100,1,2,0.4\n"),
        ):
            with self.subTest(mode=mode, contents=contents):
                source = self.root / "invalid.csv"
                source.write_text(contents, encoding="utf-8")
                out = self.root / "invalid"
                self.assertNotEqual(self._run(mode, source, out).returncode, 0)
                self.assertFalse(out.exists())

    def test_existing_report_survives_second_run(self) -> None:
        source = EXAMPLES / "battery.csv"
        out = self.root / "keep"
        run = self._run("battery", source, out)
        self.assertEqual(run.returncode, 0, run.stderr)
        snapshot = {f.name: f.read_bytes() for f in out.iterdir()}
        retry = self._run("battery", source, out, "--project", "--eol-pct", "75")
        self.assertNotEqual(retry.returncode, 0)
        self.assertEqual({f.name: f.read_bytes() for f in out.iterdir()}, snapshot)
        verify(out, source)
