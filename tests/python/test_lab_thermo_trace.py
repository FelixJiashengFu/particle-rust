"""Tests for unified lab thermo_trace.csv routing in MCP thermo_curve, research.py, and native CLI."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from unittest import mock

import _paths  # noqa: F401
from bundle_contract import collect_bundle_files
from research import diagnose_bundle, sha256, verify

BIN = os.environ.get("HIVE_BIN")


def _seal_bundle(folder: Path) -> None:
    lines = [f"{sha256(path)}  {relpath}\n" for relpath, path in collect_bundle_files(folder)]
    (folder / "SHA256SUMS.txt").write_text("".join(lines), encoding="ascii")


def _make_lab_fixture(
    root: Path,
    name: str,
    *,
    with_thermo_trace: bool = True,
    n_samples: int = 8,
    n_trace: int = 18,
) -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    seeds = [17, 42]
    (folder / "study.json").write_text(json.dumps({"name": name, "conditions": []}), encoding="utf-8")
    (folder / "summary.csv").write_text("condition,value,metric\n0,4,angle_rms_deg\n", encoding="utf-8")
    (folder / "sites.csv").write_text(
        "condition,seed,step,id,type,x,y,z\n0,17,600,0,0,0,0,0\n", encoding="utf-8"
    )
    (folder / "modes.csv").write_text(
        "condition,seed,step,h,k,l,kx,ky,kz,s_k\n0,17,600,0,0,0,0,0,0,1.0\n", encoding="utf-8"
    )
    (folder / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )

    sample_lines = [
        "condition,value,seed,step,time,centers,fitted,angle_rms_deg,temperature,potential_per_site\n"
    ]
    for seed in seeds:
        for i in range(n_samples):
            step = 341 + i * 37
            time_val = step * 0.001
            sample_lines.append(
                f"0,4,{seed},{step},{time_val:.6f},10,10,{5.0 + 0.1 * i:.4f},{1.0 + 0.01 * i:.4f},{-2.0 - 0.05 * i:.4f}\n"
            )
    (folder / "samples.csv").write_text("".join(sample_lines), encoding="utf-8")

    artifacts: dict[str, Any] = {
        "study_json": "study.json",
        "summary_csv": "summary.csv",
        "samples_csv": "samples.csv",
        "sites_csv": "sites.csv",
        "modes_csv": "modes.csv",
        "report_html": "index.html",
        "diagnostics": None,
        "ro_crate": "ro-crate-metadata.json",
    }
    if with_thermo_trace:
        trace_lines = ["condition,value,seed,step,time,temperature,potential_per_site\n"]
        for seed in seeds:
            for i in range(n_trace):
                step = 316 + i * 16
                time_val = step * 0.001
                trace_lines.append(
                    f"0,4,{seed},{step},{time_val:.6f},{1.5 + 0.01 * i:.4f},{-3.0 - 0.02 * i:.4f}\n"
                )
        (folder / "thermo_trace.csv").write_text("".join(trace_lines), encoding="utf-8")
        artifacts["thermo_trace_csv"] = "thermo_trace.csv"

    manifest = {
        "schema": "hive-study/2",
        "study_kind": "lab",
        "name": name,
        "backend": "cpu",
        "seeds": seeds,
        "steps": 600,
        "units": "reduced",
        "binary_version": "0.12.1",
        "parameter_axes": [{"path": "interactions.stillinger_weber.lambda", "values": [4.0]}],
        "conditions": [{"condition_index": 0, "params": {"interactions.stillinger_weber.lambda": 4.0}}],
        "artifacts": artifacts,
        "diagnostics": {"status": "unavailable", "file": None},
        "openmm_passed": None,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _seal_bundle(folder)
    return folder


def _fake_sampling_diagnose(
    paths: list[Path], *, column: str, start_step: int = 0, stop_step: int | None = None, detect: bool = True
) -> dict[str, Any]:
    runs = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        steps = [int(r["step"]) for r in rows]
        vals = [float(r[column]) for r in rows]
        runs.append(
            {
                "file": path.name,
                "n": len(rows),
                "first_step": steps[0],
                "last_step": steps[-1],
                "step_stride": steps[1] - steps[0],
                "t0_step": steps[0],
                "retained": len(rows),
                "mean": sum(vals) / len(vals),
                "g": 1.0,
                "n_eff": float(len(rows)),
                "sem": 0.01,
                "naive_sem": 0.01,
                "warnings": [],
            }
        )
    return {
        "pymbar_version": "mock",
        "runs": runs,
        "replicas": {
            "count": len(paths),
            "common_start_step": runs[0]["first_step"],
            "common_n": runs[0]["n"],
            "rhat": 1.01,
            "rhat_bulk": 1.02,
            "rhat_folded": 1.03,
            "warnings": [],
        },
    }


class LabThermoTraceRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
    def test_mcp_thermo_curve_reads_thermo_trace_and_falls_back_for_legacy(self) -> None:
        from research_mcp import _directory, _thermo_curve

        _make_lab_fixture(self.root, "modern-lab", with_thermo_trace=True, n_samples=8, n_trace=18)
        _make_lab_fixture(self.root, "legacy-lab", with_thermo_trace=False, n_samples=8)

        with _directory(self.root) as root_fd:
            page1 = _thermo_curve(root_fd, "modern-lab", 17, 0, 10, condition=0)
            self.assertEqual(len(page1["rows"]), 10)
            self.assertEqual(page1["next_offset"], 10)
            self.assertEqual(page1["rows"][0]["step"], 316)
            self.assertAlmostEqual(page1["rows"][0]["potential_per_site"], -3.0)
            self.assertNotIn("angle_rms_deg", page1["rows"][0])

            page2 = _thermo_curve(root_fd, "modern-lab", 17, 10, 10, condition=0)
            self.assertEqual(len(page2["rows"]), 8)
            self.assertIsNone(page2["next_offset"])
            self.assertEqual(page2["rows"][-1]["step"], 316 + 17 * 16)

            legacy = _thermo_curve(root_fd, "legacy-lab", 17, 0, 20, condition=0)
            self.assertEqual(len(legacy["rows"]), 8)
            self.assertIsNone(legacy["next_offset"])
            self.assertEqual(legacy["rows"][0]["step"], 341)
            self.assertAlmostEqual(legacy["rows"][0]["angle_rms_deg"], 5.0)

    @unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
    def test_mcp_thermo_curve_fails_closed_on_malformed_thermo_trace_rows(self) -> None:
        from research_mcp import _directory, _thermo_curve

        folder = _make_lab_fixture(self.root, "malformed-trace-lab", with_thermo_trace=True, n_trace=3)
        trace_path = folder / "thermo_trace.csv"
        header = "condition,value,seed,step,time,temperature,potential_per_site\n"
        row0 = "0,4,17,316,0.316000,1.5000,-3.0000\n"
        row1 = "0,4,17,332,0.332000,1.5100,-3.0200\n"
        masked = "unavailable study, invalid bundle or unknown seed"
        bad_rows = [
            ("truncated", "0,4,17,316\n"),
            ("blank", "\n"),
            ("extra_col", "0,4,17,316,0.316000,1.5000,-3.0000,extra\n"),
            ("empty_cond", ",4,17,316,0.316000,1.5000,-3.0000\n"),
            ("neg_cond", "-1,4,17,316,0.316000,1.5000,-3.0000\n"),
            ("non_ascii_cond", "١,4,17,316,0.316000,1.5000,-3.0000\n"),
            ("long_cond", f"{'0' * 33},4,17,316,0.316000,1.5000,-3.0000\n"),
            ("empty_seed", "0,4,,316,0.316000,1.5000,-3.0000\n"),
            ("neg_seed", "0,4,-17,316,0.316000,1.5000,-3.0000\n"),
            ("non_ascii_seed", "0,4,١٧,316,0.316000,1.5000,-3.0000\n"),
            ("long_seed", f"0,4,{'1' * 33},316,0.316000,1.5000,-3.0000\n"),
            ("bad_seed_non_matching_cond", "1,4,bad,316,0.316000,1.5000,-3.0000\n"),
        ]

        with _directory(self.root) as root_fd:
            for label, bad_row in bad_rows:
                trace_path.write_text(header + bad_row + row0, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, masked, msg=f"thermo_trace:{label}"):
                    _thermo_curve(root_fd, "malformed-trace-lab", 17, 0, 10, condition=0)

            trace_path.write_text(
                header + row0 + row1 + "0,4,bad,348,0.348000,1.5200,-3.0400\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, masked):
                _thermo_curve(root_fd, "malformed-trace-lab", 17, 0, 1, condition=0)

            trace_path.write_text(header + row0 + row1, encoding="utf-8")
            page1 = _thermo_curve(root_fd, "malformed-trace-lab", 17, 0, 1, condition=0)
            self.assertEqual([r["step"] for r in page1["rows"]], [316])
            self.assertEqual(page1["total_rows"], 2)
            self.assertEqual(page1["matched_rows"], 2)
            self.assertEqual(page1["next_offset"], 1)

    def test_diagnose_bundle_routes_thermo_columns_to_thermo_trace_and_structural_to_samples(self) -> None:
        modern = _make_lab_fixture(self.root, "modern-diag", with_thermo_trace=True, n_samples=8, n_trace=18)
        legacy = _make_lab_fixture(self.root, "legacy-diag", with_thermo_trace=False, n_samples=8)

        fake_sampling = SimpleNamespace(MIN_SAMPLES=8, diagnose=_fake_sampling_diagnose)
        with mock.patch.dict("sys.modules", {"sampling": fake_sampling}):
            diag_pot = diagnose_bundle(modern, column="potential_per_site")
            for run in diag_pot["conditions"][0]["runs"]:
                self.assertEqual(run["file"], "thermo_trace.csv")
                self.assertEqual(run["n"], 18)
                self.assertEqual(run["step_stride"], 16)
            self.assertGreaterEqual(verify(modern), 9)

            diag_temp = diagnose_bundle(modern, column="temperature")
            for run in diag_temp["conditions"][0]["runs"]:
                self.assertEqual(run["file"], "thermo_trace.csv")
                self.assertEqual(run["n"], 18)

            diag_struct = diagnose_bundle(modern, column="angle_rms_deg")
            for run in diag_struct["conditions"][0]["runs"]:
                self.assertEqual(run["file"], "samples.csv")
                self.assertEqual(run["n"], 8)
                self.assertEqual(run["step_stride"], 37)

            diag_legacy = diagnose_bundle(legacy, column="potential_per_site")
            for run in diag_legacy["conditions"][0]["runs"]:
                self.assertEqual(run["file"], "samples.csv")
                self.assertEqual(run["n"], 8)
                self.assertEqual(run["step_stride"], 37)

    @unittest.skipUnless(BIN and os.name == "posix", "requires HIVE_BIN and POSIX")
    def test_native_lab_default_study_diagnostics_and_mcp_thermo_curve_match(self) -> None:
        from research_mcp import _directory, _thermo_curve

        assert BIN is not None
        out = self.root / "native_lab_default"
        subprocess.run(
            [
                BIN,
                "lab",
                "--preset",
                "21",
                "--seeds",
                "17,42,73",
                "--order",
                "4",
                "--out",
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        self.assertGreaterEqual(verify(out), 10)

        study_doc = json.loads((out / "study.json").read_text(encoding="utf-8"))
        diag_doc = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
        for sc, dc in zip(study_doc["conditions"], diag_doc["conditions"], strict=True):
            for run in dc["runs"]:
                self.assertEqual(run["file"], "thermo_trace.csv")
                self.assertEqual(run["n"], 18)
            self.assertAlmostEqual(
                sc["equilibration"]["potential_per_site"]["rhat_bulk"],
                dc["replicas"]["rhat_bulk"],
                places=12,
            )
            self.assertAlmostEqual(
                sc["equilibration"]["potential_per_site"]["rhat_folded"],
                dc["replicas"]["rhat_folded"],
                places=12,
            )

        with _directory(self.root) as root_fd:
            for seed in (17, 42, 73):
                curve = _thermo_curve(root_fd, "native_lab_default", seed, 0, 50, condition=0)
                self.assertEqual(len(curve["rows"]), 18)
                self.assertIsNone(curve["next_offset"])
                steps = [r["step"] for r in curve["rows"]]
                self.assertEqual(steps[0], 316)
                self.assertEqual(steps[-1], 588)


if __name__ == "__main__":
    unittest.main()
