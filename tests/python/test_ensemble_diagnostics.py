"""Tests for hive-diagnostics/2 ensemble_mean/ensemble_sem/within_chain_sem and MCP fallback."""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import _paths  # noqa: F401
from research import _seal, diagnose_bundle, verify
from research_mcp import _directory, sampling_diagnostics_data


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _reference_ensemble(runs: list[dict[str, Any]]) -> dict[str, float | None]:
    means = [float(r["mean"]) for r in runs if r.get("mean") is not None]
    ens_mean = statistics.fmean(means) if means else None
    ens_sem = statistics.stdev(means) / math.sqrt(len(means)) if len(means) >= 2 else None
    sems = [float(r["sem"]) for r in runs if r.get("sem") is not None]
    within_sem = math.hypot(*sems) / len(runs) if runs and len(sems) == len(runs) else None
    return {"ensemble_mean": ens_mean, "ensemble_sem": ens_sem, "within_chain_sem": within_sem}


def _stub_run(path: Path, values: list[float], sem: float | None) -> dict[str, Any]:
    n = len(values)
    return dict(
        file=path.name,
        n=n,
        first_step=0,
        last_step=(n - 1) * 10,
        step_stride=10,
        time_stride=0.1,
        t0_index=0,
        t0_step=0,
        retained=n,
        mean=statistics.fmean(values),
        g=1.0 if sem is not None else None,
        n_eff=float(n) if sem is not None else None,
        sem=sem,
        naive_sem=sem,
        warnings=[],
    )


def _stub_replicas(count: int) -> dict[str, Any] | None:
    if count < 2:
        return None
    return dict(
        count=count,
        common_start_step=0,
        common_n=16,
        rhat_bulk=1.002,
        rhat_folded=1.003,
        rhat=1.003,
        warnings=[],
    )


def _fake_sampling_module() -> SimpleNamespace:
    def _diagnose(paths: list[Path], column: str = "potential_energy", **kw: Any) -> dict[str, Any]:
        runs = [
            _stub_run(p, [-1.0 + 0.4 * i + 0.01 * (k % 3) for k in range(16)], sem=0.05 + 0.01 * i)
            for i, p in enumerate(paths)
        ]
        return {
            "column": column,
            "detect": bool(kw.get("detect", True)),
            "pymbar_version": "4.0.3",
            "runs": runs,
            "replicas": _stub_replicas(len(runs)),
            **_reference_ensemble(runs),
        }

    def _diagnose_bundle(
        thermo_paths: list[Path],
        order_paths: list[Path],
        *,
        thermo_columns: tuple[str, ...] = ("potential_energy", "temperature"),
        detect: bool = True,
        **_kw: Any,
    ) -> dict[str, Any]:
        observables: dict[str, dict[str, Any]] = {}
        for col in thermo_columns:
            base = -1.5 if col == "potential_energy" else 0.9
            runs = [
                _stub_run(p, [base + 0.3 * i for _ in range(16)], sem=0.04 + 0.01 * i)
                for i, p in enumerate(thermo_paths)
            ]
            observables[col] = {
                "column": col,
                "source": "thermo",
                "detect": detect,
                "runs": runs,
                "replicas": _stub_replicas(len(runs)),
                **_reference_ensemble(runs),
            }
        q6_runs = [
            _stub_run(p, [0.40 + 0.06 * i for _ in range(16)], sem=0.02 + 0.005 * i)
            for i, p in enumerate(order_paths)
        ]
        observables["mean_q6"] = {
            "column": "mean_q6",
            "source": "order",
            "dimensions": 3,
            "detect": detect,
            "runs": q6_runs,
            "replicas": _stub_replicas(len(q6_runs)),
            "qualified_fraction_min": 1.0,
            "qualified_fraction_max": 1.0,
            **_reference_ensemble(q6_runs),
        }
        primary = observables["potential_energy"]
        return {
            "column": primary["column"],
            "detect": primary["detect"],
            "pymbar_version": "4.0.3",
            "runs": primary["runs"],
            "replicas": primary["replicas"],
            "ensemble_mean": primary["ensemble_mean"],
            "ensemble_sem": primary["ensemble_sem"],
            "within_chain_sem": primary["within_chain_sem"],
            "observables": observables,
        }

    return SimpleNamespace(
        MIN_SAMPLES=8,
        THERMO_COLUMNS=("potential_energy", "temperature"),
        ORDER_COLUMNS_2D=("mean_abs_psi6", "global_psi6"),
        ORDER_COLUMNS_3D=("mean_q6", "global_q6"),
        diagnose=_diagnose,
        diagnose_bundle=_diagnose_bundle,
    )


def _manifest(
    study_kind: str,
    name: str,
    seeds: list[int],
    conditions: list[dict[str, Any]],
    artifacts: dict[str, str],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    return dict(
        schema="hive-study/2",
        study_kind=study_kind,
        name=name,
        backend="cpu",
        seeds=seeds,
        steps=150,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[],
        conditions=conditions,
        artifacts=artifacts,
        diagnostics=diagnostics,
    )


def _mcp_run(seed: int, mean: float, sem: float | None, *, file: str | None = None) -> dict[str, Any]:
    row: dict[str, Any] = dict(
        n=32,
        t0_step=0,
        retained=32,
        mean=mean,
        g=1.5 if sem is not None else None,
        n_eff=21.3 if sem is not None else None,
        sem=sem,
        naive_sem=sem,
        warnings=[] if sem is not None else ["constant"],
    )
    row["file" if file is not None else "seed"] = file if file is not None else seed
    return row


class DiagnoseBundleEnsembleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_sweep(self, name: str) -> Path:
        folder = self.root / name
        folder.mkdir()
        seeds = [17, 42]
        for s in seeds:
            rows = ["step,time,potential_energy"] + [
                f"{i * 10},{i * 0.1:.2f},{-1.0 + 0.01 * s + 0.02 * (i % 3):.4f}" for i in range(16)
            ]
            (folder / f"run_c000_s{s}_thermo.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        _write_json(folder / "sweep_summary.json", {"conditions": []})
        (folder / "sweep_table.csv").write_text("condition_index\n0\n", encoding="utf-8")
        cond = {
            "condition_index": 0,
            "params": {"temperature": 1.0},
            "thermo_files": [f"run_c000_s{s}_thermo.csv" for s in seeds],
        }
        artifacts = {
            "sweep_summary": "sweep_summary.json",
            "sweep_table": "sweep_table.csv",
            "ro_crate": "ro-crate-metadata.json",
        }
        _write_json(
            folder / "manifest.json",
            _manifest("sweep", name, seeds, [cond], artifacts, {"status": "unavailable"}),
        )
        _seal(folder, name=name, description="Sweep fixture.")
        return folder

    def _make_lab(self, name: str) -> Path:
        folder = self.root / name
        folder.mkdir()
        seeds = [17, 42]
        rows = ["condition,seed,step,time,potential_per_site"] + [
            f"0,{s},{i * 10},{i * 0.1:.2f},{-0.8 + 0.01 * s + 0.01 * (i % 3):.4f}"
            for s in seeds
            for i in range(16)
        ]
        (folder / "samples.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        _write_json(folder / "study.json", {"conditions": []})
        for fname, text in (
            ("summary.csv", "condition_index\n0\n"),
            ("sites.csv", "site\n0\n"),
            ("modes.csv", "mode\n0\n"),
            ("index.html", "<html></html>\n"),
        ):
            (folder / fname).write_text(text, encoding="utf-8")
        artifacts = {
            "study_json": "study.json",
            "summary_csv": "summary.csv",
            "samples_csv": "samples.csv",
            "ro_crate": "ro-crate-metadata.json",
        }
        conds = [{"condition_index": 0, "params": {"temperature": 1.0}}]
        _write_json(
            folder / "manifest.json",
            _manifest("lab", name, seeds, conds, artifacts, {"status": "unavailable"}),
        )
        _seal(folder, name=name, description="Lab fixture.")
        return folder

    def _make_research(self, name: str) -> Path:
        folder = self.root / name
        folder.mkdir()
        seeds = [17, 42]
        (folder / "config.yml").write_text("simulation:\n  dt: 0.01\n", encoding="utf-8")
        (folder / "index.html").write_text("<html></html>\n", encoding="utf-8")
        for s in seeds:
            t_rows = ["step,time,potential_energy,temperature"] + [
                f"{i * 10},{i * 0.1:.2f},{-1.5 + 0.01 * s:.4f},{0.9 + 0.005 * s:.4f}" for i in range(16)
            ]
            o_rows = ["step,time,dimensions,qualified_fraction,mean_q6"] + [
                f"{i * 10},{i * 0.1:.2f},3,1.0,{0.40 + 0.001 * s:.4f}" for i in range(16)
            ]
            (folder / f"seed-{s}.csv").write_text("\n".join(t_rows) + "\n", encoding="utf-8")
            (folder / f"seed-{s}-order.csv").write_text("\n".join(o_rows) + "\n", encoding="utf-8")
            (folder / f"seed-{s}-sk.csv").write_text(
                "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n", encoding="utf-8"
            )
        conds = [{"condition_index": 0, "params": {}}]
        artifacts = {"ro_crate": "ro-crate-metadata.json"}
        _write_json(
            folder / "manifest.json",
            _manifest("research", name, seeds, conds, artifacts, {"status": "unavailable"}),
        )
        _seal(folder, name=name, description="Research fixture.")
        return folder

    def test_diagnose_bundle_writes_ensemble_fields_for_sweep_lab_and_research(self) -> None:
        fake_sampling = _fake_sampling_module()
        sweep_dir = self._make_sweep("sweep-ens")
        lab_dir = self._make_lab("lab-ens")
        res_dir = self._make_research("research-ens")

        with patch.dict(sys.modules, {"sampling": fake_sampling}):
            sweep_doc = diagnose_bundle(sweep_dir)
            lab_doc = diagnose_bundle(lab_dir)
            res_doc = diagnose_bundle(res_dir)

        for label, doc, folder in (
            ("sweep", sweep_doc, sweep_dir),
            ("lab", lab_doc, lab_dir),
            ("research", res_doc, res_dir),
        ):
            with self.subTest(study_kind=label):
                verify(folder)
                disk_doc = json.loads((folder / "diagnostics.json").read_text(encoding="utf-8"))
                cond = disk_doc["conditions"][0]
                expected = _reference_ensemble(cond["runs"])
                for key in ("ensemble_mean", "ensemble_sem", "within_chain_sem"):
                    self.assertIn(key, cond)
                    self.assertIsNotNone(cond[key])
                    self.assertAlmostEqual(cond[key], expected[key], places=12)
                    self.assertAlmostEqual(doc["conditions"][0][key], expected[key], places=12)
        for key in ("ensemble_mean", "ensemble_sem", "within_chain_sem"):
            self.assertAlmostEqual(res_doc[key], res_doc["conditions"][0][key], places=12)


@unittest.skipUnless(os.name == "posix", "MCP dir_fd requires POSIX")
class MCPEnsembleFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_v2_with_diag(
        self,
        name: str,
        seeds: list[int],
        conditions: list[dict[str, Any]],
        *,
        observables: dict[str, Any] | None = None,
        study_kind: str = "sweep",
    ) -> Path:
        folder = self.root / name
        folder.mkdir()
        diag: dict[str, Any] = {
            "schema": "hive-diagnostics/2",
            "study_kind": study_kind,
            "column": "potential_energy",
            "detect": False,
            "engine": "native",
            "pymbar_version": None,
            "conditions": conditions,
        }
        if observables is not None:
            diag["observables"] = observables
        _write_json(folder / "diagnostics.json", diag)
        artifacts = {"diagnostics": "diagnostics.json", "ro_crate": "ro-crate-metadata.json"}
        if study_kind == "sweep":
            _write_json(folder / "sweep_summary.json", {"conditions": []})
            (folder / "sweep_table.csv").write_text("condition_index\n0\n", encoding="utf-8")
            artifacts.update({"sweep_summary": "sweep_summary.json", "sweep_table": "sweep_table.csv"})
        elif study_kind == "research":
            (folder / "config.yml").write_text("simulation:\n  dt: 0.01\n", encoding="utf-8")
            (folder / "index.html").write_text("<html></html>\n", encoding="utf-8")
            for s in seeds:
                for suf, txt in (
                    (".csv", "step,time,potential_energy\n0,0.0,-1.0\n"),
                    ("-order.csv", "step,time,dimensions,qualified_fraction,mean_q6\n"),
                    ("-sk.csv", "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n"),
                ):
                    (folder / f"seed-{s}{suf}").write_text(txt, encoding="utf-8")
        m_conds = [{"condition_index": c["condition_index"], "params": c["params"]} for c in conditions]
        diag_meta = {"status": "available", "file": "diagnostics.json", "column": "potential_energy"}
        _write_json(
            folder / "manifest.json", _manifest(study_kind, name, seeds, m_conds, artifacts, diag_meta)
        )
        _seal(folder, name=name, description="MCP ensemble fixture.")
        return folder

    def test_mcp_reads_explicit_fields_and_falls_back_on_legacy_v2(self) -> None:
        runs_multi = [_mcp_run(17, -1.2, 0.06), _mcp_run(42, -0.8, 0.08)]
        runs_missing = [_mcp_run(17, -1.2, 0.06), _mcp_run(42, -0.8, None)]
        rep = _stub_replicas(2)
        assert rep is not None
        c0_base = {"condition_index": 0, "params": {"temperature": 1.0}, "runs": runs_multi, "replicas": rep}
        c1_base = {
            "condition_index": 1,
            "params": {"temperature": 1.5},
            "runs": runs_missing,
            "replicas": rep,
        }
        legacy_dir = self._make_v2_with_diag("legacy-v2", [17, 42], [c0_base, c1_base])
        legacy_before = (legacy_dir / "diagnostics.json").read_bytes()
        self._make_v2_with_diag(
            "new-v2",
            [17, 42],
            [
                c0_base | {"ensemble_mean": -1.0, "ensemble_sem": 0.25, "within_chain_sem": 0.05},
                c1_base | {"ensemble_mean": -1.0, "ensemble_sem": 0.2, "within_chain_sem": None},
            ],
        )
        self._make_v2_with_diag(
            "single-v2",
            [17],
            [{"condition_index": 0, "params": {}, "runs": [runs_multi[0]], "replicas": None}],
        )

        with _directory(self.root) as root_fd:
            legacy = sampling_diagnostics_data(root_fd, "legacy-v2")
            c0, c1 = legacy["conditions"]
            self.assertAlmostEqual(c0["ensemble_mean"], -1.0, places=12)
            self.assertAlmostEqual(c0["ensemble_sem"], 0.2, places=12)
            self.assertAlmostEqual(c0["within_chain_sem"], math.hypot(0.06, 0.08) / 2, places=12)
            self.assertAlmostEqual(c1["ensemble_mean"], -1.0, places=12)
            self.assertAlmostEqual(c1["ensemble_sem"], 0.2, places=12)
            self.assertIsNone(c1["within_chain_sem"])
            self.assertEqual((legacy_dir / "diagnostics.json").read_bytes(), legacy_before)
            verify(legacy_dir)

            new = sampling_diagnostics_data(root_fd, "new-v2")
            self.assertAlmostEqual(new["conditions"][0]["ensemble_sem"], 0.25, places=12)
            self.assertAlmostEqual(new["conditions"][0]["within_chain_sem"], 0.05, places=12)
            self.assertIsNone(new["conditions"][1]["within_chain_sem"])

            single = sampling_diagnostics_data(root_fd, "single-v2")
            self.assertAlmostEqual(single["conditions"][0]["ensemble_mean"], -1.2, places=12)
            self.assertIsNone(single["conditions"][0]["ensemble_sem"])
            self.assertAlmostEqual(single["conditions"][0]["within_chain_sem"], 0.06, places=12)

    def test_mcp_column_selection_and_validation_rejects_bad_ensemble_fields(self) -> None:
        runs_temp = [_mcp_run(17, 0.9, 0.03, file="seed-17.csv"), _mcp_run(42, 1.1, 0.04, file="seed-42.csv")]
        cond_runs = [_mcp_run(17, 0.9, 0.03), _mcp_run(42, 1.1, 0.04)]
        rep = _stub_replicas(2)
        assert rep is not None
        obs_entry = {
            "column": "temperature",
            "source": "thermo",
            "detect": False,
            "runs": runs_temp,
            "replicas": rep,
            "ensemble_mean": 1.0,
            "ensemble_sem": 0.1,
            "within_chain_sem": 0.025,
        }
        self._make_v2_with_diag(
            "obs-v2",
            [17, 42],
            [{"condition_index": 0, "params": {}, "runs": cond_runs, "replicas": rep}],
            observables={"temperature": obs_entry},
            study_kind="research",
        )
        bad_dir = self._make_v2_with_diag(
            "bad-v2",
            [17, 42],
            [
                {
                    "condition_index": 0,
                    "params": {},
                    "runs": cond_runs,
                    "replicas": rep,
                    "ensemble_mean": 1.0,
                    "ensemble_sem": 0.1,
                    "within_chain_sem": 0.025,
                }
            ],
        )

        with _directory(self.root) as root_fd:
            selected = sampling_diagnostics_data(root_fd, "obs-v2", column="temperature")
            c0 = selected["conditions"][0]
            self.assertAlmostEqual(c0["ensemble_mean"], 1.0, places=12)
            self.assertAlmostEqual(c0["ensemble_sem"], 0.1, places=12)
            self.assertAlmostEqual(c0["within_chain_sem"], 0.025, places=12)

            diag_path = bad_dir / "diagnostics.json"
            original = diag_path.read_text(encoding="utf-8")
            for field in ("ensemble_mean", "ensemble_sem", "within_chain_sem"):
                for bad_value in (True, "not-a-number"):
                    parsed = json.loads(original)
                    parsed["conditions"][0][field] = bad_value
                    diag_path.write_text(json.dumps(parsed), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        sampling_diagnostics_data(root_fd, "bad-v2")
                for bad_token in ("NaN", "Infinity"):
                    parsed = json.loads(original)
                    parsed["conditions"][0][field] = 0.123456
                    diag_path.write_text(
                        json.dumps(parsed).replace("0.123456", bad_token, 1), encoding="utf-8"
                    )
                    with self.assertRaises(ValueError):
                        sampling_diagnostics_data(root_fd, "bad-v2")
            diag_path.write_text(original, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
