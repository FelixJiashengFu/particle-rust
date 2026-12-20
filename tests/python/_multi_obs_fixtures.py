"""Shared fixtures and assertions for multi-condition, multi-observable sweep/lab diagnostics tests."""

from __future__ import annotations

import csv
import json
import math
import unittest
from pathlib import Path
from typing import Any

from research import _seal, diagnose_bundle, verify


def make_v1_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    metadata = dict(
        schema="hive-research/1",
        steps=100,
        backend="cpu",
        cutoff=1.25,
        seeds=[7],
        thermo_every=2,
        xyz_every=10,
        note="do not return this",
        openmm_passed=False,
        units="reduced",
        config_sha256="a" * 64,
    )
    (folder / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    diagnostics = dict(
        column="temperature",
        detect=True,
        replicas=None,
        runs=[
            dict(
                file="seed-7.csv",
                n=51,
                retained=32,
                t0_step=38,
                mean=1,
                g=2,
                n_eff=16,
                sem=0.02,
                naive_sem=0.014,
                warnings=["low_effective_count"],
            )
        ],
    )
    (folder / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    (folder / "seed-7.csv").write_text("step,time,temperature\n0,0,1\n", encoding="utf-8")
    (folder / "seed-7-order.csv").write_text(
        "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
        "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6\n"
        "0,0,2,10,1.25,3,0,0,0.8,,\n10,0.1,2,10,1.25,3,10,1,4,0.82,0.41\n",
        encoding="utf-8",
    )
    (folder / "seed-7-sk.csv").write_text(
        "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.1,0.2,0.15,3,11,10,2,1.42\n",
        encoding="utf-8",
    )
    return folder


def stub_diagnose(paths, column="potential_energy", *, start_step=0, stop_step=None, detect=True):
    return dict(
        column=column,
        detect=detect,
        pymbar_version="4.0.3",
        runs=[
            dict(
                file=Path(p).name,
                n=10,
                first_step=0,
                last_step=40,
                step_stride=4,
                time_stride=0.01,
                nskip=1,
                t0_index=1,
                t0_step=4,
                retained=9,
                mean=-1.0,
                fast_g=False,
                g=1.2,
                n_eff=7.5,
                sem=0.02,
                naive_sem=0.018,
                warnings=["low_effective_count"],
            )
            for p in paths
        ],
        replicas=dict(
            count=len(paths),
            common_start_step=4,
            common_n=9,
            rhat_bulk=1.005,
            rhat_folded=1.004,
            rhat=1.005,
            warnings=[],
        ),
    )


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def make_synthetic_sweep_bundle(root: Path, name: str = "synth-sweep") -> Path:
    bundle = root / name
    bundle.mkdir(parents=True, exist_ok=True)
    seeds = [17, 42]
    conditions = []
    for c_idx, vel in enumerate((1.0, 2.0)):
        run_files, thermo_files = [], []
        for seed in seeds:
            rf = f"run_c{c_idx:03}_s{seed}.json"
            tf = f"run_c{c_idx:03}_s{seed}_thermo.csv"
            run_files.append(rf)
            thermo_files.append(tf)
            _write_json(bundle / rf, {"seed": seed, "condition_index": c_idx})
            with (bundle / tf).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(
                    [
                        "step",
                        "time",
                        "potential_energy",
                        "temperature",
                        "pressure",
                        "kinetic_energy",
                        "total_energy",
                    ]
                )
                for i in range(16):
                    osc = 0.05 * math.sin(i * 0.7 + seed * 0.1 + c_idx)
                    pe = -1.5 - 0.2 * c_idx + osc
                    temp = 0.8 + 0.3 * c_idx + 0.04 * math.cos(i * 0.6 + seed * 0.1)
                    pres = 0.5 + 0.1 * c_idx + 0.03 * osc
                    ke = 1.2 * temp
                    writer.writerow([i * 4, f"{i * 0.01:.8f}", pe, temp, pres, ke, pe + ke])
        conditions.append(
            {
                "condition_index": c_idx,
                "params": {"simulation.targetVelocity": vel},
                "run_files": run_files,
                "thermo_files": thermo_files,
            }
        )
    _write_json(bundle / "sweep_summary.json", {"conditions": conditions})
    (bundle / "sweep_table.csv").write_text("condition_index\n0\n1\n", encoding="utf-8")
    _write_json(
        bundle / "manifest.json",
        {
            "schema": "hive-study/2",
            "study_kind": "sweep",
            "name": "Synthetic sweep",
            "backend": "cpu",
            "seeds": seeds,
            "steps": 60,
            "units": "reduced",
            "binary_version": "0.12.1",
            "parameter_axes": [{"path": "simulation.targetVelocity", "values": [1.0, 2.0]}],
            "conditions": conditions,
            "artifacts": {
                "sweep_summary": "sweep_summary.json",
                "sweep_table": "sweep_table.csv",
                "diagnostics": None,
                "ro_crate": "ro-crate-metadata.json",
            },
            "diagnostics": {"status": "unavailable", "file": None},
            "openmm_passed": None,
        },
    )
    _seal(bundle, name="Synthetic sweep", description="Synthetic multi-condition sweep.")
    return bundle


def make_synthetic_lab_bundle(root: Path, name: str = "synth-lab", *, incomplete_d2: bool = True) -> Path:
    bundle = root / name
    bundle.mkdir(parents=True, exist_ok=True)
    seeds = [17, 42]
    conditions = []
    for c_idx, val in enumerate((4.0, 28.0)):
        cfg_name = f"condition-{c_idx:02}.yml"
        (bundle / cfg_name).write_text("simulation:\n  count: 8\n", encoding="utf-8")
        conditions.append(
            {
                "condition_index": c_idx,
                "params": {"simulation.targetVelocity": val},
                "config_file": cfg_name,
            }
        )
    with (bundle / "samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "condition",
                "value",
                "seed",
                "step",
                "time",
                "centers",
                "fitted",
                "coordination",
                "mismatch_percent",
                "distance",
                "distance_sd",
                "angle_rms_deg",
                "shift_rms",
                "d2_min",
                "temperature",
                "potential_per_site",
            ]
        )
        for c_idx, val in enumerate((4.0, 28.0)):
            for seed in seeds:
                for i in range(16):
                    osc = 0.03 * math.sin(i * 0.65 + seed * 0.1 + c_idx)
                    d2_val: str | float = (
                        "" if (incomplete_d2 and c_idx == 1 and i == 0) else 0.1 + 0.01 * osc
                    )
                    writer.writerow(
                        [
                            c_idx,
                            val,
                            seed,
                            i * 4,
                            f"{i * 0.01:.8f}",
                            8,
                            8,
                            3.0 + osc,
                            1.0 + 0.5 * osc,
                            1.4 + 0.02 * osc,
                            0.05 + 0.01 * osc,
                            2.5 + 0.1 * osc,
                            0.08 + 0.01 * osc,
                            d2_val,
                            0.7 + 0.2 * c_idx + 0.03 * math.cos(i * 0.5 + seed * 0.1),
                            -2.0 - 0.1 * c_idx + osc,
                        ]
                    )
    _write_json(bundle / "study.json", {"name": "Synthetic lab"})
    (bundle / "summary.csv").write_text("condition,metric\n0,potential_per_site\n", encoding="utf-8")
    (bundle / "sites.csv").write_text("condition,seed,step,id\n", encoding="utf-8")
    (bundle / "modes.csv").write_text("condition,seed,step,h,k,l,kx,ky,kz,s_k\n", encoding="utf-8")
    (bundle / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
    _write_json(
        bundle / "manifest.json",
        {
            "schema": "hive-study/2",
            "study_kind": "lab",
            "name": "Synthetic lab",
            "backend": "cpu",
            "seeds": seeds,
            "steps": 60,
            "units": "reduced",
            "binary_version": "0.12.1",
            "parameter_axes": [{"path": "simulation.targetVelocity", "values": [4.0, 28.0]}],
            "conditions": conditions,
            "artifacts": {
                "study_json": "study.json",
                "summary_csv": "summary.csv",
                "samples_csv": "samples.csv",
                "sites_csv": "sites.csv",
                "modes_csv": "modes.csv",
                "report_html": "index.html",
                "diagnostics": None,
                "ro_crate": "ro-crate-metadata.json",
            },
            "diagnostics": {"status": "unavailable", "file": None},
            "openmm_passed": None,
        },
    )
    _seal(bundle, name="Synthetic lab", description="Synthetic multi-condition lab.")
    return bundle


def assert_diagnose_sweep_and_lab_multi_observable(case: unittest.TestCase, root: Path) -> None:
    """Exercise diagnose_bundle multi-observable sweep & lab flows (including --column & skipped metrics)."""
    sweep_dir = make_synthetic_sweep_bundle(root, "multi-obs-sweep")
    sweep_diag = diagnose_bundle(sweep_dir)
    case.assertEqual(sweep_diag["schema"], "hive-diagnostics/2")
    case.assertEqual(sweep_diag["column"], "potential_energy")
    case.assertEqual(len(sweep_diag["conditions"]), 2)
    for cond in sweep_diag["conditions"]:
        obs = cond["observables"]
        for col in ("potential_energy", "temperature", "pressure", "kinetic_energy"):
            case.assertIn(col, obs)
            case.assertEqual(len(obs[col]["runs"]), 2)
            case.assertIsNotNone(obs[col]["replicas"])
    # Explicit --column keeps standard set and adds requested column
    custom_sweep = diagnose_bundle(sweep_dir, column="total_energy")
    case.assertEqual(custom_sweep["column"], "total_energy")
    case.assertIn("total_energy", custom_sweep["conditions"][0]["observables"])
    case.assertIn("temperature", custom_sweep["conditions"][0]["observables"])
    verify(sweep_dir)

    lab_dir = make_synthetic_lab_bundle(root, "multi-obs-lab", incomplete_d2=True)
    lab_diag = diagnose_bundle(lab_dir)
    case.assertEqual(lab_diag["column"], "potential_per_site")
    case.assertIn("skipped_incomplete_metric", lab_diag.get("warnings", []))
    case.assertIn("d2_min", lab_diag["conditions"][0]["observables"])
    case.assertNotIn("d2_min", lab_diag["conditions"][1]["observables"])
    for cond in lab_diag["conditions"]:
        for col in ("potential_per_site", "temperature", "coordination"):
            case.assertIn(col, cond["observables"])
    verify(lab_dir)


def assert_mcp_sweep_and_lab_multi_observable(case: unittest.TestCase, root: Path) -> None:
    """Exercise MCP sampling_diagnostics_data on multi-condition sweep/lab bundles."""
    from research_mcp import _directory, sampling_diagnostics_data

    sweep_dir = make_synthetic_sweep_bundle(root, "mcp-multi-sweep")
    lab_dir = make_synthetic_lab_bundle(root, "mcp-multi-lab", incomplete_d2=True)
    diagnose_bundle(sweep_dir)
    diagnose_bundle(lab_dir)

    with _directory(root) as root_fd:
        # 1. Sweep without column returns per-condition observables
        all_sweep = sampling_diagnostics_data(root_fd, "mcp-multi-sweep")
        case.assertEqual(all_sweep["status"], "available")
        case.assertEqual(all_sweep["column"], "potential_energy")
        case.assertEqual(len(all_sweep["conditions"]), 2)
        for cond in all_sweep["conditions"]:
            case.assertIn("temperature", cond["observables"])
            case.assertIn("pressure", cond["observables"])
            case.assertIn("kinetic_energy", cond["observables"])

        # 2. Sweep with column="temperature" projects per-condition runs & replicas
        temp_sweep = sampling_diagnostics_data(root_fd, "mcp-multi-sweep", column="temperature")
        case.assertEqual(temp_sweep["column"], "temperature")
        case.assertEqual(len(temp_sweep["conditions"]), 2)
        case.assertNotIn("observables", temp_sweep["conditions"][0])
        case.assertAlmostEqual(
            temp_sweep["conditions"][0]["runs"][0]["mean"],
            all_sweep["conditions"][0]["observables"]["temperature"]["runs"][0]["mean"],
        )
        case.assertAlmostEqual(
            temp_sweep["conditions"][1]["runs"][0]["mean"],
            all_sweep["conditions"][1]["observables"]["temperature"]["runs"][0]["mean"],
        )

        # 3. Lab with column="temperature" and without column
        all_lab = sampling_diagnostics_data(root_fd, "mcp-multi-lab")
        case.assertIn("skipped_incomplete_metric", all_lab["warnings"])
        case.assertIn("temperature", all_lab["conditions"][0]["observables"])
        case.assertIn("coordination", all_lab["conditions"][1]["observables"])
        temp_lab = sampling_diagnostics_data(root_fd, "mcp-multi-lab", column="temperature")
        case.assertEqual(temp_lab["column"], "temperature")
        case.assertEqual(len(temp_lab["conditions"]), 2)
        case.assertEqual(len(temp_lab["conditions"][1]["runs"]), 2)

        # 4. Missing observable in one condition or nonexistent column raises ValueError
        with case.assertRaises(ValueError):
            sampling_diagnostics_data(root_fd, "mcp-multi-lab", column="d2_min")
        with case.assertRaises(ValueError):
            sampling_diagnostics_data(root_fd, "mcp-multi-sweep", column="nonexistent")

        # 5. Malformed per-condition observables rejected
        diag_path = sweep_dir / "diagnostics.json"
        original = json.loads(diag_path.read_text(encoding="utf-8"))
        bad = json.loads(json.dumps(original))
        bad["conditions"][0]["observables"]["bad col!"] = bad["conditions"][0]["observables"]["temperature"]
        diag_path.write_text(json.dumps(bad), encoding="utf-8")
        with case.assertRaises(ValueError):
            sampling_diagnostics_data(root_fd, "mcp-multi-sweep")
        diag_path.write_text(json.dumps(original), encoding="utf-8")
