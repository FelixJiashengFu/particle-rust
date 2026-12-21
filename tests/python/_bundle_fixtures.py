"""Shared sealed and unsealed study bundle fixtures for Python unit tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import research
import research_report


def make_sealed_research_bundle(root: Path, name: str, *, schema: str = "hive-study/2") -> Path:
    """Create a minimal valid sealed hive-study/2 or hive-research/1 research bundle."""
    bundle = root / name
    bundle.mkdir()
    seeds = [17, 42]
    (bundle / "config.yml").write_text("simulation:\n  steps: 40\n", encoding="utf-8")
    for seed in seeds:
        (bundle / f"seed-{seed}.csv").write_text(
            "step,time,potential_energy\n0,0,-1.0\n10,0.1,-1.1\n20,0.2,-1.05\n",
            encoding="utf-8",
        )
        (bundle / f"seed-{seed}-order.csv").write_text(
            "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
            "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6\n"
            "0,0,2,10,1.25,3,10,1,4,0.82,0.41\n"
            "10,0.1,2,10,1.25,3,10,1,4,0.85,0.44\n",
            encoding="utf-8",
        )
        (bundle / f"seed-{seed}-sk.csv").write_text(
            "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.1,0.2,0.15,3,2,10,2,1.42\n",
            encoding="utf-8",
        )
        seed_json = {
            "schema_version": "hive-run/1",
            "backend": "cpu",
            "step": 20,
            "sim_time": 0.2,
            "particle_count": 10,
            "is_3d": False,
            "box_size": [10.0, 10.0],
            "boundary": "periodic",
            "integrator": "velocity_verlet",
            "thermostat": "none",
            "provenance": {
                "schema_version": "hive-run/1",
                "app_version": "0.12.1",
                "seed": seed,
                "dt": 0.01,
                "backend": "cpu",
                "annealing": False,
            },
            "caveats": {"canonical_fluctuations": True, "omitted_observables": []},
        }
        (bundle / f"seed-{seed}.json").write_text(json.dumps(seed_json), encoding="utf-8")

    runs = [
        {
            "seed": seed,
            "file": f"seed-{seed}.csv",
            "n": 3,
            "t0_step": 0,
            "retained": 3,
            "mean": -1.05,
            "g": 1.0,
            "n_eff": 3.0,
            "sem": 0.02,
            "naive_sem": 0.02,
            "warnings": [],
        }
        for seed in seeds
    ]
    replicas = {
        "count": 2,
        "common_start_step": 0,
        "common_n": 3,
        "rhat": 1.001,
        "rhat_bulk": 1.001,
        "rhat_folded": 1.001,
        "warnings": [],
    }
    diagnostics: dict[str, Any] = {
        "column": "potential_energy",
        "detect": True,
        "runs": runs,
        "replicas": replicas,
    }
    if schema == "hive-study/2":
        diagnostics["schema"] = "hive-diagnostics/2"
        diagnostics["study_kind"] = "research"
        diagnostics["conditions"] = [{"condition_index": 0, "params": {}, "runs": runs, "replicas": replicas}]
        manifest: dict[str, Any] = {
            "schema": "hive-study/2",
            "study_kind": "research",
            "name": f"Study {name}",
            "seeds": seeds,
            "steps": 20,
            "backend": "cpu",
            "units": "reduced",
            "binary_version": "0.12.1",
            "config_sha256": research.sha256(bundle / "config.yml"),
            "parameter_axes": [],
            "conditions": [
                {
                    "condition_index": 0,
                    "params": {},
                    "run_files": [f"seed-{s}.json" for s in seeds],
                    "thermo_files": [f"seed-{s}.csv" for s in seeds],
                    "config_file": "config.yml",
                }
            ],
            "artifacts": {
                "diagnostics": "diagnostics.json",
                "report_html": "index.html",
                "ro_crate": "ro-crate-metadata.json",
            },
            "diagnostics": {"status": "available", "file": "diagnostics.json", "column": "potential_energy"},
            "openmm_passed": None,
        }
    else:
        manifest = {
            "schema": "hive-research/1",
            "seeds": seeds,
            "steps": 20,
            "backend": "cpu",
            "cutoff": 1.25,
            "thermo_every": 10,
            "xyz_every": 10,
            "units": "reduced",
            "config_sha256": research.sha256(bundle / "config.yml"),
            "openmm_passed": None,
        }

    (bundle / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    research_report.write_report(bundle, lang="en")
    research._seal(bundle, name=f"Study {name}")
    research.verify(bundle)
    return bundle


def make_sweep_bundle(
    root: Path,
    name: str,
    *,
    with_diagnostics: bool = False,
    seeds: list[int] | None = None,
    observables_by_cond: dict[int, dict[str, Any]] | None = None,
) -> Path:
    folder = root / name
    folder.mkdir()
    default_seeds = seeds is None
    seed_list = [17, 42, 73] if default_seeds else list(seeds)  # type: ignore[arg-type]
    raw_cond_vals = [
        (0, 1.0, [10.0, 20.0, 30.0]),
        (1, 2.0, [11.0, 22.0, 33.0]),
        (2, 3.0, [15.0, 25.0, 35.0]),
    ]
    cond_vals = [(idx, val, metrics[: len(seed_list)]) for idx, val, metrics in raw_cond_vals]
    conditions_summary: list[dict[str, Any]] = []
    conditions_manifest: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    for idx, val, metrics in cond_vals:
        params = {"simulation.targetVelocity": val}
        run_files: list[str] = []
        thermo_files: list[str] = []
        for seed, metric_val in zip(seed_list, metrics, strict=True):
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            run_files.append(rfile)
            thermo_files.append(tfile)
            runs.append(dict(condition_index=idx, seed=seed, file=rfile, wall_seconds=0.1))
            run_doc = dict(
                step=40,
                provenance=dict(seed=seed, overrides=dict(params={"simulation.count": 32, **params})),
                statistics=dict(thermo=dict(potential=dict(mean=metric_val))),
            )
            (folder / rfile).write_text(json.dumps(run_doc), encoding="utf-8")
            (folder / tfile).write_text("step,time,potential_energy\n0,0,-1.0\n", encoding="utf-8")
        mean_val = sum(metrics) / len(metrics)
        if observables_by_cond is not None:
            observables: dict[str, Any] = observables_by_cond[idx]
        elif default_seeds:
            observables = {"statistics.thermo.potential.mean": dict(mean=mean_val, std=1.0, sem=0.5)}
        else:
            observables = {
                "statistics.thermo.potential.mean": dict(
                    n=len(metrics),
                    mean=mean_val,
                    std=1.0 if len(metrics) >= 2 else None,
                    sem=0.5 if len(metrics) >= 2 else None,
                    min=min(metrics),
                    max=max(metrics),
                )
            }
        conditions_summary.append(
            dict(
                condition_index=idx,
                params=params,
                n_seeds=len(seed_list),
                run_files=run_files,
                observables=observables,
            )
        )
        conditions_manifest.append(
            dict(condition_index=idx, params=params, run_files=run_files, thermo_files=thermo_files)
        )

    sweep_summary = dict(
        name="Sweep Study",
        backend="gpu",
        steps=40,
        seeds=seed_list,
        fixed_overrides={"simulation.count": 32},
        axes=[dict(path="simulation.targetVelocity", values=[1.0, 2.0, 3.0])],
        total_runs=len(runs),
        wall_seconds=1.2,
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(sweep_summary), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,3\n1,3\n2,3\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )

    diag_status: dict[str, Any] = dict(status="unavailable", file=None)
    diag_artifact: str | None = None
    if with_diagnostics:
        diag_doc = dict(
            schema="hive-diagnostics/2",
            study_kind="sweep",
            column="potential_energy",
            detect=True,
            pymbar_version="4.0.3",
            conditions=[
                dict(
                    condition_index=idx,
                    params={"simulation.targetVelocity": val},
                    runs=[
                        dict(
                            seed=seed,
                            file=f"run_c{idx:03}_s{seed}_thermo.csv",
                            n=20,
                            t0_step=4,
                            retained=16,
                            mean=-1.0,
                            g=1.5,
                            n_eff=10.6,
                            sem=0.05,
                            naive_sem=0.04,
                            warnings=["low_effective_count"],
                        )
                        for seed in seed_list
                    ],
                    replicas=dict(
                        count=3,
                        common_start_step=4,
                        common_n=16,
                        rhat=1.005,
                        rhat_bulk=1.004,
                        rhat_folded=1.005,
                        warnings=[],
                    ),
                )
                for idx, val, _ in cond_vals
            ],
        )
        (folder / "diagnostics.json").write_text(json.dumps(diag_doc), encoding="utf-8")
        diag_status = dict(status="available", file="diagnostics.json", column="potential_energy")
        diag_artifact = "diagnostics.json"

    manifest = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name="Sweep Study",
        backend="gpu",
        seeds=seed_list,
        steps=40,
        units="reduced",
        binary_version="0.10.0",
        parameter_axes=[dict(path="simulation.targetVelocity", values=[1.0, 2.0, 3.0])],
        conditions=conditions_manifest,
        artifacts=dict(
            sweep_summary="sweep_summary.json",
            sweep_table="sweep_table.csv",
            diagnostics=diag_artifact,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=diag_status,
        openmm_passed=None,
        note="do not expose this",
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_lab_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    (folder / "study.json").write_text(
        json.dumps({"version": "0.10.0", "name": "Graphene"}), encoding="utf-8"
    )
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem\n"
        "0,4,angle_rms_deg,3,6.0,0.2,,\n"
        "1,65,angle_rms_deg,3,2.0,0.1,-4.0,0.1\n",
        encoding="utf-8",
    )
    (folder / "samples.csv").write_text(
        "condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site\n"
        "0,4,17,10,0.1,10,10,5.0,-1.0\n"
        "0,4,17,20,0.2,10,10,7.0,-1.0\n"
        "0,4,42,10,0.1,10,10,5.5,-1.1\n"
        "0,4,42,20,0.2,10,10,6.5,-1.1\n"
        "0,4,73,10,0.1,10,10,6.0,-1.2\n"
        "0,4,73,20,0.2,10,10,6.0,-1.2\n"
        "1,65,17,10,0.1,10,10,1.5,-1.5\n"
        "1,65,17,20,0.2,10,10,2.5,-1.5\n"
        "1,65,42,10,0.1,10,10,1.5,-1.6\n"
        "1,65,42,20,0.2,10,10,2.5,-1.6\n"
        "1,65,73,10,0.1,10,10,2.0,-1.7\n"
        "1,65,73,20,0.2,10,10,2.0,-1.7\n",
        encoding="utf-8",
    )
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Graphene",
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.10.0",
        parameter_axes=[dict(path="interactions.stillinger_weber.lambda", values=[4.0, 65.0])],
        conditions=[
            dict(
                condition_index=0,
                params={"interactions.stillinger_weber.lambda": 4.0},
                config_file="condition-00.yml",
            ),
            dict(
                condition_index=1,
                params={"interactions.stillinger_weber.lambda": 65.0},
                config_file="condition-01.yml",
            ),
        ],
        artifacts=dict(
            study_json="study.json",
            summary_csv="summary.csv",
            samples_csv="samples.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_sealed_sweep_bundle(root: Path, name: str) -> Path:
    folder = make_sweep_bundle(root, name)
    for run_path in sorted(folder.glob("run_c*_s*.json")):
        doc = json.loads(run_path.read_text(encoding="utf-8"))
        seed = doc["provenance"]["seed"]
        run_doc = {
            "schema_version": "hive-run/1",
            "backend": "gpu",
            "step": doc["step"],
            "sim_time": 0.4,
            "particle_count": 32,
            "is_3d": False,
            "box_size": [10.0, 10.0],
            "boundary": "periodic",
            "integrator": "velocity_verlet",
            "thermostat": "none",
            "provenance": {
                "schema_version": "hive-run/1",
                "app_version": "0.12.1",
                "seed": seed,
                "dt": 0.01,
                "backend": "gpu",
                "annealing": False,
            },
            "caveats": {"canonical_fluctuations": True, "omitted_observables": []},
        }
        run_path.write_text(json.dumps(run_doc), encoding="utf-8")
    research._seal(folder, name="Sweep Study", overwrite=True)
    research.verify(folder)
    return folder


def make_sealed_lab_bundle(root: Path, name: str) -> Path:
    folder = make_lab_bundle(root, name)
    (folder / "sites.csv").write_text("condition,seed,step,site\n0,17,10,0\n", encoding="utf-8")
    (folder / "modes.csv").write_text(
        "condition,seed,step,h,k,l,kx,ky,kz,s_k\n0,17,10,1,0,0,0.1,0,0,1.0\n", encoding="utf-8"
    )
    (folder / "index.html").write_text(
        '<!doctype html><html lang="en"><body>Lab</body></html>\n', encoding="utf-8"
    )
    research._seal(folder, name="Graphene", overwrite=True)
    research.verify(folder)
    return folder


def make_sealed_zao_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "molecule.json").write_text(json.dumps({"name": "water", "conformers": 1}), encoding="utf-8")
    (folder / "energies.csv").write_text("conformer,energy_kcal_mol\n1,-10.0\n", encoding="utf-8")
    (folder / "ensemble.sdf").write_text(
        "water\n\n\n  0  0  0  0  0  0            999 V2000\nM  END\n$$$$\n", encoding="utf-8"
    )
    (folder / "conformer-01.xyz").write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
    manifest = dict(
        schema="hive-study/2",
        study_kind="zao",
        name="ZAO Water",
        backend="zao",
        seeds=[17],
        steps=0,
        units="physical",
        length_unit="angstrom",
        energy_unit="kcal/mol",
        binary_version="0.12.1",
        parameter_axes=[],
        conditions=[],
        artifacts=dict(
            molecule_json="molecule.json",
            energies_csv="energies.csv",
            ensemble_sdf="ensemble.sdf",
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    research._seal(folder, name="ZAO Water", overwrite=True)
    research.verify(folder)
    return folder
