"""Exercise the read-only MCP server and multi-format bundle validation."""

import asyncio
import json
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths


def make_v1_bundle(root, name):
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


def _make_seed_summary_doc(seed, *, step=40, backend="gpu", params=None, potential_mean=-1.0):
    series_stats = dict(
        n=16,
        mean=0.8,
        std=0.05,
        sem=0.01,
        inefficiency=1.2,
        drift=0.0001,
        drift_err=0.001,
        span=0.2,
        min=0.7,
        max=0.9,
    )
    pot_stats = dict(series_stats, mean=potential_mean)
    return dict(
        schema_version="2",
        name="secret-name",
        backend=backend,
        step=step,
        sim_time=0.2,
        particle_count=32,
        is_3d=True,
        box_size=[6.0, 6.0, 6.0],
        boundary="Periodic",
        integrator="Langevin",
        thermostat="None",
        unexpected_key="must-not-leak",
        provenance=dict(
            schema_version="2",
            app_version="0.12.1",
            seed=seed,
            dt=0.002,
            backend=backend,
            annealing=False,
            config_path="/secret/path/config.yml",
            overrides=dict(params=params or {}),
        ),
        caveats=dict(
            canonical_fluctuations=True,
            non_canonical_reason=None,
            drift_significant=dict(
                temperature=False, kinetic=False, potential=False, total=False, pressure=False
            ),
            omitted_reason=None,
            omitted_observables=[],
        ),
        thermodynamics=dict(
            kinetic_energy=1.25,
            potential_energy=potential_mean,
            total_energy=1.25 + potential_mean,
            temperature=0.83,
            msqv=2.5,
            pressure=0.52,
            samples_recorded=20,
        ),
        statistics=dict(
            equilibration_discard=0.2,
            number_density=0.148,
            ensemble="Nvt",
            canonical_fluctuations=True,
            thermo=dict(
                temperature=series_stats,
                kinetic=series_stats,
                potential=pot_stats,
                total=series_stats,
                pressure=series_stats,
                ensemble="Nvt",
                cv_per_particle=1.5,
            ),
        ),
    )


def make_v2_research_drilldown_bundle(root, name):
    folder = root / name
    folder.mkdir()
    seeds = [7]
    (folder / "config.yml").write_text("simulation:\n  steps: 100\n", encoding="utf-8")
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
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
    (folder / "seed-7.json").write_text(
        json.dumps(_make_seed_summary_doc(7, step=100, backend="cpu", potential_mean=-2.5)),
        encoding="utf-8",
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="research",
        name="V2 Research",
        backend="cpu",
        seeds=seeds,
        steps=100,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[],
        conditions=[
            dict(
                condition_index=0,
                params={},
                run_files=["seed-7.json"],
                thermo_files=["seed-7.csv"],
                config_file="config.yml",
            )
        ],
        artifacts=dict(
            diagnostics="diagnostics.json",
            report_html="index.html",
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="available", file="diagnostics.json", column="temperature"),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_sweep_bundle(
    root,
    name,
    *,
    with_diagnostics=False,
    single_condition=False,
    seeds=None,
    observables_by_cond=None,
):
    folder = root / name
    folder.mkdir()
    default_seeds = seeds is None
    seeds = [17, 42, 73] if default_seeds else list(seeds)
    raw_cond_vals = [
        (0, 1.0, [10.0, 20.0, 30.0]),
        (1, 2.0, [11.0, 22.0, 33.0]),
        (2, 3.0, [15.0, 25.0, 35.0]),
    ]
    selected_conds = raw_cond_vals[:1] if single_condition else raw_cond_vals
    cond_vals = [(idx, val, metrics[: len(seeds)]) for idx, val, metrics in selected_conds]
    conditions_summary = []
    conditions_manifest = []
    runs = []
    for idx, val, metrics in cond_vals:
        params = {"simulation.targetVelocity": val}
        run_files = []
        thermo_files = []
        for seed, metric_val in zip(seeds, metrics, strict=True):
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            run_files.append(rfile)
            thermo_files.append(tfile)
            runs.append(dict(condition_index=idx, seed=seed, file=rfile, wall_seconds=0.1))
            run_doc = _make_seed_summary_doc(
                seed,
                step=40,
                backend="gpu",
                params={"simulation.count": 32, **params},
                potential_mean=metric_val,
            )
            (folder / rfile).write_text(json.dumps(run_doc), encoding="utf-8")
            (folder / tfile).write_text(
                f"step,time,potential_energy,temperature\n"
                f"0,0.0,{-1.0 - idx},{0.8 + 0.1 * idx}\n"
                f"10,0.1,{-1.5 - idx},{0.85 + 0.1 * idx}\n"
                f"20,0.2,{-2.0 - idx},{0.9 + 0.1 * idx}\n",
                encoding="utf-8",
            )
        mean_val = sum(metrics) / len(metrics)
        if observables_by_cond is not None:
            observables = observables_by_cond[idx]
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
                n_seeds=len(seeds),
                run_files=run_files,
                observables=observables,
            )
        )
        conditions_manifest.append(
            dict(
                condition_index=idx,
                params=params,
                run_files=run_files,
                thermo_files=thermo_files,
            )
        )

    axis_values = [v for _, v, _ in cond_vals]
    sweep_summary = dict(
        name="Sweep Study",
        backend="gpu",
        steps=40,
        seeds=seeds,
        fixed_overrides={"simulation.count": 32},
        axes=[dict(path="simulation.targetVelocity", values=axis_values)],
        total_runs=len(runs),
        wall_seconds=1.2,
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(sweep_summary), encoding="utf-8")
    table_rows = "\n".join(f"{idx},3" for idx, _, _ in cond_vals)
    (folder / "sweep_table.csv").write_text(f"condition_index,n_seeds\n{table_rows}\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )

    diag_status = dict(status="unavailable", file=None)
    diag_artifact = None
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
                        for seed in seeds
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
        seeds=seeds,
        steps=40,
        units="reduced",
        binary_version="0.10.0",
        parameter_axes=[dict(path="simulation.targetVelocity", values=axis_values)],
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


def make_lab_bundle(root, name, *, single_condition=False):
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    (folder / "study.json").write_text(
        json.dumps({"version": "0.10.0", "name": "Graphene"}), encoding="utf-8"
    )
    if single_condition:
        (folder / "summary.csv").write_text(
            "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem\n"
            "0,,angle_rms_deg,3,6.0,0.2,,\n",
            encoding="utf-8",
        )
        (folder / "samples.csv").write_text(
            "condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site\n"
            "0,,17,10,0.1,10,10,5.0,-1.0\n"
            "0,,17,20,0.2,10,10,,-1.1\n"
            "0,,42,10,0.1,10,10,5.5,-1.1\n"
            "0,,73,10,0.1,10,10,6.0,-1.2\n",
            encoding="utf-8",
        )
        axes = []
        conditions = [dict(condition_index=0, params={}, config_file="condition-00.yml")]
    else:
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
        axes = [dict(path="interactions.stillinger_weber.lambda", values=[4.0, 65.0])]
        conditions = [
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
        ]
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
        parameter_axes=axes,
        conditions=conditions,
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


def make_zao_bundle(root, name, *, with_embedding=True):
    folder = root / name
    folder.mkdir()
    (folder / "conformer-01.xyz").write_text(
        "2\nParticle/Dance | CC(=O)Oc1ccccc1C(=O)O | conformer 1 | angstrom | MMFF94s 10.50000000 kcal/mol\n"
        "H 0.0000 0.0000 0.0000\nH 0.0000 0.0000 0.7400\n",
        encoding="utf-8",
    )
    (folder / "conformer-02.xyz").write_text(
        "2\nParticle/Dance | CC(=O)Oc1ccccc1C(=O)O | conformer 2 | angstrom | MMFF94s 11.75000000 kcal/mol\n"
        "H 0.0000 0.0000 0.0000\nH 0.0000 0.0000 0.8000\n",
        encoding="utf-8",
    )
    (folder / "molecule.json").write_text(
        json.dumps(
            {
                "schema": "particle-dance/zao-1",
                "version": "0.12.1",
                "source": "ZAO Workbench",
                "smiles": "CC(=O)Oc1ccccc1C(=O)O",
                "canonical": "CC(=O)Oc1ccccc1C(=O)O",
                "atoms": 2,
                "requested": 6,
                "conformers": 2,
                "coordinates": "angstrom",
                "method": "MMFF94s",
                "energy_unit": "kcal/mol",
                "seed": 42,
                "unspecified_stereo": 0,
                "embedding_dimensions": 2 if with_embedding else None,
                "embedding_input": "SMILES (ZAO samples its own conformers)" if with_embedding else None,
                "secret": "do not expose this",
            }
        ),
        encoding="utf-8",
    )
    (folder / "energies.csv").write_text(
        "conformer,energy_kcal_mol,relative_kcal_mol,converged\n1,10.5,0.0,true\n2,11.75,1.25,true\n",
        encoding="utf-8",
    )
    (folder / "ensemble.sdf").write_text("aspirin\n$$$$\naspirin2\n$$$$\n", encoding="utf-8")
    if with_embedding:
        (folder / "embedding.csv").write_text("dimension,value\nzao0,-0.25\nzao1,0.5\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="zao",
        name="Particle/Dance · ZAO Workbench",
        backend="zao",
        seeds=[42],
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
            embedding_csv="embedding.csv" if with_embedding else None,
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
        note="do not expose this",
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_v2_research_bundle(root, name):
    folder = root / name
    folder.mkdir()
    seeds = [17, 42]
    (folder / "config.yml").write_text("simulation:\n  count: 32\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    for seed in seeds:
        (folder / f"seed-{seed}.csv").write_text(
            "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure\n"
            "0,0.0,1.2,-2.4,-1.2,0.8,2.4,0.5\n"
            "4,0.008,1.25,-2.5,-1.25,0.83,2.5,0.52\n",
            encoding="utf-8",
        )
        (folder / f"seed-{seed}-order.csv").write_text(
            "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
            "qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6\n"
            "0,0.0,3,216,1.7,3,216,1.0,12.0,0.1,0.05,0.42,0.08\n",
            encoding="utf-8",
        )
        (folder / f"seed-{seed}-sk.csv").write_text(
            "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.7,0.9,0.785,6,4,216,3,0.95\n",
            encoding="utf-8",
        )
    pe_runs = [
        dict(
            file="seed-17.csv",
            n=26,
            retained=16,
            t0_step=40,
            mean=-2.5,
            g=1.4,
            n_eff=11.4,
            sem=0.05,
            naive_sem=0.04,
            warnings=["low_effective_count"],
        ),
        dict(
            file="seed-42.csv",
            n=26,
            retained=18,
            t0_step=32,
            mean=-2.48,
            g=1.3,
            n_eff=13.8,
            sem=0.04,
            naive_sem=0.035,
            warnings=["low_effective_count"],
        ),
    ]
    pe_rep = dict(
        count=2,
        common_start_step=40,
        common_n=16,
        rhat=1.004,
        rhat_bulk=1.004,
        rhat_folded=1.002,
        warnings=[],
    )
    temp_runs = [
        dict(
            file="seed-17.csv",
            n=26,
            retained=20,
            t0_step=24,
            mean=0.81,
            g=1.2,
            n_eff=16.7,
            sem=0.01,
            naive_sem=0.009,
            warnings=[],
        ),
        dict(
            file="seed-42.csv",
            n=26,
            retained=20,
            t0_step=24,
            mean=0.82,
            g=1.1,
            n_eff=18.2,
            sem=0.01,
            naive_sem=0.009,
            warnings=[],
        ),
    ]
    temp_rep = dict(
        count=2,
        common_start_step=24,
        common_n=20,
        rhat=1.001,
        rhat_bulk=1.001,
        rhat_folded=1.000,
        warnings=[],
    )
    q6_runs = [
        dict(
            file="seed-17-order.csv",
            n=6,
            retained=6,
            t0_step=0,
            mean=0.42,
            g=None,
            n_eff=None,
            sem=None,
            naive_sem=None,
            warnings=["short_tail"],
        ),
        dict(
            file="seed-42-order.csv",
            n=6,
            retained=6,
            t0_step=0,
            mean=0.44,
            g=None,
            n_eff=None,
            sem=None,
            naive_sem=None,
            warnings=["short_tail"],
        ),
    ]
    q6_rep = dict(
        count=2,
        common_start_step=0,
        common_n=6,
        rhat=None,
        rhat_bulk=None,
        rhat_folded=None,
        warnings=["short_tail"],
    )
    diagnostics = dict(
        schema="hive-diagnostics/2",
        study_kind="research",
        column="potential_energy",
        detect=True,
        pymbar_version="4.0.3",
        runs=pe_runs,
        replicas=pe_rep,
        conditions=[
            dict(
                condition_index=0,
                params={},
                runs=[dict(seed=seed, **row) for seed, row in zip(seeds, pe_runs, strict=True)],
                replicas=pe_rep,
            )
        ],
        sk_start_step=40,
        sk_window_mode="auto",
        warnings=["short_sk_window"],
        observables={
            "potential_energy": dict(
                column="potential_energy", source="thermo", detect=True, runs=pe_runs, replicas=pe_rep
            ),
            "temperature": dict(
                column="temperature", source="thermo", detect=True, runs=temp_runs, replicas=temp_rep
            ),
            "mean_q6": dict(
                column="mean_q6",
                source="order",
                dimensions=3,
                detect=True,
                runs=q6_runs,
                replicas=q6_rep,
                ensemble_mean=0.43,
                ensemble_sem=0.01,
                qualified_fraction_min=0.95,
                qualified_fraction_max=1.0,
            ),
        },
    )
    (folder / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    manifest = dict(
        schema="hive-study/2",
        study_kind="research",
        name="Research v2",
        backend="cpu",
        seeds=seeds,
        steps=100,
        units="reduced",
        binary_version="0.12.0",
        parameter_axes=[],
        conditions=[
            dict(
                condition_index=0,
                params={},
                run_files=[f"seed-{seed}.json" for seed in seeds],
                thermo_files=[f"seed-{seed}.csv" for seed in seeds],
                config_file="config.yml",
            )
        ],
        artifacts=dict(
            diagnostics="diagnostics.json",
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="available", file="diagnostics.json", column="potential_energy"),
        openmm_passed=True,
        sk_start_step=40,
        sk_window_mode="auto",
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPMultiFormatTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.v1 = make_v1_bundle(self.root, "a-research")
        self.sweep = make_sweep_bundle(self.root, "b-sweep", with_diagnostics=False)
        self.sweep_diag = make_sweep_bundle(self.root, "c-sweep-diag", with_diagnostics=True)
        self.lab = make_lab_bundle(self.root, "d-lab")
        self.zao = make_zao_bundle(self.root, "e-zao")

    def test_list_studies_and_multi_format_tools(self):
        from research_mcp import (
            _directory,
            _thermo_curve,
            list_studies_data,
            paired_comparison_data,
            sampling_diagnostics_data,
            study_conditions_data,
            zao_conformer_summary_data,
        )

        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd, offset=0, limit=10)
            self.assertIsNone(listed["next_offset"])
            by_name = {s["study"]: s for s in listed["studies"]}
            self.assertEqual(set(by_name), {"a-research", "b-sweep", "c-sweep-diag", "d-lab", "e-zao"})
            self.assertEqual(by_name["a-research"]["study_kind"], "research")
            self.assertEqual(by_name["a-research"]["schema"], "hive-research/1")
            self.assertEqual(by_name["b-sweep"]["study_kind"], "sweep")
            self.assertEqual(by_name["b-sweep"]["schema"], "hive-study/2")
            self.assertNotIn("note", by_name["b-sweep"])
            self.assertFalse(by_name["b-sweep"]["diagnostics_available"])
            self.assertTrue(by_name["c-sweep-diag"]["diagnostics_available"])
            self.assertEqual(by_name["d-lab"]["study_kind"], "lab")
            self.assertEqual(by_name["e-zao"]["study_kind"], "zao")
            self.assertEqual(by_name["e-zao"]["units"], "physical")
            self.assertEqual(by_name["e-zao"]["length_unit"], "angstrom")
            self.assertEqual(by_name["e-zao"]["energy_unit"], "kcal/mol")
            self.assertNotIn("note", by_name["e-zao"])
            self.assertFalse(by_name["e-zao"]["diagnostics_available"])

            zao_conds = study_conditions_data(root_fd, "e-zao", offset=0, limit=10)
            self.assertEqual(zao_conds["study_kind"], "zao")
            self.assertEqual(zao_conds["total_conditions"], 0)
            self.assertEqual(zao_conds["conditions"], [])
            zao_diag = sampling_diagnostics_data(root_fd, "e-zao")
            self.assertEqual(zao_diag["status"], "unavailable")

            # zao_conformer_summary returns allowlisted molecule metadata, energies, and embedding dims
            zao_summary = zao_conformer_summary_data(root_fd, "e-zao")
            self.assertEqual(zao_summary["study_kind"], "zao")
            self.assertEqual(zao_summary["units"], "physical")
            self.assertEqual(zao_summary["length_unit"], "angstrom")
            self.assertEqual(zao_summary["energy_unit"], "kcal/mol")
            self.assertEqual(zao_summary["molecule"]["canonical"], "CC(=O)Oc1ccccc1C(=O)O")
            self.assertEqual(zao_summary["molecule"]["method"], "MMFF94s")
            self.assertNotIn("secret", zao_summary["molecule"])
            self.assertEqual(len(zao_summary["conformers"]), 2)
            self.assertEqual(zao_summary["conformers"][0]["energy_kcal_mol"], 10.5)
            self.assertEqual(zao_summary["conformers"][1]["relative_kcal_mol"], 1.25)
            self.assertEqual(zao_summary["embedding"], {"available": True, "dimensions": 2})

            # ZAO bundle without embedding.csv reports available=False
            make_zao_bundle(self.root, "f-zao-no-emb", with_embedding=False)
            zao_no_emb = zao_conformer_summary_data(root_fd, "f-zao-no-emb")
            self.assertEqual(zao_no_emb["embedding"], {"available": False, "dimensions": None})

            # thermo_curve returns structured unavailable status on ZAO; paired_comparison and zao_conformer_summary validate study_kind
            zao_thermo_check = _thermo_curve(root_fd, "e-zao", 42, 0, 10)
            self.assertEqual(zao_thermo_check["status"], "unavailable")
            self.assertEqual(zao_thermo_check["study_kind"], "zao")
            self.assertEqual(zao_thermo_check["reason"], "unsupported_study_kind")
            with self.assertRaisesRegex(ValueError, "sweep or lab"):
                paired_comparison_data(root_fd, "e-zao", 0, 1, "energy_kcal_mol")
            with self.assertRaisesRegex(ValueError, "zao"):
                zao_conformer_summary_data(root_fd, "b-sweep")

            # Paginated study_conditions on sweep
            page1 = study_conditions_data(root_fd, "b-sweep", offset=0, limit=2)
            self.assertEqual(page1["total_conditions"], 3)
            self.assertEqual(len(page1["conditions"]), 2)
            self.assertEqual(page1["next_offset"], 2)
            page2 = study_conditions_data(root_fd, "b-sweep", offset=2, limit=2)
            self.assertEqual(len(page2["conditions"]), 1)
            self.assertIsNone(page2["next_offset"])

            # study_conditions on lab
            lab_conds = study_conditions_data(root_fd, "d-lab", offset=0, limit=10)
            self.assertEqual(lab_conds["total_conditions"], 2)
            self.assertEqual(lab_conds["conditions"][1]["observables"]["angle_rms_deg"]["mean"], 2.0)
            self.assertEqual(
                lab_conds["conditions"][1]["observables"]["angle_rms_deg"]["paired_delta_vs_0"], -4.0
            )

            # paired_comparison on sweep
            sweep_cmp = paired_comparison_data(root_fd, "b-sweep", 0, 1, "statistics.thermo.potential.mean")
            self.assertEqual([p["delta"] for p in sweep_cmp["pairs"]], [1.0, 2.0, 3.0])
            self.assertEqual(sweep_cmp["summary"]["mean_delta"], 2.0)
            self.assertEqual(sweep_cmp["summary"]["sign_test_p"], 0.25)

            # paired_comparison on lab
            lab_cmp = paired_comparison_data(root_fd, "d-lab", 0, 1, "angle_rms_deg")
            self.assertEqual([p["delta"] for p in lab_cmp["pairs"]], [-4.0, -4.0, -4.0])
            self.assertEqual(lab_cmp["summary"]["mean_delta"], -4.0)
            self.assertEqual(lab_cmp["summary"]["sign_test_p"], 0.25)

            # paired_comparison rejected on single-condition research bundle
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "a-research", 0, 1, "temperature")

            # sampling_diagnostics unavailable vs available
            unavail = sampling_diagnostics_data(root_fd, "b-sweep")
            self.assertEqual(unavail["status"], "unavailable")
            self.assertEqual(unavail["reason"], "diagnostics_not_run")
            self.assertEqual(unavail["conditions"], [])

            avail = sampling_diagnostics_data(root_fd, "c-sweep-diag")
            self.assertEqual(avail["status"], "available")
            self.assertEqual(len(avail["conditions"]), 3)
            self.assertEqual(avail["conditions"][0]["replicas"]["rhat"], 1.005)
            self.assertEqual(avail["conditions"][0]["runs"][0]["warnings"], ["low_effective_count"])
            self.assertNotIn("observables", avail)
            self.assertNotIn("sk_start_step", avail)
            self.assertNotIn("sk_window_mode", avail)
            self.assertNotIn("warnings", avail)
            avail_col = sampling_diagnostics_data(root_fd, "c-sweep-diag", column="potential_energy")
            self.assertEqual(avail_col["column"], "potential_energy")
            with self.assertRaises(ValueError):
                sampling_diagnostics_data(root_fd, "c-sweep-diag", column="temperature")

    def test_v2_research_multi_observable_diagnostics(self):
        from research_mcp import _directory, sampling_diagnostics_data

        make_v2_research_bundle(self.root, "f-research-v2")
        with _directory(self.root) as root_fd:
            all_diag = sampling_diagnostics_data(root_fd, "f-research-v2")
            self.assertEqual(all_diag["status"], "available")
            self.assertEqual(all_diag["study_kind"], "research")
            self.assertEqual(all_diag["column"], "potential_energy")
            self.assertEqual(len(all_diag["conditions"]), 1)
            self.assertEqual(all_diag["sk_start_step"], 40)
            self.assertEqual(all_diag["sk_window_mode"], "auto")
            self.assertEqual(all_diag["warnings"], ["short_sk_window"])
            self.assertIn("potential_energy", all_diag["observables"])
            self.assertIn("temperature", all_diag["observables"])
            self.assertIn("mean_q6", all_diag["observables"])
            self.assertEqual(all_diag["observables"]["temperature"]["source"], "thermo")
            self.assertEqual(all_diag["observables"]["mean_q6"]["source"], "order")

            temp_diag = sampling_diagnostics_data(root_fd, "f-research-v2", column="temperature")
            self.assertEqual(temp_diag["status"], "available")
            self.assertEqual(temp_diag["study_kind"], "research")
            self.assertEqual(temp_diag["column"], "temperature")
            self.assertEqual(len(temp_diag["runs"]), 2)
            self.assertAlmostEqual(temp_diag["runs"][0]["mean"], 0.81)
            self.assertEqual(len(temp_diag["conditions"]), 1)
            self.assertAlmostEqual(temp_diag["conditions"][0]["runs"][0]["mean"], 0.81)
            self.assertEqual(temp_diag["sk_start_step"], 40)
            self.assertEqual(temp_diag["sk_window_mode"], "auto")
            self.assertEqual(temp_diag["warnings"], ["short_sk_window"])

            q6_diag = sampling_diagnostics_data(root_fd, "f-research-v2", column="mean_q6")
            self.assertEqual(q6_diag["column"], "mean_q6")
            self.assertEqual(len(q6_diag["runs"]), 2)
            self.assertAlmostEqual(q6_diag["runs"][0]["mean"], 0.42)
            self.assertEqual(len(q6_diag["conditions"]), 1)
            self.assertEqual(q6_diag["sk_start_step"], 40)

            with self.assertRaises(ValueError):
                sampling_diagnostics_data(root_fd, "f-research-v2", column="nonexistent")

    def test_drill_down_tools_across_all_study_kinds(self):
        from research_mcp import (
            _curve,
            _directory,
            _thermo_curve,
            order_summary_data,
            seed_summary_data,
        )

        make_v2_research_drilldown_bundle(self.root, "f-research-v2")
        make_sweep_bundle(self.root, "g-sweep-single", single_condition=True)
        make_lab_bundle(self.root, "h-lab-single", single_condition=True)

        with _directory(self.root) as root_fd:
            # hive-study/2 research bundle works without condition with identical keys to v1
            r_thermo = _thermo_curve(root_fd, "f-research-v2", 7, 0, 10)
            self.assertEqual(set(r_thermo), {"study", "seed", "offset", "rows", "next_offset"})
            self.assertEqual(r_thermo["rows"][0]["temperature"], 1)
            r_summary = seed_summary_data(root_fd, "f-research-v2", 7)
            self.assertEqual(r_summary["study"], "f-research-v2")
            self.assertEqual(r_summary["seed"], 7)
            self.assertNotIn("condition", r_summary)
            self.assertNotIn("unexpected_key", r_summary)
            self.assertNotIn("config_path", r_summary["provenance"])
            self.assertIsNone(r_summary["openmm"])
            r_order_sum = order_summary_data(root_fd, "f-research-v2")
            self.assertEqual(r_order_sum, dict(study="f-research-v2", dimensions=None, observables=None))
            r_order = _curve(root_fd, "f-research-v2", 7, "order", 0, 10)
            self.assertEqual(len(r_order["rows"]), 2)
            r_sk = _curve(root_fd, "f-research-v2", 7, "sk", 0, 10)
            self.assertEqual(r_sk["rows"][0]["s_k"], 1.42)
            # Explicit condition=0 on research succeeds; condition=1 fails
            self.assertEqual(
                _thermo_curve(root_fd, "f-research-v2", 7, 0, 10, condition=0)["rows"][0]["step"], 0
            )
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "f-research-v2", 7, 0, 10, condition=1)
            with self.assertRaises(ValueError):
                seed_summary_data(root_fd, "f-research-v2", 7, condition=1)

            # Sweep thermo_curve pagination + condition selection
            sw_p1 = _thermo_curve(root_fd, "b-sweep", 17, 0, 2, condition=1)
            self.assertEqual(sw_p1["study_kind"], "sweep")
            self.assertEqual(sw_p1["condition"], 1)
            self.assertEqual(sw_p1["seed"], 17)
            self.assertEqual([r["step"] for r in sw_p1["rows"]], [0, 10])
            self.assertEqual(sw_p1["rows"][0]["potential_energy"], -2.0)
            self.assertEqual(sw_p1["next_offset"], 2)
            sw_p2 = _thermo_curve(root_fd, "b-sweep", 17, 2, 2, condition=1)
            self.assertEqual([r["step"] for r in sw_p2["rows"]], [20])
            self.assertIsNone(sw_p2["next_offset"])

            # Sweep seed_summary allowlisting + condition selection
            sw_sum = seed_summary_data(root_fd, "b-sweep", 42, condition=2)
            self.assertEqual(sw_sum["study_kind"], "sweep")
            self.assertEqual(sw_sum["condition"], 2)
            self.assertEqual(sw_sum["seed"], 42)
            self.assertEqual(sw_sum["statistics"]["thermo"]["potential"]["mean"], 25.0)
            self.assertTrue(sw_sum["caveats"]["canonical_fluctuations"])
            self.assertIsNone(sw_sum["openmm"])
            self.assertNotIn("unexpected_key", sw_sum)
            self.assertNotIn("config_path", sw_sum["provenance"])

            # Multi-condition sweep requires explicit condition; single-condition defaults to 0
            with self.assertRaisesRegex(ValueError, "condition is required"):
                _thermo_curve(root_fd, "b-sweep", 17, 0, 10)
            with self.assertRaisesRegex(ValueError, "condition is required"):
                seed_summary_data(root_fd, "b-sweep", 17)
            sw_single_t = _thermo_curve(root_fd, "g-sweep-single", 17, 0, 10)
            self.assertEqual(sw_single_t["condition"], 0)
            self.assertEqual(len(sw_single_t["rows"]), 3)
            sw_single_s = seed_summary_data(root_fd, "g-sweep-single", 17)
            self.assertEqual(sw_single_s["condition"], 0)
            self.assertEqual(sw_single_s["statistics"]["thermo"]["potential"]["mean"], 10.0)

            # Lab thermo_curve filters samples.csv by (condition, seed) with pagination
            lab_p1 = _thermo_curve(root_fd, "d-lab", 17, 0, 1, condition=1)
            self.assertEqual(lab_p1["study_kind"], "lab")
            self.assertEqual(lab_p1["condition"], 1)
            self.assertEqual(lab_p1["next_offset"], 1)
            self.assertEqual(lab_p1["rows"][0]["step"], 10)
            self.assertEqual(lab_p1["rows"][0]["angle_rms_deg"], 1.5)
            lab_p2 = _thermo_curve(root_fd, "d-lab", 17, 1, 1, condition=1)
            self.assertIsNone(lab_p2["next_offset"])
            self.assertEqual(lab_p2["rows"][0]["step"], 20)
            self.assertEqual(lab_p2["rows"][0]["angle_rms_deg"], 2.5)

            # Multi-condition lab requires explicit condition; single-condition defaults to 0 + handles empty cells
            with self.assertRaisesRegex(ValueError, "condition is required"):
                _thermo_curve(root_fd, "d-lab", 17, 0, 10)
            lab_single = _thermo_curve(root_fd, "h-lab-single", 17, 0, 10)
            self.assertEqual(lab_single["condition"], 0)
            self.assertEqual(len(lab_single["rows"]), 2)
            self.assertIsNone(lab_single["rows"][0]["value"])
            self.assertIsNone(lab_single["rows"][1]["angle_rms_deg"])

            # Invalid condition values rejected
            for bad_cond in (-1, True, "0", 99):
                with self.assertRaises(ValueError):
                    _thermo_curve(root_fd, "b-sweep", 17, 0, 10, condition=bad_cond)
                with self.assertRaises(ValueError):
                    seed_summary_data(root_fd, "b-sweep", 17, condition=bad_cond)

            # Structured status="unavailable" responses for inapplicable study_kind combinations
            for study_name, expected_kind in (
                ("b-sweep", "sweep"),
                ("c-sweep-diag", "sweep"),
                ("d-lab", "lab"),
                ("e-zao", "zao"),
            ):
                for tool_name, resp in (
                    ("order_summary", order_summary_data(root_fd, study_name)),
                    ("order_curve", _curve(root_fd, study_name, 17, "order", 0, 10)),
                    ("structure_factor", _curve(root_fd, study_name, 17, "sk", 0, 10)),
                ):
                    self.assertEqual(resp["status"], "unavailable", (study_name, tool_name))
                    self.assertEqual(resp["study_kind"], expected_kind)
                    self.assertEqual(resp["tool"], tool_name)
                    self.assertEqual(resp["reason"], "unsupported_study_kind")
                    self.assertIsInstance(resp["message"], str)
                    self.assertTrue(resp["supported_tools"])

            for study_name, expected_kind in (("d-lab", "lab"), ("e-zao", "zao")):
                resp = seed_summary_data(root_fd, study_name, 17)
                self.assertEqual(resp["status"], "unavailable")
                self.assertEqual(resp["study_kind"], expected_kind)
                self.assertEqual(resp["tool"], "seed_summary")
                self.assertEqual(resp["reason"], "unsupported_study_kind")

            zao_thermo = _thermo_curve(root_fd, "e-zao", 42, 0, 10)
            self.assertEqual(zao_thermo["status"], "unavailable")
            self.assertEqual(zao_thermo["study_kind"], "zao")
            self.assertEqual(zao_thermo["tool"], "thermo_curve")
            self.assertEqual(zao_thermo["reason"], "unsupported_study_kind")
            self.assertEqual(
                zao_thermo["supported_tools"],
                [
                    "list_studies",
                    "study_conditions",
                    "sampling_diagnostics",
                    "qm_results",
                    "zao_conformer_summary",
                ],
            )

    def test_security_rejects_symlinks_hardlinks_and_malformed_v2(self):
        from research_mcp import _bundle, _directory, paired_comparison_data

        # Symlinked study directory rejected
        (self.root / "symlink-sweep").symlink_to(self.sweep)
        with _directory(self.root) as root_fd:
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "symlink-sweep"):
                    self.fail("symlink directory was followed")

            # Symlinked and hardlinked run file inside v2 sweep rejected
            run_file = self.sweep / "run_c000_s17.json"
            outside = self.root.parent / "outside_run.json"
            run_file.rename(outside)
            for action in (run_file.symlink_to, run_file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, "b-sweep"):
                        self.fail("linked run file was followed")
                run_file.unlink()
            outside.rename(run_file)

            # Path traversal in artifacts rejected
            bad_dir = make_sweep_bundle(self.root, "bad-manifest")
            manifest = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"]["sweep_summary"] = "../outside.json"
            (bad_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "bad-manifest"):
                    self.fail("path traversal in manifest accepted")

            # Symlinked and hardlinked ZAO artifact rejected via dir_fd/O_NOFOLLOW
            mol_file = self.zao / "molecule.json"
            outside_mol = self.root.parent / "outside_mol.json"
            mol_file.rename(outside_mol)
            for action in (mol_file.symlink_to, mol_file.hardlink_to):
                action(outside_mol)
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, "e-zao"):
                        self.fail("linked ZAO artifact was followed")
                mol_file.unlink()
            outside_mol.rename(mol_file)

            # Strict unit and step isolation between physical ZAO and reduced MD/lab bundles
            for bad_name, mutator in (
                ("zao-reduced", lambda m: m.update(units="reduced")),
                ("zao-steps", lambda m: m.update(steps=10)),
                ("zao-bad-length", lambda m: m.update(length_unit="nm")),
                ("zao-bad-energy", lambda m: m.update(energy_unit="eV")),
                ("zao-bad-backend", lambda m: m.update(backend="cpu")),
            ):
                bad_zao = make_zao_bundle(self.root, bad_name)
                manifest = json.loads((bad_zao / "manifest.json").read_text(encoding="utf-8"))
                mutator(manifest)
                (bad_zao / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, bad_name):
                        self.fail(f"invalid ZAO manifest accepted: {bad_name}")

            for bad_name, mutator in (
                ("sweep-physical", lambda m: m.update(units="physical")),
                ("sweep-zero-steps", lambda m: m.update(steps=0)),
                ("sweep-length-unit", lambda m: m.update(length_unit="angstrom")),
            ):
                bad_sweep = make_sweep_bundle(self.root, bad_name)
                manifest = json.loads((bad_sweep / "manifest.json").read_text(encoding="utf-8"))
                mutator(manifest)
                (bad_sweep / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, bad_name):
                        self.fail(f"invalid sweep manifest accepted: {bad_name}")

            # Invalid metric name rejected
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "d-lab", 0, 1, "seed")
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "b-sweep", 0, 0, "statistics.thermo.potential.mean")

            # Symlink, hardlink, and FIFO rejection on sweep thermo_files
            from research_mcp import _thermo_curve

            thermo_file = self.sweep / "run_c000_s17_thermo.csv"
            outside_thermo = self.root.parent / "outside_thermo.csv"
            thermo_file.rename(outside_thermo)
            for action in (thermo_file.symlink_to, thermo_file.hardlink_to):
                action(outside_thermo)
                with self.assertRaises(ValueError):
                    _thermo_curve(root_fd, "b-sweep", 17, 0, 10, condition=0)
                thermo_file.unlink()
            os.mkfifo(thermo_file)
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "b-sweep", 17, 0, 10, condition=0)
            thermo_file.unlink()
            outside_thermo.rename(thermo_file)

            # Symlink and hardlink rejection on lab samples.csv
            samples_file = self.lab / "samples.csv"
            outside_samples = self.root.parent / "outside_samples.csv"
            samples_file.rename(outside_samples)
            for action in (samples_file.symlink_to, samples_file.hardlink_to):
                action(outside_samples)
                with self.assertRaises(ValueError):
                    _thermo_curve(root_fd, "d-lab", 17, 0, 10, condition=0)
                samples_file.unlink()
            outside_samples.rename(samples_file)

            # Unsafe filename in sweep manifest thermo_files rejected
            bad_thermo_dir = make_sweep_bundle(self.root, "bad-thermo-manifest")
            bad_manifest = json.loads((bad_thermo_dir / "manifest.json").read_text(encoding="utf-8"))
            bad_manifest["conditions"][0]["thermo_files"][0] = "../escape.csv"
            (bad_thermo_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "bad-thermo-manifest", 17, 0, 10, condition=0)

    def test_thermo_curve_species_headers_and_validation(self):
        from research_mcp import _directory, _thermo_curve

        thermo = self.v1 / "seed-7.csv"
        with _directory(self.root) as root_fd:
            # Single-species export with both *_msqv and *_count
            thermo.write_text(
                "# provenance comment\n"
                "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv,A_count\n"
                "0,0.0,1.2,-2.4,-1.2,0.8,2.4,0.5,2.4,216\n",
                encoding="utf-8",
            )
            res = _thermo_curve(root_fd, "a-research", 7, 0, 10)
            self.assertEqual(res["rows"][0]["A_msqv"], 2.4)
            self.assertEqual(res["rows"][0]["A_count"], 216)
            self.assertIs(type(res["rows"][0]["A_count"]), int)

            # Multi-species and non-alphanumeric / formula-neutralized headers matching sanitize_csv_header
            thermo.write_text(
                "step,time,Host-Guest_msqv,Na+_msqv,col_-1+1_msqv,col_@SUM(A1)_msqv,"
                "Host-Guest_count,Na+_count,col_-1+1_count,col_@SUM(A1)_count\n"
                "0,0.0,1.1,2.2,3.3,4.4,10,20,0,5\n",
                encoding="utf-8",
            )
            res = _thermo_curve(root_fd, "a-research", 7, 0, 10)
            row = res["rows"][0]
            self.assertEqual(row["Host-Guest_msqv"], 1.1)
            self.assertEqual(row["Na+_msqv"], 2.2)
            self.assertEqual(row["col_-1+1_msqv"], 3.3)
            self.assertEqual(row["col_@SUM(A1)_msqv"], 4.4)
            self.assertEqual(row["Host-Guest_count"], 10)
            self.assertEqual(row["Na+_count"], 20)
            self.assertEqual(row["col_-1+1_count"], 0)
            self.assertEqual(row["col_@SUM(A1)_count"], 5)

            # Legacy CSVs with only THERMO columns or only *_msqv columns remain valid
            thermo.write_text("step,time,temperature\n0,0.0,1.0\n", encoding="utf-8")
            self.assertEqual(_thermo_curve(root_fd, "a-research", 7, 0, 10)["rows"][0]["temperature"], 1.0)
            thermo.write_text("step,time,A_msqv\n0,0.0,2.5\n", encoding="utf-8")
            self.assertEqual(_thermo_curve(root_fd, "a-research", 7, 0, 10)["rows"][0]["A_msqv"], 2.5)

            # Exact 64-character prefix is accepted
            max_prefix = "s" * 64
            thermo.write_text(
                f"step,time,{max_prefix}_msqv,{max_prefix}_count\n0,0.0,1.5,3\n",
                encoding="utf-8",
            )
            row = _thermo_curve(root_fd, "a-research", 7, 0, 10)["rows"][0]
            self.assertEqual(row[f"{max_prefix}_msqv"], 1.5)
            self.assertEqual(row[f"{max_prefix}_count"], 3)

            # Invalid headers must raise masked ValueError
            bad_headers = [
                "unknown_col",
                "A_other",
                "_msqv",
                "_count",
                '"A""B_msqv"',
                "A'B_count",
                '"A,B_msqv"',
                "A B_msqv",
                "A\tB_msqv",
                '"A\nB_msqv"',
                "A\x1fB_count",
                "A\x7fB_msqv",
                "A\x00B_msqv",
                "=A_msqv",
                "+A_msqv",
                "-A_msqv",
                "@A_msqv",
                "=1+1_count",
                f"{'x' * 65}_msqv",
                f"{'x' * 65}_count",
            ]
            for header in bad_headers:
                thermo.write_text(f"step,time,{header}\n0,0.0,1\n", encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "unavailable study, invalid bundle or unknown seed", msg=header
                ):
                    _thermo_curve(root_fd, "a-research", 7, 0, 10)

            # Invalid *_count values (must be non-negative ASCII integers)
            for bad_count in ("-1", "1.5", "1.0", "+1", " 1", "NaN", "Infinity", "abc", ""):
                thermo.write_text(f"step,time,A_count\n0,0.0,{bad_count}\n", encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "unavailable study, invalid bundle or unknown seed", msg=bad_count
                ):
                    _thermo_curve(root_fd, "a-research", 7, 0, 10)

            # Restore minimal fixture
            thermo.write_text("step,time,temperature\n0,0,1\n", encoding="utf-8")

    def test_sweep_observables_allow_null_std_and_sem(self):
        from research_mcp import (
            _directory,
            list_studies_data,
            paired_comparison_data,
            study_conditions_data,
        )

        # Single-seed sweep (matches default resolve_seeds = [42], EnsembleStats std=None, sem=None)
        make_sweep_bundle(self.root, "f-single-seed-sweep", seeds=[42])

        # Multi-seed sweep with a partial-sample (n=1) observable alongside a full (n=3) observable
        partial_obs = {
            idx: {
                "statistics.thermo.potential.mean": dict(
                    n=3, mean=mean_val, std=1.0, sem=0.5, min=mean_val - 1.0, max=mean_val + 1.0
                ),
                "statistics.order.psi6.mean": dict(n=1, mean=0.75, std=None, sem=None, min=0.75, max=0.75),
            }
            for idx, mean_val in ((0, 20.0), (1, 22.0), (2, 25.0))
        }
        make_sweep_bundle(
            self.root, "g-partial-sample-sweep", seeds=[17, 42, 73], observables_by_cond=partial_obs
        )

        # Minimal sweep fixture omitting n, min, and max while std and sem are null
        minimal_obs = {
            idx: {"statistics.thermo.potential.mean": dict(mean=10.0 + idx, std=None, sem=None)}
            for idx in (0, 1, 2)
        }
        make_sweep_bundle(self.root, "h-minimal-null-sweep", seeds=[42], observables_by_cond=minimal_obs)

        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd, offset=0, limit=20)
            by_name = {s["study"]: s for s in listed["studies"]}
            self.assertEqual(by_name["f-single-seed-sweep"]["seeds"], [42])

            single = study_conditions_data(root_fd, "f-single-seed-sweep", offset=0, limit=10)
            self.assertEqual(single["total_conditions"], 3)
            cond0 = single["conditions"][0]
            self.assertEqual(cond0["n_seeds"], 1)
            obs0 = cond0["observables"]["statistics.thermo.potential.mean"]
            self.assertEqual(obs0["n"], 1)
            self.assertEqual(obs0["mean"], 10.0)
            self.assertIsNone(obs0["std"])
            self.assertIsNone(obs0["sem"])
            self.assertEqual(obs0["min"], 10.0)
            self.assertEqual(obs0["max"], 10.0)

            # paired_comparison still requires at least 2 seeds
            with self.assertRaises(ValueError):
                paired_comparison_data(
                    root_fd, "f-single-seed-sweep", 0, 1, "statistics.thermo.potential.mean"
                )

            # Multi-seed sweep preserves numeric std/sem on n=3 and null std/sem on n=1
            partial = study_conditions_data(root_fd, "g-partial-sample-sweep", offset=0, limit=10)
            p_obs = partial["conditions"][0]["observables"]
            self.assertEqual(p_obs["statistics.thermo.potential.mean"]["std"], 1.0)
            self.assertEqual(p_obs["statistics.thermo.potential.mean"]["sem"], 0.5)
            self.assertEqual(p_obs["statistics.order.psi6.mean"]["n"], 1)
            self.assertEqual(p_obs["statistics.order.psi6.mean"]["mean"], 0.75)
            self.assertIsNone(p_obs["statistics.order.psi6.mean"]["std"])
            self.assertIsNone(p_obs["statistics.order.psi6.mean"]["sem"])

            # Minimal fixture omits n, min, max cleanly
            minimal = study_conditions_data(root_fd, "h-minimal-null-sweep", offset=0, limit=10)
            self.assertEqual(
                minimal["conditions"][0]["observables"]["statistics.thermo.potential.mean"],
                dict(mean=10.0, std=None, sem=None),
            )

    def test_sweep_observables_reject_invalid_std_sem_and_null_required_fields(self):
        from research_mcp import _directory, study_conditions_data

        bad_sweep = make_sweep_bundle(self.root, "bad-obs-sweep", seeds=[42])
        summary_path = bad_sweep / "sweep_summary.json"
        base_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        def write_obs(obs_entry):
            doc = json.loads(json.dumps(base_summary))
            doc["conditions"][0]["observables"]["statistics.thermo.potential.mean"] = obs_entry
            summary_path.write_text(json.dumps(doc), encoding="utf-8")

        invalid_std_sem_values = [True, False, "0.5", float("nan"), float("inf"), float("-inf"), [], {}]
        with _directory(self.root) as root_fd:
            for field in ("std", "sem"):
                for bad_val in invalid_std_sem_values:
                    entry = dict(n=1, mean=10.0, std=None, sem=None, min=10.0, max=10.0)
                    entry[field] = bad_val
                    write_obs(entry)
                    with self.assertRaisesRegex(
                        ValueError,
                        "unavailable study, invalid bundle or unknown seed",
                        msg=f"{field}={bad_val!r}",
                    ):
                        study_conditions_data(root_fd, "bad-obs-sweep", offset=0, limit=10)

            for required_field in ("mean", "min", "max", "n"):
                entry = dict(n=1, mean=10.0, std=None, sem=None, min=10.0, max=10.0)
                entry[required_field] = None
                write_obs(entry)
                with self.assertRaisesRegex(
                    ValueError,
                    "unavailable study, invalid bundle or unknown seed",
                    msg=f"{required_field}=None",
                ):
                    study_conditions_data(root_fd, "bad-obs-sweep", offset=0, limit=10)


@unittest.skipUnless(os.name == "posix" and find_spec("mcp"), "requires mcp and POSIX")
class ResearchMCPTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.study = make_v1_bundle(self.root, "film-01")

    def test_stdio_session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        make_v1_bundle(self.root, "film-02")
        make_sweep_bundle(self.root, "sweep-01")
        make_lab_bundle(self.root, "lab-01")
        make_zao_bundle(self.root, "zao-01")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (make_v1_bundle(self.root, "incomplete") / "seed-7-order.csv").unlink()
        (make_v1_bundle(self.root, "invalid") / "manifest.json").write_text('{"schema":"other/1"}')
        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual(
                        {t.name for t in tools},
                        {
                            "list_studies",
                            "order_curve",
                            "structure_factor",
                            "sampling_diagnostics",
                            "study_conditions",
                            "paired_comparison",
                            "thermo_curve",
                            "seed_summary",
                            "order_summary",
                            "qm_results",
                            "zao_conformer_summary",
                        },
                    )
                    self.assertTrue(all(t.annotations.readOnlyHint for t in tools))

                    async def call(name, **args):
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        self.assertEqual(result.structuredContent, json.loads(result.content[0].text))
                        return result.structuredContent

                    page = await call("list_studies", limit=1)
                    self.assertEqual(page["next_offset"], 1)
                    self.assertNotIn("note", page["studies"][0])
                    self.assertIs(page["studies"][0]["openmm_passed"], False)
                    self.assertEqual(page["studies"][0]["config_sha256"], "a" * 64)
                    name = page["studies"][0]["study"]
                    self.assertEqual(name, "film-01")
                    all_studies = await call("list_studies", limit=10)
                    self.assertEqual(
                        [s["study"] for s in all_studies["studies"]],
                        ["film-01", "film-02", "lab-01", "sweep-01", "zao-01"],
                    )
                    diagnostics = await call("sampling_diagnostics", study=name)
                    self.assertEqual(diagnostics["runs"][0]["warnings"], ["low_effective_count"])
                    unavail = await call("sampling_diagnostics", study="sweep-01")
                    self.assertEqual(unavail["status"], "unavailable")
                    conds = await call("study_conditions", study="sweep-01", limit=2)
                    self.assertEqual(conds["next_offset"], 2)
                    paired = await call(
                        "paired_comparison",
                        study="sweep-01",
                        baseline=0,
                        candidate=1,
                        metric="statistics.thermo.potential.mean",
                    )
                    self.assertEqual(paired["summary"]["mean_delta"], 2.0)
                    sweep_thermo = await call("thermo_curve", study="sweep-01", seed=17, condition=1, limit=2)
                    self.assertEqual(sweep_thermo["next_offset"], 2)
                    self.assertEqual(sweep_thermo["rows"][0]["potential_energy"], -2.0)
                    sweep_seed = await call("seed_summary", study="sweep-01", seed=17, condition=1)
                    self.assertEqual(sweep_seed["condition"], 1)
                    self.assertEqual(sweep_seed["statistics"]["thermo"]["potential"]["mean"], 11.0)
                    lab_thermo = await call("thermo_curve", study="lab-01", seed=17, condition=1, limit=1)
                    self.assertEqual(lab_thermo["next_offset"], 1)
                    self.assertEqual(lab_thermo["rows"][0]["angle_rms_deg"], 1.5)
                    lab_seed = await call("seed_summary", study="lab-01", seed=17, condition=1)
                    self.assertEqual(lab_seed["status"], "unavailable")
                    zao_thermo = await call("thermo_curve", study="zao-01", seed=42)
                    self.assertEqual(zao_thermo["status"], "unavailable")
                    sweep_order = await call("order_summary", study="sweep-01")
                    self.assertEqual(sweep_order["status"], "unavailable")
                    sweep_sk = await call("structure_factor", study="sweep-01", seed=17)
                    self.assertEqual(sweep_sk["status"], "unavailable")
                    spectrum = await call("structure_factor", study=name, seed=7)
                    self.assertEqual(spectrum["rows"][0]["s_k"], 1.42)
                    order = await call("order_curve", study=name, seed=7, limit=1)
                    self.assertIsNone(order["rows"][0]["global_psi6"])
                    final = await call("order_curve", study=name, seed=7, offset=order["next_offset"])
                    self.assertEqual(final["rows"][0]["global_psi6"], 0.41)
                    self.assertIsNone(final["next_offset"])
                    for args in [
                        dict(study="../film-01"),
                        dict(study=str(self.study)),
                        dict(study="alias"),
                        dict(study="incomplete"),
                        dict(study="invalid"),
                        dict(seed=12),
                        dict(limit=51),
                        dict(offset=-1),
                    ]:
                        request = dict(study=name, seed=7) | args
                        result = await session.call_tool("order_curve", request)
                        self.assertTrue(result.isError, request)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_unsafe_files_and_invalid_numbers(self):
        from research_mcp import _bundle, _curve, _directory

        file = self.study / "seed-7-sk.csv"
        outside = self.root.parent / "outside.csv"
        file.rename(outside)
        with _directory(self.root) as root:
            for action in (file.symlink_to, file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root, self.study.name):
                        self.fail("link was followed")
                file.unlink()
            os.mkfifo(file)
            with self.assertRaises(ValueError):
                _curve(root, self.study.name, 7, "sk", 0, 1)
            file.unlink()
            for invalid in ("NaN", "Infinity", "not a number"):
                file.write_text(outside.read_text().replace("1.42", invalid))
                with self.assertRaises(ValueError):
                    _curve(root, self.study.name, 7, "sk", 0, 1)


@unittest.skipUnless(os.name == "posix" and find_spec("mcp"), "requires mcp and POSIX")
class ResearchMCPLegacyTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.study = self.bundle("film-01")

    def bundle(self, name):
        folder = self.root / name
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
        (folder / "manifest.json").write_text(json.dumps(metadata))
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
        (folder / "diagnostics.json").write_text(json.dumps(diagnostics))
        (folder / "seed-7.csv").write_text("step,time,temperature\n0,0,1\n")
        (folder / "seed-7-order.csv").write_text(
            "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
            "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6\n"
            "0,0,2,10,1.25,3,0,0,0.8,,\n10,0.1,2,10,1.25,3,10,1,4,0.82,0.41\n"
        )
        (folder / "seed-7-sk.csv").write_text(
            "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.1,0.2,0.15,3,11,10,2,1.42\n"
        )
        return folder

    def test_stdio_session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self.bundle("film-02")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (self.bundle("incomplete") / "seed-7-order.csv").unlink()
        (self.bundle("invalid") / "manifest.json").write_text('{"schema":"other/1"}')
        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual(
                        {t.name for t in tools},
                        {
                            "list_studies",
                            "order_curve",
                            "structure_factor",
                            "sampling_diagnostics",
                            "thermo_curve",
                            "seed_summary",
                            "order_summary",
                            "study_conditions",
                            "paired_comparison",
                            "qm_results",
                            "zao_conformer_summary",
                        },
                    )
                    self.assertTrue(all(t.annotations.readOnlyHint for t in tools))

                    async def call(name, **args):
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        self.assertEqual(result.structuredContent, json.loads(result.content[0].text))
                        return result.structuredContent

                    page = await call("list_studies", limit=1)
                    self.assertEqual(page["next_offset"], 1)
                    self.assertNotIn("note", page["studies"][0])
                    self.assertIs(page["studies"][0]["openmm_passed"], False)
                    self.assertEqual(page["studies"][0]["config_sha256"], "a" * 64)
                    name = page["studies"][0]["study"]
                    self.assertEqual(name, "film-01")
                    second = await call("list_studies", offset=1)
                    self.assertEqual([s["study"] for s in second["studies"]], ["film-02"])
                    # Legacy hive-research/1 compatibility: missing multi-observable fields are null.
                    diagnostics = await call("sampling_diagnostics", study=name)
                    self.assertEqual(diagnostics["runs"][0]["warnings"], ["low_effective_count"])
                    self.assertIsNone(diagnostics["observables"])
                    self.assertIsNone(diagnostics["sk_start_step"])
                    self.assertIsNone(diagnostics["ensemble_mean"])
                    self.assertIsNone(diagnostics["ensemble_sem"])
                    self.assertIsNone(diagnostics["within_chain_sem"])
                    diag_col = await call("sampling_diagnostics", study=name, column="temperature")
                    self.assertEqual(diag_col["column"], "temperature")
                    self.assertIsNone(diag_col["ensemble_mean"])
                    self.assertIsNone(diag_col["ensemble_sem"])
                    self.assertIsNone(diag_col["within_chain_sem"])
                    bad_col = await session.call_tool(
                        "sampling_diagnostics", dict(study=name, column="pressure")
                    )
                    self.assertTrue(bad_col.isError)
                    legacy_order_sum = await call("order_summary", study=name)
                    self.assertIsNone(legacy_order_sum["dimensions"])
                    self.assertIsNone(legacy_order_sum["observables"])
                    thermo = await call("thermo_curve", study=name, seed=7)
                    self.assertEqual(thermo["rows"][0]["temperature"], 1)
                    spectrum = await call("structure_factor", study=name, seed=7)
                    self.assertEqual(spectrum["rows"][0]["s_k"], 1.42)
                    order = await call("order_curve", study=name, seed=7, limit=1)
                    self.assertIsNone(order["rows"][0]["global_psi6"])
                    final = await call("order_curve", study=name, seed=7, offset=order["next_offset"])
                    self.assertEqual(final["rows"][0]["global_psi6"], 0.41)
                    self.assertIsNone(final["next_offset"])
                    for args in [
                        dict(study="../film-01"),
                        dict(study=str(self.study)),
                        dict(study="alias"),
                        dict(study="incomplete"),
                        dict(study="invalid"),
                        dict(seed=12),
                        dict(limit=51),
                        dict(offset=-1),
                    ]:
                        request = dict(study=name, seed=7) | args
                        result = await session.call_tool("order_curve", request)
                        self.assertTrue(result.isError, request)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def _rich_bundle(self, name="rich-01"):
        folder = self.root / name
        folder.mkdir()
        metadata = dict(
            schema="hive-research/1",
            steps=100,
            backend="cpu",
            cutoff=1.7,
            seeds=[17, 42],
            thermo_every=4,
            xyz_every=20,
            openmm_passed=True,
            units="reduced",
            config_sha256="b" * 64,
            sk_start_step=40,
            sk_window_mode="auto",
        )
        (folder / "manifest.json").write_text(json.dumps(metadata))
        pe_runs = [
            dict(
                file="seed-17.csv",
                n=26,
                retained=16,
                t0_step=40,
                mean=-2.5,
                g=1.4,
                n_eff=11.4,
                sem=0.05,
                naive_sem=0.04,
                warnings=["low_effective_count"],
            ),
            dict(
                file="seed-42.csv",
                n=26,
                retained=18,
                t0_step=32,
                mean=-2.48,
                g=1.3,
                n_eff=13.8,
                sem=0.04,
                naive_sem=0.035,
                warnings=["low_effective_count"],
            ),
        ]
        pe_rep = dict(
            count=2,
            common_start_step=40,
            common_n=16,
            rhat=1.004,
            rhat_bulk=1.004,
            rhat_folded=1.002,
            warnings=[],
        )
        q6_runs = [
            dict(
                file="seed-17-order.csv",
                n=6,
                retained=6,
                t0_step=0,
                mean=0.42,
                g=None,
                n_eff=None,
                sem=None,
                naive_sem=None,
                warnings=["short_tail"],
            ),
            dict(
                file="seed-42-order.csv",
                n=6,
                retained=6,
                t0_step=0,
                mean=0.44,
                g=None,
                n_eff=None,
                sem=None,
                naive_sem=None,
                warnings=["short_tail"],
            ),
        ]
        q6_rep = dict(
            count=2,
            common_start_step=0,
            common_n=6,
            rhat=None,
            rhat_bulk=None,
            rhat_folded=None,
            warnings=["short_tail"],
        )
        diagnostics = dict(
            column="potential_energy",
            detect=True,
            runs=pe_runs,
            replicas=pe_rep,
            ensemble_mean=-2.49,
            ensemble_sem=0.01,
            within_chain_sem=0.03201562118716424,
            sk_start_step=40,
            sk_window_mode="auto",
            warnings=[],
            observables={
                "potential_energy": dict(
                    column="potential_energy",
                    source="thermo",
                    detect=True,
                    runs=pe_runs,
                    replicas=pe_rep,
                    ensemble_mean=-2.49,
                    ensemble_sem=0.01,
                    within_chain_sem=0.03201562118716424,
                ),
                "temperature": dict(
                    column="temperature",
                    source="thermo",
                    detect=True,
                    runs=pe_runs,
                    replicas=pe_rep,
                    ensemble_mean=-2.49,
                    ensemble_sem=0.01,
                    within_chain_sem=0.03201562118716424,
                ),
                "mean_q6": dict(
                    column="mean_q6",
                    source="order",
                    dimensions=3,
                    detect=True,
                    runs=q6_runs,
                    replicas=q6_rep,
                    ensemble_mean=0.43,
                    ensemble_sem=0.01,
                    within_chain_sem=None,
                    qualified_fraction_min=0.95,
                    qualified_fraction_max=1.0,
                ),
            },
        )
        (folder / "diagnostics.json").write_text(json.dumps(diagnostics))
        series_stats = dict(
            n=16,
            mean=0.8,
            std=0.05,
            sem=0.01,
            inefficiency=1.2,
            drift=0.0001,
            drift_err=0.001,
            span=0.2,
            min=0.7,
            max=0.9,
        )
        for seed in (17, 42):
            (folder / f"seed-{seed}.csv").write_text(
                "# provenance comment\n"
                "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv,A_count\n"
                "0,0.0,1.2,-2.4,-1.2,0.8,2.4,0.5,2.4,216\n"
                "4,0.008,1.25,-2.5,-1.25,0.83,2.5,0.52,2.5,216\n"
            )
            (folder / f"seed-{seed}-order.csv").write_text(
                "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
                "qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6\n"
                "0,0.0,3,216,1.7,3,216,1.0,12.0,0.1,0.05,0.42,0.08\n"
            )
            (folder / f"seed-{seed}-sk.csv").write_text(
                "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.7,0.9,0.785,6,4,216,3,0.95\n"
            )
            seed_json = dict(
                schema_version="2",
                name="secret-name",
                backend="cpu",
                step=100,
                sim_time=0.2,
                particle_count=216,
                is_3d=True,
                box_size=[8.0, 8.0, 8.0],
                boundary="Periodic",
                integrator="Langevin",
                thermostat="None",
                unexpected_key="must-not-leak",
                provenance=dict(
                    schema_version="2",
                    app_version="0.10.0",
                    seed=seed,
                    dt=0.002,
                    backend="cpu",
                    annealing=False,
                    config_path="/secret/path/config.yml",
                    overrides={"params": {}},
                ),
                caveats=dict(
                    canonical_fluctuations=True,
                    non_canonical_reason=None,
                    drift_significant=dict(
                        temperature=False, kinetic=False, potential=False, total=False, pressure=False
                    ),
                    omitted_reason=None,
                    omitted_observables=[],
                ),
                thermodynamics=dict(
                    kinetic_energy=1.25,
                    potential_energy=-2.5,
                    total_energy=-1.25,
                    temperature=0.83,
                    msqv=2.5,
                    pressure=0.52,
                    samples_recorded=26,
                ),
                statistics=dict(
                    equilibration_discard=0.2,
                    number_density=0.421875,
                    ensemble="Nvt",
                    canonical_fluctuations=True,
                    thermo=dict(
                        temperature=series_stats,
                        kinetic=series_stats,
                        potential=series_stats,
                        total=series_stats,
                        pressure=series_stats,
                        ensemble="Nvt",
                        cv_per_particle=1.5,
                    ),
                ),
            )
            (folder / f"seed-{seed}.json").write_text(json.dumps(seed_json))
        (folder / "seed-17-openmm.json").write_text(
            json.dumps(
                dict(
                    openmm="8.6.1",
                    platform="Reference",
                    sigma=1.0,
                    epsilon=1.0,
                    rc=2.5,
                    units="reduced",
                    passed=True,
                    signal_frames=4,
                    max_abs_force_error=0.0003,
                    max_abs_energy_error=0.0001,
                    frames=[{"step": 0}],
                    extra="leak",
                )
            )
        )
        return folder

    def test_expanded_tools_allowlisting_and_multi_observable(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._rich_bundle("rich-01")
        make_v2_research_bundle(self.root, "rich-v2")
        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()

                    async def call(name, **args):
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        return result.structuredContent

                    studies = await call("list_studies", limit=10)
                    rich = next(s for s in studies["studies"] if s["study"] == "rich-01")
                    self.assertEqual(rich["sk_start_step"], 40)
                    self.assertEqual(rich["sk_window_mode"], "auto")

                    all_diag = await call("sampling_diagnostics", study="rich-01")
                    self.assertIn("temperature", all_diag["observables"])
                    self.assertIn("mean_q6", all_diag["observables"])
                    self.assertEqual(all_diag["sk_start_step"], 40)
                    self.assertAlmostEqual(all_diag["ensemble_mean"], -2.49)
                    self.assertAlmostEqual(all_diag["ensemble_sem"], 0.01)
                    self.assertAlmostEqual(all_diag["within_chain_sem"], 0.03201562118716424)
                    pe_obs = all_diag["observables"]["potential_energy"]
                    self.assertAlmostEqual(pe_obs["ensemble_mean"], -2.49)
                    self.assertAlmostEqual(pe_obs["ensemble_sem"], 0.01)
                    self.assertAlmostEqual(pe_obs["within_chain_sem"], 0.03201562118716424)

                    q6_diag = await call("sampling_diagnostics", study="rich-01", column="mean_q6")
                    self.assertEqual(q6_diag["column"], "mean_q6")
                    self.assertEqual(len(q6_diag["runs"]), 2)
                    self.assertAlmostEqual(q6_diag["ensemble_mean"], 0.43)
                    self.assertAlmostEqual(q6_diag["ensemble_sem"], 0.01)
                    self.assertIsNone(q6_diag["within_chain_sem"])

                    thermo1 = await call("thermo_curve", study="rich-01", seed=17, limit=1)
                    self.assertEqual(thermo1["rows"][0]["step"], 0)
                    self.assertEqual(thermo1["rows"][0]["A_msqv"], 2.4)
                    self.assertEqual(thermo1["rows"][0]["A_count"], 216)
                    self.assertEqual(thermo1["next_offset"], 1)
                    thermo2 = await call("thermo_curve", study="rich-01", seed=17, offset=1)
                    self.assertEqual(thermo2["rows"][0]["step"], 4)
                    self.assertIsNone(thermo2["next_offset"])

                    s17 = await call("seed_summary", study="rich-01", seed=17)
                    self.assertNotIn("unexpected_key", s17)
                    self.assertNotIn("config_path", s17["provenance"])
                    self.assertTrue(s17["caveats"]["canonical_fluctuations"])
                    self.assertEqual(s17["openmm"]["passed"], True)
                    self.assertAlmostEqual(s17["openmm"]["max_abs_force_error"], 0.0003)
                    self.assertEqual(s17["openmm"]["signal_frames"], 4)
                    self.assertNotIn("frames", s17["openmm"])
                    self.assertNotIn("extra", s17["openmm"])

                    s42 = await call("seed_summary", study="rich-01", seed=42)
                    self.assertIsNone(s42["openmm"])

                    os_res = await call("order_summary", study="rich-01")
                    self.assertEqual(os_res["dimensions"], 3)
                    q6 = os_res["observables"]["mean_q6"]
                    self.assertAlmostEqual(q6["ensemble_mean"], 0.43)
                    self.assertAlmostEqual(q6["ensemble_sem"], 0.01)
                    self.assertIsNone(q6["within_chain_sem"])
                    self.assertEqual(q6["qualified_fraction"], {"min": 0.95, "max": 1.0})
                    self.assertIn("short_tail", q6["warnings"])

                    v2_diag = await call("sampling_diagnostics", study="rich-v2")
                    self.assertEqual(v2_diag["status"], "available")
                    self.assertIn("temperature", v2_diag["observables"])
                    self.assertIn("mean_q6", v2_diag["observables"])
                    self.assertEqual(v2_diag["sk_start_step"], 40)
                    self.assertEqual(v2_diag["sk_window_mode"], "auto")
                    self.assertEqual(v2_diag["warnings"], ["short_sk_window"])

                    v2_temp = await call("sampling_diagnostics", study="rich-v2", column="temperature")
                    self.assertEqual(v2_temp["column"], "temperature")
                    self.assertEqual(len(v2_temp["runs"]), 2)

                    v2_q6 = await call("sampling_diagnostics", study="rich-v2", column="mean_q6")
                    self.assertEqual(v2_q6["column"], "mean_q6")
                    self.assertEqual(len(v2_q6["runs"]), 2)

                    v2_os = await call("order_summary", study="rich-v2")
                    self.assertEqual(v2_os["dimensions"], 3)
                    self.assertAlmostEqual(v2_os["observables"]["mean_q6"]["ensemble_mean"], 0.43)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_unsafe_files_and_invalid_numbers(self):
        from research_mcp import _bundle, _curve, _directory, _thermo_curve

        file = self.study / "seed-7-sk.csv"
        outside = self.root.parent / "outside.csv"
        file.rename(outside)
        with _directory(self.root) as root:
            for action in (file.symlink_to, file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root, self.study.name):
                        self.fail("link was followed")
                file.unlink()
            os.mkfifo(file)
            with self.assertRaises(ValueError):
                _curve(root, self.study.name, 7, "sk", 0, 1)
            file.unlink()
            for invalid in ("NaN", "Infinity", "not a number"):
                file.write_text(outside.read_text().replace("1.42", invalid))
                with self.assertRaises(ValueError):
                    _curve(root, self.study.name, 7, "sk", 0, 1)
            file.write_text(outside.read_text())
            thermo = self.study / "seed-7.csv"
            thermo.write_text("step,time,temperature\n0,0,NaN\n")
            with self.assertRaises(ValueError):
                _thermo_curve(root, self.study.name, 7, 0, 10)
            thermo.write_text("step,time,temperature\n0,0,1\n")

        # Symlink / hardlink / FIFO rejection for optional seed-17-openmm.json
        rich = self._rich_bundle("rich-sec")
        openmm = rich / "seed-17-openmm.json"
        outside_json = self.root.parent / "outside.json"
        openmm.rename(outside_json)
        from research_mcp import server as make_server

        with _directory(self.root) as root:
            mcp = make_server(root)
            seed_summary_fn = mcp._tool_manager._tools["seed_summary"].fn
            for action in (openmm.symlink_to, openmm.hardlink_to):
                action(outside_json)
                with self.assertRaises(ValueError):
                    seed_summary_fn("rich-sec", 17)
                openmm.unlink()
            os.mkfifo(openmm)
            with self.assertRaises(ValueError):
                seed_summary_fn("rich-sec", 17)
            openmm.unlink()

            # Non-finite ensemble fields in diagnostics.json must be rejected.
            from research_mcp import sampling_diagnostics_data

            diag_path = rich / "diagnostics.json"
            original_diag = diag_path.read_text(encoding="utf-8")
            for field in ("ensemble_mean", "ensemble_sem", "within_chain_sem"):
                for bad_token in ("NaN", "Infinity"):
                    parsed = json.loads(original_diag)
                    parsed[field] = 0.123456
                    corrupted = json.dumps(parsed).replace("0.123456", bad_token, 1)
                    diag_path.write_text(corrupted, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        sampling_diagnostics_data(root, "rich-sec")
            diag_path.write_text(original_diag, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
