"""Shared sweep bundle fixture builders for research_mcp tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RO_CRATE_DOC: dict[str, Any] = {"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}

SERIES_STATS: dict[str, Any] = dict(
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
    seed_list = [17, 42, 73] if seeds is None else list(seeds)
    raw_cond_vals = [
        (0, 1.0, [10.0, 20.0, 30.0]),
        (1, 2.0, [11.0, 22.0, 33.0]),
        (2, 3.0, [15.0, 25.0, 35.0]),
    ]
    cond_vals = [(idx, val, metrics[: len(seed_list)]) for idx, val, metrics in raw_cond_vals]
    conditions_summary = []
    conditions_manifest = []
    runs = []
    for idx, val, metrics in cond_vals:
        params = {"simulation.targetVelocity": val}
        run_files = []
        thermo_files = []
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
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")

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


def make_rich_sweep_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73, 99, 101]
    analytics_params: dict[str, Any] = dict(
        stats_discard=0.2,
        msd_fit_skip=0.3,
        rdf_r_max=10.0,
        rdf_bins=80,
        sq_q_points=140,
        density_axis=0,
        density_bins=40,
        velocity_bins=32,
        dbscan_radius=1.5,
        dbscan_min_points=3,
        dbscan_species_filter=None,
        max_heavy_particles=20000,
        materials=dict(species_a=0, species_b=0, cutoff=1.5, axis=1, bins=24),
        materials_pairs=[],
    )
    cond_specs = [
        (0, 0.5, [10.0, 20.0, 30.0, 40.0, 50.0], [1.0, 1.1, 1.2, 1.3, 1.4]),
        (1, 1.0, [11.0, 22.0, 33.0, 44.0, 55.0], [1.0, 1.2, 1.1, 1.4, 1.3]),
        (2, 1.5, [15.0, 25.0, 35.0, 45.0, 55.0], [2.0, 2.1, 2.2, 2.3, 2.4]),
    ]
    conditions_summary = []
    conditions_manifest = []
    runs = []
    for idx, val, pot_vals, temp_vals in cond_specs:
        params = {"simulation.targetVelocity": val}
        run_files = []
        thermo_files = []
        for s_i, (seed, pval, tval) in enumerate(zip(seeds, pot_vals, temp_vals, strict=True)):
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            run_files.append(rfile)
            thermo_files.append(tfile)
            runs.append(dict(condition_index=idx, seed=seed, file=rfile, thermo_file=tfile, wall_seconds=0.1))
            has_drift = idx == 1 and s_i == 0
            non_canon = idx == 2 and s_i == 1
            run_ap = dict(analytics_params, rdf_bins=64) if (idx == 2 and s_i == 2) else analytics_params
            run_doc = dict(
                schema_version="2.0.0",
                backend="cpu",
                step=40,
                sim_time=0.08,
                particle_count=32,
                is_3d=False,
                box_size=[10.0, 10.0],
                boundary="Periodic",
                integrator="VelocityVerlet",
                thermostat="Berendsen" if non_canon else "Langevin",
                extra_untrusted="must-not-leak",
                provenance=dict(
                    schema_version="2.0.0",
                    app_version="0.12.1",
                    seed=seed,
                    dt=0.002,
                    backend="cpu",
                    annealing=False,
                    config_path="/secret/host/path.yml",
                    overrides=dict(params={"simulation.count": 32, **params}),
                    analytics_params=run_ap,
                ),
                caveats=dict(
                    canonical_fluctuations=not non_canon,
                    non_canonical_reason="Berendsen thermostat" if non_canon else None,
                    drift_significant=dict(
                        temperature=has_drift,
                        kinetic=False,
                        potential=has_drift,
                        total=False,
                        pressure=False,
                    ),
                    omitted_reason="too_large" if (idx == 1 and s_i == 1) else None,
                    omitted_observables=["rdf"] if (idx == 1 and s_i == 1) else [],
                ),
                thermodynamics=dict(
                    kinetic_energy=1.0,
                    potential_energy=-2.0,
                    total_energy=-1.0,
                    temperature=tval,
                    msqv=2.0,
                    pressure=0.5,
                    samples_recorded=10,
                ),
                statistics=dict(
                    equilibration_discard=0.2,
                    number_density=0.32,
                    ensemble="Nvt",
                    canonical_fluctuations=not non_canon,
                    thermo=dict(
                        temperature=dict(SERIES_STATS, mean=tval),
                        kinetic=SERIES_STATS,
                        potential=dict(SERIES_STATS, mean=pval),
                        total=SERIES_STATS,
                        pressure=SERIES_STATS,
                        ensemble="Nvt",
                        cv_per_particle=1.5,
                    ),
                ),
            )
            (folder / rfile).write_text(json.dumps(run_doc), encoding="utf-8")
            (folder / tfile).write_text(
                "# provenance\n"
                "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure\n"
                f"0,0.0,1.0,{pval},-1.0,{tval},2.0,0.5\n"
                f"20,0.04,1.1,{pval + 0.5},-0.9,{tval + 0.1},2.1,0.52\n",
                encoding="utf-8",
            )
        cond_caveats = dict(
            total_runs=len(seeds),
            canonical_fluctuations=idx != 2,
            non_canonical_runs=1 if idx == 2 else 0,
            non_canonical_reason="Berendsen thermostat" if idx == 2 else None,
            non_canonical_reasons=["Berendsen thermostat"] if idx == 2 else [],
            any_drift_significant=idx == 1,
            runs_with_drift=1 if idx == 1 else 0,
            drift_significant_counts=dict(
                temperature=1 if idx == 1 else 0,
                kinetic=0,
                potential=1 if idx == 1 else 0,
                total=0,
                pressure=0,
            ),
            drift_significant_series_count=2 if idx == 1 else 0,
            omitted_observables=["rdf"] if idx == 1 else [],
            omitted_reasons=["too_large"] if idx == 1 else [],
            missing_caveats_runs=0,
            untrusted_caveat_key="must-not-leak",
        )
        conditions_summary.append(
            dict(
                condition_index=idx,
                params=params,
                n_seeds=len(seeds),
                run_files=run_files,
                caveats=cond_caveats,
                observables={"statistics.thermo.potential.mean": dict(mean=sum(pot_vals) / len(pot_vals))},
            )
        )
        conditions_manifest.append(
            dict(condition_index=idx, params=params, run_files=run_files, thermo_files=thermo_files)
        )

    sweep_summary = dict(
        name="Rich Sweep",
        preset="01_morse_liquids",
        backend="cpu",
        steps=40,
        seeds=seeds,
        fixed_overrides={"simulation.count": 32},
        axes=[dict(path="simulation.targetVelocity", values=[0.5, 1.0, 1.5])],
        total_runs=len(runs),
        wall_seconds=0.5,
        provenance_summary=dict(
            schema_version="2.0.0",
            app_version="0.12.1",
            preset_id="01_morse_liquids",
            config_path="/secret/host/sweep.yml",
            dt=0.002,
            dt_varies=False,
            backend="cpu",
            annealing=False,
            canonical_fluctuations=False,
            non_canonical_runs=1,
            non_canonical_reason="Berendsen thermostat",
            runs_with_drift=1,
            omitted_observables=["rdf"],
            extra_prov_key="must-not-leak",
        ),
        analytics_params=dict(analytics_params, extra_ap="must-not-leak"),
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(sweep_summary), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,5\n1,5\n2,5\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")
    manifest = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name="Rich Sweep",
        preset="01_morse_liquids",
        backend="cpu",
        seeds=seeds,
        steps=40,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[dict(path="simulation.targetVelocity", values=[0.5, 1.0, 1.5])],
        conditions=conditions_manifest,
        artifacts=dict(
            sweep_summary="sweep_summary.json",
            sweep_table="sweep_table.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder
