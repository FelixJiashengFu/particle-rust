"""Lab bundle fixtures for research_mcp tests (19-column legacy and 20-column three-state)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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


def make_rich_lab_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    study_doc: dict[str, Any] = dict(
        version="0.12.1",
        name="Graphene Rich",
        secret_key="must-not-leak",
        conditions=[
            dict(
                value=4.0,
                equilibration=dict(
                    samples_per_seed=2,
                    equilibrated=True,
                    warnings=[],
                    temperature=dict(
                        seeds=[
                            dict(
                                seed=s,
                                n=2,
                                drift=0.01,
                                drift_err=0.05,
                                drift_significant=False,
                                g=1.1,
                                n_eff=1.8,
                            )
                            for s in seeds
                        ]
                    ),
                    potential_per_site=dict(
                        seeds=[
                            dict(
                                seed=s,
                                n=2,
                                drift=-0.01,
                                drift_err=0.04,
                                drift_significant=False,
                                g=1.0,
                                n_eff=2.0,
                            )
                            for s in seeds
                        ]
                    ),
                ),
                trials=[
                    dict(seed=s, total_frames=2, valid_frames=dict(angle_rms_deg=2, potential_per_site=2))
                    for s in seeds
                ],
            ),
            dict(
                value=65.0,
                equilibration=dict(
                    samples_per_seed=2,
                    equilibrated=False,
                    warnings=["significant_drift", "low_effective_samples"],
                    temperature=dict(
                        seeds=[
                            dict(
                                seed=s,
                                n=2,
                                drift=0.5 if s == 17 else 0.01,
                                drift_err=0.05,
                                drift_significant=(s == 17),
                                g=1.5,
                                n_eff=1.3,
                            )
                            for s in seeds
                        ]
                    ),
                    potential_per_site=dict(
                        seeds=[
                            dict(
                                seed=s,
                                n=2,
                                drift=-0.01,
                                drift_err=0.04,
                                drift_significant=False,
                                g=1.0,
                                n_eff=2.0,
                            )
                            for s in seeds
                        ]
                    ),
                ),
                trials=[
                    dict(seed=s, total_frames=2, valid_frames=dict(angle_rms_deg=2, potential_per_site=2))
                    for s in seeds
                ],
            ),
        ],
    )
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n"
        "0,4,angle_rms_deg,3,6.0,0.2,,,0,3,3,6,6,,,,,true,\n"
        "1,65,angle_rms_deg,3,2.0,0.1,-4.0,0.1,0,3,3,6,6,-4.43,-3.57,0.25,0.25,false,significant_drift;low_effective_samples\n",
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
    (folder / "modes.csv").write_text(
        "condition,seed,step,h,k,l,kx,ky,kz,s_k\n"
        "0,17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"
        "0,17,20,0,1,0,0.0,0.5,0.0,2.50\n"
        "1,17,20,-2,1,0,-1.0,0.5,0.0,3.75\n",
        encoding="utf-8",
    )
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Graphene Rich",
        preset="21_graphene",
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.12.1",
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
            modes_csv="modes.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _obs_eq(
    seeds: list[int],
    *,
    drift_seed: int | None,
    rhat: float | None,
    rhat_bulk: float | None,
    rhat_folded: float | None,
    max_abs_drift_z: float | None,
    min_n_eff: float | None,
    mean_g: float | None,
    any_drift_significant: bool,
    warnings: list[str],
) -> dict[str, Any]:
    return dict(
        seeds=[
            dict(
                seed=s,
                n=8,
                drift=0.45 if s == drift_seed else 0.01,
                drift_err=0.05,
                drift_significant=(s == drift_seed),
                g=1.6 if s == drift_seed else 1.0,
                n_eff=5.0 if s == drift_seed else 8.0,
            )
            for s in seeds
        ],
        max_abs_drift_z=max_abs_drift_z,
        any_drift_significant=any_drift_significant,
        mean_g=mean_g,
        min_n_eff=min_n_eff,
        rhat_bulk=rhat_bulk,
        rhat_folded=rhat_folded,
        rhat=rhat,
        warnings=warnings,
        untrusted_obs_key="must-not-leak",
    )


def make_three_state_lab_bundle(root: Path, name: str, *, include_csv_status: bool = True) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    study_doc: dict[str, Any] = dict(
        version="0.12.1",
        name="Graphene Three-State",
        conditions=[
            dict(
                value=4.0,
                equilibration=dict(
                    samples_per_seed=8,
                    status="equilibrated",
                    equilibrated=True,
                    warnings=[],
                    untrusted_eq_key="must-not-leak",
                    temperature=_obs_eq(
                        seeds,
                        drift_seed=None,
                        rhat=1.004,
                        rhat_bulk=1.004,
                        rhat_folded=1.002,
                        max_abs_drift_z=0.35,
                        min_n_eff=24.0,
                        mean_g=1.05,
                        any_drift_significant=False,
                        warnings=[],
                    ),
                    potential_per_site=_obs_eq(
                        seeds,
                        drift_seed=None,
                        rhat=1.003,
                        rhat_bulk=1.003,
                        rhat_folded=1.001,
                        max_abs_drift_z=0.25,
                        min_n_eff=26.0,
                        mean_g=1.02,
                        any_drift_significant=False,
                        warnings=[],
                    ),
                ),
                trials=[
                    dict(seed=s, total_frames=2, valid_frames=dict(angle_rms_deg=2, potential_per_site=2))
                    for s in seeds
                ],
            ),
            dict(
                value=30.0,
                equilibration=dict(
                    samples_per_seed=4,
                    status="inconclusive",
                    equilibrated=False,
                    warnings=["low_effective_samples", "short_tail"],
                    temperature=_obs_eq(
                        seeds,
                        drift_seed=None,
                        rhat=None,
                        rhat_bulk=None,
                        rhat_folded=None,
                        max_abs_drift_z=0.8,
                        min_n_eff=3.5,
                        mean_g=1.1,
                        any_drift_significant=False,
                        warnings=["low_effective_samples", "short_tail"],
                    ),
                    potential_per_site=_obs_eq(
                        seeds,
                        drift_seed=None,
                        rhat=None,
                        rhat_bulk=None,
                        rhat_folded=None,
                        max_abs_drift_z=0.6,
                        min_n_eff=4.0,
                        mean_g=1.0,
                        any_drift_significant=False,
                        warnings=["low_effective_samples", "short_tail"],
                    ),
                ),
                trials=[
                    dict(seed=s, total_frames=2, valid_frames=dict(angle_rms_deg=2, potential_per_site=2))
                    for s in seeds
                ],
            ),
            dict(
                value=65.0,
                equilibration=dict(
                    samples_per_seed=8,
                    status="not_equilibrated",
                    equilibrated=False,
                    warnings=["high_rhat", "significant_drift"],
                    temperature=_obs_eq(
                        seeds,
                        drift_seed=17,
                        rhat=2.085,
                        rhat_bulk=2.085,
                        rhat_folded=1.41,
                        max_abs_drift_z=9.0,
                        min_n_eff=5.0,
                        mean_g=1.2,
                        any_drift_significant=True,
                        warnings=["high_rhat", "significant_drift"],
                    ),
                    potential_per_site=_obs_eq(
                        seeds,
                        drift_seed=None,
                        rhat=1.92,
                        rhat_bulk=1.92,
                        rhat_folded=1.35,
                        max_abs_drift_z=1.2,
                        min_n_eff=7.5,
                        mean_g=1.08,
                        any_drift_significant=False,
                        warnings=["high_rhat"],
                    ),
                ),
                trials=[
                    dict(seed=s, total_frames=2, valid_frames=dict(angle_rms_deg=2, potential_per_site=2))
                    for s in seeds
                ],
            ),
        ],
    )
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    header = (
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings"
    )
    rows = [
        ("0,4,angle_rms_deg,3,6.0,0.2,,,0,3,3,6,6,,,,,true,", "equilibrated"),
        (
            "1,30,angle_rms_deg,3,4.0,0.1,-2.0,0.1,0,3,3,6,6,-2.4,-1.6,0.25,0.25,false,low_effective_samples;short_tail",
            "inconclusive",
        ),
        (
            "2,65,angle_rms_deg,3,2.0,0.1,-4.0,0.1,0,3,3,6,6,-4.43,-3.57,0.25,0.25,false,high_rhat;significant_drift",
            "not_equilibrated",
        ),
    ]
    if include_csv_status:
        header += ",equilibration_status"
        csv_lines = [header, *(f"{line},{status}" for line, status in rows)]
    else:
        csv_lines = [header, *(line for line, _ in rows)]
    (folder / "summary.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    (folder / "samples.csv").write_text(
        "condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site\n"
        "0,4,17,10,0.1,10,10,5.0,-1.0\n"
        "0,4,17,20,0.2,10,10,7.0,-1.0\n"
        "0,4,42,10,0.1,10,10,5.5,-1.1\n"
        "0,4,42,20,0.2,10,10,6.5,-1.1\n"
        "0,4,73,10,0.1,10,10,6.0,-1.2\n"
        "0,4,73,20,0.2,10,10,6.0,-1.2\n"
        "1,30,17,10,0.1,10,10,3.5,-1.2\n"
        "1,30,17,20,0.2,10,10,4.5,-1.2\n"
        "1,30,42,10,0.1,10,10,3.5,-1.3\n"
        "1,30,42,20,0.2,10,10,4.5,-1.3\n"
        "1,30,73,10,0.1,10,10,4.0,-1.4\n"
        "1,30,73,20,0.2,10,10,4.0,-1.4\n"
        "2,65,17,10,0.1,10,10,1.5,-1.5\n"
        "2,65,17,20,0.2,10,10,2.5,-1.5\n"
        "2,65,42,10,0.1,10,10,1.5,-1.6\n"
        "2,65,42,20,0.2,10,10,2.5,-1.6\n"
        "2,65,73,10,0.1,10,10,2.0,-1.7\n"
        "2,65,73,20,0.2,10,10,2.0,-1.7\n",
        encoding="utf-8",
    )
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Graphene Three-State",
        preset="21_graphene",
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[dict(path="interactions.stillinger_weber.lambda", values=[4.0, 30.0, 65.0])],
        conditions=[
            dict(
                condition_index=i,
                params={"interactions.stillinger_weber.lambda": val},
                config_file=f"condition-{i:02d}.yml",
            )
            for i, val in enumerate((4.0, 30.0, 65.0))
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
