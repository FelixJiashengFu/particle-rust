"""Shared Lab bundle fixtures for test_research_mcp.py."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def make_rich_lab_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    study_doc = dict(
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


def _sample_rows_for_no_imputation() -> list[str]:
    rows = [
        "condition,value,seed,step,time,centers,fitted,angle_rms_deg,distance_sd,shift_rms,potential_per_site"
    ]
    # Condition 0: 3 seeds x 4 frames, all angle/distance/potential valid; shift_rms all blank (no_reference_angle)
    for seed, base_angle, base_pot in ((17, 6.0, -1.0), (42, 7.0, -1.1), (73, 8.0, -1.2)):
        for frame in range(4):
            step = (frame + 1) * 10
            rows.append(
                f"0,4,{seed},{step},{step / 100:.2f},10,10,{base_angle},{0.2 + frame * 0.01},,{base_pot}"
            )
    # Condition 1: 3 seeds x 4 frames:
    # - angle_rms_deg: seed 73 missing 1 of 4 frames (3/4 valid -> 2 complete seeds, 11/12 frames)
    # - distance_sd: seeds 42 and 73 each missing 1 frame (only 1 complete seed -> <2 pairs)
    # - shift_rms: all blank (0/12 frames -> no_reference_angle)
    # - potential_per_site: all valid
    for seed, cand_angle, cand_pot in ((17, 2.0, -1.5), (42, 3.0, -1.6), (73, 4.0, -1.7)):
        for frame in range(4):
            step = (frame + 1) * 10
            angle_cell = "" if (seed == 73 and frame == 3) else str(cand_angle)
            dist_cell = "" if (seed in (42, 73) and frame == 2) else f"{0.1 + frame * 0.01}"
            rows.append(f"1,65,{seed},{step},{step / 100:.2f},10,10,{angle_cell},{dist_cell},,{cand_pot}")
    return rows


def make_no_imputation_lab_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    partial_angle_reason = "partial_missing_fits (11/12 frames, 2/3 complete seeds)"
    partial_dist_reason = "partial_missing_fits (10/12 frames, 1/3 complete seeds)"
    study_doc: dict[str, Any] = dict(
        version="0.12.1",
        name="Disordered Lab",
        conditions=[
            dict(
                value=4.0,
                trials=[
                    dict(
                        seed=s,
                        total_frames=4,
                        valid_frames=dict(angle_rms_deg=4, distance_sd=4, shift_rms=0, potential_per_site=4),
                    )
                    for s in seeds
                ],
                metrics=dict(
                    angle_rms_deg=dict(collapse_reason=None),
                    distance_sd=dict(collapse_reason=None),
                    shift_rms=dict(collapse_reason="no_reference_angle"),
                    potential_per_site=dict(collapse_reason=None),
                ),
            ),
            dict(
                value=65.0,
                trials=[
                    dict(
                        seed=s,
                        total_frames=4,
                        valid_frames=dict(
                            angle_rms_deg=3 if s == 73 else 4,
                            distance_sd=3 if s in (42, 73) else 4,
                            shift_rms=0,
                            potential_per_site=4,
                        ),
                    )
                    for s in seeds
                ],
                metrics=dict(
                    angle_rms_deg=dict(collapse_reason=partial_angle_reason),
                    distance_sd=dict(collapse_reason=partial_dist_reason),
                    shift_rms=dict(collapse_reason="no_reference_angle"),
                    potential_per_site=dict(collapse_reason=None),
                ),
            ),
        ],
    )
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n"
        "0,4,angle_rms_deg,3,7.0,0.5,,,0,3,3,12,12,,,,,true,\n"
        "0,4,distance_sd,3,0.215,0.0,,,0,3,3,12,12,,,,,true,\n"
        "0,4,shift_rms,3,,,,,0,0,3,0,12,,,,,true,\n"
        "0,4,potential_per_site,3,-1.1,0.05,,,0,3,3,12,12,,,,,true,\n"
        "1,65,angle_rms_deg,3,,,,,0,2,3,11,12,,,,,true,\n"
        "1,65,distance_sd,3,,,,,0,1,3,10,12,,,,,true,\n"
        "1,65,shift_rms,3,,,,,0,0,3,0,12,,,,,true,\n"
        "1,65,potential_per_site,3,-1.6,0.05,-0.5,0.0,0,3,3,12,12,-0.5,-0.5,0.25,0.25,true,\n",
        encoding="utf-8",
    )
    (folder / "samples.csv").write_text("\n".join(_sample_rows_for_no_imputation()) + "\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Disordered Lab",
        backend="cpu",
        seeds=seeds,
        steps=40,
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
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder
