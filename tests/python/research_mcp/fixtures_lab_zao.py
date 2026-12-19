"""Shared lab and ZAO bundle fixture builders for research_mcp tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fixtures_sweep import RO_CRATE_DOC

LAB_SAMPLES_CSV = (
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
    "1,65,73,20,0.2,10,10,2.0,-1.7\n"
)


def _lab_eq_seeds(seeds: list[int], *, drift_seed: int | None = None, g: float = 1.0) -> list[dict[str, Any]]:
    return [
        dict(
            seed=s,
            n=2,
            drift=0.5 if s == drift_seed else (0.01 if drift_seed is not None else -0.01),
            drift_err=0.05 if drift_seed is not None else 0.04,
            drift_significant=(s == drift_seed),
            g=g,
            n_eff=1.3 if g > 1.2 else (1.8 if g > 1.0 else 2.0),
        )
        for s in seeds
    ]


def make_lab_bundle(root: Path, name: str, *, rich: bool = False) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    if rich:
        trials = [
            dict(seed=s, total_frames=2, valid_frames=dict(angle_rms_deg=2, potential_per_site=2))
            for s in seeds
        ]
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
                        temperature=dict(seeds=_lab_eq_seeds(seeds, g=1.1)),
                        potential_per_site=dict(seeds=_lab_eq_seeds(seeds)),
                    ),
                    trials=trials,
                ),
                dict(
                    value=65.0,
                    equilibration=dict(
                        samples_per_seed=2,
                        equilibrated=False,
                        warnings=["significant_drift", "low_effective_samples"],
                        temperature=dict(seeds=_lab_eq_seeds(seeds, drift_seed=17, g=1.5)),
                        potential_per_site=dict(seeds=_lab_eq_seeds(seeds)),
                    ),
                    trials=trials,
                ),
            ],
        )
        summary_csv = (
            "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
            "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
            "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n"
            "0,4,angle_rms_deg,3,6.0,0.2,,,0,3,3,6,6,,,,,true,\n"
            "1,65,angle_rms_deg,3,2.0,0.1,-4.0,0.1,0,3,3,6,6,-4.43,-3.57,0.25,0.25,false,significant_drift;low_effective_samples\n"
        )
        (folder / "modes.csv").write_text(
            "condition,seed,step,h,k,l,kx,ky,kz,s_k\n"
            "0,17,20,-1,0,0,-0.5,0.0,0.0,1.25\n"
            "0,17,20,0,1,0,0.0,0.5,0.0,2.50\n"
            "1,17,20,-2,1,0,-1.0,0.5,0.0,3.75\n",
            encoding="utf-8",
        )
    else:
        study_doc = {"version": "0.10.0", "name": "Graphene"}
        summary_csv = (
            "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem\n"
            "0,4,angle_rms_deg,3,6.0,0.2,,\n"
            "1,65,angle_rms_deg,3,2.0,0.1,-4.0,0.1\n"
        )

    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(summary_csv, encoding="utf-8")
    (folder / "samples.csv").write_text(LAB_SAMPLES_CSV, encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")

    artifacts: dict[str, Any] = dict(
        study_json="study.json",
        summary_csv="summary.csv",
        samples_csv="samples.csv",
        diagnostics=None,
        ro_crate="ro-crate-metadata.json",
    )
    if rich:
        artifacts["modes_csv"] = "modes.csv"
    manifest: dict[str, Any] = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Graphene Rich" if rich else "Graphene",
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.12.1" if rich else "0.10.0",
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
        artifacts=artifacts,
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    if rich:
        manifest["preset"] = "21_graphene"
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_rich_lab_bundle(root: Path, name: str) -> Path:
    return make_lab_bundle(root, name, rich=True)


def make_zao_bundle(root: Path, name: str, *, with_embedding: bool = True) -> Path:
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
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")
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
