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
from _lab_mcp_fixtures import make_no_imputation_lab_bundle
from _lab_mcp_fixtures import make_rich_lab_bundle as _make_rich_lab_bundle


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


def make_sweep_bundle(root, name, *, with_diagnostics=False, seeds=None, observables_by_cond=None):
    folder = root / name
    folder.mkdir()
    default_seeds = seeds is None
    seeds = [17, 42, 73] if default_seeds else list(seeds)
    raw_cond_vals = [
        (0, 1.0, [10.0, 20.0, 30.0]),
        (1, 2.0, [11.0, 22.0, 33.0]),
        (2, 3.0, [15.0, 25.0, 35.0]),
    ]
    cond_vals = [(idx, val, metrics[: len(seeds)]) for idx, val, metrics in raw_cond_vals]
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

    sweep_summary = dict(
        name="Sweep Study",
        backend="gpu",
        steps=40,
        seeds=seeds,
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


def make_lab_bundle(root, name):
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

            # thermo_curve and paired_comparison reject ZAO bundles with clear ValueErrors
            with self.assertRaisesRegex(ValueError, "zao"):
                _thermo_curve(root_fd, "e-zao", 42, 0, 10)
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
            self.assertIsNone(avail["engine"])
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

            # Verify both native (pymbar_version=None) and pymbar engines are accepted
            diag_path = self.sweep_diag / "diagnostics.json"
            original_diag = json.loads(diag_path.read_text(encoding="utf-8"))
            for eng, ver in (("native", None), ("pymbar", "4.0.3")):
                diag_path.write_text(
                    json.dumps(original_diag | {"engine": eng, "pymbar_version": ver}),
                    encoding="utf-8",
                )
                parsed = sampling_diagnostics_data(root_fd, "c-sweep-diag")
                self.assertEqual(parsed["status"], "available")
                self.assertEqual(parsed["engine"], eng)
            diag_path.write_text(
                json.dumps(original_diag | {"engine": "invalid_engine"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                sampling_diagnostics_data(root_fd, "c-sweep-diag")
            diag_path.write_text(json.dumps(original_diag), encoding="utf-8")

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
                        ["film-01", "film-02", "lab-01", "sweep-01"],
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


def _make_rich_sweep_bundle(root, name):
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73, 99, 101]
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
    analytics_params = dict(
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
                        temperature=dict(series_stats, mean=tval),
                        kinetic=series_stats,
                        potential=dict(series_stats, mean=pval),
                        total=series_stats,
                        pressure=series_stats,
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
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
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


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPNativeAdaptersTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.sweep = _make_rich_sweep_bundle(self.root, "rich-sweep")
        self.lab_19 = _make_rich_lab_bundle(self.root, "rich-lab")
        self.lab_8 = make_lab_bundle(self.root, "legacy-lab")
        self.zao = make_zao_bundle(self.root, "rich-zao")

    def test_sweep_and_lab_study_conditions_rigor_and_backward_compat(self):
        from research_mcp import _directory, study_conditions_data

        with _directory(self.root) as root_fd:
            sw = study_conditions_data(root_fd, "rich-sweep", offset=0, limit=10)
            self.assertEqual(sw["provenance_summary"]["preset_id"], "01_morse_liquids")
            self.assertNotIn("config_path", sw["provenance_summary"])
            self.assertNotIn("extra_prov_key", sw["provenance_summary"])
            self.assertEqual(sw["analytics_params"]["rdf_bins"], 80)
            self.assertNotIn("extra_ap", sw["analytics_params"])
            self.assertTrue(sw["conditions"][0]["caveats"]["canonical_fluctuations"])
            self.assertTrue(sw["conditions"][1]["caveats"]["any_drift_significant"])
            self.assertEqual(sw["conditions"][1]["caveats"]["omitted_observables"], ["rdf"])
            self.assertFalse(sw["conditions"][2]["caveats"]["canonical_fluctuations"])
            self.assertNotIn("untrusted_caveat_key", sw["conditions"][0]["caveats"])

            # 19-column lab summary.csv
            lab19 = study_conditions_data(root_fd, "rich-lab", offset=0, limit=10)
            c0 = lab19["conditions"][0]
            c1 = lab19["conditions"][1]
            self.assertIs(c0["equilibrated"], True)
            self.assertEqual(c0["equilibration_warnings"], [])
            self.assertIs(c1["equilibrated"], False)
            self.assertEqual(c1["equilibration_warnings"], ["significant_drift", "low_effective_samples"])
            obs1 = c1["observables"]["angle_rms_deg"]
            self.assertEqual(obs1["baseline_condition"], 0)
            self.assertEqual(obs1["valid_seeds"], 3)
            self.assertEqual(obs1["total_seeds"], 3)
            self.assertEqual(obs1["valid_frames"], 6)
            self.assertEqual(obs1["total_frames"], 6)
            self.assertAlmostEqual(obs1["paired_ci95_low"], -4.43)
            self.assertAlmostEqual(obs1["paired_ci95_high"], -3.57)
            self.assertAlmostEqual(obs1["sign_test_p"], 0.25)
            self.assertAlmostEqual(obs1["holm_p"], 0.25)

            # Older 8-column lab summary.csv still parses with None for optional columns
            lab8 = study_conditions_data(root_fd, "legacy-lab", offset=0, limit=10)
            self.assertIsNone(lab8["conditions"][0]["equilibrated"])
            self.assertIsNone(lab8["conditions"][0]["equilibration_warnings"])
            obs8 = lab8["conditions"][1]["observables"]["angle_rms_deg"]
            self.assertEqual(obs8["mean"], 2.0)
            self.assertIsNone(obs8["holm_p"])
            self.assertIsNone(obs8["valid_frames"])

    def test_paired_comparison_batch_holm_bh_and_caveats(self):
        from research_mcp import _directory, paired_comparison_data

        with _directory(self.root) as root_fd:
            # Batch sweep: 2 candidates x 2 metrics = 4 comparisons
            metrics = ["statistics.thermo.potential.mean", "statistics.thermo.temperature.mean"]
            batch = paired_comparison_data(
                root_fd, "rich-sweep", 0, all_conditions=True, metrics=metrics, p_adjust="bh"
            )
            self.assertEqual(batch["comparison_count"], 4)
            self.assertEqual(batch["p_adjust_method"], "bh")
            self.assertEqual(batch["candidate_conditions"], [1, 2])
            # Raw sign_test_p values for 5 seeds:
            # c1 pot: 5/5 pos -> 0.0625; c1 temp: 2 pos, 2 neg, 1 tie -> 1.0
            # c2 pot: 5/5 pos -> 0.0625; c2 temp: 5/5 pos -> 0.0625
            # Sorted valid ps: [0.0625, 0.0625, 0.0625, 1.0] (m=4)
            # Holm: [0.25, 0.25, 0.25, 1.0]; BH: [0.0625*4/3=0.083333..., ..., 1.0]
            by_key = {(c["candidate_condition"], c["metric"]): c["summary"] for c in batch["comparisons"]}
            self.assertAlmostEqual(by_key[(1, metrics[0])]["sign_test_p_holm"], 0.25, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[0])]["sign_test_p_bh"], 0.0625 * 4 / 3, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[0])]["sign_test_p_adjusted"], 0.0625 * 4 / 3, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[1])]["sign_test_p_holm"], 1.0, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[1])]["sign_test_p_bh"], 1.0, places=12)

            cav = batch["caveats"]
            self.assertTrue(cav["has_caveats"])
            self.assertFalse(cav["canonical_fluctuations"])
            self.assertEqual(cav["non_canonical_runs"], 1)
            self.assertEqual(cav["non_canonical_seeds"], [42])
            self.assertEqual(cav["runs_with_drift"], 1)
            self.assertEqual(cav["drift_significant_seeds"], [17])
            self.assertEqual(cav["omitted_observables_count"], 1)
            self.assertEqual(cav["omitted_observables_seeds"], [42])
            self.assertTrue(cav["analytics_params_mismatch"])
            self.assertEqual(cav["analytics_params_mismatch_count"], 1)
            self.assertEqual(cav["analytics_params_mismatch_seeds"], [73])

            # Lab batched paired comparison + caveats
            lab_batch = paired_comparison_data(
                root_fd,
                "rich-lab",
                0,
                candidates=[1],
                metrics=["angle_rms_deg", "potential_per_site"],
                p_adjust="holm",
            )
            self.assertEqual(lab_batch["comparison_count"], 2)
            self.assertTrue(lab_batch["caveats"]["has_caveats"])
            self.assertEqual(lab_batch["caveats"]["unequilibrated_conditions"], [1])
            self.assertEqual(lab_batch["caveats"]["drift_significant_seeds"], [17])
            self.assertAlmostEqual(lab_batch["comparisons"][0]["summary"]["sign_test_p_holm"], 0.5, places=12)

    def test_native_thermo_seed_structure_and_unavailable_tools(self):
        from research_mcp import (
            _directory,
            _thermo_curve,
            order_curve_data,
            order_summary_data,
            seed_summary_data,
            structure_factor_data,
        )

        with _directory(self.root) as root_fd:
            # Sweep thermo_curve and seed_summary with condition + seed
            tc_sw = _thermo_curve(root_fd, "rich-sweep", 17, 0, 1, condition=1)
            self.assertEqual(tc_sw["condition"], 1)
            self.assertEqual(tc_sw["rows"][0]["potential_energy"], 11.0)
            self.assertEqual(tc_sw["next_offset"], 1)
            ss_sw = seed_summary_data(root_fd, "rich-sweep", 17, condition=1)
            self.assertEqual(ss_sw["condition"], 1)
            self.assertTrue(ss_sw["caveats"]["drift_significant"]["temperature"])
            self.assertNotIn("extra_untrusted", ss_sw)
            self.assertNotIn("config_path", ss_sw["provenance"])

            # Lab thermo_curve, seed_summary, and structure_factor (modes.csv)
            tc_lab = _thermo_curve(root_fd, "rich-lab", 17, 0, 1, condition=1)
            self.assertEqual(tc_lab["rows"][0]["angle_rms_deg"], 1.5)
            self.assertEqual(tc_lab["next_offset"], 1)
            ss_lab = seed_summary_data(root_fd, "rich-lab", 17, condition=1)
            self.assertIs(ss_lab["equilibration"]["equilibrated"], False)
            self.assertTrue(ss_lab["equilibration"]["temperature"]["drift_significant"])
            self.assertEqual(ss_lab["frames"]["total_frames"], 2)
            self.assertAlmostEqual(ss_lab["metric_means"]["angle_rms_deg"], 2.0)
            self.assertNotIn("secret_key", ss_lab)

            sf_lab = structure_factor_data(root_fd, "rich-lab", seed=17, offset=0, limit=1, condition=0)
            self.assertEqual(sf_lab["rows"][0]["h"], -1)
            self.assertEqual(sf_lab["rows"][0]["s_k"], 1.25)
            self.assertEqual(sf_lab["next_offset"], 1)
            sf_lab_c1 = structure_factor_data(root_fd, "rich-lab", condition=1)
            self.assertEqual(len(sf_lab_c1["rows"]), 1)
            self.assertEqual(sf_lab_c1["rows"][0]["h"], -2)

            # Unavailable structured responses instead of ValueError
            for study in ("rich-sweep", "rich-lab", "rich-zao"):
                self.assertEqual(order_summary_data(root_fd, study)["status"], "unavailable")
                self.assertEqual(order_curve_data(root_fd, study, 17)["status"], "unavailable")
            self.assertEqual(structure_factor_data(root_fd, "rich-sweep", seed=17)["status"], "unavailable")
            self.assertEqual(structure_factor_data(root_fd, "legacy-lab", seed=17)["status"], "unavailable")

    def test_malformed_caveats_and_symlink_rejection_on_native_files(self):
        from research_mcp import (
            _bundle,
            _directory,
            _thermo_curve,
            structure_factor_data,
            study_conditions_data,
        )

        with _directory(self.root) as root_fd:
            # Symlinked sweep thermo file rejected
            tfile = self.sweep / "run_c000_s17_thermo.csv"
            outside = self.root.parent / "outside_thermo.csv"
            tfile.rename(outside)
            tfile.symlink_to(outside)
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "rich-sweep", 17, 0, 10, condition=0)
            tfile.unlink()
            outside.rename(tfile)

            # Symlinked lab modes.csv rejected
            mfile = self.lab_19 / "modes.csv"
            outside_m = self.root.parent / "outside_modes.csv"
            mfile.rename(outside_m)
            mfile.symlink_to(outside_m)
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "rich-lab"):
                    self.fail("symlinked modes.csv was followed")
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "rich-lab", condition=0)
            mfile.unlink()
            outside_m.rename(mfile)

            # Malformed sweep caveats rejected
            bad_sweep = _make_rich_sweep_bundle(self.root, "bad-caveats")
            sw_path = bad_sweep / "sweep_summary.json"
            doc = json.loads(sw_path.read_text(encoding="utf-8"))
            doc["conditions"][0]["caveats"]["canonical_fluctuations"] = "yes"
            sw_path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                study_conditions_data(root_fd, "bad-caveats")

            # Malformed lab equilibration_warnings rejected
            bad_lab = _make_rich_lab_bundle(self.root, "bad-lab-warn")
            sum_path = bad_lab / "summary.csv"
            sum_path.write_text(
                sum_path.read_text(encoding="utf-8").replace("significant_drift", "bad warning!"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                study_conditions_data(root_fd, "bad-lab-warn")

    def test_lab_strict_no_imputation_and_collapse_reason(self):
        from research_mcp import (
            _directory,
            paired_comparison_data,
            seed_summary_data,
            study_conditions_data,
        )

        make_no_imputation_lab_bundle(self.root, "disordered-lab")
        partial_reason = "partial_missing_fits (11/12 frames, 2/3 complete seeds)"
        dist_reason = "partial_missing_fits (10/12 frames, 1/3 complete seeds)"
        with _directory(self.root) as root_fd:
            # 1. study_conditions_data exposes collapse_reason from study.json (and None on legacy bundles)
            conds = study_conditions_data(root_fd, "disordered-lab", offset=0, limit=10)
            c0_obs = conds["conditions"][0]["observables"]
            c1_obs = conds["conditions"][1]["observables"]
            self.assertIsNone(c0_obs["angle_rms_deg"]["collapse_reason"])
            self.assertEqual(c0_obs["shift_rms"]["collapse_reason"], "no_reference_angle")
            self.assertEqual(c1_obs["angle_rms_deg"]["collapse_reason"], partial_reason)
            self.assertEqual(c1_obs["distance_sd"]["collapse_reason"], dist_reason)
            self.assertEqual(c1_obs["shift_rms"]["collapse_reason"], "no_reference_angle")
            self.assertIsNone(c1_obs["potential_per_site"]["collapse_reason"])

            legacy = study_conditions_data(root_fd, "legacy-lab", offset=0, limit=10)
            self.assertIsNone(legacy["conditions"][1]["observables"]["angle_rms_deg"]["collapse_reason"])

            # 2. seed_summary_data collapses partial-frame and all-missing metrics to None
            s73 = seed_summary_data(root_fd, "disordered-lab", 73, condition=1)
            self.assertEqual(s73["samples_count"], 4)
            self.assertEqual(s73["frames"]["total_frames"], 4)
            self.assertEqual(s73["frames"]["valid_frames"]["angle_rms_deg"], 3)
            self.assertIsNone(s73["metric_means"]["angle_rms_deg"])
            self.assertIsNone(s73["metric_means"]["distance_sd"])
            self.assertIsNone(s73["metric_means"]["shift_rms"])
            self.assertAlmostEqual(s73["metric_means"]["potential_per_site"], -1.7)

            # 3. paired_comparison_data with 1 collapsed seed computes stats on 2 complete pairs + caveats
            partial_cmp = paired_comparison_data(root_fd, "disordered-lab", 0, 1, "angle_rms_deg")
            by_seed = {p["seed"]: p for p in partial_cmp["pairs"]}
            self.assertAlmostEqual(by_seed[17]["delta"], -4.0)
            self.assertAlmostEqual(by_seed[42]["delta"], -4.0)
            self.assertIsNone(by_seed[73]["delta"])
            self.assertIs(by_seed[73]["collapsed"], True)
            self.assertEqual(partial_cmp["summary"]["n"], 2)
            self.assertAlmostEqual(partial_cmp["summary"]["mean_delta"], -4.0)
            self.assertEqual(partial_cmp["summary"]["sign_test_p"], 0.5)
            self.assertTrue(partial_cmp["caveats"]["has_caveats"])
            self.assertEqual(partial_cmp["caveats"]["excluded_seeds"], [73])
            self.assertEqual(partial_cmp["caveats"]["collapse_reason"], partial_reason)

            # 4. paired_comparison_data with <2 complete pairs (1 pair and 0 pairs) collapses cleanly
            one_pair = paired_comparison_data(root_fd, "disordered-lab", 0, 1, "distance_sd")
            self.assertEqual(one_pair["summary"]["n"], 1)
            for key in ("mean_delta", "median_delta", "sd_delta", "sem_delta", "sign_test_p"):
                self.assertIsNone(one_pair["summary"][key])
            self.assertEqual(one_pair["caveats"]["excluded_seeds"], [42, 73])
            self.assertEqual(one_pair["caveats"]["collapse_reason"], dist_reason)

            zero_pairs = paired_comparison_data(root_fd, "disordered-lab", 0, 1, "shift_rms")
            self.assertEqual(zero_pairs["summary"]["n"], 0)
            self.assertIsNone(zero_pairs["summary"]["mean_delta"])
            self.assertEqual(zero_pairs["caveats"]["excluded_seeds"], [17, 42, 73])
            self.assertEqual(zero_pairs["caveats"]["collapse_reason"], "no_reference_angle")

            # 5. Batch paired_comparison_data propagates None p-values and aggregates caveats
            batch = paired_comparison_data(
                root_fd,
                "disordered-lab",
                0,
                candidates=[1],
                metrics=["angle_rms_deg", "distance_sd", "shift_rms", "potential_per_site"],
                p_adjust="holm",
            )
            by_metric = {c["metric"]: c for c in batch["comparisons"]}
            self.assertIsNone(by_metric["distance_sd"]["summary"]["sign_test_p_holm"])
            self.assertIsNone(by_metric["shift_rms"]["summary"]["sign_test_p_adjusted"])
            self.assertAlmostEqual(by_metric["potential_per_site"]["summary"]["sign_test_p_holm"], 0.5)
            self.assertTrue(batch["caveats"]["has_caveats"])
            self.assertEqual(batch["caveats"]["excluded_seeds"], [17, 42, 73])
            self.assertIn(partial_reason, batch["caveats"]["collapse_reasons"])
            self.assertIn("no_reference_angle", batch["caveats"]["collapse_reasons"])

    def test_lab_no_imputation_legacy_and_fail_closed_validation(self):
        from research_mcp import (
            _directory,
            paired_comparison_data,
            seed_summary_data,
            study_conditions_data,
        )

        # Legacy minimal study.json with a blank samples.csv cell
        legacy_blank = make_lab_bundle(self.root, "legacy-blank-lab")
        samples_path = legacy_blank / "samples.csv"
        samples_path.write_text(
            samples_path.read_text(encoding="utf-8").replace(
                "1,65,73,20,0.2,10,10,2.0,-1.7", "1,65,73,20,0.2,10,10,,-1.7"
            ),
            encoding="utf-8",
        )
        # Malformed non-numeric cell must still fail closed
        bad_cell = make_lab_bundle(self.root, "bad-cell-lab")
        bad_samples = bad_cell / "samples.csv"
        bad_samples.write_text(
            bad_samples.read_text(encoding="utf-8").replace(
                "1,65,73,20,0.2,10,10,2.0,-1.7", "1,65,73,20,0.2,10,10,oops,-1.7"
            ),
            encoding="utf-8",
        )
        # Malformed collapse_reason (wrong type / empty / too long) must fail closed
        bad_reason = make_no_imputation_lab_bundle(self.root, "bad-reason-lab")
        bad_study = bad_reason / "study.json"

        with _directory(self.root) as root_fd:
            cmp_legacy = paired_comparison_data(root_fd, "legacy-blank-lab", 0, 1, "angle_rms_deg")
            self.assertEqual(cmp_legacy["summary"]["n"], 2)
            self.assertEqual(cmp_legacy["caveats"]["excluded_seeds"], [73])
            self.assertIsNone(cmp_legacy["caveats"]["collapse_reason"])
            s_legacy = seed_summary_data(root_fd, "legacy-blank-lab", 73, condition=1)
            self.assertIsNone(s_legacy["metric_means"]["angle_rms_deg"])

            with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                paired_comparison_data(root_fd, "bad-cell-lab", 0, 1, "angle_rms_deg")
            with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                seed_summary_data(root_fd, "bad-cell-lab", 73, condition=1)

            for invalid_reason in (123, "", "x" * 257):
                doc = json.loads(bad_study.read_text(encoding="utf-8"))
                doc["conditions"][1]["metrics"]["angle_rms_deg"]["collapse_reason"] = invalid_reason
                bad_study.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                    study_conditions_data(root_fd, "bad-reason-lab", offset=0, limit=10)
                with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                    paired_comparison_data(root_fd, "bad-reason-lab", 0, 1, "angle_rms_deg")

    @unittest.skipUnless(os.environ.get("HIVE_BIN"), "requires HIVE_BIN for native CLI parity")
    def test_paired_comparison_cli_parity_with_native_binary(self):
        import math
        import subprocess

        from research_mcp import _directory, paired_comparison_data

        hive_bin = os.environ["HIVE_BIN"]
        sweep_dir = self.root / "cli-morse"
        subprocess.run(
            [
                hive_bin,
                "sweep",
                "--preset",
                "01_morse_liquids",
                "--backend",
                "cpu",
                "--steps",
                "40",
                "--seeds",
                "17,42,73",
                "--set",
                "simulation.count=32",
                "--param",
                "simulation.targetVelocity=0.5,1.0,1.5",
                "--out-dir",
                str(sweep_dir),
            ],
            check=True,
            capture_output=True,
        )
        metrics = ["statistics.thermo.temperature.mean", "statistics.thermo.potential.mean"]
        with _directory(self.root) as root_fd:
            for p_adjust in ("holm", "bh"):
                cli_raw = subprocess.check_output(
                    [
                        hive_bin,
                        "paired-sweep",
                        str(sweep_dir),
                        "--baseline",
                        "0",
                        "--all-conditions",
                        "--metric",
                        metrics[0],
                        "--metric",
                        metrics[1],
                        "--p-adjust",
                        p_adjust,
                    ],
                    text=True,
                )
                cli = json.loads(cli_raw)
                mcp = paired_comparison_data(
                    root_fd, "cli-morse", 0, all_conditions=True, metrics=metrics, p_adjust=p_adjust
                )
                self.assertEqual(mcp["comparison_count"], cli["comparison_count"])
                self.assertEqual(mcp["caveats"], cli["caveats"])
                for mc, cc in zip(mcp["comparisons"], cli["comparisons"], strict=True):
                    self.assertEqual(mc["caveats"], cc["caveats"])
                    for key in ("sign_test_p", "sign_test_p_adjusted", "sign_test_p_holm", "sign_test_p_bh"):
                        mv, cv = mc["summary"][key], cc["summary"][key]
                        if mv is None or cv is None:
                            self.assertEqual(mv, cv)
                        else:
                            self.assertTrue(math.isclose(mv, cv, rel_tol=1e-12, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
