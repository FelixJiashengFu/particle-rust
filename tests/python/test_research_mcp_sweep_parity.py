"""Unit tests for native hive-study/2 sweep parity in Research MCP adapters."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import _paths  # noqa: F401
from research_mcp import (
    _directory,
    order_curve_data,
    order_summary_data,
    paired_comparison_data,
    seed_summary_data,
    structure_factor_data,
)

SEEDS = [17, 42]

ANALYTICS_PARAMS: dict[str, Any] = {
    "stats_discard": 0.2,
    "msd_fit_skip": 0.3,
    "rdf_r_max": 4.0,
    "rdf_bins": 32,
    "sq_q_points": 16,
    "density_axis": 2,
    "density_bins": 8,
    "velocity_bins": 16,
    "dbscan_radius": 1.5,
    "dbscan_min_points": 4,
    "dbscan_species_filter": None,
    "max_heavy_particles": 5000,
    "materials": None,
    "materials_pairs": [],
}
SERIES_STATS: dict[str, Any] = dict(
    zip(
        "n mean std sem inefficiency drift drift_err span min max".split(),
        [10, 0.5, 0.05, 0.015, 1.2, 0.001, 0.01, 0.2, 0.4, 0.6],
    )
)
DIFFUSION_FIT: dict[str, Any] = dict(
    d=0.125, slope=0.75, intercept=0.02, r2=0.99, alpha=1.01, t_from=0.02, t_to=0.08, n=8
)
RDF_SHELLS: dict[str, Any] = dict(first_peak_r=1.12, first_peak_g=2.45, first_min_r=1.58, coordination=11.4)


def _make_run_doc(
    *,
    seed: int,
    cond_idx: int,
    params: dict[str, float],
    include_curves: bool,
    trajectory_analyses: dict[str, Any] | None,
) -> dict[str, Any]:
    pval = -2.0 - cond_idx * 0.5 - seed * 0.01
    q6_val = 0.42 + cond_idx * 0.15 + seed * 0.001
    pk = {"q": 6.28, "s": 2.1 + cond_idx * 0.2}
    prov: dict[str, Any] = dict(
        schema_version="2.0.0",
        app_version="0.12.1",
        seed=seed,
        dt=0.002,
        backend="cpu",
        annealing=False,
        config_path="/secret/private/config.yml",
        overrides={"params": {"simulation.count": 32, **params}},
        analytics_params=ANALYTICS_PARAMS,
    )
    if trajectory_analyses is not None:
        prov["trajectory_analyses"] = trajectory_analyses

    doc: dict[str, Any] = dict(
        schema_version="2.0.0",
        backend="cpu",
        step=40,
        sim_time=0.08,
        particle_count=32,
        is_3d=True,
        box_size=[10.0, 10.0, 10.0],
        boundary="Periodic",
        integrator="VelocityVerlet",
        thermostat="Langevin",
        wall_seconds=0.15,
        extra_untrusted="must-not-leak",
        provenance=prov,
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
            kinetic_energy=1.0,
            potential_energy=pval,
            total_energy=1.0 + pval,
            temperature=0.9,
            msqv=1.8,
            pressure=0.4,
            samples_recorded=10,
        ),
        statistics=dict(
            equilibration_discard=0.2,
            msd_fit_skip=0.3,
            number_density=0.032,
            ensemble="Nvt",
            canonical_fluctuations=True,
            thermo=dict(
                temperature=SERIES_STATS,
                kinetic=SERIES_STATS,
                potential={**SERIES_STATS, "mean": pval},
                total=SERIES_STATS,
                pressure=SERIES_STATS,
                ensemble="Nvt",
                cv_per_particle=1.5,
            ),
            diffusion=DIFFUSION_FIT,
            per_species_diffusion={"A": DIFFUSION_FIT},
            rdf_shells=RDF_SHELLS,
            pair_rdf_shells={"A-A": RDF_SHELLS},
            structure_factor_peak=pk,
            pair_structure_factor_peaks={"A-A": pk},
        ),
        order_parameters=dict(
            psi4_local_mean=0.1,
            psi6_local_mean=0.2,
            q4_local_mean=0.15,
            q6_local_mean=q6_val,
            cutoff_used=1.5,
            qualified_fraction=0.95,
            mean_neighbors=10.5,
            psi4_global=0.05,
            psi6_global=0.12,
            q4_global=0.08,
            q6_global=q6_val * 0.8,
        ),
        order_history=dict(
            metric="q6",
            samples_recorded=5,
            latest={"time": 0.08, "value": q6_val * 0.8},
            stats={**SERIES_STATS, "mean": q6_val * 0.78},
        ),
        structure_factor=dict(q_points=4, peak=pk, pair_peaks={"A-A": pk}),
        clusters=dict(
            num_clusters=2,
            noise_count=3,
            mean_size=14.5,
            largest_cluster=18,
            size_histogram=[[11, 1], [18, 1]],
        ),
        density_profile=dict(axis=2, bins=8, segregation=0.04, species_count=1),
        materials=dict(
            species_a_id=0,
            species_b_id=0,
            axis_name="z",
            species_a=0,
            species_b=0,
            species_a_name="A",
            species_b_name="A",
            cutoff=1.5,
            axis=2,
            bins=8,
            count_a=32,
            count_b=32,
            pair_count=120,
            coordination_a=7.5,
            coordination_b=7.5,
            aggregate_count=2,
            largest_aggregate=18,
            overlap=0.85,
            axis_min=0.0,
            axis_length=10.0,
        ),
        bonds=dict(
            total_bonds=60,
            periodic_wrapping_bonds=4,
            mean_length=1.12,
            min_length=0.98,
            max_length=1.29,
            std_length=0.06,
            per_pair=[
                dict(
                    pair="A-A", count=60, mean_length=1.12, min_length=0.98, max_length=1.29, std_length=0.06
                )
            ],
        ),
        msd=dict(
            samples_recorded=8,
            latest=dict(
                time=0.08,
                msd=0.14,
                diffusion_coeff=0.125,
                per_species_msd=[0.14],
                per_species_diffusion=[0.125],
            ),
            diffusion=DIFFUSION_FIT,
            per_species_diffusion={"A": DIFFUSION_FIT},
        ),
        rdf=dict(r_max=4.0, bins=32, pair_count=1, shells=RDF_SHELLS, pair_shells={"A-A": RDF_SHELLS}),
        velocity_histogram=dict(
            mean_speed=1.2,
            rms_speed=1.34,
            bins=16,
            per_species={"A": dict(count=32, mass=1.0, mean_speed=1.2, rms_speed=1.34)},
        ),
    )
    if include_curves:
        doc["curves"] = {
            "order_history": [
                [0.00, 0.20 + cond_idx * 0.1],
                [0.02, 0.25 + cond_idx * 0.1],
                [0.04, 0.30 + cond_idx * 0.1],
                [0.06, 0.32 + cond_idx * 0.1],
                [0.08, q6_val * 0.8],
            ],
            "structure_factor": {
                "q": [1.5, 3.0, 6.28, 9.0],
                "s": [0.4, 0.9, 2.1 + cond_idx * 0.2, 1.05],
                "peak": [6.28, 2.1 + cond_idx * 0.2],
            },
        }
    return doc


def _build_native_sweep(
    root: Path,
    name: str,
    *,
    include_curves: bool = False,
    with_xyz: bool = True,
    traj_by_run: dict[tuple[int, int], dict[str, Any] | None] | None = None,
) -> Path:
    folder = root / name
    folder.mkdir()
    conditions_summary = []
    conditions_manifest = []
    runs = []
    for idx, vel in enumerate((0.5, 1.0)):
        params = {"simulation.targetVelocity": vel}
        run_files = []
        thermo_files = []
        xyz_files = []
        for seed in SEEDS:
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            xfile = f"run_c{idx:03}_s{seed}.xyz.gz"
            run_files.append(rfile)
            thermo_files.append(tfile)
            xyz_files.append(xfile)
            ta = traj_by_run.get((idx, seed)) if traj_by_run is not None else None
            doc = _make_run_doc(
                seed=seed, cond_idx=idx, params=params, include_curves=include_curves, trajectory_analyses=ta
            )
            (folder / rfile).write_text(json.dumps(doc), encoding="utf-8")
            (folder / tfile).write_text("step,time,potential_energy\n0,0,-2.0\n", encoding="utf-8")
            if with_xyz:
                (folder / xfile).write_bytes(b"xyz-frame")
            runs.append(
                dict(
                    condition_index=idx,
                    seed=seed,
                    file=rfile,
                    thermo_file=tfile,
                    xyz_file=xfile if with_xyz else None,
                    wall_seconds=0.15,
                )
            )
        conditions_summary.append(
            dict(
                condition_index=idx,
                params=params,
                n_seeds=len(SEEDS),
                run_files=run_files,
                observables={
                    "statistics.thermo.potential.mean": {"mean": -2.0 - idx * 0.5, "std": 0.1, "sem": 0.07},
                    "order_parameters.q6_global": {"mean": 0.35 + idx * 0.12, "std": 0.02, "sem": 0.014},
                    "order_history.latest.value": {"mean": 0.35 + idx * 0.12, "std": 0.02, "sem": 0.014},
                },
            )
        )
        c_manifest: dict[str, Any] = dict(
            condition_index=idx, params=params, run_files=run_files, thermo_files=thermo_files
        )
        if with_xyz:
            c_manifest["xyz_files"] = xyz_files
        conditions_manifest.append(c_manifest)

    summary_doc = dict(
        name=name,
        backend="cpu",
        steps=40,
        seeds=SEEDS,
        fixed_overrides={"simulation.count": 32},
        axes=[{"path": "simulation.targetVelocity", "values": [0.5, 1.0]}],
        total_runs=len(runs),
        wall_seconds=0.6,
        analytics_params=ANALYTICS_PARAMS,
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(summary_doc), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,2\n1,2\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest_doc = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name=name,
        backend="cpu",
        seeds=SEEDS,
        steps=40,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[{"path": "simulation.targetVelocity", "values": [0.5, 1.0]}],
        conditions=conditions_manifest,
        artifacts=dict(
            sweep_summary="sweep_summary.json",
            sweep_table="sweep_table.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics={"status": "unavailable", "file": None},
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest_doc), encoding="utf-8")
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPSweepParityTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_seed_summary_preserves_all_statistics_observables_and_trajectory_provenance(self) -> None:
        traj = {"contact_survival": {"cutoff": 1.6, "species": [0, 1], "stride": 2}}
        _build_native_sweep(
            self.root,
            "full-sweep",
            include_curves=False,
            with_xyz=True,
            traj_by_run={(0, 17): traj, (0, 42): traj, (1, 17): traj, (1, 42): traj},
        )
        with _directory(self.root) as root_fd:
            res = seed_summary_data(root_fd, "full-sweep", 17, condition=1)
        self.assertNotIn("extra_untrusted", res)
        self.assertNotIn("config_path", res["provenance"])
        self.assertEqual(res["provenance"]["trajectory_analyses"], traj)
        self.assertAlmostEqual(res["wall_seconds"], 0.15)

        stats = res["statistics"]
        expected_stats = set(
            "equilibration_discard msd_fit_skip number_density ensemble canonical_fluctuations "
            "thermo diffusion per_species_diffusion rdf_shells pair_rdf_shells structure_factor_peak".split()
        )
        self.assertTrue(expected_stats.issubset(stats))
        self.assertAlmostEqual(stats["diffusion"]["d"], 0.125)
        self.assertAlmostEqual(stats["rdf_shells"]["coordination"], 11.4)
        self.assertAlmostEqual(stats["structure_factor_peak"]["s"], 2.3)

        expected_top = set(
            "order_parameters order_history structure_factor clusters density_profile "
            "materials bonds msd rdf velocity_histogram".split()
        )
        self.assertTrue(expected_top.issubset(res))
        self.assertEqual(res["clusters"]["largest_cluster"], 18)
        self.assertEqual(res["bonds"]["total_bonds"], 60)
        self.assertEqual(res["velocity_histogram"]["per_species"]["A"]["count"], 32)

    def test_paired_comparison_flags_trajectory_analyses_mismatches(self) -> None:
        base_ta = {"contact_survival": {"cutoff": 1.6}}
        cand_ta = {"contact_survival": {"cutoff": 2.0}}
        _build_native_sweep(
            self.root,
            "cross-mismatch",
            traj_by_run={(0, 17): base_ta, (0, 42): base_ta, (1, 17): cand_ta, (1, 42): cand_ta},
        )
        _build_native_sweep(
            self.root,
            "within-mismatch",
            traj_by_run={(0, 17): base_ta, (0, 42): cand_ta, (1, 17): base_ta, (1, 42): base_ta},
        )
        _build_native_sweep(
            self.root,
            "empty-vs-absent",
            traj_by_run={(0, 17): {}, (0, 42): None, (1, 17): {}, (1, 42): None},
        )
        with _directory(self.root) as root_fd:
            cross = paired_comparison_data(
                root_fd, "cross-mismatch", 0, 1, "statistics.thermo.potential.mean"
            )
            self.assertTrue(cross["caveats"]["analytics_params_mismatch"])
            self.assertEqual(cross["caveats"]["analytics_params_mismatch_count"], 2)
            self.assertEqual(cross["caveats"]["analytics_params_mismatch_seeds"], [17, 42])
            self.assertEqual(len(cross["caveats"]["flagged_runs"]), 2)
            self.assertTrue(
                all("analytics_params_mismatch" in r["reasons"] for r in cross["caveats"]["flagged_runs"])
            )

            within = paired_comparison_data(
                root_fd, "within-mismatch", 0, 1, "statistics.thermo.potential.mean"
            )
            self.assertTrue(within["caveats"]["analytics_params_mismatch"])
            self.assertEqual(within["caveats"]["analytics_params_mismatch_count"], 1)
            self.assertEqual(within["caveats"]["analytics_params_mismatch_seeds"], [42])

            empty = paired_comparison_data(
                root_fd, "empty-vs-absent", 0, 1, "statistics.thermo.potential.mean"
            )
            self.assertFalse(empty["caveats"]["analytics_params_mismatch"])
            self.assertEqual(empty["caveats"]["analytics_params_mismatch_count"], 0)

    def test_order_summary_order_curve_and_structure_factor_default_sweep(self) -> None:
        _build_native_sweep(self.root, "default-sweep", include_curves=False, with_xyz=True)
        with _directory(self.root) as root_fd:
            os0 = order_summary_data(root_fd, "default-sweep")
            self.assertEqual(os0["status"], "available")
            self.assertEqual(os0["condition"], 0)
            self.assertEqual(os0["dimensions"], 3)
            self.assertIn("order_parameters.q6_global", os0["observables"])
            self.assertEqual(len(os0["runs"]), 2)

            os1 = order_summary_data(root_fd, "default-sweep", condition=1)
            self.assertEqual(os1["condition"], 1)
            self.assertGreater(
                os1["observables"]["order_parameters.q6_global"]["mean"],
                os0["observables"]["order_parameters.q6_global"]["mean"],
            )

            oc = order_curve_data(root_fd, "default-sweep", 17, condition=1)
            self.assertEqual(oc["status"], "available")
            self.assertFalse(oc["curves_available"])
            self.assertEqual(oc["metric"], "q6")
            self.assertEqual(oc["samples_recorded"], 5)
            self.assertIsNotNone(oc["latest"])
            self.assertEqual(oc["rows"], [])

            sf = structure_factor_data(root_fd, "default-sweep", seed=17, condition=1)
            self.assertEqual(sf["status"], "available")
            self.assertFalse(sf["curves_available"])
            self.assertEqual(sf["q_points"], 4)
            self.assertAlmostEqual(sf["peak"]["s"], 2.3)
            self.assertEqual(sf["rows"], [])

    def test_order_curve_and_structure_factor_include_curves_pagination(self) -> None:
        _build_native_sweep(self.root, "curves-sweep", include_curves=True, with_xyz=True)
        with _directory(self.root) as root_fd:
            page1 = order_curve_data(root_fd, "curves-sweep", 17, offset=0, limit=2, condition=1)
            self.assertEqual(page1["status"], "available")
            self.assertTrue(page1["curves_available"])
            self.assertEqual(page1["total"], 5)
            self.assertEqual(len(page1["rows"]), 2)
            self.assertEqual(page1["next_offset"], 2)

            page2 = order_curve_data(
                root_fd, "curves-sweep", 17, offset=page1["next_offset"], limit=5, condition=1
            )
            self.assertEqual(len(page2["rows"]), 3)
            self.assertIsNone(page2["next_offset"])

            sf1 = structure_factor_data(root_fd, "curves-sweep", offset=0, limit=2, condition=1)
            self.assertEqual(sf1["status"], "available")
            self.assertTrue(sf1["curves_available"])
            self.assertEqual(sf1["seed"], 17)
            self.assertEqual(sf1["total"], 4)
            self.assertEqual(len(sf1["rows"]), 2)
            self.assertEqual(sf1["next_offset"], 2)
            self.assertAlmostEqual(sf1["peak"]["s"], 2.3)

            sf2 = structure_factor_data(
                root_fd, "curves-sweep", seed=42, offset=sf1["next_offset"], limit=2, condition=1
            )
            self.assertEqual(len(sf2["rows"]), 2)
            self.assertAlmostEqual(sf2["rows"][0]["q"], 6.28)
            self.assertIsNone(sf2["next_offset"])

    def test_missing_declared_xyz_file_rejected_by_mcp(self) -> None:
        folder = _build_native_sweep(self.root, "missing-xyz", include_curves=False, with_xyz=True)
        (folder / "run_c000_s17.xyz.gz").unlink()
        with _directory(self.root) as root_fd:
            with self.assertRaises(ValueError):
                seed_summary_data(root_fd, "missing-xyz", 17, condition=0)


if __name__ == "__main__":
    unittest.main()
