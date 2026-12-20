"""Shared research, ZAO, sweep, and lab bundle fixture builders for research_mcp tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_TESTS_PYTHON_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_PYTHON_DIR not in sys.path:
    sys.path.insert(0, _TESTS_PYTHON_DIR)

import _paths  # noqa: E402, F401
from fixtures_lab_zao import make_lab_bundle, make_rich_lab_bundle, make_zao_bundle  # noqa: E402
from fixtures_sweep import (  # noqa: E402
    RO_CRATE_DOC,
    SERIES_STATS,
    make_rich_sweep_bundle,
    make_sweep_bundle,
)

__all__ = [
    "make_lab_bundle",
    "make_rich_lab_bundle",
    "make_rich_sweep_bundle",
    "make_rich_v1_bundle",
    "make_sweep_bundle",
    "make_v1_bundle",
    "make_v2_research_bundle",
    "make_zao_bundle",
]


def _pe_runs() -> list[dict[str, Any]]:
    return [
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


def _pe_rep() -> dict[str, Any]:
    return dict(
        count=2,
        common_start_step=40,
        common_n=16,
        rhat=1.004,
        rhat_bulk=1.004,
        rhat_folded=1.002,
        warnings=[],
    )


def _q6_runs() -> list[dict[str, Any]]:
    return [
        dict(
            file=f"seed-{seed}-order.csv",
            n=6,
            retained=6,
            t0_step=0,
            mean=mean_val,
            g=None,
            n_eff=None,
            sem=None,
            naive_sem=None,
            warnings=["short_tail"],
        )
        for seed, mean_val in ((17, 0.42), (42, 0.44))
    ]


def _q6_rep() -> dict[str, Any]:
    return dict(
        count=2,
        common_start_step=0,
        common_n=6,
        rhat=None,
        rhat_bulk=None,
        rhat_folded=None,
        warnings=["short_tail"],
    )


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


def make_v2_research_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42]
    (folder / "config.yml").write_text("simulation:\n  count: 32\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")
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
    pe_runs, pe_rep = _pe_runs(), _pe_rep()
    q6_runs, q6_rep = _q6_runs(), _q6_rep()
    temp_runs = [
        dict(
            file=f"seed-{seed}.csv",
            n=26,
            retained=20,
            t0_step=24,
            mean=mean_val,
            g=g_val,
            n_eff=neff,
            sem=0.01,
            naive_sem=0.009,
            warnings=[],
        )
        for seed, mean_val, g_val, neff in ((17, 0.81, 1.2, 16.7), (42, 0.82, 1.1, 18.2))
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
        artifacts=dict(diagnostics="diagnostics.json", ro_crate="ro-crate-metadata.json"),
        diagnostics=dict(status="available", file="diagnostics.json", column="potential_energy"),
        openmm_passed=True,
        sk_start_step=40,
        sk_window_mode="auto",
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_rich_v1_bundle(root: Path, name: str = "rich-01") -> Path:
    folder = root / name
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
    (folder / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    pe_runs, pe_rep = _pe_runs(), _pe_rep()
    q6_runs, q6_rep = _q6_runs(), _q6_rep()
    within = 0.03201562118716424
    diagnostics = dict(
        column="potential_energy",
        detect=True,
        runs=pe_runs,
        replicas=pe_rep,
        ensemble_mean=-2.49,
        ensemble_sem=0.01,
        within_chain_sem=within,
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
                within_chain_sem=within,
            ),
            "temperature": dict(
                column="temperature",
                source="thermo",
                detect=True,
                runs=pe_runs,
                replicas=pe_rep,
                ensemble_mean=-2.49,
                ensemble_sem=0.01,
                within_chain_sem=within,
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
    (folder / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    for seed in (17, 42):
        (folder / f"seed-{seed}.csv").write_text(
            "# provenance comment\n"
            "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv,A_count\n"
            "0,0.0,1.2,-2.4,-1.2,0.8,2.4,0.5,2.4,216\n"
            "4,0.008,1.25,-2.5,-1.25,0.83,2.5,0.52,2.5,216\n",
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
                    temperature=SERIES_STATS,
                    kinetic=SERIES_STATS,
                    potential=SERIES_STATS,
                    total=SERIES_STATS,
                    pressure=SERIES_STATS,
                    ensemble="Nvt",
                    cv_per_particle=1.5,
                ),
            ),
        )
        (folder / f"seed-{seed}.json").write_text(json.dumps(seed_json), encoding="utf-8")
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
        ),
        encoding="utf-8",
    )
    return folder
