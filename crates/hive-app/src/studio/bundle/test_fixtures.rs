use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use hive_analytics::sweep::{SweepAxis, SweepCondition, SweepManifest, SWEEP_SUMMARY_FILENAME};
use hive_analytics::{
    write_extended_xyz_trajectory, write_thermo_csv_with_header, EnsembleStats, ThermoHistory,
    ThermoPoint,
};
use hive_core::{
    find_preset, parse_yaml_config, CpuSimulation, ParticleSnapshot, SimulationConfig,
};
use serde_json::json;

use crate::study_bundle::{
    build_native_diagnostics, write_diagnostics_json, write_manifest_json,
    ConditionDiagnosticInput, ConditionRef, DiagnosticSeriesInput, DiagnosticsStatus,
    ParameterAxisRef, StudyArtifacts, StudyKind, StudyManifestV2, DIAGNOSTICS_FILENAME,
    STUDY_SCHEMA_V2,
};

pub(super) fn sample_frames(
    preset_id: &str,
    seed: u64,
    n_frames: usize,
) -> (SimulationConfig, Vec<ParticleSnapshot>) {
    let preset = find_preset(preset_id).expect("builtin preset");
    let cfg = parse_yaml_config(preset.yaml).expect("valid preset yaml");
    let mut sim = CpuSimulation::new(&cfg, seed);
    let mut frames = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        if i > 0 {
            sim.step(5);
        }
        frames.push(sim.snapshot());
    }
    (cfg, frames)
}

pub(super) fn write_sample_thermo_csv(
    path: &Path,
    frames: &[ParticleSnapshot],
    virial_pressure_offset: f32,
) {
    let mut hist = ThermoHistory::new(frames.len().max(1));
    for f in frames {
        hist.push(ThermoPoint {
            step: f.step,
            time: f.sim_time,
            kinetic_energy: 12.5,
            potential_energy: -40.0 + f.step as f32 * 0.1,
            total_energy: -27.5 + f.step as f32 * 0.1,
            temperature: 1.23,
            msqv: 2.46,
            pressure: 5.5 + virial_pressure_offset,
            per_species_msqv: vec![2.46],
            per_species_counts: vec![f.len()],
            volume: None,
        });
    }
    write_thermo_csv_with_header(path, &hist, &["A".to_string()], Some("test provenance"))
        .expect("write thermo csv");
}

fn sample_obs_series(
    seed: u64,
    file: &str,
    steps: &[u64],
    times: &[f64],
    values: Vec<f64>,
) -> DiagnosticSeriesInput {
    DiagnosticSeriesInput {
        seed,
        file: file.to_string(),
        steps: steps.to_vec(),
        times: times.to_vec(),
        values,
        discard: 0.2,
    }
}

fn write_sample_sweep_summary(dir: &Path, preset_id: &str) {
    let mut obs_c0 = BTreeMap::new();
    obs_c0.insert(
        "thermodynamics.potential_energy.mean".to_string(),
        EnsembleStats {
            n: 2,
            mean: -39.95,
            std: Some(0.07),
            sem: Some(0.05),
            min: -40.0,
            max: -39.9,
            ci95: None,
        },
    );
    obs_c0.insert(
        "thermodynamics.temperature.mean".to_string(),
        EnsembleStats {
            n: 2,
            mean: 1.23,
            std: Some(0.02),
            sem: Some(0.014),
            min: 1.21,
            max: 1.25,
            ci95: None,
        },
    );
    let mut obs_c1 = BTreeMap::new();
    obs_c1.insert(
        "thermodynamics.potential_energy.mean".to_string(),
        EnsembleStats {
            n: 1,
            mean: -35.0,
            std: None,
            sem: None,
            min: -35.0,
            max: -35.0,
            ci95: None,
        },
    );
    let summary = SweepManifest {
        name: "morse_sweep_test".to_string(),
        preset: Some(preset_id.to_string()),
        config: None,
        backend: "cpu".to_string(),
        steps: 15,
        seeds: vec![1, 2],
        fixed_overrides: BTreeMap::new(),
        axes: vec![SweepAxis {
            path: "simulation.targetVelocity".to_string(),
            values: vec![json!(1.0), json!(1.5)],
        }],
        total_runs: 3,
        wall_seconds: 0.5,
        provenance_summary: None,
        analytics_params: None,
        conditions: vec![
            SweepCondition {
                condition_index: 0,
                steps: None,
                params: BTreeMap::from([("simulation.targetVelocity".to_string(), json!(1.0))]),
                n_seeds: 2,
                run_files: vec!["run_c0_s1.json".into(), "run_c0_s2.json".into()],
                xyz_files: None,
                caveats: None,
                observables: obs_c0,
            },
            SweepCondition {
                condition_index: 1,
                steps: None,
                params: BTreeMap::from([("simulation.targetVelocity".to_string(), json!(1.5))]),
                n_seeds: 1,
                run_files: vec!["run_c1_s1.json".into()],
                xyz_files: None,
                caveats: None,
                observables: obs_c1,
            },
        ],
        runs: Vec::new(),
        failed_runs: Vec::new(),
        execution: None,
    };
    let text = serde_json::to_string_pretty(&summary).expect("serialize sweep_summary.json");
    fs::write(dir.join(SWEEP_SUMMARY_FILENAME), text).expect("write sweep_summary.json");
}

pub(super) fn build_sweep_bundle(
    dir: &Path,
    include_xyz: bool,
    include_thermo: bool,
    include_diag: bool,
) {
    build_sweep_bundle_opts(dir, include_xyz, include_thermo, include_diag, true, true);
}

pub(super) fn build_sweep_bundle_opts(
    dir: &Path,
    include_xyz: bool,
    include_thermo: bool,
    include_diag: bool,
    include_run_files: bool,
    include_sweep_summary: bool,
) {
    let preset_id = "01_morse_liquids";
    let (cfg, frames_c0_s1) = sample_frames(preset_id, 1, 4);
    let (_, frames_c0_s2) = sample_frames(preset_id, 2, 4);
    let (_, frames_c1_s1) = sample_frames(preset_id, 1, 4);

    if include_xyz {
        write_extended_xyz_trajectory(&dir.join("run_c0_s1.xyz"), &frames_c0_s1, &cfg)
            .expect("write xyz c0 s1");
        write_extended_xyz_trajectory(&dir.join("run_c0_s2.xyz"), &frames_c0_s2, &cfg)
            .expect("write xyz c0 s2");
        write_extended_xyz_trajectory(&dir.join("run_c1_s1.xyz"), &frames_c1_s1, &cfg)
            .expect("write xyz c1 s1");
    }
    if include_thermo {
        write_sample_thermo_csv(&dir.join("thermo_c0_s1.csv"), &frames_c0_s1, 10.0);
        write_sample_thermo_csv(&dir.join("thermo_c0_s2.csv"), &frames_c0_s2, 20.0);
        write_sample_thermo_csv(&dir.join("thermo_c1_s1.csv"), &frames_c1_s1, 30.0);
    }
    if include_run_files {
        for name in ["run_c0_s1.json", "run_c0_s2.json", "run_c1_s1.json"] {
            fs::write(dir.join(name), "{}").expect("write run summary json");
        }
    }
    if include_sweep_summary {
        write_sample_sweep_summary(dir, preset_id);
    }

    let params_c0 = BTreeMap::from([("simulation.targetVelocity".to_string(), 1.0)]);
    let params_c1 = BTreeMap::from([("simulation.targetVelocity".to_string(), 1.5)]);

    if include_diag {
        let steps: Vec<u64> = (0..20).map(|i| i * 5).collect();
        let times: Vec<f64> = (0..20).map(|i| i as f64 * 0.05).collect();
        let pe1: Vec<f64> = (0..20).map(|i| -40.0 + (i as f64 * 0.3).sin()).collect();
        let pe2: Vec<f64> = (0..20).map(|i| -39.9 + (i as f64 * 0.3).cos()).collect();
        let t1: Vec<f64> = (0..20)
            .map(|i| 1.2 + 0.05 * (i as f64 * 0.2).sin())
            .collect();
        let t2: Vec<f64> = (0..20)
            .map(|i| 1.22 + 0.05 * (i as f64 * 0.2).cos())
            .collect();
        let p1: Vec<f64> = (0..20)
            .map(|i| 15.0 + 0.4 * (i as f64 * 0.25).sin())
            .collect();
        let p2: Vec<f64> = (0..20)
            .map(|i| 15.1 + 0.4 * (i as f64 * 0.25).cos())
            .collect();
        let ke1: Vec<f64> = (0..20)
            .map(|i| 12.5 + 0.2 * (i as f64 * 0.3).sin())
            .collect();
        let ke2: Vec<f64> = (0..20)
            .map(|i| 12.6 + 0.2 * (i as f64 * 0.3).cos())
            .collect();

        let c0_pe = vec![
            sample_obs_series(1, "thermo_c0_s1.csv", &steps, &times, pe1),
            sample_obs_series(2, "thermo_c0_s2.csv", &steps, &times, pe2),
        ];
        let mut c0_obs = BTreeMap::new();
        c0_obs.insert("potential_energy".to_string(), c0_pe.clone());
        c0_obs.insert(
            "temperature".to_string(),
            vec![
                sample_obs_series(1, "thermo_c0_s1.csv", &steps, &times, t1),
                sample_obs_series(2, "thermo_c0_s2.csv", &steps, &times, t2),
            ],
        );
        c0_obs.insert(
            "pressure".to_string(),
            vec![
                sample_obs_series(1, "thermo_c0_s1.csv", &steps, &times, p1),
                sample_obs_series(2, "thermo_c0_s2.csv", &steps, &times, p2),
            ],
        );
        c0_obs.insert(
            "kinetic_energy".to_string(),
            vec![
                sample_obs_series(1, "thermo_c0_s1.csv", &steps, &times, ke1),
                sample_obs_series(2, "thermo_c0_s2.csv", &steps, &times, ke2),
            ],
        );

        let c1_const = vec![sample_obs_series(
            1,
            "thermo_c1_s1.csv",
            &steps,
            &times,
            vec![-35.0; 20],
        )];
        let mut c1_obs = BTreeMap::new();
        c1_obs.insert("potential_energy".to_string(), c1_const.clone());
        c1_obs.insert(
            "temperature".to_string(),
            vec![sample_obs_series(
                1,
                "thermo_c1_s1.csv",
                &steps,
                &times,
                vec![1.5; 20],
            )],
        );
        c1_obs.insert(
            "pressure".to_string(),
            vec![sample_obs_series(
                1,
                "thermo_c1_s1.csv",
                &steps,
                &times,
                vec![35.5; 20],
            )],
        );
        c1_obs.insert(
            "kinetic_energy".to_string(),
            vec![sample_obs_series(
                1,
                "thermo_c1_s1.csv",
                &steps,
                &times,
                vec![14.0; 20],
            )],
        );

        let diag = build_native_diagnostics(
            StudyKind::Sweep,
            "potential_energy",
            &[
                ConditionDiagnosticInput {
                    condition_index: 0,
                    params: params_c0.clone(),
                    series: c0_pe,
                    observables: c0_obs,
                },
                ConditionDiagnosticInput {
                    condition_index: 1,
                    params: params_c1.clone(),
                    series: c1_const,
                    observables: c1_obs,
                },
            ],
        );
        write_diagnostics_json(dir, &diag).expect("write diagnostics.json");
    }

    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Sweep,
        name: "morse_sweep_test".to_string(),
        preset: Some(preset_id.to_string()),
        backend: "cpu".to_string(),
        seeds: vec![1, 2],
        steps: 15,
        units: "reduced".to_string(),
        length_unit: None,
        energy_unit: None,
        binary_version: "0.1.0".to_string(),
        config_sha256: None,
        parameter_axes: vec![ParameterAxisRef {
            path: "simulation.targetVelocity".to_string(),
            values: vec![1.0, 1.5],
        }],
        conditions: vec![
            ConditionRef {
                condition_index: 0,
                steps: None,
                params: params_c0,
                run_files: include_run_files
                    .then(|| vec!["run_c0_s1.json".into(), "run_c0_s2.json".into()]),
                thermo_files: include_thermo
                    .then(|| vec!["thermo_c0_s1.csv".into(), "thermo_c0_s2.csv".into()]),
                xyz_files: include_xyz
                    .then(|| vec!["run_c0_s1.xyz".into(), "run_c0_s2.xyz".into()]),
                config_file: None,
            },
            ConditionRef {
                condition_index: 1,
                steps: None,
                params: params_c1,
                run_files: include_run_files.then(|| vec!["run_c1_s1.json".into()]),
                thermo_files: include_thermo.then(|| vec!["thermo_c1_s1.csv".into()]),
                xyz_files: include_xyz.then(|| vec!["run_c1_s1.xyz".into()]),
                config_file: None,
            },
        ],
        artifacts: StudyArtifacts {
            sweep_summary: include_sweep_summary.then(|| SWEEP_SUMMARY_FILENAME.to_string()),
            diagnostics: include_diag.then(|| DIAGNOSTICS_FILENAME.to_string()),
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: if include_diag {
            DiagnosticsStatus::available("potential_energy")
        } else {
            DiagnosticsStatus::unavailable()
        },
        openmm_passed: None,
        failed_runs: Vec::new(),
        execution: None,
    };
    write_manifest_json(dir, &manifest).expect("write manifest.json");
}
