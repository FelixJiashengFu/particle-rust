use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use clap::Parser;
use hive_analytics::{
    write_extended_xyz_trajectory, write_thermo_csv_with_header, ConfigMismatchPolicy,
    ThermoHistory, ThermoPoint,
};
use hive_core::{find_preset, parse_yaml_config, CpuSimulation, ParticleSnapshot};
use tempfile::TempDir;

use super::*;
use crate::cli::Cli;
use crate::study_bundle::{
    build_native_diagnostics, write_diagnostics_json, write_manifest_json,
    ConditionDiagnosticInput, ConditionRef, DiagnosticSeriesInput, DiagnosticsStatus,
    ParameterAxisRef, StudyArtifacts, StudyKind, StudyManifestV2, DIAGNOSTICS_FILENAME,
    STUDY_SCHEMA_V2,
};

fn sample_frames(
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

fn write_sample_thermo_csv(path: &Path, frames: &[ParticleSnapshot], virial_pressure_offset: f32) {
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
        });
    }
    write_thermo_csv_with_header(path, &hist, &["A".to_string()], Some("test provenance"))
        .expect("write thermo csv");
}

fn build_sweep_bundle(dir: &Path, include_xyz: bool, include_thermo: bool, include_diag: bool) {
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

    let mut params_c0 = BTreeMap::new();
    params_c0.insert("simulation.targetVelocity".to_string(), 1.0);
    let mut params_c1 = BTreeMap::new();
    params_c1.insert("simulation.targetVelocity".to_string(), 1.5);

    if include_diag {
        let steps: Vec<u64> = (0..20).map(|i| i * 5).collect();
        let times: Vec<f64> = (0..20).map(|i| i as f64 * 0.05).collect();
        let vals1: Vec<f64> = (0..20).map(|i| -40.0 + (i as f64 * 0.3).sin()).collect();
        let vals2: Vec<f64> = (0..20).map(|i| -39.9 + (i as f64 * 0.3).cos()).collect();
        let diag = build_native_diagnostics(
            StudyKind::Sweep,
            "potential_energy",
            &[
                ConditionDiagnosticInput {
                    condition_index: 0,
                    params: params_c0.clone(),
                    series: vec![
                        DiagnosticSeriesInput {
                            seed: 1,
                            file: "thermo_c0_s1.csv".to_string(),
                            steps: steps.clone(),
                            times: times.clone(),
                            values: vals1,
                            discard: 0.2,
                        },
                        DiagnosticSeriesInput {
                            seed: 2,
                            file: "thermo_c0_s2.csv".to_string(),
                            steps: steps.clone(),
                            times: times.clone(),
                            values: vals2,
                            discard: 0.2,
                        },
                    ],
                    observables: BTreeMap::new(),
                },
                ConditionDiagnosticInput {
                    condition_index: 1,
                    params: params_c1.clone(),
                    series: vec![DiagnosticSeriesInput {
                        seed: 1,
                        file: "thermo_c1_s1.csv".to_string(),
                        steps,
                        times,
                        values: vec![-35.0; 20],
                        discard: 0.2,
                    }],
                    observables: BTreeMap::new(),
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
                params: params_c0,
                run_files: Some(vec!["run_c0_s1.json".into(), "run_c0_s2.json".into()]),
                thermo_files: include_thermo
                    .then(|| vec!["thermo_c0_s1.csv".into(), "thermo_c0_s2.csv".into()]),
                xyz_files: include_xyz
                    .then(|| vec!["run_c0_s1.xyz".into(), "run_c0_s2.xyz".into()]),
                config_file: None,
            },
            ConditionRef {
                condition_index: 1,
                params: params_c1,
                run_files: Some(vec!["run_c1_s1.json".into()]),
                thermo_files: include_thermo.then(|| vec!["thermo_c1_s1.csv".into()]),
                xyz_files: include_xyz.then(|| vec!["run_c1_s1.xyz".into()]),
                config_file: None,
            },
        ],
        artifacts: StudyArtifacts {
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
    };
    write_manifest_json(dir, &manifest).expect("write manifest.json");
}

#[test]
fn sweep_bundle_hydrates_virial_thermo_config_and_diagnostics() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), true, true, true);

    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("load sweep bundle");

    let BundleLoadResult::Trajectory(prepared) = res else {
        panic!("expected Trajectory result");
    };
    assert!(
        !prepared.hydrated.used_fallback_config,
        "bundle preset+params must resolve without force-free fallback"
    );
    assert!(
        prepared
            .hydrated
            .kinetic_only_pressure_through_step
            .is_none(),
        "saved virial thermo CSV covering trajectory must clear kinetic-only pressure notice"
    );
    let latest = prepared
        .hydrated
        .thermo_history
        .latest()
        .expect("saved thermo points");
    assert!((latest.pressure - 15.5).abs() < 1e-4);

    let ctx = prepared.bundle.expect("bundle provenance context");
    assert_eq!(ctx.study_name, "morse_sweep_test");
    assert_eq!(ctx.study_kind, StudyKind::Sweep);
    assert_eq!(ctx.condition_index, 0);
    assert_eq!(ctx.run_index, 0);
    assert_eq!(ctx.seed, 1);
    assert_eq!(ctx.total_runs(), 3);
    assert!(ctx.used_saved_thermo);
    assert_eq!(ctx.diagnostics_column.as_deref(), Some("potential_energy"));
    assert!(ctx.run_diagnostics.is_some());
    assert!(ctx
        .replica_diagnostics
        .as_ref()
        .is_some_and(|r| r.count == 2));

    // Switch to condition 1, run 0
    let res2 = prepare_bundle_run(
        tmp.path(),
        Some(BundleRunSelection {
            condition_index: 1,
            run_index: 0,
        }),
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("switch condition");
    let BundleLoadResult::Trajectory(prep2) = res2 else {
        panic!("expected Trajectory result");
    };
    assert!((prep2.hydrated.thermo_history.latest().unwrap().pressure - 35.5).abs() < 1e-4);
    let ctx2 = prep2.bundle.unwrap();
    assert_eq!(ctx2.condition_index, 1);
    assert!(ctx2
        .run_diagnostics
        .as_ref()
        .is_some_and(|r| r.warnings.iter().any(|w| w == "constant")));
}

#[test]
fn bundle_missing_xyz_files_reports_clear_error() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);

    let err = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .err()
    .expect("missing xyz_files must error");
    assert!(err.contains("--out-xyz"), "unexpected error: {err}");
}

#[test]
fn bundle_rejects_path_traversal_and_absolute_paths() {
    let tmp = TempDir::new().unwrap();
    assert!(resolve_bundle_relative_path(tmp.path(), "../secret.xyz").is_err());
    assert!(resolve_bundle_relative_path(tmp.path(), "/etc/passwd").is_err());
    assert!(resolve_bundle_relative_path(tmp.path(), "sub/../../escape.xyz").is_err());
    assert!(resolve_bundle_relative_path(tmp.path(), "").is_err());
}

#[cfg(unix)]
#[test]
fn bundle_rejects_symlink_escaping_root() {
    use std::os::unix::fs::symlink;
    let tmp = TempDir::new().unwrap();
    let outside = TempDir::new().unwrap();
    let outside_file = outside.path().join("outside.xyz");
    fs::write(&outside_file, "dummy").unwrap();
    symlink(&outside_file, tmp.path().join("link.xyz")).unwrap();

    assert!(resolve_bundle_relative_path(tmp.path(), "link.xyz").is_err());
}

#[test]
fn bundle_dispatches_lab_and_zao_study_kinds() {
    for (kind, expect_lab) in [(StudyKind::Lab, true), (StudyKind::Zao, false)] {
        let tmp = TempDir::new().unwrap();
        let manifest = StudyManifestV2 {
            schema: STUDY_SCHEMA_V2.to_string(),
            study_kind: kind,
            name: "workspace_bundle".to_string(),
            preset: None,
            backend: "cpu".to_string(),
            seeds: vec![42],
            steps: 10,
            units: "reduced".to_string(),
            length_unit: None,
            energy_unit: None,
            binary_version: "0.1.0".to_string(),
            config_sha256: None,
            parameter_axes: vec![],
            conditions: vec![],
            artifacts: StudyArtifacts {
                ro_crate: "ro-crate-metadata.json".to_string(),
                ..Default::default()
            },
            diagnostics: DiagnosticsStatus::unavailable(),
            openmm_passed: None,
        };
        write_manifest_json(tmp.path(), &manifest).unwrap();
        let res = prepare_bundle_run(
            tmp.path(),
            None,
            64 * 1024 * 1024,
            2048,
            None,
            ConfigMismatchPolicy::FallbackToSynthesized,
        )
        .expect("dispatch lab/zao");
        match (res, expect_lab) {
            (BundleLoadResult::OpenLab(p), true) => assert_eq!(p, tmp.path()),
            (BundleLoadResult::OpenZao(p), false) => assert_eq!(p, tmp.path()),
            _ => panic!("wrong workspace dispatch for {kind:?}"),
        }
    }
}

#[test]
fn cli_resolve_gui_startup_accepts_bundle_flag_and_positional_dir() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), true, true, false);
    let dir_str = tmp.path().to_str().unwrap();

    let cli_flag = Cli::try_parse_from(["particle-hive-rs", "gui", "--bundle", dir_str]).unwrap();
    let Some(crate::cli::Command::Gui(gui_args)) = cli_flag.command else {
        panic!("expected gui subcommand");
    };
    let startup = crate::resolve_gui_startup(&gui_args).expect("resolve --bundle");
    assert_eq!(startup.startup_bundle.as_deref(), Some(tmp.path()));
    assert!(startup.startup_trajectory.is_none());

    let cli_pos = Cli::try_parse_from(["particle-hive-rs", dir_str]).unwrap();
    let startup_pos = crate::resolve_gui_startup(&cli_pos.gui).expect("resolve positional bundle");
    assert_eq!(startup_pos.startup_bundle.as_deref(), Some(tmp.path()));
    assert!(startup_pos.startup_trajectory.is_none());
}

#[test]
fn research_bundle_resolves_condition_config_file_yaml() {
    let tmp = TempDir::new().unwrap();
    let preset = find_preset("01_morse_liquids").unwrap();
    fs::write(tmp.path().join("config.yml"), preset.yaml).unwrap();
    let (cfg, frames) = sample_frames("01_morse_liquids", 7, 3);
    write_extended_xyz_trajectory(&tmp.path().join("traj.xyz"), &frames, &cfg).unwrap();
    write_sample_thermo_csv(&tmp.path().join("thermo.csv"), &frames, 42.0);

    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Research,
        name: "research_yaml_bundle".to_string(),
        preset: None,
        backend: "cpu".to_string(),
        seeds: vec![7],
        steps: 10,
        units: "reduced".to_string(),
        length_unit: None,
        energy_unit: None,
        binary_version: "0.1.0".to_string(),
        config_sha256: None,
        parameter_axes: vec![],
        conditions: vec![ConditionRef {
            condition_index: 0,
            params: BTreeMap::new(),
            run_files: None,
            thermo_files: Some(vec!["thermo.csv".into()]),
            xyz_files: Some(vec!["traj.xyz".into()]),
            config_file: Some("config.yml".into()),
        }],
        artifacts: StudyArtifacts {
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
    };
    write_manifest_json(tmp.path(), &manifest).unwrap();

    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("load research bundle with config_file");
    let BundleLoadResult::Trajectory(prepared) = res else {
        panic!("expected Trajectory");
    };
    assert!(!prepared.hydrated.used_fallback_config);
    assert!(prepared
        .hydrated
        .kinetic_only_pressure_through_step
        .is_none());
    assert!((prepared.hydrated.thermo_history.latest().unwrap().pressure - 47.5).abs() < 1e-4);
}

#[test]
fn bundle_panel_renders_in_all_locales_without_overflow() {
    use crate::ui::analytics_tab::bundle_panel::show_bundle_summary;
    use crate::ui::analytics_tab::AnalyticsAction;
    use crate::ui::i18n::UiLang;

    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), true, true, true);
    let BundleLoadResult::Trajectory(prepared) = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("load sweep bundle") else {
        panic!("expected Trajectory");
    };
    let bundle_ctx = prepared.bundle.expect("bundle context");
    let egui_ctx = egui::Context::default();
    let panel_width = 300.0;
    for lang in [UiLang::En, UiLang::Zh, UiLang::Uk, UiLang::Fr, UiLang::De] {
        let mut action = AnalyticsAction::None;
        let mut out = egui_ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(panel_width, 600.0),
                )),
                ..Default::default()
            },
            |ui| {
                show_bundle_summary(ui, lang, &bundle_ctx, &mut action);
                assert!(
                    ui.min_rect().width() <= panel_width + 4.0,
                    "bundle panel overflowed {panel_width}px in {lang:?}: {}",
                    ui.min_rect().width()
                );
            },
        );
        out.textures_delta.clear();
        assert!(matches!(action, AnalyticsAction::None));
    }
}
