#[path = "test_fixtures.rs"]
mod fixtures;
#[path = "large_sweep_tests.rs"]
mod large_sweep_tests;
#[path = "ui_tests.rs"]
mod ui_tests;

use std::collections::BTreeMap;
use std::fs;

use clap::Parser;
use hive_analytics::{write_extended_xyz_trajectory, ConfigMismatchPolicy, ThermoPoint};
use hive_core::find_preset;
use tempfile::TempDir;

use self::fixtures::{
    build_sweep_bundle, build_sweep_bundle_opts, sample_frames, write_sample_thermo_csv,
};
use super::*;
use crate::cli::Cli;
use crate::study_bundle::{
    write_manifest_json, ConditionRef, DiagnosticsStatus, StudyArtifacts, StudyKind,
    StudyManifestV2, STUDY_SCHEMA_V2,
};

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
    assert!(!prepared.hydrated.used_fallback_config);
    assert!(prepared
        .hydrated
        .kinetic_only_pressure_through_step
        .is_none());
    let latest = prepared
        .hydrated
        .thermo_history
        .latest()
        .expect("saved thermo points");
    assert!((latest.pressure - 15.5).abs() < 1e-4);

    let ctx = prepared.bundle.expect("bundle provenance context");
    assert_eq!(ctx.study_name, "morse_sweep_test");
    assert_eq!(ctx.study_kind, StudyKind::Sweep);
    assert!(!ctx.is_analytics_only);
    assert_eq!(ctx.condition_index, 0);
    assert_eq!(ctx.run_index, 0);
    assert_eq!(ctx.seed, 1);
    assert_eq!(ctx.total_runs(), 3);
    assert!(ctx.used_saved_thermo);
    assert_eq!(ctx.parameter_axes.len(), 1);
    assert!(ctx.sweep_summary.is_some());
    assert_eq!(ctx.sweep_rows.len(), 2);
    assert_eq!(ctx.active_observables.len(), 4);
    assert_eq!(ctx.diagnostics_column.as_deref(), Some("potential_energy"));
    assert!(ctx.run_diagnostics.is_some());
    assert!(ctx
        .replica_diagnostics
        .as_ref()
        .is_some_and(|r| r.count == 2));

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
fn analytics_only_sweep_bundle_loads_thermo_summary_and_multi_observable_diagnostics() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);

    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("analytics-only sweep bundle must load");

    let BundleLoadResult::AnalyticsOnly(prepared) = res else {
        panic!("expected AnalyticsOnly result");
    };
    assert!(prepared.config.is_some());
    assert!((prepared.thermo_history.latest().unwrap().pressure - 15.5).abs() < 1e-4);

    let ctx = &prepared.bundle;
    assert!(ctx.is_analytics_only);
    assert!(ctx.used_saved_thermo);
    assert_eq!(ctx.parameter_axes.len(), 1);
    assert_eq!(ctx.parameter_axes[0].path, "simulation.targetVelocity");
    assert!(ctx.sweep_summary.is_some());
    assert_eq!(ctx.condition_diagnostics.len(), 2);
    assert_eq!(ctx.sweep_rows.len(), 2);

    let obs_names: Vec<&str> = ctx
        .active_observables
        .iter()
        .map(|o| o.name.as_str())
        .collect();
    assert_eq!(
        obs_names,
        vec![
            "potential_energy",
            "temperature",
            "pressure",
            "kinetic_energy"
        ]
    );
    let pe_metric = &ctx.sweep_rows[0].metrics["potential_energy"];
    assert!((pe_metric.mean.unwrap() - (-39.95)).abs() < 1e-6);
    assert!((pe_metric.sem.unwrap() - 0.05).abs() < 1e-6);
    assert!(pe_metric.min_n_eff.is_some());

    // Live thermo readbacks must not overwrite or append while analytics-only bundle is active.
    let mut cache = crate::ui::analytics_tab::AnalyticsCache::new();
    let initial_len = prepared.thermo_history.points().len();
    cache.apply_analytics_bundle(prepared.thermo_history, prepared.bundle);
    assert!(cache.is_analytics_only_bundle());
    cache.push_thermo(ThermoPoint {
        step: 99_999,
        time: 999.0,
        kinetic_energy: 1.0,
        potential_energy: -1.0,
        total_energy: 0.0,
        temperature: 1.0,
        msqv: 1.0,
        pressure: 999.0,
        per_species_msqv: vec![],
        per_species_counts: vec![],
        volume: None,
    });
    assert_eq!(cache.thermo_history.points().len(), initial_len);

    // Switching to condition 1 returns condition 1's saved thermo series and warnings.
    let res2 = prepare_bundle_run(
        tmp.path(),
        Some(BundleRunSelection {
            condition_index: 1,
            run_index: 0,
        }),
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::Error,
    )
    .expect("switch analytics-only condition");
    let BundleLoadResult::AnalyticsOnly(prep2) = res2 else {
        panic!("expected AnalyticsOnly result");
    };
    assert!((prep2.thermo_history.latest().unwrap().pressure - 35.5).abs() < 1e-4);
    assert_eq!(prep2.bundle.condition_index, 1);
    assert!(prep2.bundle.sweep_rows[1].metrics["potential_energy"].warning_count > 0);
}

#[test]
fn analytics_only_bundle_with_run_files_only_loads_without_thermo_csv() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle_opts(tmp.path(), false, false, true, true, true);

    let res = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .expect("run_files-only bundle must load");

    let BundleLoadResult::AnalyticsOnly(prepared) = res else {
        panic!("expected AnalyticsOnly result");
    };
    assert!(prepared.bundle.is_analytics_only);
    assert!(!prepared.bundle.used_saved_thermo);
    assert!(prepared.thermo_history.is_empty());
}

#[test]
fn empty_bundle_without_xyz_thermo_or_run_files_reports_clear_error() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle_opts(tmp.path(), false, false, false, false, false);

    let err = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .err()
    .expect("empty bundle must error");
    assert!(
        err.contains("xyz_files") && err.contains("thermo_files") && err.contains("run_files"),
        "unexpected error: {err}"
    );
}

#[test]
fn sweep_summary_path_traversal_is_rejected() {
    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);

    let mut manifest = read_manifest_v2(tmp.path()).unwrap();
    manifest.artifacts.sweep_summary = Some("../outside.json".to_string());
    write_manifest_json(tmp.path(), &manifest).unwrap();

    let err = prepare_bundle_run(
        tmp.path(),
        None,
        64 * 1024 * 1024,
        2048,
        None,
        ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .err()
    .expect("sweep_summary path traversal must error");
    assert!(
        err.contains("traversal") || err.contains("outside"),
        "unexpected error: {err}"
    );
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
            failed_runs: Vec::new(),
            execution: None,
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
    build_sweep_bundle(tmp.path(), false, true, true);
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
            steps: None,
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
        failed_runs: Vec::new(),
        execution: None,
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
fn startup_resolves_analytics_only_sweep_bundle_and_builds_state() {
    use crate::cli::GuiArgs;
    use crate::studio::startup::{build_startup_state, resolve_launch_payload};
    use crate::ui::i18n::UiLang;

    let tmp = TempDir::new().unwrap();
    build_sweep_bundle(tmp.path(), false, true, true);
    let resolved = resolve_launch_payload(
        None,
        None,
        Some(tmp.path().to_path_buf()),
        GuiArgs::default(),
    )
    .expect("resolve analytics-only startup bundle");
    assert!(resolved.prepared.is_none());
    let ab = resolved
        .prepared_analytics_bundle
        .as_ref()
        .expect("analytics-only payload");
    assert!(ab.bundle.is_analytics_only);
    assert!(!ab.thermo_history.is_empty());

    let state = build_startup_state(
        resolved.loaded,
        resolved.prepared.as_ref(),
        resolved.prepared_analytics_bundle.as_ref(),
        UiLang::En,
    )
    .expect("build startup state for analytics-only bundle");
    assert_eq!(state.sim.seed, 1);
}

/// A run can switch between constant pressure and a fixed box, which has no recorded volume.
#[test]
fn volumes_survive_the_thermo_csv_round_trip() {
    let volumes = [Some(125.5), None, Some(130.25)];
    let mut history = ThermoHistory::new(8);
    for (step, volume) in volumes.into_iter().enumerate() {
        history.push(ThermoPoint {
            step: step as u64,
            time: step as f64,
            kinetic_energy: 1.0,
            potential_energy: -2.0,
            total_energy: -1.0,
            temperature: 1.0,
            msqv: 3.0,
            pressure: 0.5,
            per_species_msqv: vec![3.0],
            per_species_counts: vec![10],
            volume,
        });
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("thermo.csv");
    hive_analytics::write_thermo_csv(&path, &history, &["A".to_string()]).unwrap();
    let read = super::thermo_csv::parse_thermo_csv_bounded(&path, 8).unwrap();
    let back: Vec<Option<f64>> = read.points().iter().map(|p| p.volume).collect();
    assert_eq!(back, volumes);
}
