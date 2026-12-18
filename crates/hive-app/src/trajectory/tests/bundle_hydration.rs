use std::fs;

use hive_analytics::{
    hydrate_trajectory, read_extended_xyz_frames, write_extended_xyz, OrderMetrics,
    TrajectoryHydrationOptions,
};
use hive_core::{builtin_presets, parse_yaml_config, serialize_yaml_config, CpuSimulation};

use super::super::{run, Analysis};
use super::bundle_io::{default_bundle_args, write_fixture_trajectory};
use crate::cli::{MaterialsCliArgs, WindowFractionArgs};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::replay::load_trajectory_from_path;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::UiLang;

#[test]
fn gui_replay_and_cli_bundle_hydration_produce_identical_series() {
    let _tmp_dir = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir.path().to_path_buf();
    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 16;

    let traj_path = dir.join("parity.xyz");
    write_fixture_trajectory(&traj_path, &cfg, 6);

    // 1. Hydrate via GUI Studio replay
    let mut state = crate::app_state::StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.into()),
        None,
        7,
        UiLang::En,
    )
    .expect("init studio state");
    let init_snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 0);
    let sim = MockSimBackend::new(init_snap.clone());
    let mut analytics = AnalyticsController::new(&state, init_snap, Default::default());
    let mut camera = CameraController::new([20.0, 20.0, 1.0], false);
    assert!(load_trajectory_from_path(
        &mut state,
        &sim,
        &mut camera,
        &mut analytics,
        None,
        &traj_path,
    ));

    // 2. Hydrate via shared path used by CLI `trajectory bundle`
    let parsed = read_extended_xyz_frames(&traj_path).expect("read frames");
    let hydrated = hydrate_trajectory(
        parsed,
        &TrajectoryHydrationOptions {
            name: Some("parity.xyz"),
            ..Default::default()
        },
    )
    .expect("cli hydrate");

    assert_eq!(
        analytics.cache.thermo_history.points(),
        hydrated.thermo_history.points()
    );
    assert_eq!(
        analytics.cache.kinetic_only_pressure_through_step,
        hydrated.kinetic_only_pressure_through_step
    );
    assert_eq!(
        analytics.cache.msd_tracker.history(),
        hydrated.msd_tracker.history()
    );
    assert_eq!(
        analytics.cache.msd_tracker.origin_time(),
        hydrated.msd_tracker.origin_time()
    );
    assert_eq!(analytics.cache.order_history, hydrated.order_history);
}

#[test]
fn analyze_replay_and_bundle_produce_identical_hydration_with_and_without_embedded_order() {
    let _tmp_dir = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir.path().to_path_buf();
    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 16;

    for with_order in [true, false] {
        let label = if with_order { "with_order" } else { "no_order" };
        let traj_path = dir.join(format!("parity_{label}.xyz"));
        let mut sim = CpuSimulation::new(&cfg, 7);
        for i in 0..5 {
            if i > 0 {
                sim.step(5);
            }
            let snap = sim.snapshot();
            let ord = with_order.then(|| OrderMetrics {
                psi4_global: 0.35 + 0.01 * i as f32,
                psi6_global: 0.45 + 0.02 * i as f32,
                q4_global: 0.25 + 0.01 * i as f32,
                q6_global: 0.55 + 0.02 * i as f32,
                per_particle_psi4: vec![0.35 + 0.01 * i as f32; snap.len()],
                per_particle_psi6: vec![0.45 + 0.02 * i as f32; snap.len()],
                per_particle_q4: vec![0.25 + 0.01 * i as f32; snap.len()],
                per_particle_q6: vec![0.55 + 0.02 * i as f32; snap.len()],
                ..Default::default()
            });
            write_extended_xyz(&traj_path, &snap, &cfg, ord.as_ref(), None, i > 0)
                .expect("write parity frame");
        }

        // 1. Studio replay preparation
        use crate::studio::replay::prepare_trajectory_from_path as prep;
        let fb = hive_analytics::ConfigMismatchPolicy::FallbackToSynthesized;
        let replay = prep(&traj_path, 64 << 20, 512, None, fb).expect("studio replay prepare");

        // 2. Headless `analyze` hydration + JSON bundle
        let analyze_json = dir.join(format!("analyze_{label}.json"));
        let analyze_args = crate::cli::AnalyzeArgs {
            trajectory: traj_path.clone(),
            config: None,
            preset: None,
            frame: crate::cli::FrameSelector::Last,
            start_step: None,
            stop_step: None,
            out_csv: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_mixing: None,
            materials: MaterialsCliArgs::default(),
            analysis: WindowFractionArgs::default(),
            analytics: Default::default(),
            include_curves: true,
            out_json: Some(analyze_json.clone()),
            out_dir: None,
            ..Default::default()
        };
        let analyzed = crate::headless::hydrate_analysis_trajectory(&analyze_args)
            .expect("headless analyze hydrate");
        crate::headless::cmd_analyze(analyze_args).expect("headless cmd_analyze");

        // 3. CLI `trajectory bundle`
        let bundle_json = dir.join(format!("bundle_{label}.json"));
        let mut bundle_args = default_bundle_args(traj_path.clone());
        bundle_args.include_curves = true;
        bundle_args.out_json = Some(bundle_json.clone());
        run(Analysis::Bundle(Box::new(bundle_args))).expect("trajectory run_bundle");

        assert_eq!(replay.hydrated.config, analyzed.hydrated.config);
        assert_eq!(
            replay.hydrated.thermo_history.points(),
            analyzed.hydrated.thermo_history.points()
        );
        assert_eq!(
            replay.hydrated.msd_tracker.history(),
            analyzed.hydrated.msd_tracker.history()
        );
        assert_eq!(
            replay.hydrated.msd_tracker.origin_time(),
            analyzed.hydrated.msd_tracker.origin_time()
        );
        assert_eq!(
            replay.hydrated.order_history,
            analyzed.hydrated.order_history
        );
        assert_eq!(
            replay.hydrated.order_history.len(),
            5,
            "order_history should have 5 points for {label}"
        );

        let analyze_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&analyze_json).expect("read analyze json"))
                .expect("parse analyze json");
        let bundle_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&bundle_json).expect("read bundle json"))
                .expect("parse bundle json");
        assert_eq!(
            analyze_val["curves"]["thermo"],
            bundle_val["curves"]["thermo"]
        );
        assert_eq!(analyze_val["curves"]["msd"], bundle_val["curves"]["msd"]);
        assert_eq!(
            analyze_val["curves"]["order_history"],
            bundle_val["curves"]["order_history"]
        );
    }
}

#[test]
fn bundle_rejects_empty_step_window_and_config_species_mismatch() {
    let _tmp_dir = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir.path().to_path_buf();
    let preset = &builtin_presets()[0];
    let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    cfg.simulation.count = 12;

    let traj_path = dir.join("err.xyz");
    write_fixture_trajectory(&traj_path, &cfg, 4);

    // Empty step window
    let mut empty_args = default_bundle_args(traj_path.clone());
    empty_args.start_step = Some(999);
    empty_args.stop_step = Some(1500);
    let err = run(Analysis::Bundle(Box::new(empty_args))).unwrap_err();
    assert!(err
        .to_string()
        .contains("No trajectory frames fall within step window"));

    // Mismatched species in --config (valid YAML config whose species don't match trajectory)
    let mismatch_cfg = hive_core::SimulationConfig {
        name: "mismatch".to_string(),
        simulation: cfg.simulation.clone(),
        particles: vec![hive_core::SpeciesSpec {
            name: "UnrelatedSpecies".to_string(),
            def: hive_core::ParticleDef::default(),
        }],
        ..hive_core::SimulationConfig::default()
    };
    let bad_cfg_path = dir.join("bad.yml");
    fs::write(
        &bad_cfg_path,
        serialize_yaml_config(&mismatch_cfg).expect("yaml"),
    )
    .expect("write bad.yml");

    let mut mismatch_args = default_bundle_args(traj_path);
    mismatch_args.config = Some(bad_cfg_path);
    let err = run(Analysis::Bundle(Box::new(mismatch_args))).unwrap_err();
    assert!(err.to_string().contains("Config species mismatch"));
}

#[test]
fn bundle_reconciles_mismatched_config_box_size_to_snapshot() {
    let _tmp_dir = tempfile::tempdir().expect("create temp dir");
    let dir = _tmp_dir.path().to_path_buf();
    let preset = &builtin_presets()[0];
    let mut traj_cfg = parse_yaml_config(preset.yaml).expect("parse preset");
    traj_cfg.simulation.count = 16;
    traj_cfg.simulation.size.width = 24.0;
    traj_cfg.simulation.size.height = 24.0;

    let traj_path = dir.join("small_box.xyz");
    write_fixture_trajectory(&traj_path, &traj_cfg, 3);

    // Supply a config with a much larger box size than the trajectory snapshot.
    let mut oversized_cfg = traj_cfg.clone();
    oversized_cfg.simulation.count = 400;
    oversized_cfg.simulation.size.width = 160.0;
    oversized_cfg.simulation.size.height = 160.0;
    let cfg_path = dir.join("oversized.yml");
    fs::write(
        &cfg_path,
        serialize_yaml_config(&oversized_cfg).expect("yaml"),
    )
    .expect("write oversized.yml");

    let out_json = dir.join("summary.json");
    let mut args = default_bundle_args(traj_path);
    args.config = Some(cfg_path);
    args.out_json = Some(out_json.clone());
    run(Analysis::Bundle(Box::new(args))).expect("run bundle with mismatched box");

    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out_json).expect("read summary"))
            .expect("parse summary");
    let rdf_r_max = summary["provenance"]["analytics_params"]["rdf_r_max"]
        .as_f64()
        .expect("rdf_r_max");
    // Reconciled 24x24 box has half-box 12.0 (capped at 12.0), whereas unreconciled 160x160 would differ.
    assert!(
        rdf_r_max <= 12.0 + 1e-5,
        "expected reconciled rdf_r_max <= 12.0 for 24x24 box, got {rdf_r_max}"
    );
}
