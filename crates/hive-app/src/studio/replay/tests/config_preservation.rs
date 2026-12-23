use super::*;
use hive_core::{BondRule, ForceKind, PairwiseForceRule, ThermostatMode, ThreeBodyForceRule};
use std::collections::BTreeMap;

fn rich_active_config() -> SimulationConfig {
    let mut cfg = hive_core::parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
    cfg.particles[0].def.color = "ff00aa".to_string();
    cfg.simulation.thermostat = ThermostatMode::Langevin;
    let sp = cfg.particles[0].name.clone();
    cfg.bond_rules = vec![BondRule {
        pair: format!("{sp}-{sp}"),
        cutoff: 2.4,
        style: hive_core::BondStyle::default(),
        color: Some([0.2, 0.8, 1.0, 1.0]),
        radius: Some(0.25),
    }];
    cfg.pairwise = vec![PairwiseForceRule {
        pair: [sp.clone(), sp.clone()],
        kind: ForceKind::Morse,
        params: BTreeMap::from([
            ("d".to_string(), 1.2),
            ("a".to_string(), 1.5),
            ("r0".to_string(), 1.8),
            ("cutoff".to_string(), 4.5),
        ]),
    }];
    cfg.three_body = vec![ThreeBodyForceRule {
        triplet: Some([sp.clone(), sp.clone(), sp]),
        kind: ForceKind::StillingerWeber,
        params: BTreeMap::from([
            ("lambda".to_string(), 21.0),
            ("gamma".to_string(), 1.2),
            ("sigma".to_string(), 2.0),
            ("a".to_string(), 1.8),
            ("cos0".to_string(), -0.333333),
        ]),
    }];
    cfg
}

fn setup_with_config(cfg: SimulationConfig) -> (StudioState, MockSimBackend, AnalyticsController) {
    let yaml = hive_core::serialize_yaml_config(&cfg).expect("serialize cfg");
    let state = StudioState::from_yaml(&yaml, None, None, 7, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 0);
    let sim = MockSimBackend::new(snap.clone());
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    (state, sim, analytics)
}

#[test]
fn matched_studio_config_preserves_colors_bonds_forces_and_thermostat_across_replay_and_resume() {
    let rich_cfg = rich_active_config();
    let (mut state, sim, mut analytics) = setup_with_config(rich_cfg.clone());
    let frames = vec![
        MockSimBackend::snapshot_for_config(&rich_cfg, 12, 0),
        MockSimBackend::snapshot_for_config(&rich_cfg, 12, 10),
    ];
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("matched_traj.xyz");
    hive_analytics::write_extended_xyz_trajectory(&path, &frames, &rich_cfg).expect("write traj");
    let mut camera = CameraController::new([20.0, 20.0, 1.0], false);

    let ok = load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);

    assert!(ok);
    assert!(!state.sim.used_fallback_config);
    let loaded_cfg = state.sim.effective_config();
    assert_eq!(loaded_cfg.particles[0].def.color, "ff00aa");
    assert_eq!(loaded_cfg.bond_rules, rich_cfg.bond_rules);
    assert_eq!(loaded_cfg.pairwise, rich_cfg.pairwise);
    assert_eq!(loaded_cfg.three_body, rich_cfg.three_body);
    assert_eq!(loaded_cfg.simulation.thermostat, ThermostatMode::Langevin);
    assert!(
        state
            .chrome
            .toasts
            .last()
            .is_some_and(|t| t.kind == ToastKind::Success),
        "matched load should emit a success toast"
    );

    // Resuming live keeps full forces and emits the standard info toast (no force-free warning).
    state.chrome.toasts.clear();
    return_to_live(&mut state, &sim, &mut analytics);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
    assert!(!state.sim.is_force_free_config());
    assert!(
        state.chrome.toasts.iter().any(|t| {
            t.kind == ToastKind::Info
                && t.text == UiLang::En.tr(Msg::ResumedLiveSimulationFromFrame)
        }),
        "matched return_to_live should emit standard info toast, got: {:?}",
        state.chrome.toasts
    );
}

#[test]
fn unmatched_species_falls_back_to_force_free_config_and_warns_on_load_and_resume() {
    let rich_cfg = rich_active_config();
    let (mut state, sim, mut analytics) = setup_with_config(rich_cfg.clone());

    let mut other_cfg = rich_cfg.clone();
    other_cfg.particles[0].name = "UnmatchedSpecies".to_string();
    let frames = vec![
        MockSimBackend::snapshot_for_config(&other_cfg, 12, 0),
        MockSimBackend::snapshot_for_config(&other_cfg, 12, 10),
    ];
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("unmatched_traj.xyz");
    hive_analytics::write_extended_xyz_trajectory(&path, &frames, &other_cfg).expect("write traj");
    let mut camera = CameraController::new([20.0, 20.0, 1.0], false);

    let ok = load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);

    assert!(ok);
    assert!(state.sim.used_fallback_config);
    assert!(state.sim.is_force_free_config());
    assert_eq!(
        state.sim.effective_config().species_names(),
        vec!["UnmatchedSpecies"]
    );
    assert!(state.sim.effective_config().bond_rules.is_empty());
    assert_eq!(
        state.sim.effective_config().simulation.thermostat,
        ThermostatMode::None
    );
    assert!(
        state.chrome.toasts.iter().any(|t| {
            t.kind == ToastKind::Error
                && t.text
                    .contains(UiLang::En.tr(Msg::TrajectoryFallbackNoForces))
        }),
        "fallback load must display force-free warning toast, got: {:?}",
        state.chrome.toasts
    );

    // Resuming live from a force-free fallback config must emit a clear warning.
    state.chrome.toasts.clear();
    return_to_live(&mut state, &sim, &mut analytics);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
    assert!(
        state.chrome.toasts.iter().any(|t| {
            t.kind == ToastKind::Error && t.text == UiLang::En.tr(Msg::ResumedLiveForceFreeWarning)
        }),
        "return_to_live on force-free config must warn, got: {:?}",
        state.chrome.toasts
    );
}

#[test]
fn explicit_cli_config_species_mismatch_fails_fast() {
    let rich_cfg = rich_active_config();
    let mut other_cfg = rich_cfg.clone();
    other_cfg.particles[0].name = "DifferentSpecies".to_string();
    let frames = vec![MockSimBackend::snapshot_for_config(&other_cfg, 8, 0)];
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("explicit_mismatch.xyz");
    hive_analytics::write_extended_xyz_trajectory(&path, &frames, &other_cfg).expect("write traj");

    let err = crate::studio::startup::prepare_startup_trajectory(&path, Some(&rich_cfg))
        .err()
        .expect("explicit config mismatch must fail fast")
        .to_string();
    assert!(
        err.contains("species mismatch") || err.contains("DifferentSpecies"),
        "expected species mismatch error, got: {err}"
    );
}

#[test]
fn loading_extxyz_without_time_or_unwrapped_notes_provenance_and_preserves_msd() {
    let rich_cfg = rich_active_config();
    let (mut state, sim, mut analytics) = setup_with_config(rich_cfg);

    let xyz = "\
2
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1
Host 9.5 5.0 0.0 0
Host 2.0 5.0 0.0 1
2
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:pos:R:3:id:I:1
Host 0.5 5.0 0.0 0
Host 3.0 5.0 0.0 1
";
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("no_time_or_unwrapped.xyz");
    std::fs::write(&path, xyz).expect("write xyz");
    let mut camera = CameraController::new([10.0, 10.0, 1.0], false);

    let ok = load_trajectory_from_path(&mut state, &sim, &mut camera, &mut analytics, None, &path);

    assert!(ok);
    assert!(analytics.cache.used_synthetic_timestamps);
    assert!(analytics.cache.reconstructed_unwrapped_positions);
    assert_eq!(analytics.cache.msd_tracker.history().len(), 2);
    assert!((analytics.cache.msd_tracker.history()[1].msd - 1.0).abs() < 1e-4);
    assert!(
        state.chrome.toasts.iter().any(|t| {
            t.text
                .contains(UiLang::En.tr(Msg::TrajectorySyntheticTimestamps))
                && t.text
                    .contains(UiLang::En.tr(Msg::TrajectoryReconstructedUnwrapped))
        }),
        "load notice should mention synthetic timestamps and reconstructed unwrapping, got: {:?}",
        state.chrome.toasts
    );
}

#[test]
fn a_frame_in_a_box_too_small_for_the_cutoffs_is_not_resumed() {
    let (_, sim, mut analytics) = setup();
    let fluid = hive_core::find_preset("31_constant_pressure_fluid").unwrap();
    let mut state = StudioState::from_yaml(fluid.yaml, None, None, 7, UiLang::En).unwrap();
    for (step, edge) in [(50, 8.0), (100, 4.5), (150, 9.0)] {
        let mut snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, step);
        snap.box_size = [edge; 3];
        analytics.history.push(Arc::new(snap));
    }
    sim.step(150).unwrap();

    seek_to_frame(&mut state, &sim, &mut analytics, 2);
    // Before the next frame of the interface, and after it, when the configuration has followed.
    for _ in 0..2 {
        return_to_live(&mut state, &sim, &mut analytics);
        assert_eq!(state.sim.playback_mode(), PlaybackMode::Replay);
        assert_eq!(analytics.history.len(), 4, "no frame is dropped");
        let frame = analytics.history.current().unwrap();
        if let Some(size) = frame.live_box(state.sim.effective_config()) {
            state.sim.follow_live_box(size);
        }
    }

    seek_to_frame(&mut state, &sim, &mut analytics, 1);
    return_to_live(&mut state, &sim, &mut analytics);
    assert_eq!(state.sim.playback_mode(), PlaybackMode::Live);
}
