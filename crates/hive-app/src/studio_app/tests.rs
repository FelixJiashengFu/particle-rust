use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::init::{initialize_interface, load_app_icon};
use super::*;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::ui::i18n::UiLang;

mod workspace_io;

#[test]
fn bundled_fonts_survive_fresh_and_restored_studio_startup() {
    for use_saved in [false, true] {
        let ctx = egui::Context::default();
        let key = egui::Id::unique("saved test preference");
        ctx.data_mut(|d| d.insert_temp(key, true));
        initialize_interface(&ctx, use_saved, Default::default());
        let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
            assert_eq!(
                ui.data(|d| d.get_temp::<bool>(key)),
                use_saved.then_some(true)
            );
            ui.fonts_mut(|f| {
                let math = egui::FontFamily::Name("STIX Two Math".into());
                assert_eq!(f.characters(&math)[&'𝑇'][0], "STIX Two Math");
                assert_eq!(
                    f.characters(&egui::FontFamily::Proportional)[&'动'][0],
                    "LXGW WenKai"
                );
            });
        });
        output.textures_delta.clear();
    }
}

#[test]
fn embedded_app_icon_has_transparent_corners_and_opaque_center() {
    let icon = load_app_icon().expect("decode embedded app icon");
    assert_eq!(icon.width, 256);
    assert_eq!(icon.height, 256);
    assert_eq!(icon.rgba.len(), 256 * 256 * 4);
    assert_eq!(icon.rgba[3], 0, "top-left corner alpha must be 0");
    let center_alpha = icon.rgba[(128 * 256 + 128) * 4 + 3];
    assert_eq!(center_alpha, 255, "center alpha must be 255");
}

pub(super) fn write_test_trajectory(path: &Path, cfg: &hive_core::SimulationConfig, frames_n: u64) {
    let frames: Vec<_> = (0..frames_n)
        .map(|i| {
            let mut snap = crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
                cfg,
                12,
                i * 10,
            );
            snap.sim_time = i as f64 * 0.25;
            snap.velocities.fill([0.5 + 0.1 * i as f32, 0.0, 0.0]);
            snap
        })
        .collect();
    hive_analytics::write_extended_xyz_trajectory(path, &frames, cfg).unwrap();
}

#[test]
fn poll_background_io_ignores_stale_trajectory_after_newer_load_or_yaml_reload() {
    use crate::studio::io_worker::{DialogKind, DialogOutcome, TrajectoryLoadOutcome};
    use crate::studio::sim_backend::mock::MockSimBackend;
    use hive_core::builtin_presets;

    let preset = &builtin_presets()[0];
    let state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 0);
    let sim = MockSimBackend::new(snap.clone());
    let camera = CameraController::new([20.0, 20.0, 1.0], false);
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    let mut session = StudioSession {
        state,
        sim,
        camera,
        analytics,
        io: IoWorker::new(),
        panels: Default::default(),
        palette: Default::default(),
        help_focus: Default::default(),
    };
    let ctx = egui::Context::default();

    let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
    let path_a = _tmp_dir_1.path().join(format!(
        "hive_stale_traj_a_{}_{}.xyz",
        std::process::id(),
        line!()
    ));
    let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
    let path_b = _tmp_dir_2.path().join(format!(
        "hive_stale_traj_b_{}_{}.xyz",
        std::process::id(),
        line!()
    ));
    write_test_trajectory(&path_a, session.state.sim.effective_config(), 3);
    write_test_trajectory(&path_b, session.state.sim.effective_config(), 5);

    let prepared_a = replay::prepare_trajectory_from_path(
        &path_a,
        session.analytics.history.max_bytes(),
        session.analytics.cache.thermo_history.capacity(),
        None,
        hive_analytics::ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .unwrap();
    let prepared_b = replay::prepare_trajectory_from_path(
        &path_b,
        session.analytics.history.max_bytes(),
        session.analytics.cache.thermo_history.capacity(),
        None,
        hive_analytics::ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .unwrap();

    // Simulate load A starting at generation 1, then superseded by load B at generation 2.
    let gen_a = session.io.invalidate_trajectory_loads();
    let gen_b = session.io.invalidate_trajectory_loads();
    assert!(gen_b > gen_a);

    // Both outcomes arrive, with stale A first and current B second.
    session
        .io
        .trajectory_tx
        .send(TrajectoryLoadOutcome {
            generation: gen_a,
            result: Ok(prepared_a),
        })
        .unwrap();
    session
        .io
        .trajectory_tx
        .send(TrajectoryLoadOutcome {
            generation: gen_b,
            result: Ok(prepared_b),
        })
        .unwrap();

    poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _| Ok(Vec::new()));

    assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Replay);
    assert_eq!(
        session.state.sim.active_file_path.as_deref(),
        Some(path_b.as_path())
    );
    assert_eq!(
        session.analytics.history.len(),
        5,
        "newer load B must win over stale A"
    );
    assert_eq!(session.sim.log_snapshot_reloads(), 1);
    assert_eq!(session.sim.log_snapshot().1, 0);
    assert_eq!(session.sim.log_snapshot_uploads(), 0);

    // Now simulate a trajectory load starting at generation 3, followed by a YAML dialog
    // reload before the trajectory finishes: the stale trajectory result must be ignored.
    let prepared_c = replay::prepare_trajectory_from_path(
        &path_a,
        session.analytics.history.max_bytes(),
        session.analytics.cache.thermo_history.capacity(),
        None,
        hive_analytics::ConfigMismatchPolicy::FallbackToSynthesized,
    )
    .unwrap();
    let gen_c = session.io.invalidate_trajectory_loads();
    let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
    let yaml_path = _tmp_dir_3.path().join(format!(
        "hive_stale_yaml_{}_{}.yml",
        std::process::id(),
        line!()
    ));
    std::fs::write(&yaml_path, preset.yaml).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::OpenYaml,
            path: yaml_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(session.io.load_generation() > gen_c);
    assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Live);

    session
        .io
        .trajectory_tx
        .send(TrajectoryLoadOutcome {
            generation: gen_c,
            result: Ok(prepared_c),
        })
        .unwrap();

    poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _| Ok(Vec::new()));

    assert_eq!(
        session.state.sim.playback_mode(),
        PlaybackMode::Live,
        "stale trajectory result must not overwrite YAML reload"
    );
    assert_eq!(
        session.state.sim.active_file_path.as_deref(),
        Some(yaml_path.as_path())
    );
    assert_eq!(
        session.sim.log_snapshot_reloads(),
        1,
        "no extra snapshot reload"
    );
}

#[test]
fn dropped_trajectory_loads_asynchronously_and_commits_via_direct_snapshot_reload() {
    use crate::studio::sim_backend::mock::MockSimBackend;
    use hive_core::builtin_presets;
    use std::time::{Duration, Instant};

    let preset = &builtin_presets()[0];
    let state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 0);
    let sim = MockSimBackend::new(snap.clone());
    let camera = CameraController::new([20.0, 20.0, 1.0], false);
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    let mut session = StudioSession {
        state,
        sim,
        camera,
        analytics,
        io: IoWorker::new(),
        panels: Default::default(),
        palette: Default::default(),
        help_focus: Default::default(),
    };
    let ctx = egui::Context::default();

    let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
    let path = _tmp_dir_4.path().join(format!(
        "hive_async_drop_{}_{}.xyz",
        std::process::id(),
        line!()
    ));
    write_test_trajectory(&path, session.state.sim.effective_config(), 4);

    #[derive(Debug)]
    struct TestDroppedFile(PathBuf);

    impl egui::DroppedFile for TestDroppedFile {
        fn path(&self) -> &Path {
            &self.0
        }

        fn bytes(&self) -> std::result::Result<Vec<u8>, String> {
            std::fs::read(&self.0).map_err(|e| e.to_string())
        }
    }

    let mut raw = egui::RawInput::default();
    raw.dropped_files
        .push(Arc::new(TestDroppedFile(path.clone())));
    let mut out = ctx.run_ui(raw, |ui| {
        let _ = process_global_inputs(ui.ctx(), &mut session);
    });
    out.textures_delta.clear();

    // Immediately after drop, GUI thread did not commit synchronously.
    assert_eq!(session.io.load_generation(), 1);
    assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Live);
    assert_eq!(session.sim.log_snapshot_reloads(), 0);
    assert_eq!(session.sim.log_snapshot().1, 0);
    assert_eq!(session.sim.log_snapshot_uploads(), 0);

    // Wait for the background worker to finish and poll on the UI side.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && session.state.sim.playback_mode() != PlaybackMode::Replay {
        poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _| Ok(Vec::new()));
        if session.state.sim.playback_mode() != PlaybackMode::Replay {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Replay);
    assert!(session.state.sim.paused);
    assert_eq!(session.analytics.history.len(), 4);
    assert_eq!(session.sim.log_snapshot_reloads(), 1);
    assert_eq!(session.sim.log_snapshot().1, 0);
    assert_eq!(session.sim.log_snapshot_uploads(), 0);
}

#[test]
fn background_trajectory_error_reports_toast_and_leaves_simulation_untouched() {
    use crate::studio::io_worker::{DialogKind, DialogOutcome};
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::toasts::ToastKind;
    use hive_core::builtin_presets;
    use std::time::{Duration, Instant};

    let preset = &builtin_presets()[0];
    let state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 0);
    let sim = MockSimBackend::new(snap.clone());
    let camera = CameraController::new([20.0, 20.0, 1.0], false);
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    let mut session = StudioSession {
        state,
        sim,
        camera,
        analytics,
        io: IoWorker::new(),
        panels: Default::default(),
        palette: Default::default(),
        help_focus: Default::default(),
    };
    let ctx = egui::Context::default();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::OpenTrajectory,
            path: PathBuf::from("/definitely/missing/trajectory.xyz"),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.io.load_generation(), 1);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline
        && !session
            .state
            .chrome
            .toasts
            .iter()
            .any(|t| t.kind == ToastKind::Error)
    {
        poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _| Ok(Vec::new()));
        std::thread::sleep(Duration::from_millis(5));
    }

    assert!(
        session
            .state
            .chrome
            .toasts
            .iter()
            .any(|t| t.kind == ToastKind::Error),
        "expected error toast for missing trajectory"
    );
    assert_eq!(session.state.sim.playback_mode(), PlaybackMode::Live);
    assert_eq!(session.sim.log_snapshot_reloads(), 0);
    assert_eq!(session.sim.log_snapshot().1, 0);
    assert_eq!(session.sim.log_snapshot_uploads(), 0);
}
