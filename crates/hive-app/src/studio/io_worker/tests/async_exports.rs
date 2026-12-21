use super::*;
use crate::export_helpers::selection::ExportSelectionContext;
use crate::export_helpers::{build_studio_export_bundle, save_xyz};
use crate::studio::sim_backend::SimulationBackend;
use hive_core::RuntimeOverrides;

fn make_live_session(step: u64, n: usize, fail_readbacks: bool) -> StudioSession<MockSimBackend> {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), n, step);
    let sim = MockSimBackend::new(snap.clone()).with_failing_readbacks(fail_readbacks);
    let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    make_session(state, sim, analytics)
}

#[test]
fn paused_and_replay_exports_reuse_cached_snapshot_without_readback() {
    let mut session = make_live_session(12, 16, true);
    session.state.sim.paused = true;
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    for (kind, name) in [
        (DialogKind::ExportXyz, "paused.xyz"),
        (DialogKind::ExportTrajectoryXyz, "paused_traj.xyz"),
        (DialogKind::ExportJson, "paused.json"),
        (DialogKind::ExportBundle, "paused_bundle"),
    ] {
        let path = dir.path().join(name);
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind,
                path: path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert_eq!(
            session.sim.readback_requests().0,
            0,
            "{kind:?} should reuse paused cached_snapshot without GPU readback"
        );
        assert!(!session.io.has_pending_readback_exports());
        drain_exports_for_test(&mut session, &ctx);
        assert!(
            path.exists(),
            "expected {kind:?} output at {}",
            path.display()
        );
    }

    // Replay mode also reuses the current replay frame without issuing GPU readbacks.
    session.state.sim.paused = false;
    session.state.sim.enter_replay();
    let replay_out = dir.path().join("replay.xyz");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: replay_out.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.sim.readback_requests().0, 0);
    drain_exports_for_test(&mut session, &ctx);
    assert!(replay_out.exists());
}

#[test]
fn live_snapshot_exports_use_async_readback_without_blocking_readback() {
    // Fail any synchronous readback_snapshot() call to prove only async readbacks are used.
    let mut session = make_live_session(20, 12, true);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let current = MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 12, 20);

    for (kind, name) in [
        (DialogKind::ExportXyz, "live.xyz"),
        (DialogKind::ExportJson, "live.json"),
        (DialogKind::ExportBundle, "live_bundle"),
    ] {
        let path = dir.path().join(name);
        let before_reqs = session.sim.readback_requests().0;
        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind,
                path: path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _| Ok(Vec::new()),
        );
        assert_eq!(session.sim.readback_requests().0, before_reqs + 1);
        assert!(session.io.has_pending_readback_exports());

        let raw = raw_readback_from_snapshot(
            &current,
            session.sim.current_buffer_generation(),
            GpuStatsOut::default(),
        );
        session.sim.enqueue_async_snapshot(raw);
        drain_exports_for_test(&mut session, &ctx);
        assert!(
            path.exists(),
            "expected {kind:?} output at {}",
            path.display()
        );
    }
}

#[test]
fn export_outputs_match_sync_reference_byte_for_byte() {
    let mut session = make_live_session(7, 16, false);
    session.state.sim.paused = true;
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    // 1. Extended XYZ parity.
    let async_xyz = dir.path().join("async.xyz");
    let sync_xyz = dir.path().join("sync.xyz");
    let snap = session.analytics.cached_snapshot.clone().unwrap();
    let order = hive_analytics::compute_order_metrics(&snap, None);
    let clusters = ExportSelectionContext::from_state(&session.state).clusters(&snap);
    session.analytics.cache.set_clusters(Some(clusters.clone()));
    save_xyz(
        &sync_xyz,
        &snap,
        session.state.sim.effective_config(),
        Some(&order),
        Some(&clusters),
        false,
    )
    .unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: async_xyz.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert_eq!(
        std::fs::read(&async_xyz).unwrap(),
        std::fs::read(&sync_xyz).unwrap(),
        "ExportXyz output must match synchronous save_xyz byte-for-byte"
    );

    // 2. JSON summary and Bundle parity.
    let ref_bundle = build_studio_export_bundle(
        &session.state,
        &session.analytics.cache,
        &snap,
        session.analytics.last_stats.sum_virial,
        "gpu",
        false,
    );
    let sync_json = dir.path().join("sync.json");
    let async_json = dir.path().join("async.json");
    ref_bundle.write_summary_json(&sync_json).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: async_json.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert_eq!(
        std::fs::read(&async_json).unwrap(),
        std::fs::read(&sync_json).unwrap(),
        "ExportJson output must match synchronous write_summary_json byte-for-byte"
    );

    let sync_bundle_dir = dir.path().join("sync_bundle");
    let async_bundle_dir = dir.path().join("async_bundle");
    ref_bundle.write_bundle_dir(&sync_bundle_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportBundle,
            path: async_bundle_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);

    let mut sync_entries: Vec<String> = std::fs::read_dir(&sync_bundle_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let mut async_entries: Vec<String> = std::fs::read_dir(&async_bundle_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    sync_entries.sort();
    async_entries.sort();
    assert_eq!(async_entries, sync_entries);
    for file in &sync_entries {
        assert_eq!(
            std::fs::read(async_bundle_dir.join(file)).unwrap(),
            std::fs::read(sync_bundle_dir.join(file)).unwrap(),
            "bundle file {file} must match byte-for-byte"
        );
    }
}

#[test]
fn stale_sim_epoch_does_not_overwrite_analytics_cache() {
    let mut session = make_live_session(5, 16, false);
    session.state.sim.paused = true;
    session.analytics.cache.rdf = None;
    assert!(session.analytics.cache.rdf.is_none());

    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stale_epoch.json");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportJson,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    // Advance sim_epoch before polling the export outcome.
    let cfg = session.state.sim.effective_config().clone();
    let _ = session
        .sim
        .reload_config(&cfg, &RuntimeOverrides::default(), 1)
        .unwrap();
    assert_eq!(session.sim.sim_epoch().unwrap(), 1);

    drain_exports_for_test(&mut session, &ctx);
    assert!(path.exists());
    assert!(
        session.analytics.cache.rdf.is_none(),
        "stale sim_epoch export must not overwrite analytics cache"
    );
}

#[test]
fn duplicate_dialog_kind_is_blocked_while_export_is_pending() {
    let mut session = make_live_session(3, 8, true);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("dup.xyz");

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(session.io.is_export_pending(DialogKind::ExportXyz));
    assert!(
        !session
            .io
            .open_dialog(DialogKind::ExportXyz, &ctx, UiLang::En),
        "duplicate ExportXyz dialog must be blocked while export is pending"
    );

    let current = MockSimBackend::snapshot_for_config(session.state.sim.effective_config(), 8, 3);
    let raw = raw_readback_from_snapshot(
        &current,
        session.sim.current_buffer_generation(),
        GpuStatsOut::default(),
    );
    session.sim.enqueue_async_snapshot(raw);
    drain_exports_for_test(&mut session, &ctx);
    assert!(!session.io.is_export_pending(DialogKind::ExportXyz));
    assert!(path.exists());
}

#[test]
fn save_png_and_csv_dispatch_asynchronously() {
    let mut session = make_live_session(4, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();

    let png_path = dir.path().join("shot.png");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SavePng,
            path: png_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, size| Ok(vec![128u8; (size[0] * size[1] * 4) as usize]),
    );
    let csv_path = dir.path().join("telemetry.csv");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportCsv,
            path: csv_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert!(png_path.exists());
    assert!(csv_path.exists());
    let decoded = image::open(&png_path).unwrap().to_rgba8();
    assert_eq!(decoded.dimensions(), (1920, 1080));
}

#[test]
fn recording_finalize_and_flush_for_exit_drain_cleanly() {
    let mut session = make_live_session(1, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let rec_dir = dir.path().join("rec");
    std::fs::create_dir_all(&rec_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(session.state.runtime.is_recording());

    // Stop recording should return quickly without blocking, and drain via poll_draining_recordings.
    let t0 = Instant::now();
    assert!(session.io.stop_recording(&mut session.state));
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "stop_recording must not block the UI thread"
    );
    assert!(session.io.has_draining_recordings());
    drain_exports_for_test(&mut session, &ctx);
    assert!(!session.io.has_draining_recordings());

    // Start a second recording and a pending export, then verify flush_for_exit drains both.
    let rec_dir_2 = dir.path().join("rec2");
    std::fs::create_dir_all(&rec_dir_2).unwrap();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir_2.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    let yaml_path = dir.path().join("exit_flush.yml");
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::SaveYaml,
            path: yaml_path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    session.io.flush_for_exit();
    assert!(yaml_path.exists());
}

#[test]
fn recording_reports_error_toast_with_written_and_dropped_counts_and_drains_tail() {
    let mut session = make_live_session(1, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let rec_dir = dir.path().join("rec_drops");
    std::fs::create_dir_all(&rec_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    let (paused_worker, gate) = PngEncodeWorker::spawn_paused(1).expect("spawn paused worker");
    session.io.set_recording_worker_for_test(paused_worker);

    let frame = hive_gpu::CompletedFrame {
        width: 2,
        height: 2,
        pixels: [90u8, 140, 200, 255].repeat(4),
    };
    // First frame fills the capacity-1 worker; second frame hits QueueFull and is counted as dropped.
    session.io.enqueue_captured_frames(
        &mut session.state,
        vec![frame.clone(), frame.clone()],
        None,
    );
    // Queue an in-flight tail frame in the staging ring while the worker channel is still full.
    session.io.push_test_ring_frame(frame);

    let t0 = Instant::now();
    assert!(session.io.stop_recording(&mut session.state));
    assert!(
        t0.elapsed() < Duration::from_millis(50),
        "stop_recording must stay non-blocking even when channel is full with tail frames"
    );
    drop(gate);
    drain_exports_for_test(&mut session, &ctx);

    assert!(rec_dir.join("frame_00000.png").exists());
    assert!(rec_dir.join("frame_00001.png").exists());
    assert!(!rec_dir.join("frame_00002.png").exists());

    let toast = session
        .state
        .chrome
        .toasts
        .last()
        .expect("summary toast should be emitted");
    assert_eq!(toast.kind, ToastKind::Error);
    assert!(
        toast.text.contains('2') && toast.text.contains("1 dropped"),
        "expected toast with written=2 and dropped=1, got: {}",
        toast.text
    );
}

#[test]
fn flush_for_exit_drains_inflight_tail_frames_and_clears_ring_without_worker() {
    let mut session = make_live_session(1, 8, false);
    let ctx = egui::Context::default();
    let dir = tempfile::tempdir().unwrap();
    let rec_dir = dir.path().join("rec_exit_tail");
    std::fs::create_dir_all(&rec_dir).unwrap();

    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    session.io.set_recording_max_frames_for_test(3);

    let frame = hive_gpu::CompletedFrame {
        width: 2,
        height: 2,
        pixels: [110u8, 160, 210, 255].repeat(4),
    };
    session
        .io
        .enqueue_captured_frames(&mut session.state, vec![frame.clone()], None);
    // Queue 3 tail frames in the ring; max_frames = 3 means only 2 tail frames should be written.
    session.io.push_test_ring_frame(frame.clone());
    session.io.push_test_ring_frame(frame.clone());
    session.io.push_test_ring_frame(frame.clone());

    session.io.flush_for_exit();
    assert_eq!(session.io.test_ring_len(), 0);
    assert!(rec_dir.join("frame_00000.png").exists());
    assert!(rec_dir.join("frame_00001.png").exists());
    assert!(rec_dir.join("frame_00002.png").exists());
    assert!(!rec_dir.join("frame_00003.png").exists());

    // When no recording worker is active, flush_for_exit still clears the ring.
    session.io.push_test_ring_frame(frame);
    assert_eq!(session.io.test_ring_len(), 1);
    session.io.flush_for_exit();
    assert_eq!(session.io.test_ring_len(), 0);
}
