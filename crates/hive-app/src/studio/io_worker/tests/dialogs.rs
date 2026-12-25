use super::*;

#[test]
fn dialog_deduplication_and_outcome_handling() {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
    let sim = MockSimBackend::new(snap.clone());
    let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    let mut session = make_session(state, sim, analytics);
    let ctx = egui::Context::default();

    // Duplicate dialog kind is rejected while active.
    session.io.dialogs.mark_active(DialogKind::SaveYaml);
    assert!(session.io.is_dialog_active(DialogKind::SaveYaml));
    assert!(!session
        .io
        .open_dialog(DialogKind::SaveYaml, &ctx, UiLang::En));

    // Sending an outcome clears the active flag and dispatches the save asynchronously.
    let _tmp_dir_1 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_1.path().join("hive_io_worker_save_test.yml");
    session.io.dialogs.inject_result(DialogResult::Selected {
        key: DialogKind::SaveYaml,
        path: tmp.clone(),
    });
    let outcomes = session.io.poll_dialog_outcomes();
    assert_eq!(outcomes.len(), 1);
    assert!(!session.io.is_dialog_active(DialogKind::SaveYaml));

    IoWorker::apply_dialog_outcome(
        outcomes.into_iter().next().unwrap(),
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    drain_exports_for_test(&mut session, &ctx);
    assert!(tmp.exists());
    assert_eq!(session.state.sim.active_file_path.as_ref(), Some(&tmp));

    // Recording dir outcome starts recording and unpauses simulation.
    session.state.sim.paused = true;
    let _tmp_dir_2 = tempfile::tempdir().expect("create temp dir");
    let rec_dir = _tmp_dir_2.path().to_path_buf();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(!session.state.sim.paused);
    assert_eq!(
        session.state.runtime.recording().map(|r| &r.dir),
        Some(&rec_dir)
    );
    assert!(session.io.stop_recording(&mut session.state));
    assert!(!session.state.runtime.is_recording());
    drain_exports_for_test(&mut session, &ctx);
}

#[test]
fn xyz_export_recomputes_annotations_after_dialog_simulation_advances() {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let initial = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
    let current = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 10);
    let sim = MockSimBackend::new(current.clone());
    let mut analytics = AnalyticsController::new(&state, initial.clone(), GpuStatsOut::default());
    let mut stale_order = hive_analytics::compute_order_metrics(&initial, None);
    stale_order.per_particle_psi6.fill(12345.0);
    analytics.cache.set_order(stale_order, &initial);
    let mut stale_clusters = hive_analytics::dbscan_clusters(&initial, &Default::default());
    stale_clusters.assignments_by_orig_id.fill(12345);
    analytics.cache.set_clusters(Some(stale_clusters));
    let mut session = make_session(state, sim, analytics);
    let ctx = egui::Context::default();
    let _tmp_dir_3 = tempfile::tempdir().expect("create temp dir");
    let path = _tmp_dir_3.path().join(format!(
        "hive_xyz_annotation_test_{}.xyz",
        std::process::id()
    ));
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.sim.readback_requests().0, 1);
    assert!(session.io.has_pending_readback_exports());
    let raw = raw_readback_from_snapshot(
        &current,
        session.sim.current_buffer_generation(),
        GpuStatsOut::default(),
    );
    session.sim.enqueue_async_snapshot(raw);
    drain_exports_for_test(&mut session, &ctx);

    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("Step=10"));
    assert!(text.contains("psi6:R:1"));
    assert!(
        !text.contains("12345"),
        "stale annotations must not accompany current coordinates"
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_gpu_fault_ends_an_export_that_waits_for_a_snapshot() {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 10);
    let sim = MockSimBackend::new(snap.clone());
    let analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    let mut session = make_session(state, sim, analytics);
    let ctx = egui::Context::default();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: "never_written.xyz".into(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert!(session.io.has_pending_readback_exports());

    session.state.runtime.mark_gpu_fault();
    drain_exports_for_test(&mut session, &ctx);
    assert!(!session.io.has_pending_readback_exports());
    assert_eq!(session.sim.readback_requests().0, 1, "no further request");
}

#[test]
fn save_color_image_png_writes_valid_opaque_png() {
    let pixels = vec![
        egui::Color32::from_rgba_unmultiplied(200, 100, 50, 255),
        egui::Color32::from_rgba_unmultiplied(10, 20, 30, 128),
        egui::Color32::from_rgba_unmultiplied(0, 255, 255, 255),
        egui::Color32::from_rgba_unmultiplied(255, 255, 255, 0),
    ];
    let img = egui::ColorImage::new([2, 2], pixels);
    let _tmp_dir_4 = tempfile::tempdir().expect("create temp dir");
    let tmp = _tmp_dir_4.path().join("hive_app_screenshot_unit_test.png");
    save_color_image_png(&tmp, &img).expect("save png");

    let decoded = image::open(&tmp).expect("read png").to_rgba8();
    assert_eq!(decoded.dimensions(), (2, 2));
    for p in decoded.pixels() {
        assert_eq!(p[3], 255);
    }
}
