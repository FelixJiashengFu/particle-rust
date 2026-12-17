use super::*;

#[test]
fn selection_xyz_order_is_computed_on_the_saved_particles() {
    let mut state =
        StudioState::from_yaml(builtin_presets()[0].yaml, None, None, 1, UiLang::En).unwrap();
    let mut snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 9, 10);
    snap.positions[0][0] = 1.9;
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.filters.slab_enabled[0] = true;
    state.filters.slab_min[0] = 0.0;
    state.filters.slab_max[0] = 1.95;
    let sim = MockSimBackend::new(snap.clone());
    let mut analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    analytics
        .cache
        .set_order(hive_analytics::compute_order_metrics(&snap, None), &snap);
    let mut session = make_session(state, sim, analytics);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("single.xyz");
    let ctx = egui::Context::default();
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::ExportXyz,
            path: path.clone(),
        },
        &ctx,
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    assert_eq!(session.sim.sync_snapshot_readbacks(), 0);
    crate::studio::export_worker::tests::complete_async_snapshot_readback(&session.sim);
    wait_for_exports(&mut session, &ctx);
    let frames = hive_analytics::read_extended_xyz_frames(&path).unwrap();
    assert_eq!(frames[0].snapshot.len(), 1);
    let metric = frames[0].order.as_ref().unwrap();
    assert_eq!(metric.mean_neighbors, 0.0);
    assert_eq!(metric.psi6_global, 0.0);
}

#[test]
fn selection_trajectory_applies_cluster_brush_even_with_embedded_labels() {
    let mut state =
        StudioState::from_yaml(builtin_presets()[0].yaml, None, None, 1, UiLang::En).unwrap();
    let mut snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 3, 10);
    snap.cluster_ids = Some(vec![0, 0, 0]);
    snap.positions[2][0] += 15.0;
    state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
    state.analytics_sim.dbscan_min_points = 2;
    state.analytics_sim.dbscan_radius = 3.0;
    state.analytics_sim.active_brush = Some(crate::app_state::ActivePlotBrush::ClusterSize {
        min_size: 2.0,
        max_size: 2.0,
    });
    let sim = MockSimBackend::new(snap.clone());
    let mut analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    analytics.cache.set_clusters(None);
    let frames = replay::trajectory_frames_for_export(&mut state, &sim, &analytics).unwrap();
    assert_eq!(frames[0].orig_ids, vec![0, 1]);
}
