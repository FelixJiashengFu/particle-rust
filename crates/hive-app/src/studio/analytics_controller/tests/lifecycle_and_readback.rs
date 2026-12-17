use std::time::Duration;

use super::super::*;
use crate::analytics_worker::TargetedFlags;
use crate::history::PlaybackMode;
use crate::studio::io_worker::DialogKind;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::UiLang;
use hive_core::builtin_presets;

#[test]
fn initial_analytics_populate_rdf_and_order_within_limit_and_skip_above() {
    use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.analytics.auto_order = true;
    state.visuals.color_mode = ColorModeChoice::Speed;

    let small = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 25, 0);
    let ctrl = AnalyticsController::new(&state, small, GpuStatsOut::default());
    assert!(ctrl.cache.rdf.is_some());
    assert!(ctrl.cache.order.is_some());

    let large = MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        HEAVY_ANALYTICS_LIMIT + 1,
        0,
    );
    let ctrl = AnalyticsController::new(&state, large, GpuStatsOut::default());
    assert_eq!(ctrl.cache.n_particles, HEAVY_ANALYTICS_LIMIT + 1);
    assert!(
        ctrl.cache.rdf.is_none(),
        "automatic RDF is skipped above the limit"
    );
    assert!(
        ctrl.cache.order.is_none(),
        "automatic order is skipped above the limit"
    );
}

#[test]
fn step_and_pick_refresh_targets_respect_visibility_and_limit() {
    use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.chrome.panels.inspector.open = true;
    state.chrome.right_tab = RightTab::Analytics;
    state.analytics.auto_order = true;
    state.analytics_sim.dbscan_auto = true;

    let t = AnalyticsController::step_refresh_targets(&state, 25);
    assert!(t.velocity && t.rdf && t.density && t.order && t.clusters);
    let t = AnalyticsController::step_refresh_targets(&state, HEAVY_ANALYTICS_LIMIT + 1);
    assert!(t.velocity && t.density);
    assert!(!t.rdf && !t.order && !t.clusters);

    state.sim.paused = true;
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 25, 5);
    let ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    let t = ctrl.picked_targets(&state);
    assert!(
        t.order && t.clusters,
        "paused picking refreshes order and clusters"
    );

    let large_snap = MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        HEAVY_ANALYTICS_LIMIT + 1,
        5,
    );
    let large_ctrl = AnalyticsController::new(&state, large_snap, GpuStatsOut::default());
    let t = large_ctrl.picked_targets(&state);
    assert!(
        !t.order && !t.clusters,
        "picking above heavy analytics limit must skip order and auto-DBSCAN clusters"
    );
}

#[test]
fn live_frames_are_captured_at_the_stride_and_replayed_frames_never_are() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let cfg = state.sim.effective_config().clone();
    let first = MockSimBackend::snapshot_for_config(&cfg, 12, 0);
    let mut ctrl = AnalyticsController::new(&state, first, GpuStatsOut::default());
    let stride = ctrl.history.stride();
    assert_eq!(ctrl.history.len(), 1, "the initial frame is buffered");

    ctrl.capture_for_history(
        &state,
        &Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, stride - 1)),
    );
    assert_eq!(ctrl.history.len(), 1, "inside the stride: skipped");

    let captured = Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, stride));
    ctrl.capture_for_history(&state, &captured);
    assert_eq!(ctrl.history.len(), 2);
    assert_eq!(ctrl.history.last_step(), Some(stride));
    assert!(Arc::ptr_eq(&ctrl.history.current().unwrap(), &captured));

    state.sim.enter_replay();
    ctrl.capture_for_history(
        &state,
        &Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, stride * 5)),
    );
    assert_eq!(ctrl.history.len(), 2, "replayed frames are not re-captured");
}

#[test]
fn restart_analytics_starts_a_fresh_timeline() {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let cfg = state.sim.effective_config().clone();
    let mut ctrl = AnalyticsController::new(
        &state,
        MockSimBackend::snapshot_for_config(&cfg, 12, 0),
        GpuStatsOut::default(),
    );
    ctrl.history
        .push(Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, 50)));
    ctrl.replay_temperature = Some(1.0);
    assert_eq!(ctrl.history.len(), 2);

    let restarted = Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, 0));
    ctrl.restart_analytics(&state, Arc::clone(&restarted), GpuStatsOut::default(), 2);

    assert_eq!(ctrl.history.len(), 1);
    assert_eq!(ctrl.history.cursor(), 0);
    assert!(ctrl.replay_temperature.is_none());
    assert!(Arc::ptr_eq(&ctrl.history.current().unwrap(), &restarted));
    assert!(Arc::ptr_eq(
        ctrl.cached_snapshot.as_ref().unwrap(),
        &restarted
    ));
}

#[test]
fn telemetry_reports_the_timeline_and_replay_temperature() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let cfg = state.sim.effective_config().clone();
    let mut ctrl = AnalyticsController::new(
        &state,
        MockSimBackend::snapshot_for_config(&cfg, 12, 0),
        GpuStatsOut::default(),
    );
    ctrl.history
        .push(Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, 50)));
    let live = ctrl.telemetry(&state, 50, 0.1, 12, SelectionCounts::default());
    assert_eq!(live.timeline.mode, PlaybackMode::Live);
    assert_eq!(live.timeline.frame_count, 2);
    assert_eq!(live.timeline.frame_index, 1);
    assert!(live.timeline.bytes_used > 0);

    state.sim.enter_replay();
    ctrl.replay_temperature = Some(0.75);
    let replay = ctrl.telemetry(&state, 50, 0.1, 12, SelectionCounts::default());
    assert_eq!(replay.timeline.mode, PlaybackMode::Replay);
    assert_eq!(replay.temperature, Some(0.75));
    assert!(
        replay.energy_drift.is_none(),
        "no drift readout on a recorded frame"
    );
}

#[test]
fn finite_min_max_handles_finite_non_finite_and_empty() {
    assert_eq!(finite_min_max([]), None);
    assert_eq!(
        finite_min_max([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
        None
    );
    assert_eq!(
        finite_min_max([f32::NAN, -2.5, f32::INFINITY, 4.0, 1.25, f32::NEG_INFINITY]),
        Some((-2.5, 4.0))
    );
    assert_eq!(finite_min_max([3.5]), Some((3.5, 3.5)));
}

#[test]
fn legend_range_from_iter_clamps_order_and_handles_non_finite() {
    assert_eq!(
        legend_range_from_iter(ColorModeChoice::Order, [0.1, 0.4, 0.85]),
        LegendRange::Auto(0.0, 1.0)
    );
    assert_eq!(
        legend_range_from_iter(ColorModeChoice::Order, [0.0, 1.0]),
        LegendRange::Auto(0.0, 1.0)
    );
    assert_eq!(
        legend_range_from_iter(ColorModeChoice::Order, [-0.2, 0.8]),
        LegendRange::Auto(-0.2, 0.8)
    );
    assert_eq!(
        legend_range_from_iter(ColorModeChoice::Order, [0.2, 1.5]),
        LegendRange::Auto(0.2, 1.5)
    );
    assert_eq!(
        legend_range_from_iter(ColorModeChoice::Speed, [0.1, 0.85]),
        LegendRange::Auto(0.1, 0.85)
    );
    assert_eq!(
        legend_range_from_iter(ColorModeChoice::Energy, [f32::NAN, f32::INFINITY]),
        LegendRange::Unknown
    );
}

#[test]
fn legend_range_returns_species_and_discrete_even_when_range_lock_is_true() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, crate::ui::i18n::UiLang::En)
        .expect("preset");
    let snap = crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        8,
        0,
    );
    let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    state.filters.range_lock = true;
    state.filters.range_min = 0.5;
    state.filters.range_max = 2.5;

    state.visuals.color_mode = ColorModeChoice::Type;
    assert_eq!(analytics.legend_range(&state), LegendRange::Species);

    state.visuals.color_mode = ColorModeChoice::Cluster;
    assert_eq!(analytics.legend_range(&state), LegendRange::Discrete);

    state.visuals.color_mode = ColorModeChoice::Speed;
    assert_eq!(
        analytics.legend_range(&state),
        LegendRange::Locked(0.5, 2.5)
    );
}

#[test]
fn ordinary_unpaused_frame_skips_stats_and_snapshot_readback() {
    let plan = periodic_readback_plan(
        false,
        10,
        false,
        Duration::from_millis(16),
        Duration::from_millis(16),
        20_000,
    );
    assert_eq!(
        plan,
        PeriodicReadbackPlan {
            snapshot: false,
            stats: false
        }
    );
}

#[test]
fn inspect_only_poll_skips_stats_readback() {
    let plan = periodic_readback_plan(
        false,
        10,
        true,
        Duration::from_millis(60),
        Duration::from_millis(60),
        20_000,
    );
    assert_eq!(
        plan,
        PeriodicReadbackPlan {
            snapshot: true,
            stats: false
        }
    );
}

#[test]
fn periodic_analytics_poll_reads_stats_at_particle_count_thresholds() {
    let below_limit = periodic_readback_plan(
        false,
        10,
        false,
        Duration::from_millis(10),
        Duration::from_millis(160),
        20_000,
    );
    assert_eq!(
        below_limit,
        PeriodicReadbackPlan {
            snapshot: true,
            stats: true
        }
    );
    let large_too_soon = periodic_readback_plan(
        false,
        10,
        false,
        Duration::from_millis(10),
        Duration::from_millis(200),
        20_001,
    );
    assert_eq!(
        large_too_soon,
        PeriodicReadbackPlan {
            snapshot: false,
            stats: false
        }
    );
    let large_due = periodic_readback_plan(
        false,
        10,
        false,
        Duration::from_millis(10),
        Duration::from_millis(450),
        20_001,
    );
    assert_eq!(
        large_due,
        PeriodicReadbackPlan {
            snapshot: true,
            stats: true
        }
    );
}

#[test]
fn paused_frame_only_reads_stats_on_initial_warmup_frame() {
    let paused_normal = periodic_readback_plan(
        true,
        10,
        true,
        Duration::from_millis(500),
        Duration::from_millis(500),
        5_000,
    );
    assert_eq!(
        paused_normal,
        PeriodicReadbackPlan {
            snapshot: false,
            stats: false
        }
    );
    let paused_warmup = periodic_readback_plan(
        true,
        2,
        false,
        Duration::from_millis(0),
        Duration::from_millis(160),
        5_000,
    );
    assert_eq!(
        paused_warmup,
        PeriodicReadbackPlan {
            snapshot: true,
            stats: true
        }
    );
}

#[test]
fn materials_worker_keeps_request_parameters_and_exports_only_matching_results() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let snapshot = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 11);
    let backend = MockSimBackend::new(snapshot.clone());
    let mut ctrl = AnalyticsController::new(&state, snapshot, GpuStatsOut::default());
    let requested = state.analytics_sim.materials;
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    assert!(ctrl.cache.materials_pending.is_some());
    state.analytics_sim.materials.cutoff *= 2.;
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    let result = ctrl
        .cache
        .materials
        .as_ref()
        .expect("background measurement");
    assert_eq!(result.options, requested);
    assert_eq!(result.step, 11);
    assert_eq!(
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::SaveMaterialsCsv),
        None
    );
    state.analytics_sim.materials = requested;
    assert_eq!(
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::SaveMaterialsCsv),
        Some(DialogKind::ExportMaterialsCsv)
    );
    ctrl.cache.materials_pending = Some(backend.sim_epoch().unwrap().wrapping_add(1));
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert!(
        ctrl.cache.materials_pending.is_none(),
        "a reset simulation epoch cannot leave a pending request stuck"
    );
}

#[test]
fn cluster_color_refresh_respects_automatic_particle_guard() {
    use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
    assert!(AnalyticsController::cluster_color_targets(HEAVY_ANALYTICS_LIMIT).clusters);
    assert!(!AnalyticsController::cluster_color_targets(HEAVY_ANALYTICS_LIMIT + 1).clusters);
}

#[test]
fn targeted_jobs_upload_order_and_clusters_for_current_generation() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.chrome.panels.inspector.open = true;
    state.chrome.right_tab = RightTab::Analytics;

    let init_snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 0);
    let backend = MockSimBackend::new(init_snap.clone());
    let mut ctrl = AnalyticsController::new(&state, init_snap, GpuStatsOut::default());
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    ctrl.dispatch_targeted(
        &mut state,
        &backend,
        TargetedFlags {
            order: true,
            clusters: true,
            ..Default::default()
        },
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    while (ctrl.cache.clusters.is_none() || ctrl.cache.order.is_none()) && Instant::now() < deadline
    {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(5));
    }

    assert!(ctrl.cache.order.is_some());
    assert!(ctrl.cache.clusters.is_some());
    let (_, _, order_uploads, cluster_uploads, _) = backend.log_snapshot();
    assert_eq!(order_uploads, 1);
    assert_eq!(cluster_uploads, 1);
}

#[test]
fn periodic_poll_requests_async_snapshot_and_live_particle_readbacks() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.tool.selected_orig_id = Some(3);

    let init_snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 0);
    let backend = MockSimBackend::new(init_snap.clone());
    let mut ctrl = AnalyticsController::new(&state, init_snap, GpuStatsOut::default());
    ctrl.last_analytics_poll = Instant::now() - Duration::from_secs(1);
    ctrl.last_inspect_poll = Instant::now() - Duration::from_secs(1);

    let ctx = egui::Context::default();
    ctrl.poll_if_needed(&ctx, &mut state, &backend, 16);

    let (snapshot_requests, particle_requests) = backend.readback_requests();
    assert_eq!(snapshot_requests, 1);
    assert_eq!(particle_requests, vec![3]);
}
