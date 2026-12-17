use std::time::Duration;

use super::super::*;
use crate::analytics_worker::TargetedFlags;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::analytics_tab::AnalyticsAction;
use crate::ui::i18n::UiLang;
use hive_core::builtin_presets;

#[test]
fn step_refresh_targets_and_debouncer_include_materials_within_heavy_limit() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.chrome.panels.inspector.open = true;
    state.chrome.right_tab = RightTab::Analytics;

    let targets = AnalyticsController::step_refresh_targets(&state, 64);
    assert_eq!(targets.materials, Some(state.analytics_sim.materials));

    let heavy_targets = AnalyticsController::step_refresh_targets(&state, 50_000);
    assert_eq!(heavy_targets.materials, None);

    state.chrome.right_tab = RightTab::Appearance;
    let hidden_targets = AnalyticsController::step_refresh_targets(&state, 64);
    assert_eq!(hidden_targets.materials, None);

    // Debounced RefreshDistribution for Materials updates cache.materials automatically.
    state.chrome.right_tab = RightTab::Analytics;
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 24, 5);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    state.analytics_sim.materials.cutoff = 2.75;
    state.analytics_sim.materials.bins = 12;
    ctrl.handle_analytics_action(
        &mut state,
        &backend,
        AnalyticsAction::RefreshDistribution {
            target: crate::ui::analytics_tab::DistributionTarget::Materials,
            debounced: false,
        },
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        if ctrl
            .cache
            .materials
            .as_ref()
            .is_some_and(|m| m.options == state.analytics_sim.materials)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let updated = ctrl
        .cache
        .materials
        .as_ref()
        .expect("updated materials morphology");
    assert_eq!(updated.options, state.analytics_sim.materials);
    assert_eq!(updated.step, 5);
}

#[test]
fn compute_materials_worker_panic_clears_pending_sets_error_and_emits_single_toast() {
    use crate::analytics_worker::execute_job;
    use crate::ui::toasts::ToastKind;

    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 7);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());

    let mut panic_count = 0usize;
    ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
        if panic_count < 2 {
            panic_count += 1;
            panic!("materials boom #{panic_count}");
        }
        execute_job(job)
    }));
    ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

    // First ComputeMaterials panics in worker_loop.
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    assert!(ctrl.cache.materials_pending.is_some());

    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }

    assert!(
        ctrl.cache.materials_pending.is_none(),
        "materials_pending must clear after a worker job panic"
    );
    let err = ctrl
        .cache
        .materials_error
        .as_deref()
        .expect("materials_error must be set after panic");
    assert!(err.contains("materials boom #1"));
    assert_eq!(state.chrome.toasts.len(), 1);
    assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
    assert!(state.chrome.toasts[0].text.contains("materials boom #1"));

    // Second panic must still clear materials_pending and update materials_error,
    // without flooding toasts.
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(ctrl
        .cache
        .materials_error
        .as_deref()
        .is_some_and(|e| e.contains("materials boom #2")));
    assert_eq!(
        state.chrome.toasts.len(),
        1,
        "repeated worker panics must not flood the status toast banner"
    );

    // Third ComputeMaterials succeeds on the same surviving worker thread.
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(ctrl.cache.materials_error.is_none());
    assert!(ctrl.cache.materials.is_some());
}

#[test]
fn paused_studio_repaints_to_deliver_an_already_completed_materials_job() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.sim.paused = true;
    state.timing.set_frame_count_for_test(10);

    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 3);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    assert!(ctrl.cache.materials_pending.is_some());

    // Complete the job after the frame's drain but before its repaint decision.
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.worker.as_ref().unwrap().is_busy() {
        assert!(Instant::now() < deadline, "worker did not finish");
        std::thread::sleep(Duration::from_millis(2));
    }
    let ctx = egui::Context::default();
    for _ in 0..2 {
        ctx.run_ui(egui::RawInput::default(), |_| {})
            .textures_delta
            .clear();
    }
    let out = ctx.run_ui(egui::RawInput::default(), |ui| {
        ctrl.poll_if_needed(ui.ctx(), &mut state, &backend, 16);
    });
    assert_eq!(
        out.viewport_output[&egui::ViewportId::ROOT].repaint_delay,
        Duration::ZERO
    );

    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(ctrl.cache.materials.is_some());
    assert!(!ctrl.worker.as_ref().unwrap().needs_poll());
}

#[test]
fn disconnected_worker_breaks_repaint_loop_and_recovers_on_restart_analytics() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.sim.paused = true;
    state.timing.set_frame_count_for_test(10);

    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 3);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    ctrl.worker = Some(AnalyticsWorker::disconnected_for_test());
    ctrl.worker_fault_notified = Some(WorkerFaultNotice::JobPanicked);
    ctrl.cache.materials_pending = Some(backend.sim_epoch().expect("sim_epoch"));

    assert!(
        !ctrl.worker.as_ref().unwrap().is_busy(),
        "disconnected worker must report is_busy() == false"
    );

    let ctx = egui::Context::default();
    // Warm up egui's initial frames so the baseline repaint delay is idle.
    for _ in 0..2 {
        let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
        out.textures_delta.clear();
    }
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        ctrl.poll_if_needed(ui.ctx(), &mut state, &backend, 16);
    });
    out.textures_delta.clear();
    let repaint_delay = out
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .expect("root viewport output")
        .repaint_delay;
    assert_eq!(
        repaint_delay,
        Duration::ZERO,
        "one frame must be scheduled to observe a disconnected worker"
    );

    // Polling detects disconnect, clears materials_pending, sets error and one-time toast.
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert!(ctrl.worker.is_none());
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(ctrl.cache.materials_error.is_some());
    assert_eq!(state.chrome.toasts.len(), 1);
    assert!(ctrl.worker_fault_notified == Some(WorkerFaultNotice::Unavailable));

    // Restarting analytics spawns a replacement worker and clears the one-time fault flag.
    let next_epoch = backend.sim_epoch().expect("sim_epoch");
    ctrl.restart_analytics(&state, Arc::new(snap), GpuStatsOut::default(), next_epoch);
    assert!(ctrl.worker.as_ref().is_some_and(|w| !w.is_disconnected()));
    assert!(ctrl.worker_fault_notified.is_none());

    // Verify the recovered worker actually executes jobs.
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    assert!(ctrl.cache.materials_pending.is_some());
    let deadline = Instant::now() + Duration::from_secs(5);
    while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(ctrl.cache.materials_error.is_none());
    assert!(ctrl.cache.materials.is_some());
}

#[test]
fn missing_worker_handles_submit_poll_and_compute_materials_safely() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.sim.paused = true;
    state.timing.set_frame_count_for_test(10);

    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 16, 4);
    let backend = MockSimBackend::new(snap.clone());
    let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
    ctrl.worker = None;
    ctrl.worker_fault_detail = Some("simulated OS thread limit".to_string());
    ctrl.worker_fault_notified = None;

    // Submit targeted work safely does nothing.
    ctrl.dispatch_targeted(
        &mut state,
        &backend,
        TargetedFlags {
            order: true,
            clusters: true,
            ..Default::default()
        },
    );

    // ComputeMaterials safely sets localized error and emits one-time fault toast.
    ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
    assert!(ctrl.cache.materials_pending.is_none());
    assert!(ctrl
        .cache
        .materials_error
        .as_deref()
        .is_some_and(|e| e.contains("simulated OS thread limit")));
    assert_eq!(state.chrome.toasts.len(), 1);

    // Polling safely handles None worker without panicking or duplicating toasts.
    ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
    assert_eq!(state.chrome.toasts.len(), 1);

    // poll_if_needed does not request repaint when worker is missing.
    let ctx = egui::Context::default();
    for _ in 0..2 {
        let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
        out.textures_delta.clear();
    }
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        ctrl.poll_if_needed(ui.ctx(), &mut state, &backend, 16);
    });
    out.textures_delta.clear();
    let repaint_delay = out
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .expect("root viewport output")
        .repaint_delay;
    assert_eq!(
        repaint_delay,
        Duration::MAX,
        "missing worker must not trigger a repaint spin loop"
    );
}

#[test]
fn stale_snapshot_gen_refreshes_when_analytics_becomes_visible() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 7, UiLang::En).expect("state");
    state.chrome.panels.inspector.open = false;
    state.chrome.right_tab = RightTab::Visuals;

    let snap0 = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 20, 0);
    let snap1 = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 20, 40);
    let backend = MockSimBackend::new(snap0.clone());
    let mut ctrl = AnalyticsController::new(&state, snap0, GpuStatsOut::default());
    ctrl.attach_epoch(backend.sim_epoch().expect("epoch"));
    ctrl.history.push(Arc::new(snap1));

    // Scrub while Analytics is hidden: distributions are cleared and snapshot_gen advances.
    crate::studio::replay::seek_to_frame(&mut state, &backend, &mut ctrl, 1);
    assert!(ctrl.cache.velocity_hist.is_none());
    assert!(ctrl.cache.materials.is_none());
    assert!(
        !ctrl.refresh_if_stale(&mut state, &backend),
        "hidden Analytics must not dispatch a refresh"
    );

    // Open Inspector on RightTab::Analytics: refresh_if_stale dispatches once.
    state.chrome.panels.inspector.open = true;
    state.chrome.right_tab = RightTab::Analytics;
    assert!(ctrl.refresh_if_stale(&mut state, &backend));
    assert!(
        !ctrl.refresh_if_stale(&mut state, &backend),
        "already-refreshed generation must not re-dispatch"
    );

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        if ctrl.cache.velocity_hist.is_some()
            && ctrl.cache.density.is_some()
            && ctrl.cache.materials.as_ref().is_some_and(|m| m.step == 40)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(ctrl.cache.velocity_hist.is_some());
    assert!(ctrl.cache.density.is_some());
    assert_eq!(ctrl.cache.materials.as_ref().map(|m| m.step), Some(40));
}
