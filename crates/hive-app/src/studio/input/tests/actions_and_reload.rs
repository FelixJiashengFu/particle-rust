use std::sync::Arc;

use hive_core::{builtin_presets, ParticleSnapshot};
use hive_gpu::GpuStatsOut;

use super::super::*;
use super::make_harness;
use crate::actions::StudioAction;
use crate::app_state::{InteractiveTool, StudioState};
use crate::choices::ColorModeChoice;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::i18n::UiLang;
use crate::ui::toasts::ToastKind;

#[test]
fn cycle_particle_id_wraps_forward_and_backward() {
    let ids = [10, 20, 30];
    assert_eq!(cycle_particle_id(&[], None, 1), None);
    assert_eq!(cycle_particle_id(&ids, None, 1), Some(10));
    assert_eq!(cycle_particle_id(&ids, None, -1), Some(30));
    assert_eq!(cycle_particle_id(&ids, Some(10), 1), Some(20));
    assert_eq!(cycle_particle_id(&ids, Some(30), 1), Some(10));
    assert_eq!(cycle_particle_id(&ids, Some(10), -1), Some(30));
    // Stale id not in snapshot resets cleanly to first/last.
    assert_eq!(cycle_particle_id(&ids, Some(999), 1), Some(10));
    assert_eq!(cycle_particle_id(&ids, Some(999), -1), Some(30));
}

#[test]
fn cycle_particle_visits_only_visible_particles_and_returns_none_when_all_filtered() {
    let StudioSession {
        mut state,
        sim,
        mut analytics,
        ..
    } = make_harness();
    let snap = ParticleSnapshot {
        step: 0,
        sim_time: 0.0,
        box_size: [100.0, 100.0, 100.0],
        is_3d: true,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[10.0, 10.0, 10.0], [20.0, 10.0, 10.0], [80.0, 10.0, 10.0]],
        unwrapped_positions: vec![[10.0, 10.0, 10.0], [20.0, 10.0, 10.0], [80.0, 10.0, 10.0]],
        velocities: vec![[1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
        forces: vec![[0.0; 3]; 3],
        potential_energies: vec![0.0; 3],
        local_counts: vec![0.0; 3],
        types: vec![0, 0, 1],
        orig_ids: vec![100, 200, 300],
        species_names: vec!["A".into(), "B".into()].into(),
        species_radii: vec![1.0, 1.0].into(),
        species_masses: vec![1.0, 1.0].into(),
        cluster_ids: Some(vec![0, 1, u32::MAX]),
    };
    analytics.set_cached_snapshot(Arc::new(snap));

    // Hide species 1 (300) and filter speed to [3.0, 7.0] (hides 100) -> only 200 is visible.
    state.filters.species_visibility_mask &= !(1u64 << 1);
    state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Hide;
    state.filters.scalar_filter_metric = ColorModeChoice::Speed;
    state.filters.scalar_filter_min = 3.0;
    state.filters.scalar_filter_max = 7.0;

    cycle_particle(&mut state, &sim, &mut analytics, 1);
    assert_eq!(state.tool.selected_orig_id, Some(200));
    cycle_particle(&mut state, &sim, &mut analytics, 1);
    assert_eq!(state.tool.selected_orig_id, Some(200));

    // Filter out all particles -> returns None.
    state.filters.isolate_cluster_id = Some(99);
    cycle_particle(&mut state, &sim, &mut analytics, 1);
    assert_eq!(state.tool.selected_orig_id, None);
}

#[test]
fn apply_action_dispatches_play_step_tool_and_color_mode() {
    let ctx = egui::Context::default();
    let mut session = make_harness();

    assert!(!session.state.sim.paused);
    apply_action(&ctx, StudioAction::TogglePlay, &mut session);
    assert!(session.state.sim.paused);

    apply_action(&ctx, StudioAction::StepOnce, &mut session);
    apply_action(
        &ctx,
        StudioAction::SetTool(InteractiveTool::Vortex),
        &mut session,
    );
    apply_action(
        &ctx,
        StudioAction::SetColorMode(ColorModeChoice::Order),
        &mut session,
    );

    assert_eq!(session.state.tool.active_tool, InteractiveTool::Vortex);
    assert_eq!(session.state.visuals.color_mode, ColorModeChoice::Order);
    // Order colouring is computed on the background worker and uploaded once it lands.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while session.sim.log_snapshot().2 == 0 && std::time::Instant::now() < deadline {
        session
            .analytics
            .poll_async_readbacks_and_worker(&mut session.state, &session.sim);
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let (steps, _, order_uploads, _, _) = session.sim.log_snapshot();
    assert_eq!(steps, vec![1]);
    assert_eq!(order_uploads, 1);
}

#[test]
fn reload_yaml_and_reset_simulation_work_without_gpu() {
    let ctx = egui::Context::default();
    let mut session = make_harness();

    // Reload valid preset YAML carries interface state and reloads backend.
    session.state.chrome.panels.workbench.width = 333.0;
    session.state.filters.range_lock = true;
    session.state.filters.species_visibility_mask = 1;
    let next_preset = &builtin_presets()[1];
    reload_simulation_from_yaml(
        &mut session,
        next_preset.yaml,
        Some(next_preset.id.to_string()),
        None,
        true,
    );
    assert_eq!(
        session.state.sim.active_preset_id.as_deref(),
        Some(next_preset.id)
    );
    assert_eq!(session.state.chrome.panels.workbench.width, 333.0);
    assert!(!session.state.filters.range_lock);
    assert_eq!(session.state.filters.species_visibility_mask, u64::MAX);
    assert!(session.camera.pending_fit);

    // Reload invalid YAML leaves state intact and reports error toast.
    let toasts_before = session.state.chrome.toasts.len();
    reload_simulation_from_yaml(&mut session, "not: [valid: yaml", None, None, false);
    assert_eq!(session.state.chrome.toasts.len(), toasts_before + 1);
    assert_eq!(
        session.state.sim.active_preset_id.as_deref(),
        Some(next_preset.id)
    );

    // Reset clears selection and reloads backend.
    session.state.tool.selected_orig_id = Some(3);
    session.state.runtime.follow_selected = true;
    apply_action(&ctx, StudioAction::ResetSim, &mut session);
    assert!(session.state.tool.selected_orig_id.is_none());
    assert!(!session.state.runtime.follow_selected);
    let (_, reloads, _, _, _) = session.sim.log_snapshot();
    assert_eq!(reloads, 2);
}

#[test]
fn failed_preset_reload_preserves_the_displayed_simulation() {
    let mut session = make_harness();
    session.sim = session.sim.with_poisoned(true);
    let previous = session.state.sim.active_preset_id.clone();
    load_preset(&mut session, &builtin_presets()[1]);
    assert_eq!(session.state.sim.active_preset_id, previous);
    assert!(session.state.runtime.has_gpu_fault());
    assert!(session
        .state
        .chrome
        .toasts
        .iter()
        .all(|toast| toast.kind != ToastKind::Success));
}

#[test]
fn poisoned_backend_reports_error_toast_and_reset_recovers() {
    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 6, 0);
    let sim = MockSimBackend::new(snap.clone()).with_poisoned(true);
    let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());

    step_once(&mut state, &sim, &mut analytics);
    assert!(
        state
            .chrome
            .toasts
            .iter()
            .any(|t| t.kind == ToastKind::Error),
        "expected an error toast when backend reports lock poison"
    );
    assert!(state.runtime.has_gpu_fault());

    // Reset is the recovery path: it clears the poison and reinitialises the engine.
    reset_simulation(&mut state, &sim, &mut analytics);
    assert!(!state.runtime.has_gpu_fault());
    assert!(sim.step_count().is_ok());
}
