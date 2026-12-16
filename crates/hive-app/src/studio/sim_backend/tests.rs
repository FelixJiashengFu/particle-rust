use super::*;
use crate::ui::i18n::UiLang;
use hive_core::builtin_presets;

#[test]
fn sim_mutex_reports_poison_once_without_toast_spam() {
    let handle = SimMutex::new(42u32);
    let cloned = handle.clone();
    let _ = std::thread::spawn(move || {
        let _ = cloned.with_sim("intentional_panic", |_| {
            panic!("simulated GPU thread panic");
        });
    })
    .join();

    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");

    let err1 = handle
        .with_sim("step", |v| *v)
        .expect_err("poisoned mutex must return SimLockError");
    assert_eq!(err1.context, "step");
    assert!(handle.is_poison_logged());
    handle.report_lock_error(&mut state, &err1);
    assert!(handle.is_poison_notified());
    assert_eq!(state.chrome.toasts.len(), 1);

    // Subsequent lock failures return Err without spamming duplicate toasts.
    let err2 = handle
        .with_sim("readback_snapshot", |v| *v)
        .expect_err("still poisoned");
    handle.report_lock_error(&mut state, &err2);
    assert_eq!(state.chrome.toasts.len(), 1);
}

#[test]
fn failed_preset_reload_preserves_studio_state_and_backend_overrides() {
    use crate::studio::analytics_controller::AnalyticsController;
    use crate::studio::camera_controller::CameraController;
    use crate::studio::input::reload_simulation_from_yaml;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::toasts::ToastKind;

    let preset_a = &builtin_presets()[0];
    let preset_b = &builtin_presets()[1];
    let mut state =
        StudioState::from_yaml(preset_a.yaml, Some(preset_a.id.into()), None, 7, UiLang::En)
            .expect("state");
    state.update_sim_overrides(|s| s.dt = Some(0.0015));

    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 12, 5);
    let sim = MockSimBackend::new(snap.clone()).with_failing_reloads(true);
    let analytics = AnalyticsController::new(&state, snap, Default::default());
    let camera = CameraController::new([20.0, 20.0, 1.0], false);

    let before_preset_id = state.sim.active_preset_id.clone();
    let before_overrides = state.sim.overrides().clone();
    let before_step = sim.step_count().unwrap();

    let mut session = crate::studio::session::StudioSession {
        sim,
        state,
        camera,
        analytics,
        panels: Default::default(),
        io: Default::default(),
        palette: Default::default(),
        help_focus: Default::default(),
    };
    let ok = reload_simulation_from_yaml(
        &mut session,
        preset_b.yaml,
        Some(preset_b.id.into()),
        None,
        true,
    );

    let state = &session.state;
    let sim = &session.sim;
    assert!(!ok, "failed GPU reload must return false");
    assert_eq!(state.sim.active_preset_id, before_preset_id);
    assert_eq!(state.sim.overrides(), &before_overrides);
    assert_eq!(sim.step_count().unwrap(), before_step);
    assert_eq!(
        sim.log_snapshot().1,
        0,
        "failed reload must not commit a reload"
    );
    assert_eq!(
        sim.log_snapshot().4,
        0,
        "failed reload must not mutate live backend overrides"
    );
    assert!(state
        .chrome
        .toasts
        .iter()
        .any(|t| t.kind == ToastKind::Error));
}
