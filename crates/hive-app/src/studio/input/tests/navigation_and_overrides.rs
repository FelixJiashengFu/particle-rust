use egui::{Key, Modifiers};
use hive_gpu::GpuStatsOut;

use super::super::*;
use super::{action_discriminant, key_raw_input, make_harness, run_nav_key};
use crate::actions::{CameraAction, StudioAction};
use crate::app_state::{InteractiveTool, SingleKeyShortcutMode, StudioState};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::mock::MockSimBackend;
use crate::ui::i18n::Msg;
use crate::ui::toasts::ToastKind;

#[test]
fn help_open_question_mark_respects_single_key_shortcut_mode() {
    let ctx = egui::Context::default();
    let mut session = make_harness();
    session.state.runtime.help_open = true;

    let run_help_input = |session: &mut StudioSession<MockSimBackend>,
                          raw: egui::RawInput,
                          modifiers: Modifiers|
     -> StudioAction {
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = modifiers);
        let action = process_global_inputs(&ctx, session);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        action
    };

    let bare_question = || {
        (
            egui::RawInput {
                events: vec![egui::Event::Text("?".to_string())],
                ..Default::default()
            },
            Modifiers::SHIFT,
        )
    };

    // Enabled: bare `?` closes help, `Alt+?` does not.
    session.state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Enabled;
    let (raw, mods) = bare_question();
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "ToggleHelp"
    );
    let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "None"
    );

    // RequireAlt: bare `?` does not close help; `Alt+?` and `F1` do.
    session.state.chrome.single_key_shortcuts = SingleKeyShortcutMode::RequireAlt;
    let (raw, mods) = bare_question();
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "None"
    );
    let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "ToggleHelp"
    );
    let (raw, mods) = key_raw_input(Key::F1, Modifiers::NONE);
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "ToggleHelp"
    );

    // Disabled: neither bare `?` nor `Alt+?` closes help; `F1` still does.
    session.state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Disabled;
    let (raw, mods) = bare_question();
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "None"
    );
    let (raw, mods) = key_raw_input(Key::Questionmark, Modifiers::ALT);
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "None"
    );
    let (raw, mods) = key_raw_input(Key::F1, Modifiers::NONE);
    assert_eq!(
        action_discriminant(run_help_input(&mut session, raw, mods)),
        "ToggleHelp"
    );
}

#[test]
fn sync_overrides_rolls_back_on_gpu_limit_error_and_recovers_on_next_valid_edit() {
    use crate::export_helpers::{export_config_from_ui, provenance_from_studio};
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;
    use hive_core::{builtin_presets, serialize_yaml_config, OverrideUpdateError};

    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
    let sim = MockSimBackend::new(snap);

    // 1. Commit and sync a valid override: engine accepts it and snapshot advances.
    assert!(state.update_sim_overrides(|s| s.dt = Some(0.005)));
    sync_overrides_to_gpu(&mut state, &sim);
    assert_eq!(state.sim.accepted_overrides().sim.dt, Some(0.005));
    assert!((state.sim.effective_config().simulation.dt - 0.005).abs() < 1e-6);

    // 2. Next override passes Studio validation but fails GPU prefix-sum limit.
    sim.set_override_error(Some(OverrideUpdateError::GpuLimitExceeded(
        "prefix-sum cell limit exceeded".into(),
    )));
    assert!(state.set_param_override("simulation.minGridSize", 0.5));
    sync_overrides_to_gpu(&mut state, &sim);

    // Studio must roll back overrides and effective_config to the last accepted snapshot.
    assert!(!state.has_param_override("simulation.minGridSize"));
    assert_eq!(state.sim.overrides(), state.sim.accepted_overrides());
    assert_eq!(state.sim.overrides().sim.dt, Some(0.005));
    assert!((state.sim.effective_config().simulation.dt - 0.005).abs() < 1e-6);
    assert_eq!(
        state.sim.effective_config().simulation.min_grid_size,
        state.sim.base_config().simulation.min_grid_size
    );

    // Localized error toast is displayed.
    assert_eq!(state.chrome.toasts.len(), 1);
    assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
    assert!(state.chrome.toasts[0]
        .text
        .starts_with(UiLang::En.tr(Msg::OverrideRejectedByEngine)));
    assert!(state.chrome.toasts[0]
        .text
        .contains("prefix-sum cell limit exceeded"));

    // Exported provenance and YAML match the active engine configuration.
    let export_cfg = export_config_from_ui(&state.analytics, &state.analytics_sim, false);
    let prov = provenance_from_studio(&state.sim, &export_cfg, "gpu", None);
    assert_eq!(&prov.overrides, state.sim.accepted_overrides());
    assert!((prov.dt - 0.005).abs() < 1e-6);
    let exported_yaml = serialize_yaml_config(state.sim.effective_config()).unwrap();
    let reparsed = hive_core::parse_yaml_config(&exported_yaml).unwrap();
    assert!((reparsed.simulation.dt - 0.005).abs() < 1e-6);
    assert!(
        (reparsed.simulation.min_grid_size - state.sim.base_config().simulation.min_grid_size)
            .abs()
            < 1e-6
    );

    // 3. Subsequent valid edit succeeds without lockout.
    sim.set_override_error(None);
    assert!(state.update_sim_overrides(|s| s.dt = Some(0.006)));
    sync_overrides_to_gpu(&mut state, &sim);
    assert_eq!(state.sim.accepted_overrides().sim.dt, Some(0.006));
    assert!((state.sim.effective_config().simulation.dt - 0.006).abs() < 1e-6);
}

#[test]
fn reset_and_reload_refresh_accepted_overrides_snapshot() {
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;
    use hive_core::{builtin_presets, OverrideUpdateError};

    let preset = &builtin_presets()[0];
    let mut state = StudioState::from_yaml(
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        42,
        UiLang::En,
    )
    .unwrap();
    let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
    let camera = CameraController::new(box_arr, is_3d);
    let analytics = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
    let sim = MockSimBackend::new(snap);

    assert!(state.update_sim_overrides(|s| s.dt = Some(0.007)));
    sync_overrides_to_gpu(&mut state, &sim);
    assert_eq!(state.sim.accepted_overrides().sim.dt, Some(0.007));

    // A rejected reset must preserve the last engine-accepted configuration.
    sim.set_override_error(Some(OverrideUpdateError::GpuLimitExceeded("limit".into())));
    state.reset_all_overrides();
    sync_overrides_to_gpu(&mut state, &sim);
    assert_eq!(state.sim.overrides().sim.dt, Some(0.007));
    assert_eq!(state.sim.accepted_overrides().sim.dt, Some(0.007));

    sim.set_override_error(None);
    state.reset_all_overrides();
    sync_overrides_to_gpu(&mut state, &sim);
    assert!(state.sim.accepted_overrides().is_empty());

    // A subsequent engine error rolls back to empty overrides, not the old 0.007.
    sim.set_override_error(Some(OverrideUpdateError::GpuLimitExceeded("limit".into())));
    assert!(state.update_sim_overrides(|s| s.dt = Some(0.009)));
    sync_overrides_to_gpu(&mut state, &sim);
    assert!(state.sim.overrides().is_empty());
    assert!(
        (state.sim.effective_config().simulation.dt - state.sim.base_config().simulation.dt).abs()
            < 1e-6
    );

    // Reloading from YAML resets accepted_overrides to empty as well.
    sim.set_override_error(None);
    assert!(state.update_sim_overrides(|s| s.dt = Some(0.008)));
    sync_overrides_to_gpu(&mut state, &sim);
    assert_eq!(state.sim.accepted_overrides().sim.dt, Some(0.008));

    let mut session = StudioSession {
        sim,
        state,
        camera,
        analytics,
        panels: Default::default(),
        io: Default::default(),
        palette: Default::default(),
        help_focus: Default::default(),
    };
    let reloaded = reload_simulation_from_yaml(
        &mut session,
        preset.yaml,
        Some(preset.id.to_string()),
        None,
        false,
    );
    assert!(reloaded);
    let state = &session.state;
    assert!(state.sim.overrides().is_empty());
    assert!(state.sim.accepted_overrides().is_empty());
}

#[test]
fn navigation_shortcuts_bind_roll_and_brush_reticle_across_modes() {
    // Shift+Alt+ArrowLeft/Right roll the camera regardless of active tool or focus.
    let shift_alt = Modifiers::SHIFT | Modifiers::ALT;
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowLeft, shift_alt),
            true,
            InteractiveTool::Orbit,
            false
        ),
        StudioAction::Camera(CameraAction::RollStep(-1))
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowRight, shift_alt),
            true,
            InteractiveTool::Attract,
            true
        ),
        StudioAction::Camera(CameraAction::RollStep(1))
    ));

    // With a brush tool active, unmodified arrows move the reticle; Shift+arrows still pan.
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowLeft, Modifiers::NONE),
            true,
            InteractiveTool::Attract,
            false
        ),
        StudioAction::MoveBrushReticle(-1, 0)
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowUp, Modifiers::NONE),
            true,
            InteractiveTool::Spawn,
            false
        ),
        StudioAction::MoveBrushReticle(0, 1)
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowRight, Modifiers::SHIFT),
            true,
            InteractiveTool::Attract,
            false
        ),
        StudioAction::Camera(CameraAction::PanStep(1, 0))
    ));

    // With Orbit active, unmodified arrows still orbit in 3D and pan in 2D.
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowRight, Modifiers::NONE),
            true,
            InteractiveTool::Orbit,
            false
        ),
        StudioAction::Camera(CameraAction::OrbitStep(1, 0))
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::ArrowRight, Modifiers::NONE),
            false,
            InteractiveTool::Orbit,
            false
        ),
        StudioAction::Camera(CameraAction::PanStep(1, 0))
    ));

    // Enter / Shift+Enter fire only when a brush tool is active and no widget has focus.
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::Enter, Modifiers::NONE),
            true,
            InteractiveTool::Attract,
            false
        ),
        StudioAction::ApplyBrushOnce
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::Enter, Modifiers::SHIFT),
            true,
            InteractiveTool::Attract,
            false
        ),
        StudioAction::ToggleBrushLatch
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::Enter, Modifiers::NONE),
            true,
            InteractiveTool::Attract,
            true
        ),
        StudioAction::None
    ));
    assert!(matches!(
        run_nav_key(
            key_raw_input(Key::Enter, Modifiers::NONE),
            true,
            InteractiveTool::Orbit,
            false
        ),
        StudioAction::None
    ));

    // Shift+Alt+Arrows and Enter remain active in all SingleKeyShortcutMode settings.
    let ctx = egui::Context::default();
    let mut session = make_harness();
    session.state.tool.active_tool = InteractiveTool::Attract;
    for mode in SingleKeyShortcutMode::ALL {
        session.state.chrome.single_key_shortcuts = mode;
        let (raw, mods) = key_raw_input(Key::ArrowRight, shift_alt);
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = mods);
        let act = process_global_inputs(&ctx, &mut session);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        assert!(
            matches!(act, StudioAction::Camera(CameraAction::RollStep(1))),
            "Shift+Alt+ArrowRight must roll in mode {mode:?}"
        );

        let (raw, mods) = key_raw_input(Key::Enter, Modifiers::NONE);
        ctx.begin_pass(raw);
        ctx.input_mut(|i| i.modifiers = mods);
        let act = process_global_inputs(&ctx, &mut session);
        let mut out = ctx.end_pass();
        out.textures_delta.clear();
        assert!(
            matches!(act, StudioAction::ApplyBrushOnce),
            "Enter must apply brush in mode {mode:?}"
        );
    }
}

#[test]
fn brush_reticle_actions_and_state_safety_clears_latch() {
    let ctx = egui::Context::default();
    let mut session = make_harness();
    assert_eq!(session.state.tool.brush_cursor_uv, [0.5, 0.5]);
    apply_action(
        &ctx,
        StudioAction::SetTool(InteractiveTool::Attract),
        &mut session,
    );
    apply_action(&ctx, StudioAction::MoveBrushReticle(2, 1), &mut session);
    assert!((session.state.tool.brush_cursor_uv[0] - 0.60).abs() < 1e-5);
    assert!((session.state.tool.brush_cursor_uv[1] - 0.45).abs() < 1e-5);

    apply_action(&ctx, StudioAction::CenterBrushReticle, &mut session);
    assert_eq!(session.state.tool.brush_cursor_uv, [0.5, 0.5]);

    // Pulse and latch on force brush.
    apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
    assert!(session.state.tool.brush_pulse_frames > 0);

    let toasts_before = session.state.chrome.toasts.len();
    apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
    assert!(session.state.tool.brush_latched);
    assert_eq!(session.state.chrome.toasts.len(), toasts_before + 1);

    // Switching to Orbit clears latch and pulse.
    apply_action(
        &ctx,
        StudioAction::SetTool(InteractiveTool::Orbit),
        &mut session,
    );
    assert!(!session.state.tool.brush_latched);
    assert_eq!(session.state.tool.brush_pulse_frames, 0);

    // Opening command palette clears latch and pulse.
    apply_action(
        &ctx,
        StudioAction::SetTool(InteractiveTool::Vortex),
        &mut session,
    );
    apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
    apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
    assert!(session.state.tool.brush_latched);
    apply_action(&ctx, StudioAction::OpenPalette, &mut session);
    assert!(session.palette.open);
    assert!(!session.state.tool.brush_latched);
    assert_eq!(session.state.tool.brush_pulse_frames, 0);
    // Close palette again.
    apply_action(&ctx, StudioAction::OpenPalette, &mut session);
    assert!(!session.palette.open);

    // Resetting simulation clears latch and pulse.
    apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
    apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
    assert!(session.state.tool.brush_latched);
    apply_action(&ctx, StudioAction::ResetSim, &mut session);
    assert!(!session.state.tool.brush_latched);
    assert_eq!(session.state.tool.brush_pulse_frames, 0);

    // Spawn tool pulses for 1 frame and cannot latch.
    apply_action(
        &ctx,
        StudioAction::SetTool(InteractiveTool::Spawn),
        &mut session,
    );
    apply_action(&ctx, StudioAction::ApplyBrushOnce, &mut session);
    assert_eq!(session.state.tool.brush_pulse_frames, 1);
    apply_action(&ctx, StudioAction::ToggleBrushLatch, &mut session);
    assert!(!session.state.tool.brush_latched);
}
