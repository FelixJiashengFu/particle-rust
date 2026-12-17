use egui::{Key, Modifiers};

use super::super::*;
use super::{action_discriminant, key_raw_input, make_harness, run_command_key, run_single_key};
use crate::actions::{CameraAction, StudioAction};
use crate::app_state::SingleKeyShortcutMode;
use crate::ui::panels::PanelId;

#[test]
fn comma_steps_back_only_in_enabled_mode_and_leaves_alt_comma_to_the_split_adjust() {
    let comma = |mods| key_raw_input(Key::Comma, mods);
    assert_eq!(
        action_discriminant(run_single_key(
            comma(Modifiers::NONE),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "StepBack"
    );
    for extra in [Modifiers::CTRL, Modifiers::SHIFT] {
        assert_eq!(
            action_discriminant(run_single_key(
                comma(extra),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "None"
        );
    }
    // RequireAlt: Alt+, is the existing "adjust split" shortcut; it must not be shadowed.
    assert_eq!(
        action_discriminant(run_single_key(
            comma(Modifiers::ALT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            comma(Modifiers::NONE),
            SingleKeyShortcutMode::Disabled,
            false
        )),
        "None"
    );
}

#[test]
fn period_steps_once_only_in_enabled_mode_and_leaves_alt_period_to_the_split_adjust() {
    let period = |mods| key_raw_input(Key::Period, mods);
    assert_eq!(
        action_discriminant(run_single_key(
            period(Modifiers::NONE),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "StepOnce"
    );
    for extra in [Modifiers::CTRL, Modifiers::SHIFT] {
        assert_eq!(
            action_discriminant(run_single_key(
                period(extra),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            "None"
        );
    }
    // RequireAlt: Alt+. is the existing "adjust split" shortcut; it must not be shadowed.
    assert_eq!(
        action_discriminant(run_single_key(
            period(Modifiers::ALT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            period(Modifiers::NONE),
            SingleKeyShortcutMode::Disabled,
            false
        )),
        "None"
    );
}

#[test]
fn all_18_single_key_shortcuts_respect_mode_and_exact_modifiers() {
    let bindings: [(Key, &str); 16] = [
        (Key::Num1, "Tool1"),
        (Key::Num2, "Tool2"),
        (Key::Num3, "Tool3"),
        (Key::Num4, "Tool4"),
        (Key::Num5, "Tool5"),
        (Key::Num6, "Tool6"),
        (Key::Num7, "Tool7"),
        (Key::Num8, "Tool8"),
        (Key::Space, "TogglePlay"),
        (Key::R, "ResetSim"),
        (Key::F, "Fit"),
        (Key::A, "ToggleAutoRotate"),
        (Key::G, "ToggleFollow"),
        (Key::T, "ToggleTone"),
        (Key::OpenBracket, "ToggleLeft"),
        (Key::CloseBracket, "ToggleRight"),
    ];

    for (key, expected) in bindings {
        // Enabled: unmodified fires; Alt / Ctrl / Shift do not.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(key, Modifiers::NONE),
                SingleKeyShortcutMode::Enabled,
                false
            )),
            expected,
            "{key:?} should fire in Enabled mode"
        );
        for extra in [Modifiers::ALT, Modifiers::CTRL, Modifiers::SHIFT] {
            assert_eq!(
                action_discriminant(run_single_key(
                    key_raw_input(key, extra),
                    SingleKeyShortcutMode::Enabled,
                    false
                )),
                "None",
                "{key:?} with {extra:?} must not fire in Enabled mode"
            );
        }

        // RequireAlt: Alt fires; unmodified / Ctrl+Alt / Alt+Shift do not.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(key, Modifiers::ALT),
                SingleKeyShortcutMode::RequireAlt,
                false
            )),
            expected,
            "Alt+{key:?} should fire in RequireAlt mode"
        );
        for wrong in [
            Modifiers::NONE,
            Modifiers::CTRL,
            Modifiers::ALT | Modifiers::CTRL,
            Modifiers::ALT | Modifiers::SHIFT,
        ] {
            assert_eq!(
                action_discriminant(run_single_key(
                    key_raw_input(key, wrong),
                    SingleKeyShortcutMode::RequireAlt,
                    false
                )),
                "None",
                "{key:?} with {wrong:?} must not fire in RequireAlt mode"
            );
        }

        // Disabled: neither unmodified nor Alt fires.
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(key, Modifiers::NONE),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None",
            "{key:?} must not fire in Disabled mode"
        );
        assert_eq!(
            action_discriminant(run_single_key(
                key_raw_input(key, Modifiers::ALT),
                SingleKeyShortcutMode::Disabled,
                false
            )),
            "None",
            "Alt+{key:?} must not fire in Disabled mode"
        );
    }

    // Focused button suppresses Space in Enabled mode, but not Alt+Space in RequireAlt.
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Space, Modifiers::NONE),
            SingleKeyShortcutMode::Enabled,
            true
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Space, Modifiers::ALT),
            SingleKeyShortcutMode::RequireAlt,
            true
        )),
        "TogglePlay"
    );
}

#[test]
fn question_mark_shortcut_handles_shift_and_modifiers_across_modes() {
    let text_question = |modifiers: Modifiers| {
        (
            egui::RawInput {
                events: vec![egui::Event::Text("?".to_string())],
                ..Default::default()
            },
            modifiers,
        )
    };

    // Enabled: plain/shifted ? works; Ctrl+? and Alt+? do not.
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Questionmark, Modifiers::SHIFT),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "ToggleHelp"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Slash, Modifiers::SHIFT),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "ToggleHelp"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            text_question(Modifiers::SHIFT),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "ToggleHelp"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            text_question(Modifiers::CTRL),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Questionmark, Modifiers::ALT),
            SingleKeyShortcutMode::Enabled,
            false
        )),
        "None"
    );

    // RequireAlt: Alt+? and Alt+Shift+/ work without Event::Text("?"); plain ? and Alt+/ do not.
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Questionmark, Modifiers::ALT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "ToggleHelp"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Questionmark, Modifiers::ALT | Modifiers::SHIFT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "ToggleHelp"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Slash, Modifiers::ALT | Modifiers::SHIFT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "ToggleHelp"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Slash, Modifiers::ALT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            text_question(Modifiers::SHIFT),
            SingleKeyShortcutMode::RequireAlt,
            false
        )),
        "None"
    );

    // Disabled: none of the ? combinations fire.
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Questionmark, Modifiers::SHIFT),
            SingleKeyShortcutMode::Disabled,
            false
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Questionmark, Modifiers::ALT),
            SingleKeyShortcutMode::Disabled,
            false
        )),
        "None"
    );
    assert_eq!(
        action_discriminant(run_single_key(
            key_raw_input(Key::Slash, Modifiers::ALT | Modifiers::SHIFT),
            SingleKeyShortcutMode::Disabled,
            false
        )),
        "None"
    );
}

#[test]
fn command_shortcuts_remain_active_regardless_of_single_key_mode() {
    assert_eq!(
        action_discriminant(run_command_key(key_raw_input(Key::L, Modifiers::COMMAND))),
        "OpenLab"
    );
    assert_eq!(
        action_discriminant(run_command_key(key_raw_input(Key::K, Modifiers::COMMAND))),
        "OpenPalette"
    );
    assert_eq!(
        action_discriminant(run_command_key(key_raw_input(Key::O, Modifiers::COMMAND))),
        "OpenYaml"
    );
    assert_eq!(
        action_discriminant(run_command_key(key_raw_input(Key::S, Modifiers::COMMAND))),
        "SaveYaml"
    );
    assert_eq!(
        action_discriminant(run_command_key(key_raw_input(
            Key::S,
            Modifiers::COMMAND | Modifiers::SHIFT
        ))),
        "SaveStudioScreenshot"
    );
    assert_eq!(
        action_discriminant(run_command_key(key_raw_input(Key::F1, Modifiers::NONE))),
        "ToggleHelp"
    );
}

#[test]
fn focused_slider_consumes_arrows_without_moving_camera_while_alt_arrows_resize_panel() {
    let ctx = egui::Context::default();
    let mut session = make_harness();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 800.0));
    let mut slider_val = 5.0_f32;
    let mut slider_id = None;

    // Frame 0: render a slider and focus it.
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let resp = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0));
                resp.request_focus();
                slider_id = Some(resp.id);
            });
        },
    );
    out.textures_delta.clear();
    let slider_id = slider_id.unwrap();
    assert_eq!(ctx.memory(|m| m.focused()), Some(slider_id));

    // While the slider holds focus, unmodified and Shift arrows return None (no camera move)
    // in both 3D and 2D modes, while the slider itself still receives the arrow keys.
    let initial_val = slider_val;
    for is_3d in [true, false] {
        session.state.sim.set_three_dimensions_for_test(is_3d);
        for (key, mods) in [
            (Key::ArrowRight, Modifiers::NONE),
            (Key::ArrowLeft, Modifiers::NONE),
            (Key::ArrowUp, Modifiers::NONE),
            (Key::ArrowDown, Modifiers::NONE),
            (Key::ArrowRight, Modifiers::SHIFT),
        ] {
            let (mut raw, modifiers) = key_raw_input(key, mods);
            raw.screen_rect = Some(screen);
            let mut action = StudioAction::None;
            let mut out = ctx.run_ui(raw, |ui| {
                ui.ctx().input_mut(|i| i.modifiers = modifiers);
                action = process_global_inputs(ui.ctx(), &mut session);
                egui::CentralPanel::default().show(ui, |ui| {
                    let _ = ui.add(egui::Slider::new(&mut slider_val, 0.0..=10.0));
                });
            });
            out.textures_delta.clear();
            assert!(
                action.is_none(),
                "focused slider must suppress camera shortcut for {key:?} ({mods:?}) in 3d={is_3d}, got {}",
                action_discriminant(action)
            );
        }
    }
    assert_ne!(
        slider_val, initial_val,
        "focused slider should have adjusted its value from arrow keys"
    );

    // Alt+Arrow still resizes the active panel even when a widget holds focus.
    let (mut raw, modifiers) = key_raw_input(Key::ArrowRight, Modifiers::ALT);
    raw.screen_rect = Some(screen);
    ctx.begin_pass(raw);
    ctx.input_mut(|i| i.modifiers = modifiers);
    let resize_action = process_global_inputs(&ctx, &mut session);
    let mut out = ctx.end_pass();
    out.textures_delta.clear();
    assert!(
        matches!(
            resize_action,
            StudioAction::ResizePanel(PanelId::Inspector, 1, 0)
        ),
        "expected Alt+ArrowRight to resize active panel, got {}",
        action_discriminant(resize_action)
    );

    // Once focus leaves the slider, arrow keys resume camera orbit/pan.
    ctx.memory_mut(|m| m.surrender_focus(slider_id));
    session.state.sim.set_three_dimensions_for_test(true);
    let (mut raw, modifiers) = key_raw_input(Key::ArrowRight, Modifiers::NONE);
    raw.screen_rect = Some(screen);
    ctx.begin_pass(raw);
    ctx.input_mut(|i| i.modifiers = modifiers);
    let orbit_action = process_global_inputs(&ctx, &mut session);
    let mut out = ctx.end_pass();
    out.textures_delta.clear();
    assert!(
        matches!(
            orbit_action,
            StudioAction::Camera(CameraAction::OrbitStep(1, 0))
        ),
        "expected unfocused ArrowRight to orbit 3D camera, got {}",
        action_discriminant(orbit_action)
    );
}
