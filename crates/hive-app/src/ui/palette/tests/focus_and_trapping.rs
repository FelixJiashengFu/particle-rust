use egui::{Id, Key, Modifiers, Pos2, Rect, Vec2};

use super::super::modal::MAX_ROWS;
use super::super::*;
use super::{key_event, run_ui_frame, test_state};
use crate::app_state::SingleKeyShortcutMode;
use crate::ui::i18n::UiLang;

#[test]
fn palette_traps_tab_and_shift_tab_and_restores_focus_on_close() {
    let ctx = egui::Context::default();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let state = test_state(UiLang::En);
    let mut palette = PaletteState::default();
    let mut trigger_id = None;

    // Frame 0: render a background button and focus it.
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let resp = ui.button("Trigger");
            resp.request_focus();
            trigger_id = Some(resp.id);
        });
    });
    let trigger_id = trigger_id.unwrap();
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));

    // Open palette and narrow results to a small deterministic set.
    palette.open(&ctx);
    palette.query = "camera:".to_string();
    let expected_rows = search(&entries(&state), &palette.query).len().min(MAX_ROWS);
    assert!(expected_rows >= 2, "expected multiple camera entries");

    let run_frame = |events: Vec<egui::Event>, palette: &mut PaletteState| {
        run_ui_frame(&ctx, screen, events, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = ui.button("Trigger");
            });
            let _ = show_palette(ui.ctx(), screen, palette, &state);
        })
    };

    // Frame 1: initial focus moves to search TextEdit and sets modal layer.
    let _ = run_frame(vec![], &mut palette);
    let search_id = ctx.memory(|m| m.focused()).expect("search input focused");
    assert_ne!(search_id, trigger_id);
    assert_eq!(
        ctx.memory(|m| m.top_modal_layer()),
        Some(egui::LayerId::new(
            egui::Order::Foreground,
            Id::unique("command_palette")
        ))
    );

    // Tab forward through all visible rows and wrap back to search_id.
    let mut visited = vec![search_id];
    for _ in 0..expected_rows {
        let _ = run_frame(vec![key_event(Key::Tab, Modifiers::NONE)], &mut palette);
        let focused = ctx.memory(|m| m.focused()).expect("row focused");
        assert_ne!(focused, trigger_id, "focus escaped modal to trigger");
        visited.push(focused);
    }
    assert_eq!(visited.len(), 1 + expected_rows);
    // One more Tab wraps back to search_id.
    let _ = run_frame(vec![key_event(Key::Tab, Modifiers::NONE)], &mut palette);
    assert_eq!(ctx.memory(|m| m.focused()), Some(search_id));

    // Shift+Tab wraps backward from search_id to the last visible row.
    let _ = run_frame(vec![key_event(Key::Tab, Modifiers::SHIFT)], &mut palette);
    assert_eq!(ctx.memory(|m| m.focused()), visited.last().copied());

    // Filtering out the currently focused row falls back to search_id.
    palette.query = "zzzz_no_match_zzzz".to_string();
    let _ = run_frame(vec![], &mut palette);
    assert_eq!(ctx.memory(|m| m.focused()), Some(search_id));

    // Escape closes the palette and restores focus to trigger_id.
    let _ = run_frame(vec![key_event(Key::Escape, Modifiers::NONE)], &mut palette);
    assert!(!palette.open);
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));
}

#[test]
fn help_focuses_close_button_traps_tab_restores_focus_and_exposes_accesskit_button() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let mut help_focus = ModalFocusState::default();
    let mut trigger_id = None;

    // Frame 0: focus a non-modal background trigger button.
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let resp = ui.button("Help trigger");
            resp.request_focus();
            trigger_id = Some(resp.id);
        });
    });
    let trigger_id = trigger_id.unwrap();
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));

    // Open help overlay.
    let mut help_open = true;
    let mut shortcut_mode = SingleKeyShortcutMode::Enabled;
    help_focus.on_open(&ctx);

    let run_frame = |events: Vec<egui::Event>,
                     open: &mut bool,
                     mode: &mut SingleKeyShortcutMode,
                     focus: &mut ModalFocusState,
                     lang| {
        run_ui_frame(&ctx, screen, events, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let _ = ui.button("Help trigger");
            });
            show_help(ui.ctx(), screen, open, mode, focus, lang);
        })
    };

    // Frame 1: egui::Area runs a first-frame sizing pass; initial focus is still requested.
    let _ = run_frame(
        vec![],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let close_id = ctx.memory(|m| m.focused()).expect("close button focused");
    assert_ne!(close_id, trigger_id);
    assert_eq!(
        ctx.memory(|m| m.top_modal_layer()),
        Some(egui::LayerId::new(
            egui::Order::Foreground,
            Id::unique("shortcut_sheet")
        ))
    );

    // Frame 2: Area is visible and emits AccessKit Button role + localized accessible name.
    let out = run_frame(
        vec![],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update emitted");
    let close_node = update
        .nodes
        .iter()
        .find(|(nid, _)| *nid == close_id.accesskit_id())
        .map(|(_, node)| node)
        .expect("close button node present in AccessKit tree");
    assert_eq!(close_node.role(), egui::accesskit::Role::Button);
    assert_eq!(close_node.label(), Some("Close keyboard shortcuts"));

    // Verify localized Chinese label as well.
    let out_zh = run_frame(
        vec![],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::Zh,
    );
    let update_zh = out_zh
        .platform_output
        .accesskit_update
        .expect("accesskit update emitted for zh");
    let close_node_zh = update_zh
        .nodes
        .iter()
        .find(|(nid, _)| *nid == close_id.accesskit_id())
        .map(|(_, node)| node)
        .expect("close button node present in zh AccessKit tree");
    assert_eq!(close_node_zh.role(), egui::accesskit::Role::Button);
    assert_eq!(close_node_zh.label(), Some("关闭快捷键一览"));

    // Tab cycles through close button, the 3 shortcut mode buttons, and the scroll region, then wraps back.
    let mut visited = vec![close_id];
    for _ in 0..(SingleKeyShortcutMode::ALL.len() + 1) {
        let _ = run_frame(
            vec![key_event(Key::Tab, Modifiers::NONE)],
            &mut help_open,
            &mut shortcut_mode,
            &mut help_focus,
            UiLang::En,
        );
        let focused = ctx.memory(|m| m.focused()).expect("modal control focused");
        assert_ne!(focused, trigger_id);
        assert!(!visited.contains(&focused));
        visited.push(focused);
    }
    assert_eq!(visited.len(), 2 + SingleKeyShortcutMode::ALL.len());
    let _ = run_frame(
        vec![key_event(Key::Tab, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    assert_eq!(ctx.memory(|m| m.focused()), Some(close_id));
    let _ = run_frame(
        vec![key_event(Key::Tab, Modifiers::SHIFT)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    assert_eq!(ctx.memory(|m| m.focused()), visited.last().copied());

    // Escape closes help and restores focus to trigger_id.
    let _ = run_frame(
        vec![key_event(Key::Escape, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    assert!(!help_open);
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));
}

#[test]
fn switching_between_overlays_preserves_original_return_focus() {
    let ctx = egui::Context::default();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let state = test_state(UiLang::En);
    let mut palette = PaletteState::default();
    let mut help_focus = ModalFocusState::default();
    let mut trigger_id = None;

    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let resp = ui.button("Original trigger");
            resp.request_focus();
            trigger_id = Some(resp.id);
        });
    });
    let trigger_id = trigger_id.unwrap();

    // Open palette from trigger.
    palette.open(&ctx);
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        let _ = show_palette(ui.ctx(), screen, &mut palette, &state);
    });
    let palette_search_id = ctx.memory(|m| m.focused()).unwrap();
    assert_ne!(palette_search_id, trigger_id);

    // Switch from palette -> help (mirrors StudioApp::apply_action).
    palette.close(&ctx);
    let mut help_open = true;
    let mut shortcut_mode = SingleKeyShortcutMode::Enabled;
    help_focus.on_open(&ctx);
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        show_help(
            ui.ctx(),
            screen,
            &mut help_open,
            &mut shortcut_mode,
            &mut help_focus,
            UiLang::En,
        );
    });
    let help_close_id = ctx.memory(|m| m.focused()).unwrap();
    assert_ne!(help_close_id, trigger_id);
    assert_ne!(help_close_id, palette_search_id);

    // Switch from help -> palette (mirrors StudioApp::apply_action).
    help_focus.on_close(&ctx);
    palette.open(&ctx);
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        let _ = show_palette(ui.ctx(), screen, &mut palette, &state);
    });
    assert_eq!(ctx.memory(|m| m.focused()), Some(palette_search_id));

    // Closing palette restores the original non-modal trigger.
    palette.close(&ctx);
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));
}

#[test]
fn closing_overlay_without_saved_focus_clears_modal_focus() {
    let ctx = egui::Context::default();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let mut help_open = true;
    let mut shortcut_mode = SingleKeyShortcutMode::Enabled;
    let mut help_focus = ModalFocusState::default();

    assert_eq!(ctx.memory(|m| m.focused()), None);
    help_focus.on_open(&ctx);

    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        show_help(
            ui.ctx(),
            screen,
            &mut help_open,
            &mut shortcut_mode,
            &mut help_focus,
            UiLang::En,
        );
    });
    assert!(ctx.memory(|m| m.focused()).is_some());

    let _ = run_ui_frame(
        &ctx,
        screen,
        vec![key_event(Key::Escape, Modifiers::NONE)],
        |ui| {
            show_help(
                ui.ctx(),
                screen,
                &mut help_open,
                &mut shortcut_mode,
                &mut help_focus,
                UiLang::En,
            );
        },
    );
    assert!(!help_open);
    assert_eq!(ctx.memory(|m| m.focused()), None);
}
