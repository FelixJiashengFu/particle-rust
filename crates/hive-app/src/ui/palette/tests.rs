use egui::{Id, Key, Modifiers, Pos2, Rect, Vec2};
use hive_core::builtin_presets;

use crate::actions::{CameraAction, StudioAction};
use crate::app_state::{InteractiveTool, SingleKeyShortcutMode, StudioState};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::panels::PanelId;

use super::modal::MAX_ROWS;
use super::*;

#[test]
fn fuzzy_prefers_word_starts_and_rejects_missing_letters() {
    assert!(fuzzy_score("oled", "18 · OLED Host–Guest Dispersion (3D)").is_some());
    assert!(fuzzy_score("xyz", "Export Extended XYZ").is_some());
    assert!(fuzzy_score("zzq", "Reset simulation").is_none());
    let word = fuzzy_score("ion", "Ion Traps").unwrap();
    let scattered = fuzzy_score("ion", "simulation options").unwrap();
    assert!(word > scattered);
    assert_eq!(fuzzy_score("   ", "anything"), Some(0));
}

#[test]
fn search_finds_presets_in_either_language_and_keeps_everything_for_empty_query() {
    let preset = hive_core::find_preset("20_oled_emitter_aggregation").unwrap();
    let state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let all = entries(&state);
    assert_eq!(search(&all, "").len(), all.len());
    for query in ["Français", "Deutsch", "French", "German"] {
        assert!(search(&all, query)
            .iter()
            .any(|entry| matches!(entry.action, StudioAction::ToggleLanguage)));
    }
    let emitter = search(&all, "emitter aggregation");
    assert!(
        matches!(emitter.first().map(|e| e.action), Some(StudioAction::SelectPreset(p)) if p.id == preset.id)
    );
    // Chinese title of the same preset, typed while the UI is in English.
    let zh = search(&all, "发光体聚集");
    assert!(zh
        .iter()
        .any(|e| matches!(e.action, StudioAction::SelectPreset(p) if p.id == preset.id)));
    assert!(search(&all, "vortex")
        .iter()
        .any(|e| matches!(e.action, StudioAction::SetTool(InteractiveTool::Vortex))));
    // Single-key shortcut mode commands are searchable in both languages.
    assert!(search(&all, "single-key").iter().any(|e| matches!(
        e.action,
        StudioAction::SetSingleKeyShortcutMode(SingleKeyShortcutMode::Disabled)
    )));
    assert!(search(&all, "单键")
        .iter()
        .any(|e| matches!(e.action, StudioAction::CycleSingleKeyShortcutMode)));
}

#[test]
fn palette_entries_and_help_rows_match_single_key_shortcut_mode() {
    let preset = &builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();

    let key_for = |entries: &[PaletteEntry], pred: fn(StudioAction) -> bool| -> String {
        entries
            .iter()
            .find(|e| pred(e.action))
            .expect("expected palette entry")
            .keys
            .clone()
    };

    state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Enabled;
    let en_entries = entries(&state);
    assert_eq!(
        key_for(&en_entries, |a| matches!(a, StudioAction::ResetSim)),
        "R"
    );
    assert_eq!(
        key_for(&en_entries, |a| matches!(a, StudioAction::ToggleHelp)),
        "F1"
    );
    assert_eq!(
        key_for(&en_entries, |a| matches!(a, StudioAction::OpenYaml)),
        if cfg!(target_os = "macos") {
            "⌘ O"
        } else {
            "Ctrl O"
        }
    );

    state.chrome.single_key_shortcuts = SingleKeyShortcutMode::RequireAlt;
    let alt_entries = entries(&state);
    assert_eq!(
        key_for(&alt_entries, |a| matches!(a, StudioAction::ResetSim)),
        "Alt+R"
    );
    assert_eq!(
        key_for(&alt_entries, |a| matches!(
            a,
            StudioAction::SetTool(InteractiveTool::Orbit)
        )),
        "Alt+1"
    );
    assert_eq!(
        key_for(&alt_entries, |a| matches!(a, StudioAction::ToggleHelp)),
        "F1"
    );

    state.chrome.single_key_shortcuts = SingleKeyShortcutMode::Disabled;
    let dis_entries = entries(&state);
    assert_eq!(
        key_for(&dis_entries, |a| matches!(a, StudioAction::ResetSim)),
        ""
    );
    assert_eq!(
        key_for(&dis_entries, |a| matches!(a, StudioAction::ToggleLeft)),
        ""
    );
    assert_eq!(
        key_for(&dis_entries, |a| matches!(a, StudioAction::ToggleHelp)),
        "F1"
    );

    let rows_en = help_rows(SingleKeyShortcutMode::Enabled, UiLang::En);
    assert!(rows_en.iter().any(|(k, _)| k == "Space"));
    assert!(rows_en.iter().any(|(k, _)| k == "F1  ?"));

    let rows_alt = help_rows(SingleKeyShortcutMode::RequireAlt, UiLang::En);
    assert!(rows_alt.iter().any(|(k, _)| k == "Alt+Space"));
    assert!(rows_alt.iter().any(|(k, _)| k == "Alt+1 – Alt+8"));
    assert!(rows_alt.iter().any(|(k, _)| k == "Alt+[   Alt+]"));
    assert!(rows_alt.iter().any(|(k, _)| k == "F1  Alt+?"));
    assert!(
        !rows_alt
            .iter()
            .any(|(_, msg)| matches!(msg, Msg::StepForwardOnePass | Msg::StepBackOneFrame2)),
        "RequireAlt help rows must not dual-claim Alt+, / Alt+. against AdjustSplit"
    );

    let rows_dis = help_rows(SingleKeyShortcutMode::Disabled, UiLang::En);
    assert!(!rows_dis.iter().any(|(k, _)| k.contains("Space")));
    assert!(!rows_dis.iter().any(|(k, _)| k.contains('?')));
    assert!(rows_dis.iter().any(|(k, _)| k == "F1"));
    assert!(rows_dis.iter().any(|(k, _)| k == "Ctrl/⌘ K"));
}

#[test]
fn palette_includes_step_camera_particle_and_panel_actions_bilingually() {
    let preset = &builtin_presets()[0];
    for lang in [UiLang::En, UiLang::Zh] {
        let state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap();
        let all = entries(&state);
        assert!(search(&all, "orbit left").iter().any(|e| matches!(
            e.action,
            StudioAction::Camera(CameraAction::OrbitStep(-1, 0))
        )));
        assert!(search(&all, "向左平移")
            .iter()
            .any(|e| matches!(e.action, StudioAction::Camera(CameraAction::PanStep(-1, 0)))));
        assert!(search(&all, "zoom in")
            .iter()
            .any(|e| matches!(e.action, StudioAction::Camera(CameraAction::ZoomStep(1)))));
        assert!(search(&all, "下一个粒子")
            .iter()
            .any(|e| matches!(e.action, StudioAction::CycleParticle(1))));
        assert!(search(&all, "widen").iter().any(|e| matches!(
            e.action,
            StudioAction::ResizePanel(PanelId::Workbench, 1, 0)
        )));
        assert!(search(&all, "分割比例")
            .iter()
            .any(|e| matches!(e.action, StudioAction::AdjustSplit(1))));
        assert!(search(&all, "roll clockwise")
            .iter()
            .any(|e| matches!(e.action, StudioAction::Camera(CameraAction::RollStep(1)))));
        assert!(search(&all, "重置滚转")
            .iter()
            .any(|e| matches!(e.action, StudioAction::Camera(CameraAction::ResetRoll))));
        assert!(search(&all, "reticle left")
            .iter()
            .any(|e| matches!(e.action, StudioAction::MoveBrushReticle(-1, 0))));
        assert!(search(&all, "保持")
            .iter()
            .any(|e| matches!(e.action, StudioAction::ToggleBrushLatch)));
    }
}

#[test]
fn palette_rows_and_help_close_emit_accesskit_metadata() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let state = test_state(UiLang::En);
    let mut pal = PaletteState::default();
    pal.open(&ctx);
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));

    // Frame 1 completes Area's initial sizing pass; frame 2 emits full AccessKit nodes.
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        let _ = show_palette(ui.ctx(), screen, &mut pal, &state);
    });
    let out = run_ui_frame(&ctx, screen, vec![], |ui| {
        let _ = show_palette(ui.ctx(), screen, &mut pal, &state);
    });
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    let rows: Vec<_> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ListBoxOption)
        .collect();
    assert!(
        !rows.is_empty(),
        "command palette should emit ListBoxOption rows"
    );
    assert!(rows
        .iter()
        .all(|(_, n)| n.label().is_some_and(|l| !l.is_empty())));
    assert!(rows
        .iter()
        .any(|(_, n)| n.toggled() == Some(egui::accesskit::Toggled::True)));

    let mut help_open = true;
    let mut help_mode = SingleKeyShortcutMode::Enabled;
    let mut help_focus = ModalFocusState::default();
    help_focus.on_open(&ctx);
    let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
        show_help(
            ui.ctx(),
            screen,
            &mut help_open,
            &mut help_mode,
            &mut help_focus,
            UiLang::Zh,
        );
    });
    let help_out = run_ui_frame(&ctx, screen, vec![], |ui| {
        show_help(
            ui.ctx(),
            screen,
            &mut help_open,
            &mut help_mode,
            &mut help_focus,
            UiLang::Zh,
        );
    });
    let help_update = help_out
        .platform_output
        .accesskit_update
        .expect("help accesskit update");
    assert!(help_update.nodes.iter().any(|(_, n)| {
        n.role() == egui::Role::Button && n.label() == Some("关闭快捷键一览")
    }));
}

fn test_state(lang: UiLang) -> StudioState {
    let preset = &builtin_presets()[0];
    StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap()
}

fn key_event(key: Key, modifiers: Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

fn raw_input_with(screen: Rect, events: Vec<egui::Event>) -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(screen),
        events,
        ..Default::default()
    }
}

fn run_ui_frame(
    ctx: &egui::Context,
    screen: Rect,
    events: Vec<egui::Event>,
    f: impl FnMut(&mut egui::Ui),
) -> egui::FullOutput {
    let mut out = ctx.run_ui(raw_input_with(screen, events), f);
    out.textures_delta.clear();
    out
}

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

fn has_two_color_focus_ring(
    out: &egui::FullOutput,
    core: egui::Color32,
    halo: egui::Color32,
) -> bool {
    let mut found_core = false;
    let mut found_halo = false;
    for clipped in &out.shapes {
        if let egui::Shape::Rect(rect_shape) = &clipped.shape {
            if rect_shape.stroke.color == core {
                found_core = true;
            }
            if rect_shape.stroke.color == halo {
                found_halo = true;
            }
        }
    }
    found_core && found_halo
}

#[test]
fn help_short_viewport_tabs_to_scroll_region_with_focus_ring_and_keyboard_scroll() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    // Short viewport forces the shortcut rows list to overflow vertically.
    let short_screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 320.0));
    let mut help_open = true;
    let mut shortcut_mode = SingleKeyShortcutMode::Enabled;
    let mut help_focus = ModalFocusState::default();
    help_focus.on_open(&ctx);

    let scroll_region_id = Id::unique("shortcut_sheet").with("rows_scroll_region");
    let metrics_id = scroll_region_id.with("metrics");

    let run_frame = |events: Vec<egui::Event>,
                     open: &mut bool,
                     mode: &mut SingleKeyShortcutMode,
                     focus: &mut ModalFocusState,
                     lang: UiLang| {
        run_ui_frame(&ctx, short_screen, events, |ui| {
            show_help(ui.ctx(), short_screen, open, mode, focus, lang);
        })
    };

    // Frame 1 & 2: initial sizing pass and layout metrics population.
    let _ = run_frame(
        vec![],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let _ = run_frame(
        vec![],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );

    // Tab past close button and the 3 mode buttons onto the scroll region.
    for _ in 0..(SingleKeyShortcutMode::ALL.len() + 1) {
        let _ = run_frame(
            vec![key_event(Key::Tab, Modifiers::NONE)],
            &mut help_open,
            &mut shortcut_mode,
            &mut help_focus,
            UiLang::En,
        );
    }
    assert_eq!(
        ctx.memory(|m| m.focused()),
        Some(scroll_region_id),
        "Tab should reach the Shortcut Help scroll region"
    );

    // Verify localized AccessKit Region labels and visible two-color focus ring.
    for (lang, expected_label) in [
        (UiLang::En, "Keyboard shortcuts and gestures list"),
        (UiLang::Zh, "快捷键与手势列表"),
        (UiLang::Uk, "Список клавіатурних скорочень і жестів"),
        (UiLang::Fr, "Liste des raccourcis clavier et des gestes"),
        (UiLang::De, "Liste der Tastenkürzel und Gesten"),
    ] {
        let out = run_frame(
            vec![],
            &mut help_open,
            &mut shortcut_mode,
            &mut help_focus,
            lang,
        );
        let update = out
            .platform_output
            .accesskit_update
            .as_ref()
            .expect("accesskit update");
        assert!(
            update.nodes.iter().any(|(nid, n)| {
                *nid == scroll_region_id.accesskit_id()
                    && n.role() == egui::accesskit::Role::Region
                    && n.label() == Some(expected_label)
            }),
            "missing scroll region AccessKit label `{expected_label}` for {lang:?}"
        );
        let (core, halo) = crate::ui::glass::focus_ring_colors();
        assert!(
            has_two_color_focus_ring(&out, core, halo),
            "focused Shortcut Help scroll region should paint two-color focus ring"
        );
    }

    let read_metrics = || -> (f32, f32, f32) {
        ctx.data(|d| d.get_temp::<(f32, f32, f32)>(metrics_id))
            .expect("scroll metrics recorded")
    };
    let (offset0, content_h, viewport_h) = read_metrics();
    assert!(
        content_h > viewport_h + 40.0,
        "short viewport should overflow shortcut rows ({content_h} <= {viewport_h})"
    );
    assert_eq!(offset0, 0.0);

    // ArrowDown scrolls down.
    let _ = run_frame(
        vec![key_event(Key::ArrowDown, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let offset_down = read_metrics().0;
    assert!(
        offset_down > offset0,
        "ArrowDown should scroll down ({offset_down} <= {offset0})"
    );

    // PageDown scrolls further down.
    let _ = run_frame(
        vec![key_event(Key::PageDown, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let offset_page_down = read_metrics().0;
    assert!(
        offset_page_down > offset_down,
        "PageDown should scroll further down ({offset_page_down} <= {offset_down})"
    );

    // ArrowUp scrolls back up.
    let _ = run_frame(
        vec![key_event(Key::ArrowUp, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let offset_up = read_metrics().0;
    assert!(
        offset_up < offset_page_down,
        "ArrowUp should scroll up ({offset_up} >= {offset_page_down})"
    );

    // End jumps to the bottom.
    let _ = run_frame(
        vec![key_event(Key::End, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let offset_end = read_metrics().0;
    assert!(
        offset_end > offset_up,
        "End should scroll to bottom ({offset_end} <= {offset_up})"
    );

    // PageUp scrolls up from the bottom.
    let _ = run_frame(
        vec![key_event(Key::PageUp, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let offset_page_up = read_metrics().0;
    assert!(
        offset_page_up < offset_end,
        "PageUp should scroll up from bottom ({offset_page_up} >= {offset_end})"
    );

    // Home returns to the top.
    let _ = run_frame(
        vec![key_event(Key::Home, Modifiers::NONE)],
        &mut help_open,
        &mut shortcut_mode,
        &mut help_focus,
        UiLang::En,
    );
    let offset_home = read_metrics().0;
    assert_eq!(offset_home, 0.0, "Home should scroll back to top");

    // Focus remained trapped on the scroll region throughout.
    assert_eq!(ctx.memory(|m| m.focused()), Some(scroll_region_id));
}

#[test]
fn palette_search_input_paints_focus_ring_in_dark_and_light_themes() {
    use crate::ui::themes::{set_pal, UiTone};

    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    for tone in [UiTone::Dark, UiTone::Light] {
        let mut state = test_state(UiLang::En);
        state.appearance.tone = tone;
        set_pal(state.appearance.palette());

        let ctx = egui::Context::default();
        let mut palette = PaletteState::default();
        palette.open(&ctx);

        let run_frame = |events: Vec<egui::Event>, palette: &mut PaletteState| {
            run_ui_frame(&ctx, screen, events, |ui| {
                let _ = show_palette(ui.ctx(), screen, palette, &state);
            })
        };

        // Frame 1 requests focus on the search input; frame 2 renders it focused with the ring.
        let _ = run_frame(vec![], &mut palette);
        let search_id = ctx.memory(|m| m.focused()).expect("search input focused");
        let out_initial = run_frame(vec![], &mut palette);
        let (core, halo) = crate::ui::glass::focus_ring_colors();
        assert!(
            has_two_color_focus_ring(&out_initial, core, halo),
            "Command Palette search input should paint focus ring initially in {tone:?} theme"
        );

        // Tab away to a result row, then Shift+Tab back to the search input.
        let _ = run_frame(vec![key_event(Key::Tab, Modifiers::NONE)], &mut palette);
        assert_ne!(ctx.memory(|m| m.focused()), Some(search_id));
        let _ = run_frame(vec![key_event(Key::Tab, Modifiers::SHIFT)], &mut palette);
        assert_eq!(ctx.memory(|m| m.focused()), Some(search_id));
        let out_returned = run_frame(vec![], &mut palette);
        assert!(
            has_two_color_focus_ring(&out_returned, core, halo),
            "Command Palette search input should paint focus ring after tabbing back in {tone:?} theme"
        );
    }
}

#[test]
fn palette_search_input_exposes_localized_accesskit_name_in_all_locales() {
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    for lang in UiLang::ALL {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let state = test_state(lang);
        let mut pal = PaletteState::default();
        pal.open(&ctx);

        let _ = run_ui_frame(&ctx, screen, vec![], |ui| {
            let _ = show_palette(ui.ctx(), screen, &mut pal, &state);
        });
        let out = run_ui_frame(&ctx, screen, vec![], |ui| {
            let _ = show_palette(ui.ctx(), screen, &mut pal, &state);
        });
        let update = out
            .platform_output
            .accesskit_update
            .expect("palette accesskit update");

        let inputs: Vec<Option<String>> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::TextInput)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
            .collect();
        let expected = lang.tr(Msg::SearchPresetsToolsColoringAndActions);
        assert!(
            inputs.contains(&Some(expected.to_string())),
            "{lang:?}: missing palette search AccessKit name `{expected}` in {inputs:?}"
        );
        assert!(
            inputs.iter().all(|n| n.is_some()),
            "{lang:?}: unlabeled TextInput in palette: {inputs:?}"
        );
    }
}

#[test]
fn palette_empty_state_emits_debounced_polite_live_status_without_per_frame_duplicates() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 800.0));
    let state = test_state(UiLang::En);
    let mut palette = PaletteState::default();
    palette.open(&ctx);

    let run_at = |time: f64, palette: &mut PaletteState| {
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                time: Some(time),
                ..Default::default()
            },
            |ui| {
                let _ = show_palette(ui.ctx(), screen, palette, &state);
            },
        );
        out.textures_delta.clear();
        out.platform_output
            .accesskit_update
            .expect("accesskit update")
    };

    // Warm up Area sizing pass and verify persistent empty Status node exists before typing.
    let _ = run_at(0.0, &mut palette);
    let up0 = run_at(0.02, &mut palette);
    let status0 = up0
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .map(|(_, n)| n)
        .expect("persistent Status node mounted");
    assert_eq!(status0.live(), Some(egui::accesskit::Live::Polite));
    assert!(status0.is_live_atomic());
    assert_eq!(status0.label(), Some(""));

    // Rapid query edits producing zero matches within 250ms debounce window do not announce yet.
    palette.query = "zzz_no_match_1".to_string();
    let up1 = run_at(0.05, &mut palette);
    let status1 = up1
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .map(|(_, n)| n)
        .expect("status node");
    assert_eq!(status1.label(), Some(""));

    palette.query = "zzz_no_match_12".to_string();
    let up2 = run_at(0.15, &mut palette);
    let status2 = up2
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .map(|(_, n)| n)
        .expect("status node");
    assert_eq!(status2.label(), Some(""));

    // After 250ms settles, Status node announces "No matches" politely without stealing focus.
    let focus_before = ctx.memory(|m| m.focused());
    let up3 = run_at(0.35, &mut palette);
    let status3 = up3
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
        .map(|(_, n)| n)
        .expect("status node");
    assert_eq!(status3.live(), Some(egui::accesskit::Live::Polite));
    assert!(status3.is_live_atomic());
    assert_eq!(status3.label(), Some("No matches"));
    assert_eq!(ctx.memory(|m| m.focused()), focus_before);
}
