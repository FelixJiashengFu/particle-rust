use egui::{Pos2, Rect, Vec2};

use super::super::*;
use super::{run_ui_frame, test_state};
use crate::actions::{CameraAction, StudioAction};
use crate::app_state::{InteractiveTool, SingleKeyShortcutMode, StudioState};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::panels::PanelId;
use hive_core::builtin_presets;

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
