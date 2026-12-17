use egui::{Id, Key, Modifiers, Pos2, Rect, Vec2};

use super::super::*;
use super::{key_event, run_ui_frame, test_state};
use crate::app_state::SingleKeyShortcutMode;
use crate::ui::i18n::{Msg, UiLang};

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
