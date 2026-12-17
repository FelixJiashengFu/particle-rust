use egui::{Pos2, Rect, Vec2};

use super::super::*;
use super::screen;
use crate::ui::i18n::UiLang;

#[test]
fn chrome_grip_menu_opens_on_enter_space_click_and_right_click_without_breaking_drag_or_double_click(
) {
    use crate::ui::glass::{self, GlassKind, GlassPrefs};

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let prefs = PanelPrefs::default();
    let layout = DockLayout::compute(screen(), &prefs, [1.0, 1.0], None);
    let wb = layout.frame(PanelId::Workbench);
    let grip_rect = chrome_grip_rect(wb.rect);
    let grip_id = egui::Id::unique(("panel_chrome", PanelId::Workbench.index())).with("grip");

    let run_frame = |events: Vec<egui::Event>, time: f64| -> (ChromeEvents, egui::FullOutput) {
        let mut ev = ChromeEvents::default();
        let input = egui::RawInput {
            screen_rect: Some(screen()),
            time: Some(time),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            glass::begin_frame(ui.ctx(), GlassPrefs::default());
            ev = glass::card(
                ui.ctx(),
                egui::Id::unique(("test_grip_card", 0usize)),
                egui::Order::Middle,
                wb.rect,
                24.0,
                GlassKind::Panel,
                1.0,
                egui::Margin {
                    left: 14,
                    right: 14,
                    top: 26,
                    bottom: 12,
                },
                |ui| chrome_grip(ui, PanelId::Workbench, wb.rect, wb.side, false, UiLang::En),
            )
            .inner;
        });
        out.textures_delta.clear();
        (ev, out)
    };

    let has_hide_panel_button = |out: &egui::FullOutput| -> bool {
        out.platform_output
            .accesskit_update
            .as_ref()
            .is_some_and(|u| {
                u.nodes
                    .iter()
                    .any(|(_, n)| n.role() == egui::Role::Button && n.label() == Some("Hide panel"))
            })
    };

    let key = |k: egui::Key| {
        vec![egui::Event::Key {
            key: k,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]
    };

    // Warmup frame.
    let (_, out0) = run_frame(vec![], 0.1);
    assert!(!has_hide_panel_button(&out0));

    // Focus grip and press Enter -> menu opens.
    ctx.memory_mut(|m| m.request_focus(grip_id));
    let _ = run_frame(key(egui::Key::Enter), 0.2);
    let (_, out_enter) = run_frame(vec![], 0.3);
    assert!(
        has_hide_panel_button(&out_enter),
        "Enter on focused grip should open panel options menu"
    );

    // Escape closes the menu.
    let _ = run_frame(key(egui::Key::Escape), 0.4);
    let (_, out_esc) = run_frame(vec![], 0.5);
    assert!(
        !has_hide_panel_button(&out_esc),
        "Escape should close panel options menu"
    );

    // Focus grip and press Space -> menu opens.
    ctx.memory_mut(|m| m.request_focus(grip_id));
    let _ = run_frame(key(egui::Key::Space), 0.6);
    let (_, out_space) = run_frame(vec![], 0.7);
    assert!(
        has_hide_panel_button(&out_space),
        "Space on focused grip should open panel options menu"
    );
    let _ = run_frame(key(egui::Key::Escape), 0.8);
    let _ = run_frame(vec![], 0.9);

    // Right-click on grip opens the menu.
    let c = grip_rect.center();
    let _ = run_frame(vec![egui::Event::PointerMoved(c)], 1.0);
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Secondary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        1.05,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Secondary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        1.1,
    );
    let (_, out_right) = run_frame(vec![], 1.15);
    assert!(
        has_hide_panel_button(&out_right),
        "Right-click on grip should open panel options menu"
    );
    let _ = run_frame(key(egui::Key::Escape), 1.2);
    let _ = run_frame(vec![], 1.25);

    // Left-click on grip opens the menu.
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        2.0,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        2.05,
    );
    let (_, out_left) = run_frame(vec![], 2.1);
    assert!(
        has_hide_panel_button(&out_left),
        "Left-click on grip should open panel options menu"
    );
    let _ = run_frame(key(egui::Key::Escape), 2.2);
    let _ = run_frame(vec![], 2.25);

    // Dragging the grip triggers drag_started/dragging without opening the menu.
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        3.0,
    );
    let (ev_drag, out_drag) = run_frame(
        vec![egui::Event::PointerMoved(c + Vec2::new(40.0, 20.0))],
        3.05,
    );
    assert!(
        ev_drag.drag_started.is_some() || ev_drag.dragging.is_some(),
        "dragging grip should still emit drag events"
    );
    assert!(
        !has_hide_panel_button(&out_drag),
        "dragging grip must not open panel options menu"
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c + Vec2::new(40.0, 20.0),
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        3.1,
    );

    // Double-clicking the grip floats/docks without leaving the menu open.
    let _ = run_frame(vec![egui::Event::PointerMoved(c)], 4.0);
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        4.05,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        4.10,
    );
    let _ = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        4.15,
    );
    let (ev_dbl, _) = run_frame(
        vec![egui::Event::PointerButton {
            pos: c,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        4.20,
    );
    let (_, out_dbl) = run_frame(vec![], 4.25);
    assert!(
        ev_dbl.double_clicked,
        "double-clicking grip should still emit double_clicked"
    );
    assert!(
        !has_hide_panel_button(&out_dbl),
        "double-clicking grip must not leave panel options menu open"
    );
}

#[test]
fn chrome_context_menu_resize_and_split_buttons_emit_localized_accesskit_labels() {
    use crate::ui::glass::{self, GlassKind, GlassPrefs};
    use crate::ui::i18n::Msg;
    use crate::ui::theme;

    let cases = [
        (PanelId::Workbench, DockSide::Left, true),
        (PanelId::Inspector, DockSide::Top, false),
        (PanelId::Workbench, DockSide::Float, false),
    ];

    for lang in UiLang::ALL {
        let forbidden = ["−", "+", lang.tr(Msg::Reset)];
        for (panel_id, side, shares_edge) in cases {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());
            let rect = Rect::from_min_size(Pos2::new(40.0, 80.0), Vec2::new(340.0, 500.0));
            let grip_center = chrome_grip_rect(rect).center();

            let run = |events: Vec<egui::Event>| {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen()),
                        events,
                        ..Default::default()
                    },
                    |ui| {
                        glass::begin_frame(ui.ctx(), GlassPrefs::default());
                        let _ = glass::card(
                            ui.ctx(),
                            egui::Id::unique(("test_chrome_ctx_card", panel_id.index())),
                            egui::Order::Middle,
                            rect,
                            24.0,
                            GlassKind::Panel,
                            1.0,
                            egui::Margin {
                                left: 14,
                                right: 14,
                                top: 26,
                                bottom: 12,
                            },
                            |ui| chrome(ui, panel_id, rect, side, shares_edge, lang),
                        );
                    },
                );
                let update = out.platform_output.accesskit_update.take();
                out.textures_delta.clear();
                update
            };

            // Warmup + hover + right-click on grip to open context menu + two settle frames.
            let _ = run(vec![]);
            let _ = run(vec![]);
            let _ = run(vec![egui::Event::PointerMoved(grip_center)]);
            for pressed in [true, false] {
                let _ = run(vec![
                    egui::Event::PointerMoved(grip_center),
                    egui::Event::PointerButton {
                        pos: grip_center,
                        button: egui::PointerButton::Secondary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    },
                ]);
            }
            let _ = run(vec![]);
            let update = run(vec![]).expect("context menu accesskit update");

            for (_, n) in &update.nodes {
                if n.role() == egui::Role::Button {
                    if let Some(label) = n.label() {
                        assert!(
                            !forbidden.contains(&label),
                            "{lang:?}/{panel_id:?}/{side:?}: bare button label {label:?}"
                        );
                    }
                }
            }

            let mut expected: Vec<String> = match side {
                DockSide::Left | DockSide::Right => vec![
                    panel_action_label(panel_id, lang, Msg::NarrowerAltPlusLeft),
                    panel_action_label(panel_id, lang, Msg::WiderAltPlusRight),
                ],
                DockSide::Top | DockSide::Bottom => vec![
                    panel_action_label(panel_id, lang, Msg::ShorterAltPlusDown),
                    panel_action_label(panel_id, lang, Msg::TallerAltPlusUp),
                ],
                DockSide::Float => vec![
                    panel_action_label(panel_id, lang, Msg::NarrowerAltPlusLeft),
                    panel_action_label(panel_id, lang, Msg::WiderAltPlusRight),
                    panel_action_label(panel_id, lang, Msg::ShorterAltPlusDown),
                    panel_action_label(panel_id, lang, Msg::TallerAltPlusUp),
                ],
            };
            let reset_label = panel_reset_label(panel_id, lang, side);
            assert!(
                reset_label.contains(lang.tr(Msg::Reset)),
                "{lang:?}: Label in Name violated for {reset_label:?}"
            );
            expected.push(reset_label);
            if shares_edge {
                expected.push(lang.tr(Msg::DecreaseWorkbenchShareAltPlus).to_owned());
                expected.push(lang.tr(Msg::IncreaseWorkbenchShareAltPlus).to_owned());
                let split_reset = lang.tr(Msg::ResetSplitRatioTo50).to_owned();
                assert!(split_reset.contains(lang.tr(Msg::Reset)));
                expected.push(split_reset);
            }

            for label in &expected {
                let matches: Vec<_> = update
                    .nodes
                    .iter()
                    .filter(|(_, n)| {
                        n.role() == egui::Role::Button && n.label() == Some(label.as_str())
                    })
                    .collect();
                assert_eq!(
                    matches.len(),
                    1,
                    "{lang:?}/{panel_id:?}/{side:?}: expected 1 button labeled {label:?}, found {}",
                    matches.len()
                );
                let b = matches[0].1.bounds().expect("menu button bounds");
                assert!(
                    b.x1 - b.x0 >= 24.0 && b.y1 - b.y0 >= 24.0,
                    "{lang:?}: menu button {label:?} too small: {b:?}"
                );
            }
        }
    }
}
