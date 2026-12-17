use egui::{Id, Pos2, Rect, Role, Sense, Vec2};

use super::*;

#[test]
fn prefs_sanitize_and_reduce_transparency() {
    let p = GlassPrefs {
        frost: f32::NAN,
        tint: 7.0,
        frost_taps: 99,
        ..Default::default()
    }
    .sanitized();
    assert_eq!(p.frost, GlassPrefs::default().frost);
    assert_eq!(p.tint, 0.95);
    assert_eq!(p.frost_taps, 32);

    let opaque = GlassPrefs {
        transparency: false,
        ..Default::default()
    };
    assert!(opaque.material(GlassKind::Panel).tint_cover >= 0.94);
    let default_panel = GlassPrefs::default().material(GlassKind::Panel).tint_cover;
    assert!((0.83..0.9).contains(&default_panel));
    assert!(GlassPrefs::default().material(GlassKind::Dock).tint_cover >= 0.83);
}

#[test]
fn layer_converts_points_to_pixels_and_skips_invisible_glass() {
    let ctx = egui::Context::default();
    begin_frame(&ctx, GlassPrefs::default());
    let r = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(100.0, 40.0));
    push(&ctx, r, 20.0, GlassKind::Dock, 1.0);
    push(&ctx, r, 20.0, GlassKind::Dock, 0.0);
    push_lit(&ctx, r, 20.0, GlassKind::Lens, 1.0, Some((r.center(), 0.5)));
    let mut items = take_layer(&ctx).items;
    items.rotate_right(1);
    let layer = GlassLayer { items };
    assert_eq!(layer.len(), 3);
    let shapes = layer.to_shapes(&GlassPrefs::default(), 2.0);
    assert_eq!(shapes.len(), 2, "the transparent one is dropped");
    assert_eq!(shapes[0].rect, [20.0, 40.0, 220.0, 120.0]);
    assert_eq!(shapes[0].radius, 40.0);
    assert!(shapes[0].press.is_none());
    let press = shapes[1].press.expect("press light");
    assert_eq!(press.offset_px, [0.0, 0.0]);
    assert!(take_layer(&ctx).is_empty(), "taking empties the layer");
}

#[test]
fn lens_tabs_emits_accesskit_metadata_and_focus_ring() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let tab_id = Id::unique("test_tabs");
    let mut selected = 1usize;

    let mut out = ctx.run_ui(Default::default(), |ui| {
        lens_tabs(ui, tab_id, &["Presets", "Params", "YAML"], &mut selected);
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    let tabs: Vec<_> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == Role::Tab)
        .collect();
    assert_eq!(tabs.len(), 3);
    for (idx, expected) in ["Presets", "Params", "YAML"].iter().enumerate() {
        let (_, node) = tabs
            .iter()
            .find(|(_, n)| n.label() == Some(*expected))
            .unwrap_or_else(|| panic!("missing tab `{expected}`"));
        let want_toggled = if idx == 1 {
            egui::accesskit::Toggled::True
        } else {
            egui::accesskit::Toggled::False
        };
        assert_eq!(node.toggled(), Some(want_toggled));
    }

    let unfocused_shapes = out.shapes.len();
    ctx.memory_mut(|m| m.request_focus(tab_id.with(("tab", 0usize))));
    let mut focused_out = ctx.run_ui(Default::default(), |ui| {
        lens_tabs(ui, tab_id, &["Presets", "Params", "YAML"], &mut selected);
    });
    focused_out.textures_delta.clear();
    assert!(
        focused_out.shapes.len() > unfocused_shapes,
        "focused tab should paint focus-ring strokes"
    );
}

#[test]
fn lens_rail_and_icon_button_emit_accesskit_metadata() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let rail_id = Id::unique("test_rail");
    let labels = ["Orbit (1)", "Inspect (2)", "Attract (3)"];

    let mut out = ctx.run_ui(Default::default(), |ui| {
        lens_rail(
            ui,
            rail_id,
            labels.len(),
            2,
            36.0,
            |_p, _i, _r, _c| {},
            |i| labels[i].to_string(),
        );
        let _ = icon_button(ui, 32.0, true, "Play (Space)", |_p, _r, _c| {});
        let _ = icon_button(ui, 32.0, false, "Reset (R)", |_p, _r, _c| {});
    });
    out.textures_delta.clear();

    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    for (idx, expected) in labels.iter().enumerate() {
        let (_, node) = update
            .nodes
            .iter()
            .find(|(_, n)| n.role() == Role::RadioButton && n.label() == Some(*expected))
            .unwrap_or_else(|| panic!("missing rail node `{expected}`"));
        let want = if idx == 2 {
            egui::accesskit::Toggled::True
        } else {
            egui::accesskit::Toggled::False
        };
        assert_eq!(node.toggled(), Some(want));
    }

    let (_, play) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Button && n.label() == Some("Play (Space)"))
        .expect("missing Play icon_button");
    assert_eq!(play.toggled(), Some(egui::accesskit::Toggled::True));

    let (_, reset) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Button && n.label() == Some("Reset (R)"))
        .expect("missing Reset icon_button");
    assert_eq!(reset.toggled(), Some(egui::accesskit::Toggled::False));
}

#[test]
fn focus_ring_colors_differ_between_dark_and_light_palettes() {
    use crate::ui::themes::{set_pal, Accent, Palette};

    set_pal(Palette::new(
        true,
        Accent::Blue.color(true),
        [0.05, 0.06, 0.09],
    ));
    let (dark_core, dark_halo) = focus_ring_colors();

    set_pal(Palette::new(
        false,
        Accent::Blue.color(false),
        [0.95, 0.96, 0.98],
    ));
    let (light_core, light_halo) = focus_ring_colors();

    assert_ne!(dark_core, dark_halo);
    assert_ne!(light_core, light_halo);
    assert_ne!(dark_core, light_core);
}

#[test]
fn a11y_live_region_emits_alert_and_status_with_change_caching() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let run_frame = |assertive: bool, summary: &str| {
        let mut changed = false;
        let mut out = ctx.run_ui(Default::default(), |ui| {
            let id = ui.make_persistent_id("test_live_region");
            let resp = ui.interact(
                Rect::from_min_size(Pos2::ZERO, Vec2::new(100.0, 20.0)),
                id,
                Sense::hover(),
            );
            changed = a11y_live_region(&resp, assertive, summary);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        (changed, update)
    };

    // 1. Polite status on first frame -> changed = true
    let (changed1, update1) = run_frame(false, "Running");
    assert!(changed1);
    let (id1, node1) = update1
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Status)
        .expect("status live region");
    assert_eq!(node1.live(), Some(egui::accesskit::Live::Polite));
    assert!(node1.is_live_atomic());
    assert_eq!(node1.label(), Some("Running"));

    // 2. Identical summary on next frame -> changed = false, label preserved
    let (changed2, update2) = run_frame(false, "Running");
    assert!(!changed2);
    let (id2, node2) = update2
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Status)
        .expect("status live region");
    assert_eq!(id2, id1);
    assert_eq!(node2.label(), Some("Running"));

    // 3. Assertive alert with new summary -> changed = true, Role::Alert + Live::Assertive
    let (changed3, update3) = run_frame(true, "GPU fault");
    assert!(changed3);
    let (id3, node3) = update3
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Alert)
        .expect("alert live region");
    assert_eq!(id3, id1);
    assert_eq!(node3.live(), Some(egui::accesskit::Live::Assertive));
    assert!(node3.is_live_atomic());
    assert_eq!(node3.label(), Some("GPU fault"));
}

#[test]
fn a11y_name_preserves_slider_role_and_numeric_value() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut val = 42.0f32;
    let mut text = String::from("lj");

    let mut out = ctx.run_ui(Default::default(), |ui| {
        let slider_resp = ui.add(egui::Slider::new(&mut val, 0.0..=100.0).show_value(false));
        a11y_name(&slider_resp, "Timeline frame");
        let edit_resp = ui.add(egui::TextEdit::singleline(&mut text));
        a11y_name(&edit_resp, "Search presets");
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let (_, slider) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Slider)
        .expect("slider node");
    assert_eq!(slider.label(), Some("Timeline frame"));
    assert_eq!(slider.numeric_value(), Some(42.0));

    let (_, edit) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::TextInput)
        .expect("text input node");
    assert_eq!(edit.label(), Some("Search presets"));
}

#[test]
fn a11y_live_status_debounced_mounts_persistently_and_debounces_updates() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let status_id = Id::unique("debounced_status_test");

    let run_at = |time: f64, msg: &str| {
        let mut changed = false;
        let mut out = ctx.run_ui(
            egui::RawInput {
                time: Some(time),
                ..Default::default()
            },
            |ui| {
                changed = a11y_live_status_debounced(ui, status_id, msg, LIVE_STATUS_DEBOUNCE_SECS);
            },
        );
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        let node = update
            .nodes
            .iter()
            .find(|(nid, _)| *nid == status_id.accesskit_id())
            .map(|(_, n)| n.clone())
            .expect("persistent Status node must be mounted");
        (changed, node)
    };

    // Frame 0: mounted empty before any status appears.
    let (c0, n0) = run_at(0.0, "");
    assert!(!c0);
    assert_eq!(n0.role(), Role::Status);
    assert_eq!(n0.live(), Some(egui::accesskit::Live::Polite));
    assert!(n0.is_live_atomic());
    assert_eq!(n0.label(), Some(""));

    // Rapid edits within 250ms do not emit yet.
    let (c1, n1) = run_at(0.05, "No matches");
    assert!(!c1);
    assert_eq!(n1.label(), Some(""));
    let (c2, n2) = run_at(0.15, "  No   matches ");
    assert!(!c2);
    assert_eq!(n2.label(), Some(""));

    // After 250ms settles, announces normalized text once.
    let (c3, n3) = run_at(0.31, "No matches");
    assert!(c3);
    assert_eq!(n3.label(), Some("No matches"));

    // Subsequent identical frames do not re-emit.
    let (c4, n4) = run_at(0.40, "No matches");
    assert!(!c4);
    assert_eq!(n4.label(), Some("No matches"));
}

#[test]
fn accessible_popover_opens_on_focus_or_hover_stays_open_over_popup_and_dismisses_on_escape() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
    let trigger_id = Id::unique("popover_trigger_test");

    let run = |events: Vec<egui::Event>, focus_trigger: bool| {
        let mut popup_rect = None;
        let mut escape_leftover = false;
        let mut trigger_rect = Rect::NOTHING;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                let (rect, _) = ui.allocate_exact_size(Vec2::new(100.0, 24.0), Sense::hover());
                let resp = ui.interact(rect, trigger_id, Sense::focusable_noninteractive());
                trigger_rect = resp.rect;
                if focus_trigger {
                    resp.request_focus();
                }
                popup_rect = accessible_popover(ui, &resp, |ui| {
                    ui.label("Scientific explanation");
                });
                escape_leftover = ui.input(|i| i.key_pressed(egui::Key::Escape));
            },
        );
        out.textures_delta.clear();
        (out, trigger_rect, popup_rect, escape_leftover)
    };

    // Unfocused, unhovered -> closed.
    let (unfocused_out, trigger_rect, rect0, _) = run(vec![], false);
    assert!(rect0.is_none());
    let unfocused_shapes = unfocused_out.shapes.len();

    // Focus trigger -> focus ring painted & popover opens.
    let _ = run(vec![], true);
    let (focused_out, _, rect1, _) = run(vec![], false);
    assert!(rect1.is_some(), "popover must open on keyboard focus");
    assert_eq!(ctx.memory(|m| m.focused()), Some(trigger_id));
    assert!(
        focused_out.shapes.len() > unfocused_shapes,
        "focused trigger must paint focus ring and popover"
    );

    // Press Escape -> popover dismisses, Escape is consumed, focus stays on trigger.
    let escape_ev = egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let (_, _, rect_esc, leftover) = run(vec![escape_ev], false);
    assert!(rect_esc.is_none(), "Escape must dismiss popover");
    assert!(
        !leftover,
        "popover must consume Escape before parent modals"
    );
    assert_eq!(
        ctx.memory(|m| m.focused()),
        Some(trigger_id),
        "Escape must not move keyboard focus away from trigger"
    );

    // Surrender focus so dismissed state resets, then open via pointer hover.
    ctx.memory_mut(|m| m.surrender_focus(trigger_id));
    let _ = run(vec![], false);

    let hover_trigger = vec![egui::Event::PointerMoved(trigger_rect.center())];
    let _ = run(hover_trigger.clone(), false);
    let (_, _, rect_hover, _) = run(hover_trigger, false);
    let popup_rect = rect_hover.expect("popover must open on hover");

    // Move pointer off trigger and onto the popup rect -> must stay open (SCR39 / F95).
    let hover_popup = vec![egui::Event::PointerMoved(popup_rect.center())];
    let (_, _, rect_on_popup, _) = run(hover_popup, false);
    assert!(
        rect_on_popup.is_some(),
        "popover must remain open while pointer is over popup rect"
    );

    // Move pointer far away -> closes.
    let away = vec![egui::Event::PointerMoved(Pos2::new(750.0, 550.0))];
    let (_, _, rect_away, _) = run(away, false);
    assert!(rect_away.is_none());
}

#[test]
fn focusable_label_no_ring_and_disabled_trigger_popovers() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
    let esc = egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let run = |events: Vec<egui::Event>, focus_lbl: bool, focus_btn: bool| {
        let (mut lbl_id, mut dis_rect, mut btn_pop, mut dis_pop) =
            (Id::NULL, Rect::NOTHING, None, None);
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                let l = focusable_label_popover(ui, "E_drift", "Energy drift", "Relative drift");
                lbl_id = l.id;
                if focus_lbl {
                    l.request_focus();
                }
                let b = ui.button("Custom");
                if focus_btn {
                    b.request_focus();
                }
                btn_pop = accessible_popover_text_no_ring(ui, &b, "Custom tip");
                ui.add_enabled_ui(false, |ui| {
                    let d = ui.button("Disabled");
                    dis_rect = d.rect;
                    dis_pop = accessible_popover_text(ui, &d, "Disabled tip");
                });
            },
        );
        out.textures_delta.clear();
        (out, lbl_id, dis_rect, btn_pop, dis_pop)
    };
    let (_, lbl_id, dis_rect, _, _) = run(vec![], false, false);
    let _ = run(vec![], true, false);
    let _ = run(vec![], false, false);
    let (out_lbl, _, _, _, _) = run(vec![], false, false);
    assert_eq!(ctx.memory(|m| m.focused()), Some(lbl_id));
    let upd = out_lbl.platform_output.accesskit_update.expect("accesskit");
    assert!(upd.nodes.iter().any(|(_, n)| {
        n.role() == Role::Label
            && (n.value() == Some("Energy drift") || n.label() == Some("Energy drift"))
    }));
    assert!(upd
        .nodes
        .iter()
        .any(|(_, n)| n.value() == Some("Relative drift")));
    let (out_esc, _, _, _, _) = run(vec![esc.clone()], false, false);
    assert_eq!(ctx.memory(|m| m.focused()), Some(lbl_id));
    assert!(!out_esc
        .platform_output
        .accesskit_update
        .unwrap()
        .nodes
        .iter()
        .any(|(_, n)| n.value() == Some("Relative drift")));
    let _ = run(vec![], false, true);
    let (_, _, _, btn_pop, _) = run(vec![], false, false);
    assert!(btn_pop.is_some(), "no-ring popover opens on focus");
    let _ = run(vec![esc], false, false);
    let hover_dis = vec![egui::Event::PointerMoved(dis_rect.center())];
    let _ = run(hover_dis.clone(), false, false);
    let (_, _, _, _, dis_pop) = run(hover_dis, false, false);
    assert!(
        dis_pop.is_some(),
        "disabled trigger popover must open on pointer hover"
    );
}
