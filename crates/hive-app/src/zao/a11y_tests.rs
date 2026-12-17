use super::*;
use crate::app_state::RuntimeStatusState;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::palette::ModalFocusState;
use crate::ui::theme::{cpk_element_color, cpk_label_ink};
use crate::ui::themes::{pal, set_pal, Palette};
use egui::{accesskit, Color32, Event, Key, Modifiers, Pos2, RawInput, Rect, Role};
use std::sync::{mpsc, Arc};

struct Harness {
    ctx: egui::Context,
    panel: view::Panel,
    lang: UiLang,
    focus: ModalFocusState,
}

impl Harness {
    fn new() -> Self {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        Self {
            ctx,
            panel: view::Panel::new(None, None),
            lang: UiLang::En,
            focus: ModalFocusState::default(),
        }
    }

    fn run(&mut self, events: Vec<Event>) -> (bool, egui::FullOutput) {
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(960., 620.))),
            events,
            ..Default::default()
        };
        let mut back = false;
        let mut out = self.ctx.run_ui(raw, |ui| {
            back = self
                .panel
                .show_with_focus(ui, &mut self.lang, &mut self.focus);
        });
        out.textures_delta.clear();
        (back, out)
    }

    fn key(&mut self, key: Key, modifiers: Modifiers) -> (bool, egui::FullOutput) {
        self.run(vec![Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        }])
    }

    fn click(&mut self, pos: Pos2) -> (bool, egui::FullOutput) {
        self.run(vec![
            Event::PointerMoved(pos),
            Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            },
            Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            },
        ])
    }
}

fn bounds_center(bounds: accesskit::Rect) -> Pos2 {
    Pos2::new(
        ((bounds.x0 + bounds.x1) * 0.5) as f32,
        ((bounds.y0 + bounds.y1) * 0.5) as f32,
    )
}

fn srgb_to_linear(channel: u8) -> f64 {
    let s = f64::from(channel) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance(c: Color32) -> f64 {
    0.2126 * srgb_to_linear(c.r()) + 0.7152 * srgb_to_linear(c.g()) + 0.0722 * srgb_to_linear(c.b())
}

fn contrast_ratio(a: Color32, b: Color32) -> f64 {
    let la = relative_luminance(a);
    let lb = relative_luminance(b);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

#[test]
fn accesskit_tree_exposes_programmatic_names_and_roles_for_zao_controls() {
    let mut h = Harness::new();
    let (back, out) = h.run(vec![]);
    assert!(!back);
    let update = out
        .platform_output
        .accesskit_update
        .expect("expected AccessKit update");

    let has_named_input = |name: &str| {
        update
            .nodes
            .iter()
            .any(|(_, n)| n.label() == Some(name) && !n.labelled_by().is_empty())
    };
    assert!(
        has_named_input("SMILES"),
        "SMILES TextEdit must expose programmatic name and labelled_by"
    );
    assert!(
        has_named_input(h.lang.tr(Msg::ZaoCount)),
        "Conformer count DragValue must expose programmatic name and labelled_by"
    );
    assert!(
        has_named_input(h.lang.tr(Msg::ZaoPort)),
        "Port DragValue must expose programmatic name and labelled_by"
    );
    assert!(
        update
            .nodes
            .iter()
            .any(|(_, n)| n.role() == Role::Button && n.label() == Some(UiLang::SWITCH_HINT)),
        "Language toggle button must expose full UiLang::SWITCH_HINT name"
    );
    assert!(
        update.nodes.iter().any(|(_, n)| {
            n.role() == Role::Canvas
                && n.label()
                    .is_some_and(|l| l.contains(h.lang.tr(Msg::ZaoOpen)))
        }),
        "3D conformer viewport must expose Role::Canvas with an accessible name"
    );
}

#[test]
fn status_banners_emit_assertive_alerts_and_polite_statuses_without_moving_focus() {
    let mut h = Harness::new();
    h.focus.on_open(&h.ctx);

    let (_, out_idle) = h.run(vec![]);
    let initial_focus = h.ctx.memory(|m| m.focused());
    assert!(
        initial_focus.is_some(),
        "initial focus should move into ZAO"
    );
    let idle_update = out_idle.platform_output.accesskit_update.expect("idle");
    let idle_alerts: Vec<_> = idle_update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == Role::Alert && n.live() == Some(accesskit::Live::Assertive))
        .map(|(id, _)| *id)
        .collect();
    let idle_statuses: Vec<_> = idle_update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == Role::Status && n.live() == Some(accesskit::Live::Polite))
        .map(|(id, _)| *id)
        .collect();
    assert!(idle_alerts.len() >= 2);
    assert!(idle_statuses.len() >= 4);

    h.panel.input.smiles = "CCO".into();
    h.panel.error = Some("connection refused".into());
    h.panel.message = h.lang.tr(Msg::ZaoCopied).into();
    Arc::make_mut(&mut h.panel.studies[h.panel.active_study].study)
        .ensemble
        .unspecified_stereo = 2;

    let (_, out_active) = h.run(vec![]);
    assert_eq!(
        h.ctx.memory(|m| m.focused()),
        initial_focus,
        "updating live regions must not move keyboard focus"
    );
    let active_update = out_active.platform_output.accesskit_update.expect("active");
    let find_live = |role: Role, live: accesskit::Live, needle: &str| {
        active_update.nodes.iter().find(|(_, n)| {
            n.role() == role
                && n.live() == Some(live)
                && n.label().is_some_and(|l| l.contains(needle))
        })
    };

    let (err_id, _) = find_live(
        Role::Alert,
        accesskit::Live::Assertive,
        "connection refused",
    )
    .expect("error banner must emit Role::Alert with Live::Assertive");
    assert!(idle_alerts.contains(err_id));

    let (stereo_id, _) = find_live(
        Role::Alert,
        accesskit::Live::Assertive,
        h.lang.tr(Msg::ZaoStereo),
    )
    .expect("stereo warning must emit Role::Alert with Live::Assertive");
    assert!(idle_alerts.contains(stereo_id));

    let (stale_id, _) = find_live(
        Role::Status,
        accesskit::Live::Polite,
        h.lang.tr(Msg::ZaoStale),
    )
    .expect("stale banner must emit Role::Status with Live::Polite");
    assert!(idle_statuses.contains(stale_id));

    let (copy_id, _) = find_live(
        Role::Status,
        accesskit::Live::Polite,
        h.lang.tr(Msg::ZaoCopied),
    )
    .expect("copy/export banner must emit Role::Status with Live::Polite");
    assert!(idle_statuses.contains(copy_id));

    let (_tx, rx) = mpsc::channel();
    h.panel.job = Some(rx);
    let (_, out_busy) = h.run(vec![]);
    assert_eq!(h.ctx.memory(|m| m.focused()), initial_focus);
    let busy_update = out_busy.platform_output.accesskit_update.expect("busy");
    let (busy_id, _) = busy_update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == Role::Status
                && n.live() == Some(accesskit::Live::Polite)
                && n.label() == Some(h.lang.tr(Msg::ZaoWorking))
        })
        .expect("busy banner must emit Role::Status with Live::Polite");
    assert!(idle_statuses.contains(busy_id));
}

#[test]
fn keyboard_scene_controls_focus_ring_rotation_reset_and_atom_cycling() {
    let mut h = Harness::new();

    let (_, out_unfocused) = h.run(vec![]);
    let unfocused_shapes = out_unfocused.shapes.len();
    let update = out_unfocused
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    let canvas_bounds = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == Role::Canvas)
        .and_then(|(_, n)| n.bounds())
        .expect("canvas bounds");

    h.click(bounds_center(canvas_bounds));
    let (_, out_focused) = h.run(vec![]);
    assert!(
        out_focused.shapes.len() > unfocused_shapes,
        "focusing the 3D canvas must paint the focus ring"
    );

    let rot_default = h.panel.scene.rotation;
    h.key(Key::ArrowRight, Modifiers::NONE);
    let rot_after_normal = h.panel.scene.rotation;
    let normal_angle = rot_default.angle_between(rot_after_normal);
    assert!(normal_angle > 0.1, "ArrowRight must rotate the molecule");

    h.key(Key::ArrowRight, Modifiers::SHIFT);
    let fine_angle = rot_after_normal.angle_between(h.panel.scene.rotation);
    assert!(
        fine_angle > 0.01 && fine_angle < normal_angle * 0.5,
        "Shift+ArrowRight must apply a finer rotation step"
    );

    h.key(Key::R, Modifiers::NONE);
    assert!(h.panel.scene.rotation.angle_between(rot_default) < 1e-4);

    h.key(Key::ArrowUp, Modifiers::NONE);
    assert!(h.panel.scene.rotation.angle_between(rot_default) > 0.1);
    h.key(Key::Home, Modifiers::NONE);
    assert!(h.panel.scene.rotation.angle_between(rot_default) < 1e-4);

    let (_, out_atom0) = h.key(Key::CloseBracket, Modifiers::NONE);
    assert_eq!(h.panel.scene.inspected, Some(0));
    let atom0_update = out_atom0.platform_output.accesskit_update.expect("atom0");
    assert!(
        atom0_update.nodes.iter().any(|(_, n)| {
            n.role() == Role::Status
                && n.live() == Some(accesskit::Live::Polite)
                && n.label().is_some_and(|l| l.contains('Å'))
        }),
        "cycling atoms must announce coordinate readout via polite live status"
    );

    h.key(Key::CloseBracket, Modifiers::NONE);
    assert_eq!(h.panel.scene.inspected, Some(1));

    h.key(Key::OpenBracket, Modifiers::NONE);
    assert_eq!(h.panel.scene.inspected, Some(0));
}

#[test]
fn all_nine_cpk_element_groups_pass_wcag_aa_contrast_across_all_shading_rings() {
    let prev = pal();
    let palettes = [
        (
            "dark",
            Palette::new(true, Color32::from_rgb(80, 160, 255), [0.05, 0.07, 0.10]),
        ),
        (
            "light",
            Palette::new(false, Color32::from_rgb(20, 90, 200), [0.95, 0.96, 0.98]),
        ),
    ];
    let elements = ["H", "C", "O", "N", "F", "Cl", "S", "P", "Br", "Fe"];

    for (theme_name, palette) in palettes {
        set_pal(palette);
        for sym in elements {
            let base = cpk_element_color(sym);
            let ink = cpk_label_ink(sym);
            let base_ratio = contrast_ratio(base, ink);
            assert!(
                base_ratio >= 4.5,
                "{theme_name} theme {sym} base RGB {base:?} vs {ink:?} contrast {base_ratio:.2} < 4.5"
            );
            for k in 0..12 {
                let s = k as f32 / 12.0;
                let ring = base.gamma_multiply(0.68 + 0.42 * s);
                let ring_ratio = contrast_ratio(ring, ink);
                assert!(
                    ring_ratio >= 4.5,
                    "{theme_name} theme {sym} ring k={k} RGB {ring:?} vs {ink:?} contrast {ring_ratio:.2} < 4.5"
                );
            }
        }
    }
    set_pal(prev);
}

#[test]
fn zao_workspace_saves_and_restores_studio_focus_and_respects_escape_guards() {
    let mut h = Harness::new();
    let mut runtime = RuntimeStatusState::default();

    let mut studio_btn_id = None;
    let raw = || RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(960., 620.))),
        ..Default::default()
    };
    let mut out = h.ctx.run_ui(raw(), |ui| {
        let resp = ui.button("ZAO Workbench");
        resp.request_focus();
        studio_btn_id = Some(resp.id);
    });
    out.textures_delta.clear();
    let studio_btn_id = studio_btn_id.unwrap();
    let mut out = h.ctx.run_ui(raw(), |ui| {
        let _ = ui.button("ZAO Workbench");
    });
    out.textures_delta.clear();
    assert_eq!(h.ctx.memory(|m| m.focused()), Some(studio_btn_id));

    runtime.open_zao(&h.ctx);
    assert!(runtime.zao_open);
    h.focus = runtime.zao_focus.clone();

    let (back, _) = h.run(vec![]);
    assert!(!back);
    let (back, out_smiles) = h.run(vec![]);
    assert!(!back);
    let zao_initial_focus = h.ctx.memory(|m| m.focused());
    assert!(zao_initial_focus.is_some());
    assert_ne!(zao_initial_focus, Some(studio_btn_id));

    // Focusing SMILES TextEdit and pressing Escape must NOT close ZAO.
    let smiles_bounds = out_smiles
        .platform_output
        .accesskit_update
        .expect("accesskit update")
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some("SMILES") && !n.labelled_by().is_empty())
        .and_then(|(_, n)| n.bounds())
        .expect("SMILES input bounds");
    h.click(bounds_center(smiles_bounds));
    h.run(vec![]);
    assert!(h.ctx.text_edit_focused());
    let (back_in_text, _) = h.key(Key::Escape, Modifiers::NONE);
    assert!(
        !back_in_text,
        "Escape while SMILES TextEdit is focused must not close ZAO"
    );

    // Pressing Escape on the next frame exits ZAO and restores focus to the Studio trigger button.
    let (back, _) = h.key(Key::Escape, Modifiers::NONE);
    assert!(back, "Escape should exit ZAO when no text field is focused");
    runtime.zao_focus = h.focus;
    runtime.close_zao(&h.ctx);
    assert!(!runtime.zao_open);

    let mut out = h.ctx.run_ui(raw(), |ui| {
        let _ = ui.button("ZAO Workbench");
    });
    out.textures_delta.clear();
    assert_eq!(h.ctx.memory(|m| m.focused()), Some(studio_btn_id));
}
