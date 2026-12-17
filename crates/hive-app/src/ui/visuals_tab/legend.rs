use crate::ui::i18n::{Msg, UiLang};
use egui::{Color32, CornerRadius, RichText, Stroke, Ui, Vec2};
use hive_core::SpeciesSpec;

use crate::app_state::VisualFilterState;
use crate::ui::glass;
use crate::ui::theme::{
    accent, accent_dim, border, compact_button, text_muted, text_primary, wash,
};

/// Interactive species visibility toggle chips (click to hide/show, Alt-click to isolate).
pub(super) fn species_legend(
    ui: &mut Ui,
    lang: UiLang,
    species: &[SpeciesSpec],
    filters: &mut VisualFilterState,
) {
    let num_species = species.len();
    let alt_held = ui.input(|i| i.modifiers.alt);
    let mut clicked_toggle: Option<usize> = None;
    let mut clicked_isolate: Option<usize> = None;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
        for (idx, sp) in species.iter().enumerate() {
            let visible = filters.is_species_visible(idx);
            let c = sp.def.color_rgba();
            let col = Color32::from_rgb(
                (c[0] * 255.0) as u8,
                (c[1] * 255.0) as u8,
                (c[2] * 255.0) as u8,
            );
            let dot_col = if visible {
                col
            } else {
                col.linear_multiply(0.35)
            };
            let label = if sp.def.radius > 0.0 {
                sp.name.clone()
            } else {
                format!("{} ({})", sp.name, lang.tr(Msg::Hidden))
            };
            let text = if visible {
                RichText::new(&label).size(12.0).color(text_primary())
            } else {
                RichText::new(&label)
                    .size(12.0)
                    .strikethrough()
                    .color(text_muted())
            };
            let (fill, stroke_color) = if visible {
                (accent_dim(), accent())
            } else {
                (wash(10), border())
            };
            let frame_resp = egui::Frame::NONE
                .fill(fill)
                .stroke(Stroke::new(1.0, stroke_color))
                .corner_radius(CornerRadius::same(10))
                .inner_margin(egui::Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.set_min_size(Vec2::new(8.0, 16.0));
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let (r, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), egui::Sense::hover());
                        if sp.def.radius > 0.0 {
                            ui.painter().circle_filled(r.center(), 4.5, dot_col);
                        } else {
                            ui.painter()
                                .circle_stroke(r.center(), 4.0, Stroke::new(1.2, dot_col));
                        }
                        ui.label(text);
                    });
                });
            // The renderer always shows species outside the visibility mask.
            // Keep their legend entries readable without exposing a dead control.
            if idx >= u64::BITS as usize {
                continue;
            }
            let resp = ui
                .interact(
                    frame_resp.response.rect,
                    ui.scope_id().with(("species_chip", idx)),
                    egui::Sense::click(),
                )
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            glass::accessible_popover_text_no_ring(
                ui,
                &resp,
                lang.tr(Msg::ClickToHideShowSpeciesAltClickToIsolate),
            );
            glass::a11y_selected(&resp, egui::Role::Button, visible, &label);
            glass::paint_focus_ring_rect(
                &ui.painter_at(resp.rect.expand(4.0)),
                &resp,
                resp.rect,
                10.0,
            );
            if resp.clicked() {
                if alt_held {
                    clicked_isolate = Some(idx);
                } else {
                    clicked_toggle = Some(idx);
                }
            }
        }
        if filters.any_species_hidden(num_species)
            && compact_button(ui, lang.tr(Msg::ShowAll)).clicked()
        {
            filters.reset_species_visibility();
        }
    });

    if let Some(idx) = clicked_isolate {
        filters.isolate_species(idx, num_species);
    } else if let Some(idx) = clicked_toggle {
        filters.toggle_species(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::i18n::UiLang;

    fn legend_test_data() -> (Vec<SpeciesSpec>, VisualFilterState) {
        let yaml = r#"
simulation:
  size: { width: 20, height: 20, depth: 20 }
  threeDimensions: true
particles:
  H:
    count: 5
    mass: 1.0
    radius: 0.4
  O:
    count: 5
    mass: 16.0
    radius: 0.6
  M:
    count: 5
    mass: 0.0
    radius: 0.0
"#;
        let cfg = hive_core::parse_yaml_config(yaml).unwrap();
        (cfg.particles, VisualFilterState::default())
    }

    fn run_legend_frame(
        ctx: &egui::Context,
        lang: UiLang,
        species: &[SpeciesSpec],
        filters: &mut VisualFilterState,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(360.0, 500.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                species_legend(ui, lang, species, filters);
            });
        });
        out.textures_delta.clear();
        out
    }

    fn key_press(key: egui::Key) -> Vec<egui::Event> {
        vec![
            egui::Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::Key {
                key,
                physical_key: None,
                pressed: false,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    }

    fn find_button<'a>(
        out: &'a egui::FullOutput,
        label: &str,
    ) -> Option<(egui::accesskit::NodeId, &'a egui::accesskit::Node)> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        update
            .nodes
            .iter()
            .find(|(_, n)| n.role() == egui::Role::Button && n.label() == Some(label))
            .map(|(id, n)| (*id, n))
    }

    #[test]
    fn species_chips_expose_accesskit_semantics_and_24px_targets() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let (species, mut filters) = legend_test_data();
        filters.toggle_species(1); // Hide "O" so both states and "Show all" appear.

        let out = run_legend_frame(&ctx, UiLang::En, &species, &mut filters, vec![]);
        let ppp = out.pixels_per_point;

        let expected = [
            ("H", egui::accesskit::Toggled::True),
            ("O", egui::accesskit::Toggled::False),
            ("M (hidden)", egui::accesskit::Toggled::True),
        ];

        for (label, want_toggled) in expected {
            let (_, node) = find_button(&out, label)
                .unwrap_or_else(|| panic!("missing Role::Button node for `{label}`"));
            assert_eq!(
                node.toggled(),
                Some(want_toggled),
                "unexpected toggled state for `{label}`"
            );
            let bounds = node.bounds().expect("chip bounds");
            let width = (bounds.x1 - bounds.x0) as f32 / ppp;
            let height = (bounds.y1 - bounds.y0) as f32 / ppp;
            assert!(
                width >= 24.0 && (24.0..40.0).contains(&height),
                "chip `{label}` size ({width:.1}x{height:.1}) must be >= 24x24 and compact"
            );
        }

        let (_, show_all) =
            find_button(&out, "Show all").expect("missing Role::Button node for `Show all`");
        let bounds = show_all.bounds().expect("Show all bounds");
        let width = (bounds.x1 - bounds.x0) as f32 / ppp;
        let height = (bounds.y1 - bounds.y0) as f32 / ppp;
        assert!(
            width >= 24.0 && height >= 24.0,
            "`Show all` button size ({width:.1}x{height:.1}) must be >= 24x24"
        );
    }

    #[test]
    fn legend_localizes_the_hidden_suffix_and_leaves_out_of_mask_species_as_text() {
        for (lang, hidden_label) in [
            (UiLang::En, "M (hidden)"),
            (UiLang::Zh, "M (隐藏)"),
            (UiLang::Uk, "M (приховано)"),
            (UiLang::Fr, "M (masqué)"),
            (UiLang::De, "M (ausgeblendet)"),
        ] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let (mut species, mut filters) = legend_test_data();
            let template = species[0].clone();
            while species.len() <= u64::BITS as usize {
                let mut entry = template.clone();
                entry.name = format!("S{}", species.len());
                species.push(entry);
            }

            let out = run_legend_frame(&ctx, lang, &species, &mut filters, vec![]);
            assert!(find_button(&out, hidden_label).is_some());
            assert!(find_button(&out, "S63").is_some());
            assert!(find_button(&out, "S64").is_none());
            let update = out.platform_output.accesskit_update.unwrap();
            assert!(update.nodes.iter().any(|(_, node)| {
                node.role() == egui::Role::Label && node.value() == Some("S64")
            }));
        }
    }

    #[test]
    fn species_chips_paint_focus_ring_and_activate_with_enter_and_space() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let (species, mut filters) = legend_test_data();

        let unfocused = run_legend_frame(&ctx, UiLang::En, &species, &mut filters, vec![]);
        let unfocused_shapes = unfocused.shapes.len();

        // Tab moves keyboard focus to the first species chip ("H").
        let focused = run_legend_frame(
            &ctx,
            UiLang::En,
            &species,
            &mut filters,
            key_press(egui::Key::Tab),
        );
        assert!(
            focused.shapes.len() > unfocused_shapes,
            "focused species chip should paint focus-ring strokes ({} <= {})",
            focused.shapes.len(),
            unfocused_shapes
        );
        assert!(filters.is_species_visible(0));

        // Pressing Enter while focused toggles the species off.
        let _ = run_legend_frame(
            &ctx,
            UiLang::En,
            &species,
            &mut filters,
            key_press(egui::Key::Enter),
        );
        assert!(
            !filters.is_species_visible(0),
            "Enter should toggle focused species chip off"
        );

        // Pressing Space while focused toggles the species back on.
        let _ = run_legend_frame(
            &ctx,
            UiLang::En,
            &species,
            &mut filters,
            key_press(egui::Key::Space),
        );
        assert!(
            filters.is_species_visible(0),
            "Space should toggle focused species chip back on"
        );
    }

    #[test]
    fn species_chips_preserve_alt_click_isolation_and_show_all_reset() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let (species, mut filters) = legend_test_data();

        let out = run_legend_frame(&ctx, UiLang::En, &species, &mut filters, vec![]);
        let ppp = out.pixels_per_point;
        let (_, o_node) = find_button(&out, "O").expect("missing O chip");
        let b = o_node.bounds().expect("O chip bounds");
        let o_center = egui::pos2(
            ((b.x0 + b.x1) * 0.5) as f32 / ppp,
            ((b.y0 + b.y1) * 0.5) as f32 / ppp,
        );

        ctx.input_mut(|i| i.modifiers = egui::Modifiers::ALT);
        let alt_click = vec![
            egui::Event::PointerMoved(o_center),
            egui::Event::PointerButton {
                pos: o_center,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::ALT,
            },
            egui::Event::PointerButton {
                pos: o_center,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::ALT,
            },
        ];
        let _ = run_legend_frame(&ctx, UiLang::En, &species, &mut filters, alt_click);
        ctx.input_mut(|i| i.modifiers = egui::Modifiers::NONE);
        assert!(!filters.is_species_visible(0));
        assert!(filters.is_species_visible(1));
        assert!(!filters.is_species_visible(2));

        let after_isolate = run_legend_frame(&ctx, UiLang::En, &species, &mut filters, vec![]);
        let (_, reset_node) = find_button(&after_isolate, "Show all").expect("Show all button");
        let rb = reset_node.bounds().expect("Show all bounds");
        let reset_center = egui::pos2(
            ((rb.x0 + rb.x1) * 0.5) as f32 / ppp,
            ((rb.y0 + rb.y1) * 0.5) as f32 / ppp,
        );
        let click_reset = vec![
            egui::Event::PointerMoved(reset_center),
            egui::Event::PointerButton {
                pos: reset_center,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos: reset_center,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ];
        let _ = run_legend_frame(&ctx, UiLang::En, &species, &mut filters, click_reset);
        assert!(filters.is_species_visible(0));
        assert!(filters.is_species_visible(1));
        assert!(filters.is_species_visible(2));
    }
}
