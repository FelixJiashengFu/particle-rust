use egui::{Pos2, Rect, Shape, Vec2};
use hive_gpu::BackdropPattern;

use crate::ui::i18n::{Msg, UiLang};
use crate::ui::themes::{Accent, AppearanceState, CustomBackdrop, ThemeGroup, THEMES};

use super::editors::custom_editor;
use super::swatches::{gradient_rounded_rect, swatch_card};
use super::{accent_row, filter_chips, pattern_label, show_appearance_tab};
use crate::app_state::StudioState;

#[test]
fn every_pattern_has_a_label_and_every_card_paints() {
    for k in BackdropPattern::ALL {
        assert!(!pattern_label(k, UiLang::Zh).is_empty());
        assert!(!pattern_label(k, UiLang::En).is_empty());
    }
    let ctx = egui::Context::default();
    let mut out = ctx.run_ui(Default::default(), |ui| {
        for (i, t) in THEMES.iter().enumerate() {
            let b = CustomBackdrop::from_preset(t);
            let _ = swatch_card(
                ui,
                Vec2::new(100.0, 74.0),
                &b,
                t.name(UiLang::En),
                t.dark,
                i == 0,
                i,
            );
        }
    });
    assert!(!out.shapes.is_empty());
    out.textures_delta.clear();
}

#[test]
fn gradient_card_mesh_is_a_closed_fan() {
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(100.0, 50.0));
    let Shape::Mesh(mesh) = gradient_rounded_rect(
        rect,
        9.0,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    ) else {
        panic!("a mesh");
    };
    let n = mesh.vertices.len() - 1;
    assert_eq!(mesh.indices.len(), n * 3);
    assert!(mesh
        .vertices
        .iter()
        .all(|v| rect.expand(0.01).contains(v.pos)));
    // Top is red, bottom is blue.
    let top = mesh
        .vertices
        .iter()
        .min_by(|a, b| a.pos.y.total_cmp(&b.pos.y))
        .unwrap();
    let bottom = mesh
        .vertices
        .iter()
        .max_by(|a, b| a.pos.y.total_cmp(&b.pos.y))
        .unwrap();
    assert!(top.color.r() > 200 && bottom.color.b() > 200);
}

#[test]
fn swatch_card_and_accent_row_emit_accesskit_metadata() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut appearance = AppearanceState {
        accent: Accent::Jade,
        ..Default::default()
    };

    let mut out = ctx.run_ui(Default::default(), |ui| {
        let t0 = &THEMES[0];
        let t1 = &THEMES[1];
        let b0 = CustomBackdrop::from_preset(t0);
        let b1 = CustomBackdrop::from_preset(t1);
        let _ = swatch_card(
            ui,
            Vec2::new(100.0, 74.0),
            &b0,
            t0.name(UiLang::En),
            t0.dark,
            true,
            0,
        );
        let _ = swatch_card(
            ui,
            Vec2::new(100.0, 74.0),
            &b1,
            t1.name(UiLang::En),
            t1.dark,
            false,
            1,
        );
        accent_row(ui, UiLang::En, &mut appearance);
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let (_, card0) = update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::Role::RadioButton && n.label() == Some(THEMES[0].name(UiLang::En))
        })
        .expect("missing first swatch_card node");
    assert_eq!(card0.toggled(), Some(egui::accesskit::Toggled::True));

    let (_, card1) = update
        .nodes
        .iter()
        .find(|(_, n)| {
            n.role() == egui::Role::RadioButton && n.label() == Some(THEMES[1].name(UiLang::En))
        })
        .expect("missing second swatch_card node");
    assert_eq!(card1.toggled(), Some(egui::accesskit::Toggled::False));

    let (_, jade) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::Role::RadioButton && n.label() == Some("Jade"))
        .expect("missing Jade accent node");
    assert_eq!(jade.toggled(), Some(egui::accesskit::Toggled::True));

    // Verify Chinese localization for accent_row as well.
    let mut zh_out = ctx.run_ui(Default::default(), |ui| {
        accent_row(ui, UiLang::Zh, &mut appearance);
    });
    zh_out.textures_delta.clear();
    let zh_update = zh_out
        .platform_output
        .accesskit_update
        .expect("zh accesskit update");
    assert!(zh_update.nodes.iter().any(|(_, n)| {
        n.role() == egui::Role::RadioButton
            && n.label() == Some("翡翠")
            && n.toggled() == Some(egui::accesskit::Toggled::True)
    }));
}

#[test]
fn custom_pattern_combo_and_sliders_link_accesskit_labels() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut out = ctx.run_ui(Default::default(), |ui| {
        show_appearance_tab(ui, &mut state.appearance, &mut state.chrome);
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let label_for = |node: &egui::accesskit::Node| -> Option<String> {
        node.labelled_by().iter().find_map(|id| {
            update
                .nodes
                .iter()
                .find(|(nid, _)| nid == id)
                .and_then(|(_, l)| l.value().or_else(|| l.label()))
                .map(ToOwned::to_owned)
        })
    };

    let combo_labels: Vec<String> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .filter_map(|(_, n)| label_for(n))
        .collect();
    assert!(
        combo_labels.iter().any(|l| l == "Pattern"),
        "missing custom_pattern ComboBox label in {combo_labels:?}"
    );

    let slider_labels: Vec<String> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::Slider)
        .filter_map(|(_, n)| label_for(n))
        .collect();
    for expected in ["Texture", "Glow", "Frost", "Duration"] {
        assert!(
            slider_labels.iter().any(|l| l == expected),
            "missing appearance Slider label `{expected}` in {slider_labels:?}"
        );
    }
}

#[test]
fn custom_backdrop_color_pickers_and_filter_chips_emit_accesskit_metadata_in_all_locales() {
    for lang in UiLang::ALL {
        // 1. All 5 custom backdrop color pickers + distinct glow/pattern opacity sliders.
        let mut appearance = AppearanceState::default();
        appearance.begin_custom();
        appearance.custom.pattern = 1; // Non-None pattern so PatternColour row renders.
        assert_ne!(appearance.custom.pattern_kind(), BackdropPattern::None);

        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut out = ctx.run_ui(Default::default(), |ui| {
            custom_editor(ui, lang, &mut appearance);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("custom_editor accesskit update");

        let color_picker_names: Vec<String> = update
            .nodes
            .iter()
            .filter(|(_, n)| {
                matches!(n.role(), egui::Role::ColorWell | egui::Role::Button)
                    && n.label() != Some(lang.tr(Msg::Flat))
            })
            .filter_map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
            .collect();

        let (glow_color, glow_opacity, pat_color, pat_opacity) = match lang {
            UiLang::En => (
                "Glow colour",
                "Glow opacity",
                "Pattern colour",
                "Pattern opacity",
            ),
            UiLang::Zh => ("光晕颜色", "光晕不透明度", "图案颜色", "图案不透明度"),
            UiLang::Fr => (
                "Couleur du halo",
                "Opacité du halo",
                "Couleur du motif",
                "Opacité du motif",
            ),
            UiLang::De => (
                "Leuchtfarbe",
                "Deckkraft des Leuchtens",
                "Musterfarbe",
                "Deckkraft des Musters",
            ),
            UiLang::Uk => (
                "Колір сяйва",
                "Непрозорість сяйва",
                "Колір візерунка",
                "Непрозорість візерунка",
            ),
        };
        for expected in [
            lang.tr(Msg::DockTop),
            lang.tr(Msg::Middle),
            lang.tr(Msg::DockBottom),
            glow_color,
            pat_color,
        ] {
            assert!(
                color_picker_names.iter().any(|n| n == expected),
                "{lang:?}: missing custom backdrop color picker `{expected}` in {color_picker_names:?}"
            );
        }

        let slider_names: Vec<Option<String>> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Slider)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
            .collect();
        assert_eq!(
            slider_names.len(),
            2,
            "{lang:?}: expected 2 custom backdrop opacity sliders, got {slider_names:?}"
        );
        assert!(
            slider_names.contains(&Some(glow_opacity.to_string())),
            "{lang:?}: missing `{glow_opacity}` in {slider_names:?}"
        );
        assert!(
            slider_names.contains(&Some(pat_opacity.to_string())),
            "{lang:?}: missing `{pat_opacity}` in {slider_names:?}"
        );
        assert_ne!(glow_color, glow_opacity);
        assert_ne!(pat_color, pat_opacity);

        // 2. filter_chips expose Role::Button with Toggled::True/False.
        for active_filter in [None, Some(ThemeGroup::ALL[0])] {
            let mut filter = active_filter;
            let fctx = egui::Context::default();
            fctx.enable_accesskit();
            let mut fout = fctx.run_ui(Default::default(), |ui| {
                filter_chips(ui, lang, &mut filter);
            });
            fout.textures_delta.clear();
            let fupdate = fout
                .platform_output
                .accesskit_update
                .expect("filter_chips accesskit update");

            let all_label = lang.tr(Msg::All);
            let (_, all_node) = fupdate
                .nodes
                .iter()
                .find(|(_, n)| n.role() == egui::Role::Button && n.label() == Some(all_label))
                .unwrap_or_else(|| panic!("{lang:?}: missing All chip `{all_label}`"));
            assert_eq!(
                all_node.toggled(),
                Some(if active_filter.is_none() {
                    egui::accesskit::Toggled::True
                } else {
                    egui::accesskit::Toggled::False
                })
            );

            for g in ThemeGroup::ALL {
                let glabel = g.label(lang);
                let (_, gnode) = fupdate
                    .nodes
                    .iter()
                    .find(|(_, n)| n.role() == egui::Role::Button && n.label() == Some(glabel))
                    .unwrap_or_else(|| panic!("{lang:?}: missing group chip `{glabel}`"));
                assert_eq!(
                    gnode.toggled(),
                    Some(if active_filter == Some(g) {
                        egui::accesskit::Toggled::True
                    } else {
                        egui::accesskit::Toggled::False
                    })
                );
            }
        }
    }
}
