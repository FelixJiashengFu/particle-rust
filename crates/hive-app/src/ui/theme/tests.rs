use egui::{Color32, FontFamily, Vec2};

use super::*;
use crate::ui::themes::{set_pal, Palette};

#[test]
fn legend_values_are_compact_and_safe() {
    assert_eq!(format_legend_value(0.0), "0.000");
    assert_eq!(format_legend_value(1.23456), "1.235");
    assert_eq!(format_legend_value(123.456), "123.5");
    assert_eq!(format_legend_value(12345.0), "1.23 × 10^{4}");
    assert_eq!(format_legend_value(0.000_12), "1.20 × 10^{-4}");
    assert_eq!(format_legend_value(f32::NAN), "–");
}

#[test]
fn apply_palette_sets_wcag_min_interact_size() {
    let ctx = egui::Context::default();
    for theme in crate::ui::themes::THEMES {
        let p = crate::ui::themes::AppearanceState {
            theme_id: theme.id.into(),
            ..Default::default()
        }
        .palette();
        apply_palette(&ctx, &p);
        let egui_theme = if p.dark {
            egui::Theme::Dark
        } else {
            egui::Theme::Light
        };
        let style = ctx.style_of(egui_theme);
        assert_eq!(style.spacing.interact_size.y, 24.0);
        assert!(style.spacing.interact_size.x >= 24.0);
        assert_eq!(style.spacing.item_spacing, Vec2::new(7.0, 6.0));
    }
}

#[test]
fn compact_button_enforces_24px_minimum_in_en_and_zh() {
    let ctx = egui::Context::default();
    let p = Palette::default();
    apply_palette(&ctx, &p);
    let labels = [
        "x",
        "Reset",
        "重置",
        "Flat",
        "单色",
        "Load Preset",
        "当前预设 · 重载",
        "Copy as table",
        "复制为表格",
    ];
    let mut rects = Vec::new();
    let mut padding_restored = false;
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        let before = ui.spacing().button_padding;
        for label in labels {
            let resp = compact_button(ui, label);
            rects.push((label, resp.rect));
        }
        padding_restored = ui.spacing().button_padding == before;
    });
    out.textures_delta.clear();
    assert!(padding_restored, "button_padding should be restored");
    for (label, rect) in rects {
        assert!(
            rect.width() >= 24.0 && rect.height() >= 24.0,
            "compact_button({label:?}) too small: {rect:?}"
        );
    }
}

#[test]
fn labeled_compact_button_enforces_24px_minimum_and_accesskit_label_in_en_and_zh() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let p = Palette::default();
    apply_palette(&ctx, &p);

    let cases = [
        ("−", "Workbench: Narrower (Alt+Left)", Vec2::new(12.0, 14.0)),
        ("+", "工作台: 加宽 (Alt+→)", Vec2::new(10.0, 10.0)),
        ("←", "Orbit left (Left)", Vec2::new(34.0, 26.0)),
        ("重置", "重置工作台宽度", Vec2::new(24.0, 24.0)),
    ];

    let mut results = Vec::new();
    let mut padding_restored = false;
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        let before = ui.spacing().button_padding;
        for (visible, a11y_name, requested_min) in cases {
            let resp = labeled_compact_button(ui, visible, a11y_name, requested_min);
            results.push((visible, a11y_name, requested_min, resp.id, resp.rect));
        }
        padding_restored = ui.spacing().button_padding == before;
    });
    out.textures_delta.clear();

    assert!(padding_restored, "button_padding should be restored");
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    for (visible, a11y_name, requested_min, id, rect) in results {
        let expected_min = requested_min.max(Vec2::new(24.0, 24.0));
        assert!(
            rect.width() >= expected_min.x && rect.height() >= expected_min.y,
            "labeled_compact_button({visible:?}, {a11y_name:?}) too small: {rect:?} < {expected_min:?}"
        );
        let (_, node) = update
            .nodes
            .iter()
            .find(|(nid, _)| *nid == id.accesskit_id())
            .unwrap_or_else(|| panic!("missing AccessKit node for {a11y_name:?}"));
        assert_eq!(node.role(), egui::accesskit::Role::Button);
        assert_eq!(
            node.label(),
            Some(a11y_name),
            "AccessKit label should use descriptive name instead of visible glyph {visible:?}"
        );
    }
}

#[test]
fn labeled_row_and_labeled_combo_box_link_accesskit_labelled_by() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut slider_val = 0.5f32;
    let mut choice = "A";

    let mut out = ctx.run_ui(Default::default(), |ui| {
        labeled_row(ui, "Sphere scale", |ui, label_id| {
            ui.add(egui::Slider::new(&mut slider_val, 0.0..=1.0))
                .labelled_by(label_id);
        });
        labeled_row(ui, "Color mode", |ui, label_id| {
            egui::ComboBox::from_id_salt("row_combo")
                .selected_text(choice)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut choice, "A", "A");
                })
                .response
                .labelled_by(label_id);
        });
        ui.horizontal(|ui| {
            labeled_combo_box(ui, "Boundary", "direct_combo", "Periodic", None, |ui| {
                ui.selectable_value(&mut choice, "A", "Periodic");
            });
        });
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let label_for = |node: &egui::accesskit::Node| -> Option<String> {
        node.labelled_by()
            .iter()
            .find_map(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, n)| n.value().or_else(|| n.label()))
            })
            .map(ToOwned::to_owned)
    };

    let (_, slider) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::Role::Slider)
        .expect("slider node");
    assert_eq!(label_for(slider).as_deref(), Some("Sphere scale"));
    assert_eq!(slider.numeric_value(), Some(0.5));

    let combos: Vec<_> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .collect();
    assert_eq!(combos.len(), 2);
    let combo_labels: Vec<_> = combos.iter().filter_map(|(_, n)| label_for(n)).collect();
    assert!(combo_labels.contains(&"Color mode".to_string()));
    assert!(combo_labels.contains(&"Boundary".to_string()));
}

#[test]
fn progress_bar_renders_external_percentage_label_across_bounds() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let p = Palette::default();
    apply_palette(&ctx, &p);

    for (frac, expected) in [
        (-0.2, "0%"),
        (0.0, "0%"),
        (0.42, "42%"),
        (1.0, "100%"),
        (1.5, "100%"),
        (f32::NAN, "0%"),
    ] {
        let mut out = ctx.run_ui(Default::default(), |ui| {
            progress_bar(ui, frac);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");
        assert!(
            update
                .nodes
                .iter()
                .any(|(_, n)| n.role() == egui::Role::Label && n.value() == Some(expected)),
            "progress_bar({frac}) should emit external label {expected:?}"
        );
    }
}

#[test]
fn labeled_slider_links_accesskit_labelled_by() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut radius = 12.0f32;

    let mut out = ctx.run_ui(Default::default(), |ui| {
        labeled_slider(
            ui,
            "Cluster radius",
            egui::Slider::new(&mut radius, 0.5..=20.0),
        );
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let (_, slider) = update
        .nodes
        .iter()
        .find(|(_, n)| n.role() == egui::Role::Slider)
        .expect("slider node");
    assert_eq!(
        accesskit_resolved_name(&update, slider).as_deref(),
        Some("Cluster radius")
    );
    assert_eq!(slider.numeric_value(), Some(12.0));
}

#[test]
fn labeled_compact_button_enabled_preserves_24px_size_and_disabled_state() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let p = Palette::default();
    apply_palette(&ctx, &p);

    let cases = [
        (
            true,
            "Save CSV",
            "Save CSV: 1. Thermodynamics (time series)",
        ),
        (false, "导出 CSV", "导出 CSV: 1. 热力学（时间序列）"),
        (false, "Зберегти CSV", "Зберегти CSV: 1. Термодинаміка"),
    ];

    let mut results = Vec::new();
    let mut padding_restored = false;
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        let before = ui.spacing().button_padding;
        for (enabled, visible, a11y_name) in cases {
            let resp = labeled_compact_button_enabled(
                ui,
                enabled,
                visible,
                a11y_name,
                Vec2::new(10.0, 12.0),
            );
            results.push((enabled, visible, a11y_name, resp.id, resp.rect));
        }
        padding_restored = ui.spacing().button_padding == before;
    });
    out.textures_delta.clear();

    assert!(padding_restored, "button_padding should be restored");
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    for (enabled, visible, a11y_name, id, rect) in results {
        assert!(
            rect.width() >= 24.0 && rect.height() >= 24.0,
            "labeled_compact_button_enabled({enabled}, {visible:?}) too small: {rect:?}"
        );
        assert!(
            a11y_name.contains(visible),
            "SC 2.5.3 Label in Name: {a11y_name:?} must contain {visible:?}"
        );
        let (_, node) = update
            .nodes
            .iter()
            .find(|(nid, _)| *nid == id.accesskit_id())
            .unwrap_or_else(|| panic!("missing AccessKit node for {a11y_name:?}"));
        assert_eq!(node.role(), egui::accesskit::Role::Button);
        assert_eq!(node.label(), Some(a11y_name));
        assert_eq!(node.is_disabled(), !enabled);
    }
}

#[test]
fn labeled_selectable_preserves_toggled_state_and_contextual_label() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let p = Palette::default();
    apply_palette(&ctx, &p);

    let cases = [
        (true, "x", "7. Density Profile: Axis x"),
        (false, "y", "7. 密度分布: 方向 y"),
        (true, "Ліворуч", "Робоча панель: Ліворуч"),
    ];

    let mut results = Vec::new();
    let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
        for (selected, visible, a11y_name) in cases {
            let resp = labeled_selectable(ui, selected, visible, a11y_name);
            results.push((selected, visible, a11y_name, resp.id));
        }
    });
    out.textures_delta.clear();

    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");
    for (selected, visible, a11y_name, id) in results {
        assert!(
            a11y_name.contains(visible),
            "SC 2.5.3 Label in Name: {a11y_name:?} must contain {visible:?}"
        );
        let (_, node) = update
            .nodes
            .iter()
            .find(|(nid, _)| *nid == id.accesskit_id())
            .unwrap_or_else(|| panic!("missing AccessKit node for {a11y_name:?}"));
        assert_eq!(node.label(), Some(a11y_name));
        assert_eq!(
            node.toggled(),
            Some(if selected {
                egui::accesskit::Toggled::True
            } else {
                egui::accesskit::Toggled::False
            }),
            "labeled_selectable({visible:?}) must preserve native toggled state"
        );
    }
}

#[test]
fn selected_faces_change_han_and_preserve_ukrainian_and_math() {
    use crate::ui::themes::InterfaceFont;
    let ctx = egui::Context::default();
    for (selection, cjk, latin) in [
        (InterfaceFont::NotoSans, "HIVE Sans CJK", "HIVE Sans Text"),
        (
            InterfaceFont::NotoSerif,
            "HIVE Serif CJK",
            "HIVE Serif Text",
        ),
        (InterfaceFont::XiaoWei, "ZCOOL XiaoWei", "HIVE Serif Text"),
    ] {
        install_fonts(&ctx, selection);
        let mut frame = ctx.run_ui(Default::default(), |ui| {
            ui.fonts_mut(|fonts| {
                for family in [FontFamily::Proportional, FontFamily::Monospace] {
                    let faces = fonts.characters(&family);
                    for ch in "材料温度字体".chars() {
                        assert_eq!(faces[&ch][0], cjk, "{selection:?}: {ch}");
                    }
                }
                let text = fonts.characters(&FontFamily::Proportional);
                for ch in "ЇїҐґЄєІі".chars() {
                    assert_eq!(text[&ch][0], latin, "{selection:?}: {ch}");
                }
                let math = fonts.characters(&FontFamily::Name("STIX Two Math".into()));
                assert_eq!(math[&'𝑇'][0], "STIX Two Math");
            });
        });
        frame.textures_delta.clear();
    }
}

#[test]
fn both_text_families_resolve_han_to_wenkai_and_cover_ukrainian() {
    let ctx = egui::Context::default();
    install_fonts(&ctx, Default::default());
    let mut output = ctx.run_ui(Default::default(), |ui| {
        ui.fonts_mut(|fonts| {
            for family in [FontFamily::Proportional, FontFamily::Monospace] {
                assert!(fonts.has_glyphs(
                    &egui::FontId::new(13.5, family.clone()),
                    "Українська Ґґ Єє Іі Її Français œ é è ê à ç Deutsch ÄÖÜäöüß"
                ));
                let faces = fonts.characters(&family);
                for han in "分子动力学势能軌跡".chars() {
                    assert_eq!(faces[&han][0], "LXGW WenKai");
                }
            }
        });
    });
    output.textures_delta.clear();
}

#[test]
fn molecule_palette_and_cpk_colors_adapt_to_dark_and_light_themes() {
    let dark = Palette::new(true, Color32::from_rgb(80, 160, 255), [0.05, 0.07, 0.1]);
    let light = Palette::new(false, Color32::from_rgb(20, 90, 200), [0.95, 0.96, 0.98]);

    set_pal(dark);
    let dark_bg = molecule_canvas_bg();
    let dark_grid = molecule_canvas_grid();
    let dark_bond = molecule_bond_color();
    let dark_h = cpk_element_color("H");

    set_pal(light);
    let light_bg = molecule_canvas_bg();
    let light_grid = molecule_canvas_grid();
    let light_bond = molecule_bond_color();
    let light_h = cpk_element_color("H");

    assert_ne!(dark_bg, light_bg);
    assert_ne!(dark_grid, light_grid);
    assert_ne!(dark_bond, light_bond);
    assert_ne!(dark_h, light_h);
    assert_eq!(cpk_label_ink("H"), Color32::BLACK);
    assert_eq!(cpk_label_ink("C"), Color32::WHITE);
}
