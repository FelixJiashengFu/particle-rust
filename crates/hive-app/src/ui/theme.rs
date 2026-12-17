mod colors;
mod fonts_and_palette;
mod widgets;

use egui::{epaint::CornerRadius, Color32, Stroke, Ui, Vec2};

use crate::app_state::sample_colormap_rgb;
use crate::choices::ColormapChoice;
use crate::ui::i18n::{Msg, UiLang};

pub use colors::{
    accent, accent_dim, amber, amber_dim, border, border_strong, brush_fg, brush_fill,
    cpk_element_color, cpk_label_ink, emerald, emerald_dim, molecule_atom_outline,
    molecule_bond_color, molecule_canvas_bg, molecule_canvas_grid, plot_series, rose, rose_dim,
    strong, text_muted, text_primary, text_secondary, wash, BG_OBSIDIAN,
};
pub use fonts_and_palette::{apply_palette, install_fonts};
pub use widgets::{
    card_frame, compact_button, compact_button_enabled, labeled_combo_box, labeled_compact_button,
    labeled_compact_button_enabled, labeled_row, labeled_selectable, labeled_slider, pill_badge,
    progress_bar, section_header,
};

/// Mantissa and superscript exponent are laid out by the math widget.
pub(super) fn scientific_notation(value: f64, precision: usize) -> String {
    let number = format!("{value:.precision$e}");
    match number.split_once('e') {
        Some((mantissa, exponent)) => format!("{mantissa} × 10^{{{exponent}}}"),
        None => "—".into(),
    }
}

/// Formats a legend bound compactly (`0.0123`, `12.3`, `1.2e4`).
pub fn format_legend_value(v: f32) -> String {
    if !v.is_finite() {
        return "–".to_string();
    }
    let a = v.abs();
    if a != 0.0 && !(1e-3..1e4).contains(&a) {
        scientific_notation(v as f64, 2)
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.3}")
    }
}

/// A rounded scientific colormap bar, with the data range it currently spans under it
/// (`range = None`: the shader's automatic 0..1 normalisation, labelled as such).
pub fn colormap_legend_bar(
    ui: &mut Ui,
    colormap: ColormapChoice,
    lang: UiLang,
    range: Option<(f32, f32)>,
) {
    let desired = Vec2::new(ui.available_width().max(120.0), 14.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    let steps = 64;
    let mut mesh = egui::Mesh::default();
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let rgb = sample_colormap_rgb(colormap, t);
        let col = Color32::from_rgb(
            (rgb[0] * 255.0).round() as u8,
            (rgb[1] * 255.0).round() as u8,
            (rgb[2] * 255.0).round() as u8,
        );
        let x = rect.left() + t * rect.width();
        mesh.colored_vertex(egui::pos2(x, rect.top()), col);
        mesh.colored_vertex(egui::pos2(x, rect.bottom()), col);
        if i > 0 {
            let b = (2 * i) as u32;
            mesh.add_triangle(b - 2, b - 1, b);
            mesh.add_triangle(b - 1, b + 1, b);
        }
    }
    painter.add(egui::Shape::mesh(mesh));
    // Round the ends by painting the panel's darkness over the corners' outside.
    painter.rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(1.0, wash(40)),
        egui::StrokeKind::Inside,
    );

    let (lo, hi) = match range {
        Some((lo, hi)) => (format_legend_value(lo), format_legend_value(hi)),
        None => ("0".to_string(), "1".to_string()),
    };
    ui.horizontal(|ui| {
        ui.small(lang.tr(Msg::StatMin));
        super::math::formula_styled(ui, &lo, 12.0, text_muted());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.small(lang.tr(Msg::StatMax));
            super::math::formula_styled(ui, &hi, 12.0, text_muted());
        });
    });
}

#[cfg(test)]
pub(crate) fn accesskit_resolved_name(
    update: &egui::accesskit::TreeUpdate,
    node: &egui::accesskit::Node,
) -> Option<String> {
    if let Some(label) = node.label().filter(|s| !s.trim().is_empty()) {
        return Some(label.to_owned());
    }
    node.labelled_by()
        .iter()
        .find_map(|id| {
            update
                .nodes
                .iter()
                .find(|(nid, _)| nid == id)
                .and_then(|(_, n)| n.value().or_else(|| n.label()))
                .filter(|s| !s.trim().is_empty())
        })
        .map(ToOwned::to_owned)
}

#[cfg(test)]
mod tests;
