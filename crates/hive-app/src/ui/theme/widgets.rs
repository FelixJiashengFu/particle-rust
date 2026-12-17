use egui::{epaint::CornerRadius, Color32, Frame, Margin, Stroke, Ui, Vec2};

use super::colors::{accent, border, text_muted, text_primary, text_secondary, wash};

/// A card inside a glass panel: a faint white wash and hairline (the accent when selected).
pub fn card_frame(selected: bool) -> Frame {
    Frame::new()
        .fill(if selected { wash(18) } else { wash(9) })
        .stroke(Stroke::new(
            1.0,
            if selected {
                accent().gamma_multiply(0.85)
            } else {
                border()
            },
        ))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(11, 9))
}

/// A quiet uppercase section header, as glass sidebars title their groups.
pub fn section_header(ui: &mut Ui, title: &str) {
    ui.add_space(8.0);
    ui.label(
        egui::RichText::new(title.to_uppercase())
            .size(10.5)
            .strong()
            .extra_letter_spacing(0.6)
            .color(text_muted()),
    );
    ui.add_space(2.0);
}

/// Renders a fixed-width label column followed by child controls, passing the label's `egui::Id`
/// so interactive children (e.g. `ComboBox`, `Slider`) can link to it via `.labelled_by(label_id)`
/// (WCAG 2.2 SC 4.1.2 / ARIA16).
pub fn labeled_row<R>(ui: &mut Ui, label: &str, add: impl FnOnce(&mut Ui, egui::Id) -> R) -> R {
    ui.horizontal(|ui| {
        let label_resp = ui
            .allocate_ui_with_layout(
                Vec2::new(108.0, 20.0),
                egui::Layout::left_to_right(egui::Align::Center),
                |ui| {
                    ui.set_min_width(108.0);
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(label)
                                .size(12.5)
                                .color(text_secondary()),
                        )
                        .truncate(),
                    )
                    .on_hover_text(label)
                },
            )
            .inner;
        let prev_slider_w = ui.spacing().slider_width;
        let avail = ui.available_width();
        if avail.is_finite() && avail > 0.0 {
            ui.spacing_mut().slider_width = (avail - 64.0).clamp(52.0, prev_slider_w.max(52.0));
        }
        let out = add(ui, label_resp.id);
        ui.spacing_mut().slider_width = prev_slider_w;
        out
    })
    .inner
}

/// Renders a visible label followed by a `Slider` whose AccessKit node is linked to the label
/// via `.labelled_by(label_resp.id)` (WCAG 2.2 SC 4.1.2 / ARIA16).
pub fn labeled_slider(
    ui: &mut Ui,
    label: impl Into<egui::WidgetText>,
    slider: egui::Slider<'_>,
) -> egui::Response {
    let label_resp = ui.label(label);
    ui.add(slider).labelled_by(label_resp.id)
}

/// Renders a visible label followed by a `ComboBox` whose AccessKit node is linked to the label
/// via `.labelled_by(label_resp.id)` (WCAG 2.2 SC 4.1.2 / ARIA16).
pub fn labeled_combo_box<R>(
    ui: &mut Ui,
    label: impl Into<egui::WidgetText>,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    selected_text: impl Into<egui::WidgetText>,
    width: Option<f32>,
    show_ui: impl FnOnce(&mut Ui) -> R,
) -> egui::InnerResponse<Option<R>> {
    let label_resp = ui.label(label);
    let mut combo = egui::ComboBox::from_id_salt(id_salt).selected_text(selected_text);
    if let Some(w) = width {
        combo = combo.width(w);
    }
    let mut inner = combo.show_ui(ui, show_ui);
    inner.response = inner.response.labelled_by(label_resp.id);
    inner
}

fn compact_button_sized_enabled(
    ui: &mut Ui,
    enabled: bool,
    text: impl Into<egui::WidgetText>,
    min_size: Vec2,
) -> egui::Response {
    let min_size = min_size.max(Vec2::new(24.0, 24.0));
    let prev_padding = ui.spacing().button_padding;
    ui.spacing_mut().button_padding = Vec2::new(6.0, 2.0);
    let response = ui.add_enabled(enabled, egui::Button::new(text).min_size(min_size));
    ui.spacing_mut().button_padding = prev_padding;
    response
}

/// A compact action button that still meets the WCAG 2.2 24×24 logical-pixel minimum target size.
pub fn compact_button(ui: &mut Ui, text: impl Into<egui::WidgetText>) -> egui::Response {
    compact_button_sized_enabled(ui, true, text, Vec2::new(24.0, 24.0))
}

/// A compact action button with explicit enabled state and 24×24 logical-pixel minimum target size.
pub fn compact_button_enabled(
    ui: &mut Ui,
    enabled: bool,
    text: impl Into<egui::WidgetText>,
) -> egui::Response {
    compact_button_sized_enabled(ui, enabled, text, Vec2::new(24.0, 24.0))
}

/// A compact action button with explicit enabled state, 24×24 logical-pixel minimum target size,
/// AccessKit button label, and hover tooltip (WCAG 2.2 SC 2.5.8, SC 4.1.2, and SC 2.4.6).
pub fn labeled_compact_button_enabled(
    ui: &mut Ui,
    enabled: bool,
    text: impl Into<egui::WidgetText>,
    a11y_name: &str,
    min_size: Vec2,
) -> egui::Response {
    let response = compact_button_sized_enabled(ui, enabled, text, min_size);
    crate::ui::glass::a11y_label(&response, egui::Role::Button, a11y_name);
    response
        .on_hover_text(a11y_name)
        .on_disabled_hover_text(a11y_name)
}

/// A compact action button with an explicit AccessKit button label and hover tooltip
/// (WCAG 2.2 SC 2.5.8, SC 4.1.2, and SC 2.4.6).
pub fn labeled_compact_button(
    ui: &mut Ui,
    text: impl Into<egui::WidgetText>,
    a11y_name: &str,
    min_size: Vec2,
) -> egui::Response {
    labeled_compact_button_enabled(ui, true, text, a11y_name, min_size)
}

/// A selectable label with an explicit contextual AccessKit name and hover tooltip,
/// preserving `egui`'s native selectable role and toggled state (WCAG 2.2 SC 4.1.2 / SC 2.4.6).
pub fn labeled_selectable(
    ui: &mut Ui,
    selected: bool,
    text: impl Into<egui::WidgetText>,
    a11y_name: &str,
) -> egui::Response {
    let response = ui.selectable_label(selected, text);
    crate::ui::glass::a11y_name(&response, a11y_name);
    response.on_hover_text(a11y_name)
}

/// A compact pill badge (`2D`, `3D`, `(*)`, `PBC`, …).
pub fn pill_badge(ui: &mut Ui, text: &str, fg: Color32, bg: Color32) -> egui::Response {
    Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.linear_multiply(0.35)))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(7, 1))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(text)
                    .size(10.5)
                    .strong()
                    .monospace()
                    .color(fg),
            )
        })
        .inner
}

/// A progress bar whose percentage readout sits outside the filled track on the card surface
/// (`text_primary()`), with a calibrated `border()` track stroke (WCAG 2.2 SC 1.4.3 / SC 1.4.11).
pub fn progress_bar(ui: &mut Ui, fraction: f32) {
    let frac = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pct = format!("{:.0}%", frac * 100.0);
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.label(
            egui::RichText::new(&pct)
                .size(11.5)
                .strong()
                .monospace()
                .color(text_primary()),
        );
        let desired = Vec2::new(ui.available_width().max(48.0), 12.0);
        let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
        let radius = CornerRadius::same(6);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, radius, wash(14));
        if frac > 0.0 {
            let fill_rect =
                egui::Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
            painter
                .with_clip_rect(fill_rect)
                .rect_filled(rect, radius, accent());
        }
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(1.0, border()),
            egui::StrokeKind::Inside,
        );
    });
}
