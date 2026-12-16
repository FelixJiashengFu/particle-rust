use std::sync::Arc;

use egui::{
    epaint::CornerRadius, Color32, FontData, FontDefinitions, FontFamily, Frame, Margin, Stroke,
    TextStyle, Ui, Vec2,
};

use crate::app_state::sample_colormap_rgb;
use crate::choices::ColormapChoice;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::themes::{pal, set_pal, Palette};

// Colours come from the active theme's palette (`ui::themes`): dark or light glass, text that
// keeps its contrast on it, and the chosen accent. `BG_OBSIDIAN` is only the fallback colour a
// screenshot is composited on.
pub const BG_OBSIDIAN: Color32 = Color32::from_rgb(9, 12, 19);

pub fn accent() -> Color32 {
    pal().accent
}
pub fn accent_dim() -> Color32 {
    pal().accent_dim
}
pub fn amber() -> Color32 {
    pal().amber
}
pub fn amber_dim() -> Color32 {
    pal().amber_dim
}
pub fn emerald() -> Color32 {
    pal().emerald
}
pub fn emerald_dim() -> Color32 {
    pal().emerald_dim
}
pub fn rose() -> Color32 {
    pal().rose
}
pub fn rose_dim() -> Color32 {
    pal().rose_dim
}
pub fn text_primary() -> Color32 {
    pal().text
}
pub fn text_secondary() -> Color32 {
    pal().text2
}
pub fn text_muted() -> Color32 {
    pal().muted
}
/// The strongest text: white on dark glass, near-black on light glass.
pub fn strong() -> Color32 {
    pal().strong()
}
/// A wash for controls on glass: white on dark themes, ink on light ones (premultiplied).
pub fn wash(alpha: u8) -> Color32 {
    pal().wash(alpha)
}
/// Calibrated resting control and card border (>= 3.0:1 against `panel_tint`).
pub fn border() -> Color32 {
    pal().border
}
/// Calibrated hovered/open control border (>= 3.0:1 against `panel_tint`).
pub fn border_strong() -> Color32 {
    pal().border_strong
}
/// Calibrated foreground/stroke color for active plot brushes.
pub fn brush_fg() -> Color32 {
    pal().brush_fg
}
/// Calibrated translucent fill color for active plot brush bands and status badges.
pub fn brush_fill() -> Color32 {
    pal().brush_fill
}
/// Calibrated plot series line color (`index` wraps across the 6-color palette).
pub fn plot_series(index: usize) -> Color32 {
    let series = pal().plot_series;
    series[index % series.len()]
}

/// Molecular viewer canvas background color, adapting to dark and light themes.
pub fn molecule_canvas_bg() -> Color32 {
    if pal().dark {
        Color32::from_rgb(11, 23, 38)
    } else {
        Color32::from_rgb(236, 241, 247)
    }
}

/// Molecular viewer background dot-grid color, adapting to dark and light themes.
pub fn molecule_canvas_grid() -> Color32 {
    if pal().dark {
        Color32::from_rgb(23, 39, 57)
    } else {
        Color32::from_rgb(204, 214, 226)
    }
}

/// Molecular viewer bond stroke color, adapting to dark and light themes.
pub fn molecule_bond_color() -> Color32 {
    if pal().dark {
        Color32::from_rgb(147, 172, 199)
    } else {
        Color32::from_rgb(92, 108, 128)
    }
}

/// Molecular viewer atom outline color, adapting to dark and light themes.
pub fn molecule_atom_outline() -> Color32 {
    if pal().dark {
        Color32::from_rgb(6, 16, 33)
    } else {
        Color32::from_rgb(56, 70, 88)
    }
}

/// Palette-aware CPK element color for molecular visualizations.
pub fn cpk_element_color(symbol: &str) -> Color32 {
    if pal().dark {
        match symbol {
            "H" => Color32::from_rgb(215, 232, 240),
            "C" => Color32::from_rgb(87, 122, 159),
            "O" => Color32::from_rgb(229, 78, 78),
            "N" => Color32::from_rgb(58, 107, 244),
            "F" | "Cl" => Color32::from_rgb(47, 192, 130),
            "S" => Color32::from_rgb(245, 195, 44),
            "P" => Color32::from_rgb(249, 142, 54),
            "Br" => Color32::from_rgb(170, 79, 54),
            _ => Color32::from_rgb(148, 107, 190),
        }
    } else {
        match symbol {
            "H" => Color32::from_rgb(196, 212, 224),
            "C" => Color32::from_rgb(72, 104, 138),
            "O" => Color32::from_rgb(212, 62, 62),
            "N" => Color32::from_rgb(48, 92, 218),
            "F" | "Cl" => Color32::from_rgb(34, 162, 108),
            "S" => Color32::from_rgb(218, 165, 20),
            "P" => Color32::from_rgb(224, 118, 32),
            "Br" => Color32::from_rgb(154, 68, 46),
            _ => Color32::from_rgb(128, 88, 172),
        }
    }
}

/// High-contrast label ink color for atom symbols rendered over `cpk_element_color`.
pub fn cpk_label_ink(symbol: &str) -> Color32 {
    if matches!(symbol, "H" | "F" | "Cl" | "S" | "P") {
        Color32::BLACK
    } else {
        Color32::WHITE
    }
}

/// Register only the active face set. Code keeps its fixed-width Latin face, while CJK
/// follows the selection. The unsubsetted WenKai remains available for user-entered names.
pub fn install_fonts(ctx: &egui::Context, selection: super::themes::InterfaceFont) {
    use super::themes::InterfaceFont;
    type Face = (&'static str, &'static [u8]);
    const WENKAI: Face = (
        "LXGW WenKai",
        include_bytes!("../../assets/fonts/LXGWWenKai-Regular.ttf"),
    );
    const SANS: Face = (
        "HIVE Sans CJK",
        include_bytes!("../../assets/fonts/HiveSansCJK.otf"),
    );
    const SERIF: Face = (
        "HIVE Serif CJK",
        include_bytes!("../../assets/fonts/HiveSerifCJK.otf"),
    );
    const XIAOWEI: Face = (
        "ZCOOL XiaoWei",
        include_bytes!("../../assets/fonts/ZCOOLXiaoWei-Regular.ttf"),
    );
    const SANS_TEXT: Face = (
        "HIVE Sans Text",
        include_bytes!("../../assets/fonts/HiveSansText.ttf"),
    );
    const SERIF_TEXT: Face = (
        "HIVE Serif Text",
        include_bytes!("../../assets/fonts/HiveSerifText.ttf"),
    );

    let mut fonts = FontDefinitions::default();
    let (proportional, cjk): (&[Face], Option<Face>) = match selection {
        InterfaceFont::WenKai => (&[], None),
        InterfaceFont::NotoSans => (&[SANS_TEXT, SANS], Some(SANS)),
        InterfaceFont::NotoSerif => (&[SERIF_TEXT, SERIF], Some(SERIF)),
        InterfaceFont::XiaoWei => (&[XIAOWEI, SERIF_TEXT], Some(XIAOWEI)),
    };
    for &(name, data) in std::iter::once(&WENKAI).chain(proportional) {
        fonts
            .font_data
            .insert(name.to_owned(), Arc::new(FontData::from_static(data)));
    }
    let body = fonts.families.entry(FontFamily::Proportional).or_default();
    body.insert(1, WENKAI.0.to_owned());
    body.splice(
        0..0,
        proportional.iter().map(|(name, _)| (*name).to_owned()),
    );
    let mono = fonts.families.entry(FontFamily::Monospace).or_default();
    mono.insert(1, WENKAI.0.to_owned());
    if let Some((name, _)) = cjk {
        mono.insert(1, name.to_owned());
    }

    super::math::install_font(&mut fonts);
    ctx.set_fonts(fonts);
}

/// Applies a palette to egui: translucent controls meant to sit on glass, large radii, text in
/// the palette's colours, light or dark. Cheap enough to call whenever the theme changes.
pub fn apply_palette(ctx: &egui::Context, p: &Palette) {
    set_pal(*p);
    let theme = if p.dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    };
    ctx.set_theme(theme);

    let mut visuals = if p.dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };
    let w = |a: u8| p.wash(a);
    visuals.dark_mode = p.dark;
    visuals.override_text_color = Some(p.text);
    visuals.weak_text_color = Some(p.text2);
    visuals.hyperlink_color = p.accent;
    visuals.warn_fg_color = p.amber;
    visuals.error_fg_color = p.rose;

    // Panels and cards are glass drawn under egui: egui itself paints no panel background.
    visuals.panel_fill = Color32::TRANSPARENT;
    // Popups, menus and tooltips float above the glass: tinted like the panels, nearly opaque.
    visuals.window_fill = p.window_fill;
    visuals.extreme_bg_color = if p.dark {
        Color32::from_rgba_premultiplied(5, 7, 11, 150)
    } else {
        Color32::from_rgba_premultiplied(250, 250, 252, 200)
    };
    visuals.faint_bg_color = w(8);
    visuals.text_edit_bg_color = Some(if p.dark {
        Color32::from_rgba_premultiplied(4, 6, 10, 160)
    } else {
        Color32::from_rgba_premultiplied(245, 245, 248, 215)
    });

    visuals.window_corner_radius = CornerRadius::same(14);
    visuals.menu_corner_radius = CornerRadius::same(12);
    visuals.window_stroke = Stroke::new(1.0, w(30));
    visuals.window_shadow = egui::epaint::Shadow {
        offset: [0, 10],
        blur: 28,
        spread: 0,
        color: Color32::from_black_alpha(if p.dark { 110 } else { 46 }),
    };
    visuals.popup_shadow = visuals.window_shadow;

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(
        p.accent.r(),
        p.accent.g(),
        p.accent.b(),
        if p.dark { 70 } else { 56 },
    );
    visuals.selection.stroke = Stroke::new(1.0, p.accent);
    visuals.slider_trailing_fill = true;
    visuals.handle_shape = egui::style::HandleShape::Circle;

    apply_widget_visuals(&mut visuals, p);
    ctx.set_visuals_of(theme, visuals);

    ctx.style_mut_of(theme, |style| {
        style.spacing.item_spacing = Vec2::new(7.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 4.0);
        style.spacing.slider_width = 140.0;
        style.spacing.interact_size.x = style.spacing.interact_size.x.max(24.0);
        style.spacing.interact_size.y = 24.0;
        style.spacing.menu_margin = Margin::same(8);
        style.spacing.window_margin = Margin::same(10);
        style.spacing.combo_width = 120.0;
        style.text_styles.insert(
            TextStyle::Body,
            egui::FontId::new(13.5, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Button,
            egui::FontId::new(13.5, FontFamily::Proportional),
        );
        style.text_styles.insert(
            TextStyle::Monospace,
            egui::FontId::new(12.0, FontFamily::Monospace),
        );
        style.text_styles.insert(
            TextStyle::Small,
            egui::FontId::new(11.0, FontFamily::Proportional),
        );
    });
}

fn apply_widget_visuals(visuals: &mut egui::Visuals, p: &Palette) {
    let w = |a: u8| p.wash(a);
    let radius = CornerRadius::same(9);
    visuals.widgets.noninteractive.bg_fill = Color32::TRANSPARENT;
    visuals.widgets.noninteractive.weak_bg_fill = w(6);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, w(22));
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text2);
    visuals.widgets.noninteractive.corner_radius = radius;

    visuals.widgets.inactive.bg_fill = w(18);
    visuals.widgets.inactive.weak_bg_fill = w(14);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text);
    visuals.widgets.inactive.corner_radius = radius;

    visuals.widgets.hovered.bg_fill = w(30);
    visuals.widgets.hovered.weak_bg_fill = w(26);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.border_strong);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.5, p.strong());
    visuals.widgets.hovered.corner_radius = radius;
    visuals.widgets.hovered.expansion = 1.0;

    let active = Color32::from_rgba_unmultiplied(p.accent.r(), p.accent.g(), p.accent.b(), 64);
    visuals.widgets.active.bg_fill = active;
    visuals.widgets.active.weak_bg_fill = active;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.accent);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5, p.strong());
    visuals.widgets.active.corner_radius = radius;

    visuals.widgets.open.bg_fill = w(30);
    visuals.widgets.open.weak_bg_fill = w(26);
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, p.border_strong);
    visuals.widgets.open.corner_radius = radius;
}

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
mod tests {
    use super::*;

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
mod font_tests {
    use super::*;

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
}
