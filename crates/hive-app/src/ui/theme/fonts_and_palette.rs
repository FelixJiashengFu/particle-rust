use std::sync::Arc;

use egui::{
    epaint::CornerRadius, Color32, FontData, FontDefinitions, FontFamily, Margin, Stroke,
    TextStyle, Vec2,
};

use crate::ui::themes::{set_pal, InterfaceFont, Palette};

/// Register only the active face set. Code keeps its fixed-width Latin face, while CJK
/// follows the selection. The unsubsetted WenKai remains available for user-entered names.
pub fn install_fonts(ctx: &egui::Context, selection: InterfaceFont) {
    type Face = (&'static str, &'static [u8]);
    const WENKAI: Face = (
        "LXGW WenKai",
        include_bytes!("../../../assets/fonts/LXGWWenKai-Regular.ttf"),
    );
    const SANS: Face = (
        "HIVE Sans CJK",
        include_bytes!("../../../assets/fonts/HiveSansCJK.otf"),
    );
    const SERIF: Face = (
        "HIVE Serif CJK",
        include_bytes!("../../../assets/fonts/HiveSerifCJK.otf"),
    );
    const XIAOWEI: Face = (
        "ZCOOL XiaoWei",
        include_bytes!("../../../assets/fonts/ZCOOLXiaoWei-Regular.ttf"),
    );
    const SANS_TEXT: Face = (
        "HIVE Sans Text",
        include_bytes!("../../../assets/fonts/HiveSansText.ttf"),
    );
    const SERIF_TEXT: Face = (
        "HIVE Serif Text",
        include_bytes!("../../../assets/fonts/HiveSerifText.ttf"),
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

    crate::ui::math::install_font(&mut fonts);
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
