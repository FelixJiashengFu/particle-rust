//! The Appearance tab: thirty themes on painted swatch cards (filtered by group, as in Yejian
//! PDF's background picker), accents, light/dark panels, a custom backdrop and the glass.

mod editors;
mod swatches;
#[cfg(test)]
mod tests;

use egui::{Color32, RichText, ScrollArea, Sense, Slider, Stroke, Ui, Vec2};
use hive_gpu::BackdropPattern;

use crate::app_state::UiChromeState;
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{
    accent, border, border_strong, compact_button, labeled_row, section_header, strong,
    text_secondary, wash,
};
use crate::ui::themes::{
    find_theme, Accent, AppearanceState, CustomBackdrop, ThemeGroup, ThemePreset, UiTone,
    CUSTOM_THEME_ID, THEMES,
};

use editors::{custom_editor, glass_editor, notifications_editor};
use swatches::swatch_card;

/// The name of a pattern in the custom backdrop editor.
pub fn pattern_label(p: BackdropPattern, lang: UiLang) -> &'static str {
    use BackdropPattern as P;
    match p {
        P::None => lang.tr(Msg::None),
        P::Grid => lang.tr(Msg::Grid),
        P::Linen => lang.tr(Msg::Linen),
        P::PaperGrain => lang.tr(Msg::PatternPaperGrain),
        P::Marble => lang.tr(Msg::ThemeMarbleName),
        P::WoodDesk => lang.tr(Msg::Wood),
        P::Terrazzo => lang.tr(Msg::ThemeTerrazzoName),
        P::Charcoal => lang.tr(Msg::Charcoal),
        P::StarrySky => lang.tr(Msg::Stars),
        P::Candlelight => lang.tr(Msg::ThemeCandlelightName),
        P::RainWindow => lang.tr(Msg::Rain),
        P::Tundra => lang.tr(Msg::Mist),
        P::Sunset => lang.tr(Msg::ThemeSunsetName),
        P::BlankSpace => lang.tr(Msg::PatternBlankSpace),
    }
}

pub fn theme_name(t: &ThemePreset, lang: UiLang) -> &'static str {
    t.name(lang)
}

/// Renders the Appearance tab.
pub fn show_appearance_tab(
    ui: &mut Ui,
    appearance: &mut AppearanceState,
    chrome: &mut UiChromeState,
) {
    let lang = chrome.lang;
    ScrollArea::vertical()
        .id_salt("appearance_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            interface_font_section(ui, lang, appearance);
            theme_picker_section(ui, lang, appearance, &mut chrome.theme_filter);
            accent_and_panels_section(ui, lang, appearance);

            section_header(ui, lang.tr(Msg::CustomBackdrop));
            custom_editor(ui, lang, appearance);

            section_header(ui, lang.tr(Msg::LiquidGlass));
            glass_editor(
                ui,
                lang,
                &mut chrome.glass,
                &mut chrome.single_key_shortcuts,
            );

            section_header(ui, lang.tr(Msg::Notifications));
            notifications_editor(ui, lang, &mut chrome.toast_prefs);
            ui.add_space(8.0);
        });
}

fn interface_font_section(ui: &mut Ui, lang: UiLang, appearance: &mut AppearanceState) {
    section_header(ui, lang.tr(Msg::InterfaceFont));
    ui.horizontal_wrapped(|ui| {
        for face in super::themes::InterfaceFont::ALL {
            if ui
                .selectable_value(&mut appearance.interface_font, face, face.label(lang))
                .changed()
            {
                ui.ctx().request_repaint();
            }
        }
    });
    ui.label(
        RichText::new("粒子 · Particles · Частинки")
            .size(17.0)
            .color(strong()),
    );
    ui.add_space(4.0);
}

fn theme_picker_section(
    ui: &mut Ui,
    lang: UiLang,
    appearance: &mut AppearanceState,
    theme_filter: &mut Option<ThemeGroup>,
) {
    section_header(ui, lang.tr(Msg::ThemeBackdrop));
    filter_chips(ui, lang, theme_filter);
    ui.add_space(4.0);
    theme_grid(ui, lang, appearance, *theme_filter);

    ui.add_space(2.0);
    ui.horizontal(|ui| {
        let current = match find_theme(&appearance.theme_id) {
            Some(t) if appearance.theme_id != CUSTOM_THEME_ID => {
                format!("{} · {}", theme_name(t, lang), t.desc(lang))
            }
            _ => lang.tr(Msg::CustomBackdrop).to_string(),
        };
        ui.add(
            egui::Label::new(RichText::new(current).size(11.5).color(text_secondary())).truncate(),
        );
    });
    ui.horizontal(|ui| {
        let surprise_resp = compact_button(ui, lang.tr(Msg::SurpriseMe));
        glass::accessible_popover_text(ui, &surprise_resp, lang.tr(Msg::PickARandomBuiltInTheme));
        if surprise_resp.clicked() {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos() as usize)
                .unwrap_or(7);
            let cur = THEMES
                .iter()
                .position(|t| t.id == appearance.theme_id)
                .unwrap_or(0);
            // Never the same one twice in a row.
            let next = (cur + 1 + now % (THEMES.len() - 1)) % THEMES.len();
            appearance.theme_id = THEMES[next].id.to_string();
        }
        let reset_resp = compact_button(ui, lang.tr(Msg::ResetDefault));
        glass::accessible_popover_text(
            ui,
            &reset_resp,
            lang.tr(Msg::BackToDeepSpaceWithTheThemesAccent),
        );
        if reset_resp.clicked() {
            let custom = appearance.custom;
            let interface_font = appearance.interface_font;
            *appearance = AppearanceState {
                custom,
                interface_font,
                ..Default::default()
            };
        }
    });
}

fn accent_and_panels_section(ui: &mut Ui, lang: UiLang, appearance: &mut AppearanceState) {
    section_header(ui, lang.tr(Msg::AccentPanels));
    accent_row(ui, lang, appearance);
    ui.add_space(4.0);
    labeled_row(ui, lang.tr(Msg::Panels), |ui, label_id| {
        ui.horizontal_wrapped(|ui| {
            for (tone, label) in [
                (UiTone::Auto, lang.tr(Msg::Match)),
                (UiTone::Dark, lang.tr(Msg::Dark)),
                (UiTone::Light, lang.tr(Msg::Light)),
            ] {
                ui.selectable_value(&mut appearance.tone, tone, label)
                    .labelled_by(label_id);
            }
        });
    });
    labeled_row(ui, lang.tr(Msg::TextureStrength), |ui, label_id| {
        let resp = ui
            .add(Slider::new(&mut appearance.pattern_strength, 0.0..=2.0))
            .labelled_by(label_id);
        glass::accessible_popover_text(
            ui,
            &resp,
            lang.tr(Msg::HowStronglyTexturesAndAtmospheresShow),
        );
    });
    labeled_row(ui, lang.tr(Msg::GlowStrength), |ui, label_id| {
        ui.add(Slider::new(&mut appearance.glow_strength, 0.0..=2.0))
            .labelled_by(label_id);
    });
}

fn filter_chips(ui: &mut Ui, lang: UiLang, filter: &mut Option<ThemeGroup>) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
        let chip = |ui: &mut Ui, label: &str, on: bool| -> bool {
            let fg = if on { strong() } else { text_secondary() };
            let fill = if on {
                let a = accent();
                Color32::from_rgba_unmultiplied(a.r(), a.g(), a.b(), 70)
            } else {
                wash(10)
            };
            let resp = ui.add(
                egui::Button::new(RichText::new(label).size(12.0).color(fg))
                    .fill(fill)
                    .stroke(Stroke::new(1.0, if on { accent() } else { border() }))
                    .corner_radius(11),
            );
            glass::a11y_selected(&resp, egui::Role::Button, on, label);
            resp.clicked()
        };
        if chip(ui, lang.tr(Msg::All), filter.is_none()) {
            *filter = None;
        }
        for g in ThemeGroup::ALL {
            if chip(ui, g.label(lang), *filter == Some(g)) {
                *filter = Some(g);
            }
        }
    });
}

fn theme_grid(ui: &mut Ui, lang: UiLang, a: &mut AppearanceState, filter: Option<ThemeGroup>) {
    let themes: Vec<&ThemePreset> = THEMES
        .iter()
        .filter(|t| filter.is_none_or(|g| t.group == g))
        .collect();
    let cols = if ui.available_width() > 420.0 { 4 } else { 3 };
    let gap = 7.0;
    let w = ((ui.available_width() - gap * (cols as f32 - 1.0)) / cols as f32).max(60.0);
    let h = w * 0.52 + 22.0;
    for chunk in themes.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for t in chunk {
                let selected = a.theme_id == t.id;
                let backdrop = CustomBackdrop::from_preset(t);
                let resp = swatch_card(
                    ui,
                    Vec2::new(w, h),
                    &backdrop,
                    theme_name(t, lang),
                    t.dark,
                    selected,
                    t.group as usize * 31 + t.id.len(),
                );
                glass::accessible_popover_text_no_ring(ui, &resp, t.desc(lang));
                if resp.clicked() {
                    a.theme_id = t.id.to_string();
                }
            }
        });
        ui.add_space(gap - ui.spacing().item_spacing.y);
    }
    if filter.is_none() {
        ui.horizontal(|ui| {
            let selected = a.theme_id == CUSTOM_THEME_ID;
            let custom = a.custom;
            let resp = swatch_card(
                ui,
                Vec2::new(w, h),
                &custom,
                lang.tr(Msg::Custom),
                custom.is_dark(),
                selected,
                99,
            );
            glass::accessible_popover_text_no_ring(
                ui,
                &resp,
                lang.tr(Msg::TheBackdropYouEditBelow),
            );
            if resp.clicked() {
                a.theme_id = CUSTOM_THEME_ID.to_string();
            }
        });
    }
}

pub(super) fn accent_row(ui: &mut Ui, lang: UiLang, a: &mut AppearanceState) {
    let dark = a.is_dark();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
        for acc in Accent::ALL {
            let col = if acc == Accent::Auto {
                let theme_accent = find_theme(&a.theme_id)
                    .map(|t| t.accent)
                    .unwrap_or_default();
                theme_accent.color(dark)
            } else {
                acc.color(dark)
            };
            let label = acc.label(lang);
            let (rect, resp) = ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
            let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
            glass::accessible_popover_text_no_ring(ui, &resp, label);
            let p = ui.painter_at(rect.expand(4.0));
            let on = a.accent == acc;
            p.circle_filled(rect.center(), 8.5, col);
            if acc == Accent::Auto {
                p.text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "A",
                    egui::FontId::proportional(10.5),
                    if col.intensity() > 0.55 {
                        Color32::from_rgb(16, 18, 22)
                    } else {
                        Color32::WHITE
                    },
                );
            }
            if on {
                p.circle_stroke(rect.center(), 11.2, Stroke::new(2.0, col));
            } else if resp.hovered() {
                p.circle_stroke(rect.center(), 11.0, Stroke::new(1.0, border_strong()));
            }
            if resp.clicked() {
                a.accent = acc;
            }
            let selected_now = a.accent == acc;
            glass::a11y_selected(&resp, egui::Role::RadioButton, selected_now, label);
            glass::paint_focus_ring_circle(&p, &resp, rect.center(), 12.5);
        }
    });
}
