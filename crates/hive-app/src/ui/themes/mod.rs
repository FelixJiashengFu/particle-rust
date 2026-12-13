//! Studio themes: what the scene is drawn on and the colour of every glass panel over it.
//!
//! Thirty themes in five groups, like the reading backgrounds of Yejian PDF: six studio themes
//! made for particles, and Yejian's own twenty-four (solid, gradient, texture, atmosphere) with
//! their names and colours. A theme is light or dark; the panels, text and controls follow it,
//! as Yejian's palette follows the polarity of its background. Accents and a custom backdrop
//! (any three colours, a glow and any pattern) make the rest.

mod catalog;
mod palette;
#[cfg(test)]
mod tests;

use egui::Color32;
use hive_gpu::{BackdropPattern, BackdropStyle};
use serde::{Deserialize, Serialize};

use crate::ui::i18n::{Msg, UiLang};

#[allow(unused_imports)]
pub use catalog::{find_theme, THEMES};
#[allow(unused_imports)]
pub use palette::{color32, luminance, pal, rgb, set_pal, Palette};

#[allow(clippy::too_many_arguments)]
pub(super) const fn t(
    id: &'static str,
    name: Msg,
    desc: Msg,
    group: ThemeGroup,
    dark: bool,
    stops: [u32; 3],
) -> ThemePreset {
    ThemePreset {
        id,
        name,
        desc,
        group,
        dark,
        stops,
        glow: (0, 0.0),
        pattern: BackdropPattern::None,
        pattern_color: (0, 0.0),
        accent: Accent::Auto,
    }
}

pub(super) const fn glow(mut p: ThemePreset, color: u32, strength: f32) -> ThemePreset {
    p.glow = (color, strength);
    p
}

pub(super) const fn pattern(
    mut p: ThemePreset,
    kind: BackdropPattern,
    color: u32,
    strength: f32,
) -> ThemePreset {
    p.pattern = kind;
    p.pattern_color = (color, strength);
    p
}

pub(super) const fn accent(mut p: ThemePreset, a: Accent) -> ThemePreset {
    p.accent = a;
    p
}

/// Groups of the theme picker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeGroup {
    Studio,
    Solid,
    Gradient,
    Texture,
    Atmosphere,
}

impl ThemeGroup {
    pub const ALL: [Self; 5] = [
        Self::Studio,
        Self::Solid,
        Self::Gradient,
        Self::Texture,
        Self::Atmosphere,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Studio => lang.tr(Msg::Studio),
            Self::Solid => lang.tr(Msg::ThemeGroupSolid),
            Self::Gradient => lang.tr(Msg::Gradient),
            Self::Texture => lang.tr(Msg::ThemeGroupTexture),
            Self::Atmosphere => lang.tr(Msg::Ambient),
        }
    }
}

/// Accent colour of controls, lenses and highlights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Accent {
    /// The theme's own accent.
    #[default]
    Auto,
    Blue,
    Vermilion,
    Jade,
    Amber,
    Violet,
    Rose,
    Graphite,
}

impl Accent {
    pub const ALL: [Self; 8] = [
        Self::Auto,
        Self::Blue,
        Self::Vermilion,
        Self::Jade,
        Self::Amber,
        Self::Violet,
        Self::Rose,
        Self::Graphite,
    ];

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::Auto => lang.tr(Msg::AccentThemeAuto),
            Self::Blue => lang.tr(Msg::GlassBlue),
            Self::Vermilion => lang.tr(Msg::Vermilion),
            Self::Jade => lang.tr(Msg::Jade),
            Self::Amber => lang.tr(Msg::Amber),
            Self::Violet => lang.tr(Msg::Violet),
            Self::Rose => lang.tr(Msg::Rose),
            Self::Graphite => lang.tr(Msg::ThemeGraphiteName),
        }
    }

    /// The accent on a dark and on a light theme (`Auto` falls back to blue).
    pub fn color(self, dark: bool) -> Color32 {
        let (d, l) = match self {
            Self::Auto | Self::Blue => ((110, 200, 255), (0, 84, 184)),
            Self::Vermilion => ((250, 134, 114), (166, 44, 30)),
            Self::Jade => ((84, 214, 168), (6, 102, 72)),
            Self::Amber => ((246, 188, 92), (136, 74, 6)),
            Self::Violet => ((188, 164, 255), (96, 58, 194)),
            Self::Rose => ((255, 140, 178), (170, 30, 86)),
            Self::Graphite => ((226, 230, 238), (52, 56, 64)),
        };
        let (r, g, b) = if dark { d } else { l };
        Color32::from_rgb(r, g, b)
    }
}

/// Overrides the light/dark polarity a theme gives the panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UiTone {
    #[default]
    Auto,
    Dark,
    Light,
}

/// The interface face is independent of the color theme and the math font.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceFont {
    #[default]
    WenKai,
    NotoSans,
    NotoSerif,
    XiaoWei,
}

impl InterfaceFont {
    pub const ALL: [Self; 4] = [Self::WenKai, Self::NotoSans, Self::NotoSerif, Self::XiaoWei];

    pub fn label(self, lang: UiLang) -> &'static str {
        match self {
            Self::WenKai => lang.tr(Msg::InterfaceFontWenkai),
            Self::NotoSans => lang.tr(Msg::InterfaceFontNotoSans),
            Self::NotoSerif => lang.tr(Msg::InterfaceFontNotoSerif),
            Self::XiaoWei => lang.tr(Msg::InterfaceFontXiaowei),
        }
    }
}

/// One built-in theme.
#[derive(Debug, Clone, Copy)]
pub struct ThemePreset {
    pub id: &'static str,
    pub name: Msg,
    pub desc: Msg,
    pub group: ThemeGroup,
    pub dark: bool,
    /// Top, middle, bottom (0xRRGGBB).
    pub stops: [u32; 3],
    pub glow: (u32, f32),
    pub pattern: BackdropPattern,
    pub pattern_color: (u32, f32),
    pub accent: Accent,
}

impl ThemePreset {
    pub const fn name(&self, lang: UiLang) -> &'static str {
        lang.tr(self.name)
    }

    pub const fn desc(&self, lang: UiLang) -> &'static str {
        lang.tr(self.desc)
    }
}

/// A backdrop the user composed (persisted).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CustomBackdrop {
    pub stops: [[f32; 3]; 3],
    pub glow: [f32; 4],
    /// Index into [`BackdropPattern::ALL`].
    pub pattern: u8,
    pub pattern_color: [f32; 4],
}

impl Default for CustomBackdrop {
    fn default() -> Self {
        Self::from_preset(&THEMES[0])
    }
}

impl CustomBackdrop {
    pub fn from_preset(p: &ThemePreset) -> Self {
        let pc = rgb(p.pattern_color.0);
        let g = rgb(p.glow.0);
        Self {
            stops: p.stops.map(rgb),
            glow: [g[0], g[1], g[2], p.glow.1],
            pattern: BackdropPattern::ALL
                .iter()
                .position(|k| *k == p.pattern)
                .unwrap_or(0) as u8,
            pattern_color: [pc[0], pc[1], pc[2], p.pattern_color.1],
        }
    }

    pub fn pattern_kind(&self) -> BackdropPattern {
        BackdropPattern::ALL
            .get(self.pattern as usize)
            .copied()
            .unwrap_or_default()
    }

    pub fn sanitized(mut self) -> Self {
        let unit = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        for s in &mut self.stops {
            *s = s.map(unit);
        }
        self.glow = self.glow.map(unit);
        self.pattern_color = self.pattern_color.map(unit);
        if self.pattern as usize >= BackdropPattern::ALL.len() {
            self.pattern = 0;
        }
        self
    }

    /// Light or dark, judged by the middle of the gradient.
    pub fn is_dark(&self) -> bool {
        luminance(self.stops[1]) < 0.35
    }
}

/// Everything the appearance settings decide (persisted).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppearanceState {
    pub interface_font: InterfaceFont,
    /// A built-in theme id, or `custom`.
    pub theme_id: String,
    pub accent: Accent,
    pub tone: UiTone,
    pub custom: CustomBackdrop,
    /// × the strength of textures and atmospheres.
    pub pattern_strength: f32,
    /// × the glow.
    pub glow_strength: f32,
}

impl Default for AppearanceState {
    fn default() -> Self {
        Self {
            interface_font: InterfaceFont::default(),
            theme_id: THEMES[0].id.to_string(),
            accent: Accent::Auto,
            tone: UiTone::Auto,
            custom: CustomBackdrop::default(),
            pattern_strength: 1.0,
            glow_strength: 1.0,
        }
    }
}

pub const CUSTOM_THEME_ID: &str = "custom";

impl AppearanceState {
    pub fn sanitized(mut self) -> Self {
        if self.theme_id != CUSTOM_THEME_ID && find_theme(&self.theme_id).is_none() {
            self.theme_id = THEMES[0].id.to_string();
        }
        self.custom = self.custom.sanitized();
        let fix = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 2.0)
            } else {
                1.0
            }
        };
        self.pattern_strength = fix(self.pattern_strength);
        self.glow_strength = fix(self.glow_strength);
        self
    }

    /// The backdrop the current theme draws (the custom one for `custom`).
    pub fn backdrop(&self) -> CustomBackdrop {
        match find_theme(&self.theme_id) {
            Some(p) if self.theme_id != CUSTOM_THEME_ID => CustomBackdrop::from_preset(p),
            _ => self.custom,
        }
    }

    /// Starts a custom theme from whatever is on screen now.
    pub fn begin_custom(&mut self) {
        if self.theme_id != CUSTOM_THEME_ID {
            self.custom = self.backdrop();
            self.theme_id = CUSTOM_THEME_ID.to_string();
        }
    }

    pub fn is_dark(&self) -> bool {
        match self.tone {
            UiTone::Dark => true,
            UiTone::Light => false,
            UiTone::Auto => match find_theme(&self.theme_id) {
                Some(p) if self.theme_id != CUSTOM_THEME_ID => p.dark,
                _ => self.custom.is_dark(),
            },
        }
    }

    fn theme_accent(&self) -> Accent {
        match (self.accent, find_theme(&self.theme_id)) {
            (Accent::Auto, Some(p)) => p.accent,
            (a, _) => a,
        }
    }

    /// The backdrop as the GPU draws it.
    pub fn backdrop_style(&self, pixels_per_point: f32) -> BackdropStyle {
        let b = self.backdrop();
        BackdropStyle {
            stops: b.stops,
            glow: [
                b.glow[0],
                b.glow[1],
                b.glow[2],
                (b.glow[3] * self.glow_strength).clamp(0.0, 1.0),
            ],
            glow_center: [0.5, 0.32],
            pattern: b.pattern_kind(),
            pattern_color: [
                b.pattern_color[0],
                b.pattern_color[1],
                b.pattern_color[2],
                (b.pattern_color[3] * self.pattern_strength).clamp(0.0, 1.0),
            ],
            pattern_scale: pixels_per_point.max(0.5),
            seed: 7,
        }
    }

    /// The colours of the interface on this theme.
    pub fn palette(&self) -> Palette {
        let dark = self.is_dark();
        let mid = self.backdrop().stops[1];
        Palette::new(dark, self.theme_accent().color(dark), mid)
    }
}
