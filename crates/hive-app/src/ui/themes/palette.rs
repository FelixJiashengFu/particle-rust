use std::cell::Cell;

use egui::Color32;

use super::AppearanceState;

pub fn rgb(hex: u32) -> [f32; 3] {
    [
        ((hex >> 16) & 0xFF) as f32 / 255.0,
        ((hex >> 8) & 0xFF) as f32 / 255.0,
        (hex & 0xFF) as f32 / 255.0,
    ]
}

pub fn color32(c: [f32; 3]) -> Color32 {
    let b = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgb(b(c[0]), b(c[1]), b(c[2]))
}

pub(super) fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Relative luminance of an sRGB colour (WCAG).
pub fn luminance(c: [f32; 3]) -> f32 {
    let lin = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2])
}

/// The colours of the interface: text, accents, washes and the panels' glass tint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Palette {
    pub dark: bool,
    pub text: Color32,
    pub text2: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub accent_dim: Color32,
    pub amber: Color32,
    pub amber_dim: Color32,
    pub emerald: Color32,
    pub emerald_dim: Color32,
    pub rose: Color32,
    pub rose_dim: Color32,
    /// Calibrated resting interactive control and card border (>= 3.0:1 against `panel_tint`).
    pub border: Color32,
    /// Calibrated hovered/open interactive control border (>= 3.0:1 against `panel_tint`).
    pub border_strong: Color32,
    /// Foreground/stroke color for active plot brushes (>= 4.5:1 against `panel_tint` and `brush_fill`).
    pub brush_fg: Color32,
    /// Translucent fill color for active plot brush bands and status badges.
    pub brush_fill: Color32,
    /// Six calibrated plot series line colors (>= 3.0:1 against `panel_tint`).
    pub plot_series: [Color32; 6],
    /// sRGB tint of panel glass, harmonised with the backdrop.
    pub panel_tint: [f32; 3],
    /// Popups and menus.
    pub window_fill: Color32,
    /// The window's clear colour (behind everything, rarely seen).
    pub clear: Color32,
}

impl Palette {
    pub fn new(dark: bool, accent: Color32, backdrop_mid: [f32; 3]) -> Self {
        let dim = |c: Color32, a: u8| Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), a);
        let backdrop_dark = luminance(backdrop_mid) < 0.35;
        if dark {
            let mix_weight = if backdrop_dark { 0.62 } else { 0.96 };
            let tint = mix3(backdrop_mid, [0.045, 0.055, 0.08], mix_weight);
            Self {
                dark,
                text: Color32::from_rgb(236, 241, 248),
                text2: Color32::from_rgb(172, 182, 198),
                muted: Color32::from_rgb(168, 178, 194),
                accent,
                accent_dim: dim(accent, 36),
                amber: Color32::from_rgb(255, 196, 92),
                amber_dim: Color32::from_rgba_unmultiplied(255, 196, 92, 34),
                emerald: Color32::from_rgb(72, 222, 160),
                emerald_dim: Color32::from_rgba_unmultiplied(72, 222, 160, 34),
                rose: Color32::from_rgb(255, 134, 152),
                rose_dim: Color32::from_rgba_unmultiplied(255, 134, 152, 34),
                border: Color32::from_rgba_premultiplied(104, 104, 104, 104),
                border_strong: Color32::from_rgba_premultiplied(140, 140, 140, 140),
                brush_fg: Color32::from_rgb(80, 232, 255),
                brush_fill: Color32::from_rgba_unmultiplied(64, 224, 255, 38),
                plot_series: [
                    Color32::from_rgb(56, 189, 248),
                    Color32::from_rgb(245, 158, 11),
                    Color32::from_rgb(52, 211, 153),
                    Color32::from_rgb(251, 113, 133),
                    Color32::from_rgb(192, 132, 252),
                    Color32::from_rgb(251, 146, 60),
                ],
                panel_tint: tint,
                window_fill: Color32::from_rgba_unmultiplied(
                    ((tint[0] * 255.0) as u8).saturating_add(6),
                    ((tint[1] * 255.0) as u8).saturating_add(8),
                    ((tint[2] * 255.0) as u8).saturating_add(12),
                    246,
                ),
                clear: color32(mix3(backdrop_mid, [0.0, 0.0, 0.0], 0.4)),
            }
        } else {
            let mix_weight = if !backdrop_dark { 0.72 } else { 0.98 };
            let tint = mix3(backdrop_mid, [0.985, 0.985, 0.99], mix_weight);
            Self {
                dark,
                text: Color32::from_rgb(29, 29, 31),
                text2: Color32::from_rgb(84, 84, 92),
                muted: Color32::from_rgb(88, 88, 96),
                accent,
                accent_dim: dim(accent, 24),
                amber: Color32::from_rgb(136, 74, 6),
                amber_dim: Color32::from_rgba_unmultiplied(136, 74, 6, 22),
                emerald: Color32::from_rgb(8, 106, 62),
                emerald_dim: Color32::from_rgba_unmultiplied(8, 106, 62, 22),
                rose: Color32::from_rgb(174, 32, 46),
                rose_dim: Color32::from_rgba_unmultiplied(174, 32, 46, 22),
                border: Color32::from_rgba_premultiplied(0, 0, 0, 118),
                border_strong: Color32::from_rgba_premultiplied(0, 0, 0, 148),
                brush_fg: Color32::from_rgb(0, 96, 128),
                brush_fill: Color32::from_rgba_unmultiplied(0, 128, 168, 34),
                plot_series: [
                    Color32::from_rgb(2, 108, 162),
                    Color32::from_rgb(176, 84, 0),
                    Color32::from_rgb(5, 122, 82),
                    Color32::from_rgb(186, 28, 62),
                    Color32::from_rgb(118, 46, 186),
                    Color32::from_rgb(162, 68, 12),
                ],
                panel_tint: tint,
                window_fill: Color32::from_rgba_unmultiplied(
                    (tint[0] * 255.0).min(250.0) as u8,
                    (tint[1] * 255.0).min(250.0) as u8,
                    (tint[2] * 255.0).min(252.0) as u8,
                    248,
                ),
                clear: color32(backdrop_mid),
            }
        }
    }

    /// A wash for controls on glass: white on dark themes, ink on light ones (premultiplied).
    pub fn wash(&self, alpha: u8) -> Color32 {
        if self.dark {
            Color32::from_rgba_premultiplied(alpha, alpha, alpha, alpha)
        } else {
            Color32::from_rgba_premultiplied(0, 0, 0, alpha)
        }
    }

    /// The strongest contrast: white on dark themes, near-black on light ones.
    pub fn strong(&self) -> Color32 {
        if self.dark {
            Color32::WHITE
        } else {
            Color32::from_rgb(10, 10, 12)
        }
    }
}

impl Default for Palette {
    fn default() -> Self {
        AppearanceState::default().palette()
    }
}

thread_local! {
    static CURRENT: Cell<Option<Palette>> = const { Cell::new(None) };
}

/// The palette of the frame being drawn.
pub fn pal() -> Palette {
    CURRENT.with(|c| c.get()).unwrap_or_default()
}

/// Sets the palette for the frames that follow.
pub fn set_pal(p: Palette) {
    CURRENT.with(|c| c.set(Some(p)));
}
