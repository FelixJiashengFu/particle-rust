//! Liquid glass for the studio's egui interface.
//!
//! egui draws text and controls; the glass under them is drawn on the GPU by
//! [`hive_gpu::GlassCompositor`], in the same frame, under every egui layer. Widgets here record
//! the glass they need into a per-frame [`GlassLayer`] kept in egui's memory; the studio takes it
//! at the end of the frame and hands it to the scene paint callback.
//!
//! The look and the motion follow Liquid Glass UI (https://github.com/bilalgursen/liquid-glass,
//! MIT): a lens that travels to the chosen tab on a spring (`SPRINGS.slide`, ω 14, ζ 0.75) and
//! stretches as it goes (`SPRINGS.hoverX`, ω 17, ζ 0.42), the white light of a press on a
//! surface (`LIGHT`: 0.16 on a dark page, rising in about 0.24 s and fading in 0.42 s), and panels
//! of dark frosted glass with a thin white line inside the rim.

mod popover;
mod spring;
#[cfg(test)]
mod tests;
mod widgets;

use egui::{Id, Pos2, Rect};
use hive_gpu::{GlassMaterial, GlassPress, GlassShape};
use serde::{Deserialize, Serialize};

use crate::ui::themes::{pal, Palette};

#[allow(unused_imports)]
pub use popover::{
    accessible_popover, accessible_popover_text, accessible_popover_text_no_ring,
    accessible_popover_with_ring, focusable_label_popover, focusable_popover_group,
    focusable_truncated_label_popover,
};
#[allow(unused_imports)]
pub use spring::{
    press_light, spring, spring_kick, Spring, SPRING_PANEL, SPRING_SLIDE, SPRING_STRETCH,
};
#[allow(unused_imports)]
pub use widgets::{
    a11y_label, a11y_live_region, a11y_live_status, a11y_live_status_debounced, a11y_name,
    a11y_selected, card, floating, focus_ring_colors, hairline_v, icon_button, icon_button_labeled,
    lens_rail, lens_tabs, lerp_color, paint_focus_ring_circle, paint_focus_ring_rect,
    LIVE_STATUS_DEBOUNCE_SECS,
};

/// How the studio's glass looks (persisted between sessions).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlassPrefs {
    /// `false` = Reduce transparency: panels become nearly opaque.
    pub transparency: bool,
    /// × the frost blur of panels (0 = clear glass).
    pub frost: f32,
    /// How much of the dark tint covers panels (0.2..=0.95).
    pub tint: f32,
    /// × the rim bend.
    pub refraction: f32,
    /// How much the rim mirrors the particles next to it.
    pub mirror: f32,
    /// Frost taps per pixel (8..=32; fewer is faster on weak GPUs).
    pub frost_taps: u32,
    /// `false` = Reduce motion: every spring jumps to its target.
    pub motion: bool,
}

impl Default for GlassPrefs {
    fn default() -> Self {
        Self {
            transparency: true,
            frost: 1.0,
            tint: 0.86,
            refraction: 1.0,
            mirror: 0.55,
            frost_taps: 24,
            motion: true,
        }
    }
}

impl GlassPrefs {
    pub fn sanitized(mut self) -> Self {
        let fix =
            |v: f32, lo: f32, hi: f32, d: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
        let d = Self::default();
        self.frost = fix(self.frost, 0.0, 2.5, d.frost);
        self.tint = fix(self.tint, 0.2, 0.95, d.tint);
        self.refraction = fix(self.refraction, 0.0, 2.5, d.refraction);
        self.mirror = fix(self.mirror, 0.0, 1.5, d.mirror);
        self.frost_taps = self.frost_taps.clamp(8, 32);
        self
    }

    /// The material of a kind of glass under these preferences, in the current theme's colours.
    pub fn material(&self, kind: GlassKind) -> GlassMaterial {
        self.material_in(kind, &pal())
    }

    /// The material of a kind of glass on a given palette: panels take the theme's tint (dark or
    /// light glass, as Yejian PDF's panels follow their background), lenses lean to the accent.
    pub fn material_in(&self, kind: GlassKind, p: &Palette) -> GlassMaterial {
        let a = p.accent;
        let accent = [
            a.r() as f32 / 255.0,
            a.g() as f32 / 255.0,
            a.b() as f32 / 255.0,
        ];
        let lean = |w: f32| -> [f32; 3] {
            [
                accent[0] + (1.0 - accent[0]) * w,
                accent[1] + (1.0 - accent[1]) * w,
                accent[2] + (1.0 - accent[2]) * w,
            ]
        };
        let (cover_shift, line_alpha, shadow) = if p.dark {
            (0.0, 0.16, 0.16)
        } else {
            (0.03, 0.62, 0.2)
        };
        let panel = |cover: f32| {
            let mut m = GlassMaterial::panel_dark();
            m.tint = p.panel_tint;
            m.tint_cover = (cover + cover_shift).clamp(0.15, 0.97);
            m.line = [1.0, 1.0, 1.0, line_alpha];
            m.shadow = shadow;
            m
        };
        let mut m = match kind {
            GlassKind::Panel => panel(self.tint),
            GlassKind::Dock => {
                let mut m = panel((self.tint - 0.03).max(0.15));
                m.frost_px = GlassMaterial::dock_dark().frost_px;
                m.refraction = GlassMaterial::dock_dark().refraction;
                m.line[3] = (line_alpha + 0.04).min(1.0);
                m
            }
            GlassKind::Toast => panel((self.tint + 0.06).min(0.95)),
            GlassKind::Lens => {
                let mut m = GlassMaterial::lens();
                m.tint = lean(if p.dark { 0.55 } else { 0.8 });
                m.tint_cover = if p.dark { 0.14 } else { 0.42 };
                m.line = [1.0, 1.0, 1.0, if p.dark { 0.28 } else { 0.8 }];
                m
            }
            GlassKind::Highlight => GlassMaterial {
                tint: lean(if p.dark { 0.6 } else { 0.85 }),
                tint_cover: if p.dark { 0.24 } else { 0.5 },
                frost_px: 7.0,
                magnify: 0.0,
                line: [1.0, 1.0, 1.0, if p.dark { 0.28 } else { 0.8 }],
                ..GlassMaterial::lens()
            },
        };
        m.frost_px *= self.frost;
        m.refraction *= self.refraction;
        m.mirror = (m.mirror * self.mirror / 0.85).min(1.5);
        if !self.transparency {
            m = m.opaque();
        }
        m
    }
}

/// The kinds of glass the studio draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlassKind {
    /// Large frosted cards (sidebars, inspector, palette).
    Panel,
    /// Floating capsules: the dock, the tool rail, the status bar.
    Dock,
    /// Notifications.
    Toast,
    /// The clear lens that travels between tabs and tools.
    Lens,
    /// A frosted lens for the chosen row of a list, where text must stay easy to read.
    Highlight,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct GlassItem {
    rect: Rect,
    radius: f32,
    kind: GlassKind,
    opacity: f32,
    press: Option<(Pos2, f32)>,
    /// Lenses ride on the panels they sit in, whatever order they were recorded in.
    z: u8,
}

/// The glass of one frame, in points, in the order it is drawn (later on top).
#[derive(Debug, Clone, Default)]
pub struct GlassLayer {
    pub(super) items: Vec<GlassItem>,
}

impl GlassLayer {
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The shapes in physical pixels, ready for the compositor.
    pub fn to_shapes(&self, prefs: &GlassPrefs, pixels_per_point: f32) -> Vec<GlassShape> {
        let ppp = pixels_per_point.max(0.25);
        let mut items: Vec<&GlassItem> = self.items.iter().collect();
        items.sort_by_key(|it| it.z);
        items
            .into_iter()
            .filter(|it| it.opacity > 0.003 && it.rect.is_positive())
            .map(|it| {
                let r = it.rect;
                let mut shape = GlassShape::new(
                    [r.min.x * ppp, r.min.y * ppp, r.max.x * ppp, r.max.y * ppp],
                    it.radius * ppp,
                    prefs.material(it.kind),
                );
                shape.opacity = it.opacity.clamp(0.0, 1.0);
                if let Some((at, amount)) = it.press {
                    // LIGHT: as wide as 0.9 × the glass's longer side, 36..180 px.
                    let reach = (r.width().max(r.height()) * 0.9).clamp(36.0, 180.0);
                    shape.press = Some(GlassPress {
                        offset_px: [(at.x - r.center().x) * ppp, (at.y - r.center().y) * ppp],
                        radius_px: reach * ppp,
                        amount: amount.clamp(0.0, 1.0),
                    });
                }
                shape
            })
            .collect()
    }
}

fn layer_id() -> Id {
    Id::unique("hive_glass_layer")
}

fn prefs_id() -> Id {
    Id::unique("hive_glass_prefs")
}

/// Starts a frame: forgets last frame's glass and publishes the preferences to widgets.
pub fn begin_frame(ctx: &egui::Context, prefs: GlassPrefs) {
    ctx.data_mut(|d| {
        d.insert_temp(layer_id(), GlassLayer::default());
        d.insert_temp(prefs_id(), prefs);
    });
}

/// Takes the glass recorded this frame.
pub fn take_layer(ctx: &egui::Context) -> GlassLayer {
    ctx.data_mut(|d| d.remove_temp::<GlassLayer>(layer_id()))
        .unwrap_or_default()
}

pub fn prefs(ctx: &egui::Context) -> GlassPrefs {
    ctx.data(|d| d.get_temp::<GlassPrefs>(prefs_id()))
        .unwrap_or_default()
}

/// Records a glass surface (points).
pub fn push(ctx: &egui::Context, rect: Rect, radius: f32, kind: GlassKind, opacity: f32) {
    push_lit(ctx, rect, radius, kind, opacity, None);
}

/// Records a glass surface lit by a press at `press.0` with strength `press.1`.
pub fn push_lit(
    ctx: &egui::Context,
    rect: Rect,
    radius: f32,
    kind: GlassKind,
    opacity: f32,
    press: Option<(Pos2, f32)>,
) {
    let item = GlassItem {
        rect,
        radius,
        kind,
        opacity,
        press: press.filter(|(_, a)| *a > 0.002),
        z: match kind {
            GlassKind::Lens | GlassKind::Highlight => 1,
            _ => 0,
        },
    };
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<GlassLayer>(layer_id())
            .items
            .push(item)
    });
}
