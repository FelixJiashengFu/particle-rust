use bytemuck::{Pod, Zeroable};

/// The kit designs its shading for a lens this many design units tall.
pub const GLASS_DESIGN_HEIGHT: f32 = 120.0;

/// The look of one glass surface. Lengths in design units unless they say px.
///
/// [`GlassMaterial::default`] is the kit's clear glass at rest; the named constructors are the
/// materials the studio uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassMaterial {
    /// Tint colour, sRGB in `0..=1`.
    pub tint: [f32; 3],
    /// How much of the tint covers what shows through (0 = clear, 1 = flat colour).
    pub tint_cover: f32,
    /// Frosted blur of what shows through: a gaussian deviation in physical px (0 = sharp).
    pub frost_px: f32,
    /// How much of the frost shows over the sharp bend (0..=1).
    pub frost_mix: f32,
    /// How far the rim bends what lies beneath (kit: 44).
    pub refraction: f32,
    /// Colour split along the bend (kit: 0.12).
    pub dispersion: f32,
    /// Magnification of the middle (kit: 0; the tabs lens magnifies).
    pub magnify: f32,
    /// Width of the bevel that shades the rim (kit: 50.4).
    pub bevel: f32,
    /// Light strength: 0 = flat liquid, 1 = full glass lighting.
    pub strength: f32,
    /// Multipliers of the rim light, fresnel, inner shading, top reflection and caustic (kit: 1).
    pub rim: f32,
    pub fresnel: f32,
    pub inner: f32,
    pub reflection: f32,
    pub caustic: f32,
    /// × the rim light's line width (kit: 1).
    pub rim_width: f32,
    /// Saturation of what shows through (kit: 1).
    pub saturation: f32,
    /// × how far in the bend reaches (kit: 1) and its falloff exponent (kit: 1.6).
    pub bend_depth: f32,
    pub bend_curve: f32,
    /// Blur of clear glass in its middle and at its rim, in mip levels (kit: 0.35, 2.2).
    pub clear_blur: [f32; 2],
    /// Drop shadow strength, softness and offset (kit at rest: 0.066, 20.4, 11).
    pub shadow: f32,
    pub shadow_softness: f32,
    pub shadow_offset: f32,
    /// A flat rim line just inside the edge: sRGB colour and opacity, and its width in px.
    pub line: [f32; 4],
    pub line_width_px: f32,
    /// How much the rim mirrors what surrounds the glass (0 = nothing, 1 = the kit's clear glass).
    pub mirror: f32,
}

impl Default for GlassMaterial {
    fn default() -> Self {
        Self {
            tint: [1.0, 1.0, 1.0],
            tint_cover: 0.0,
            frost_px: 0.0,
            frost_mix: 1.0,
            refraction: 44.0,
            dispersion: 0.12,
            magnify: 0.0,
            bevel: GLASS_DESIGN_HEIGHT * 0.42,
            strength: 1.0,
            rim: 1.0,
            fresnel: 1.0,
            inner: 1.0,
            reflection: 1.0,
            caustic: 1.0,
            rim_width: 1.0,
            saturation: 1.0,
            bend_depth: 1.0,
            bend_curve: 1.6,
            clear_blur: [0.35, 2.2],
            shadow: 0.066,
            shadow_softness: 20.4,
            shadow_offset: 11.0,
            line: [1.0, 1.0, 1.0, 0.0],
            line_width_px: 1.0,
            mirror: 1.0,
        }
    }
}

impl GlassMaterial {
    /// Dark frosted glass for large panels on a dark scene (the kit's dark card, with a white
    /// line just inside the rim).
    pub fn panel_dark() -> Self {
        Self {
            tint: [0.075, 0.09, 0.125],
            tint_cover: 0.58,
            frost_px: 16.0,
            refraction: 30.0,
            dispersion: 0.08,
            saturation: 1.45,
            shadow: 0.16,
            shadow_softness: 30.0,
            shadow_offset: 14.0,
            line: [1.0, 1.0, 1.0, 0.16],
            mirror: 0.85,
            ..Self::default()
        }
    }

    /// The floating dock and status pills: lighter frost, a little more of the scene shows.
    pub fn dock_dark() -> Self {
        Self {
            tint_cover: 0.46,
            frost_px: 11.0,
            refraction: 40.0,
            line: [1.0, 1.0, 1.0, 0.2],
            ..Self::panel_dark()
        }
    }

    /// Clear, slightly magnifying glass: the lens that travels between tabs.
    pub fn lens() -> Self {
        Self {
            tint: [0.72, 0.84, 1.0],
            tint_cover: 0.12,
            frost_px: 0.0,
            refraction: 44.0,
            dispersion: 0.12,
            magnify: 0.16,
            saturation: 1.25,
            shadow: 0.1,
            line: [1.0, 1.0, 1.0, 0.28],
            mirror: 1.0,
            ..Self::default()
        }
    }

    /// Glass in its own colour (an accent chip): no mirror, a flat tint thinning at the rim.
    pub fn tinted(rgb: [f32; 3], cover: f32) -> Self {
        Self {
            tint: rgb,
            tint_cover: cover.clamp(0.0, 1.0),
            frost_px: 6.0,
            mirror: 0.0,
            line: [1.0, 1.0, 1.0, 0.18],
            ..Self::default()
        }
    }

    /// The same glass with almost nothing of the scene showing through (accessibility). Frost and
    /// mirror would not show under such a tint, so they are skipped: this is also the cheap mode
    /// for weak GPUs.
    pub fn opaque(mut self) -> Self {
        self.tint_cover = self.tint_cover.max(0.94);
        self.mirror = 0.0;
        self.frost_px = 0.0;
        self
    }
}

/// The light of a press: centred `offset_px` from the shape's centre, `radius_px` wide.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassPress {
    pub offset_px: [f32; 2],
    pub radius_px: f32,
    /// 0 = none; LIGHT.strengthDark of the kit is 0.16, a press brings up to 1.
    pub amount: f32,
}

/// One glass surface of a frame, in physical pixels of the render target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassShape {
    /// `[min_x, min_y, max_x, max_y]` in physical px.
    pub rect: [f32; 4],
    /// Corner radius in physical px (clamped to a pill).
    pub radius: f32,
    pub material: GlassMaterial,
    pub press: Option<GlassPress>,
    /// Overall opacity, for fading a surface in and out.
    pub opacity: f32,
}

impl GlassShape {
    pub fn new(rect: [f32; 4], radius: f32, material: GlassMaterial) -> Self {
        Self {
            rect,
            radius,
            material,
            press: None,
            opacity: 1.0,
        }
    }

    /// Physical px per design unit: a shape's shorter side measured against the kit's 120-unit
    /// lens, between 16 and 96 points, so large panels keep a bevel of a button's proportions.
    pub fn unit(&self, pixels_per_point: f32) -> f32 {
        let ppp = finite_or(pixels_per_point, 1.0).max(0.25);
        let w = (self.rect[2] - self.rect[0]).abs();
        let h = (self.rect[3] - self.rect[1]).abs();
        finite_or(w.min(h), 0.0).clamp(16.0 * ppp, 96.0 * ppp) / GLASS_DESIGN_HEIGHT
    }

    /// Packs the shape for the shader.
    pub fn to_gpu(&self, pixels_per_point: f32) -> GlassShapeGpu {
        let m = &self.material;
        let unit = self.unit(pixels_per_point);
        let x0 = finite_or(self.rect[0].min(self.rect[2]), 0.0);
        let x1 = finite_or(self.rect[0].max(self.rect[2]), 0.0);
        let y0 = finite_or(self.rect[1].min(self.rect[3]), 0.0);
        let y1 = finite_or(self.rect[1].max(self.rect[3]), 0.0);
        let half = [((x1 - x0) * 0.5).max(0.5), ((y1 - y0) * 0.5).max(0.5)];
        let centre = [(x0 + x1) * 0.5, (y0 + y1) * 0.5];
        let radius = finite_or(self.radius, 0.0).clamp(0.0, half[0].min(half[1]));
        let strength = finite_or(m.strength, 1.0).clamp(0.0, 3.0);
        let shadow = finite_or(m.shadow, 0.0).max(0.0);
        let softness = finite_or(m.shadow_softness, 20.0).max(1.0);
        let offset = finite_or(m.shadow_offset, 0.0);
        let margin = if shadow > 0.0 {
            (offset.abs() * 1.6 + softness * 1.5) * unit + 16.0
        } else {
            2.0
        };
        let press = self.press.unwrap_or(GlassPress {
            offset_px: [0.0, 0.0],
            radius_px: 1.0,
            amount: 0.0,
        });
        GlassShapeGpu {
            rect: [centre[0], centre[1], half[0], half[1]],
            form: [radius, finite_or(m.bevel, 50.4).max(2.0), unit, margin],
            optics: [
                finite_or(m.refraction, 0.0),
                finite_or(m.dispersion, 0.0).max(0.0),
                finite_or(m.magnify, 0.0).max(0.0),
                finite_or(m.frost_px, 0.0).max(0.0),
            ],
            tint: [
                finite_or(m.tint[0], 1.0).clamp(0.0, 1.0),
                finite_or(m.tint[1], 1.0).clamp(0.0, 1.0),
                finite_or(m.tint[2], 1.0).clamp(0.0, 1.0),
                finite_or(m.tint_cover, 0.0).clamp(0.0, 1.0),
            ],
            look: [
                0.55 * strength * finite_or(m.rim, 1.0).max(0.0),
                0.02 * finite_or(m.fresnel, 1.0).max(0.0),
                0.1 * strength * finite_or(m.inner, 1.0).max(0.0),
                0.3 * strength * finite_or(m.reflection, 1.0).max(0.0),
            ],
            look2: [
                0.08 * strength * finite_or(m.caustic, 1.0).max(0.0),
                finite_or(m.saturation, 1.0).max(0.0),
                0.35 * finite_or(m.bend_depth, 1.0).max(0.05),
                finite_or(m.bend_curve, 1.6).max(0.05),
            ],
            shadow: [shadow * strength.max(0.25), softness, offset, 0.0],
            line: [
                finite_or(m.line[0], 1.0).clamp(0.0, 1.0),
                finite_or(m.line[1], 1.0).clamp(0.0, 1.0),
                finite_or(m.line[2], 1.0).clamp(0.0, 1.0),
                finite_or(m.line[3], 0.0).clamp(0.0, 1.0),
            ],
            press: [
                finite_or(press.offset_px[0], 0.0),
                finite_or(press.offset_px[1], 0.0),
                finite_or(press.radius_px, 1.0).max(1.0),
                finite_or(press.amount, 0.0).clamp(0.0, 1.0),
            ],
            extra: [
                finite_or(m.line_width_px, 0.0).max(0.0),
                finite_or(m.clear_blur[0], 0.0).max(0.0),
                finite_or(m.clear_blur[1], 0.0).max(0.0),
                0.02 * strength * finite_or(m.reflection, 1.0).max(0.0),
            ],
            misc: [
                finite_or(m.mirror, 0.0).clamp(0.0, 2.0),
                finite_or(m.frost_mix, 1.0).clamp(0.0, 1.0),
                finite_or(self.opacity, 1.0).clamp(0.0, 1.0),
                finite_or(m.rim_width, 1.0).max(0.05),
            ],
        }
    }
}

fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

/// One glass shape as `glass.wgsl` reads it (11 × `vec4<f32>`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GlassShapeGpu {
    pub rect: [f32; 4],
    pub form: [f32; 4],
    pub optics: [f32; 4],
    pub tint: [f32; 4],
    pub look: [f32; 4],
    pub look2: [f32; 4],
    pub shadow: [f32; 4],
    pub line: [f32; 4],
    pub press: [f32; 4],
    pub extra: [f32; 4],
    pub misc: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GlassGlobalsGpu {
    pub screen: [f32; 4],
    pub scene: [f32; 4],
    pub params: [f32; 4],
    pub surface: [f32; 4],
}

/// Where the scene lies on the render target, and how the frame is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassFrame {
    /// Render target size in physical px.
    pub target_px: [u32; 2],
    /// The scene texture's rect on the target: `[x, y, width, height]` in physical px.
    pub scene_rect_px: [f32; 4],
    /// Points to pixels, for sizing each shape's design unit.
    pub pixels_per_point: f32,
    /// Colour of the page where the scene is transparent (sRGB).
    pub surface: [f32; 3],
    /// Frost taps per pixel (8..=32; the kit takes 32).
    pub frost_taps: u32,
}
