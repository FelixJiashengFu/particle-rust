/// What the scene is drawn on.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SceneBackground {
    /// One flat colour: `VisualOptions::background_color`.
    #[default]
    Solid,
    /// A vertical gradient from `top` to `VisualOptions::background_color`, with a soft radial
    /// glow (`glow` rgb, `glow[3]` = strength) near the upper middle. Gives liquid glass panels
    /// something to bend even where there are no particles.
    Gradient { top: [f32; 3], glow: [f32; 4] },
    /// A themed backdrop: three gradient stops, a glow and a procedural pattern.
    Styled(BackdropStyle),
}

/// A procedural texture or atmosphere over a styled backdrop (`background.wgsl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum BackdropPattern {
    #[default]
    None = 0,
    Grid = 1,
    Linen = 2,
    PaperGrain = 3,
    Marble = 4,
    WoodDesk = 5,
    Terrazzo = 6,
    Charcoal = 7,
    StarrySky = 8,
    Candlelight = 9,
    RainWindow = 10,
    Tundra = 11,
    Sunset = 12,
    BlankSpace = 13,
}

impl BackdropPattern {
    pub const ALL: [Self; 14] = [
        Self::None,
        Self::Grid,
        Self::Linen,
        Self::PaperGrain,
        Self::Marble,
        Self::WoodDesk,
        Self::Terrazzo,
        Self::Charcoal,
        Self::StarrySky,
        Self::Candlelight,
        Self::RainWindow,
        Self::Tundra,
        Self::Sunset,
        Self::BlankSpace,
    ];
}

/// A themed scene backdrop. Colours are sRGB in `0..=1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackdropStyle {
    /// Top, middle and bottom of the vertical gradient.
    pub stops: [[f32; 3]; 3],
    /// Radial glow colour and strength, and its centre in uv (y down).
    pub glow: [f32; 4],
    pub glow_center: [f32; 2],
    pub pattern: BackdropPattern,
    /// Pattern colour and strength (`0..=1`).
    pub pattern_color: [f32; 4],
    /// Physical pixels per pattern unit (the window's pixels per point keeps textures the same
    /// size on every display).
    pub pattern_scale: f32,
    pub seed: u32,
}

impl Default for BackdropStyle {
    fn default() -> Self {
        Self {
            stops: [
                [0.075, 0.105, 0.17],
                [0.05, 0.07, 0.11],
                [0.03, 0.04, 0.062],
            ],
            glow: [0.16, 0.42, 0.62, 0.22],
            glow_center: [0.5, 0.32],
            pattern: BackdropPattern::None,
            pattern_color: [1.0, 1.0, 1.0, 0.0],
            pattern_scale: 1.0,
            seed: 7,
        }
    }
}

impl SceneBackground {
    /// The studio's default backdrop: deep navy fading to near-black with a faint teal glow.
    pub fn studio() -> Self {
        Self::Gradient {
            top: [0.075, 0.105, 0.17],
            glow: [0.16, 0.42, 0.62, 0.22],
        }
    }
}
