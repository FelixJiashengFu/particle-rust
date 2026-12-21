mod backdrop;
mod gpu_structs;
#[cfg(test)]
mod tests;
mod visual;

pub use backdrop::{BackdropPattern, BackdropStyle, SceneBackground};
pub use gpu_structs::{
    BackgroundUniformsGpu, BondInstanceGpu, CameraUniformsGpu, DrawIndirectArgsGpu, LineVertexGpu,
    SwBondGpu, ThermoStateGpu, TrailMetaGpu, TrailUniformsGpu, VisualUniformsGpu,
};
pub use hive_core::GpuStatsOut;
pub use visual::{PlotBrushMode, ScalarFilterMode, VisualOptions};

/// Maximum number of GPU-extracted bonds per frame.
pub const MAX_GPU_BONDS: u32 = 262_144;

/// Maximum number of particles tracked in the GPU trail ring buffer.
pub const MAX_TRAIL_PARTICLES: u32 = 8_192;

/// Number of history position slots per particle in the GPU trail ring buffer.
pub const TRAIL_RING_SLOTS: u32 = 128;

/// Maximum number of precomputed Stillinger-Weber neighbors stored per particle on the GPU.
/// Particles exceeding this count fall back to spatial-grid scanning without truncation.
pub const SW_MAX_BONDS_PER_PARTICLE: usize = 32;

/// 7 supported particle coloring modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum ColorMode {
    #[default]
    Type = 0,
    Speed = 1,
    Force = 2,
    PotentialEnergy = 3,
    Neighbors = 4,
    Cluster = 5,
    OrderParam = 6,
}

impl ColorMode {
    pub const ALL: [Self; 7] = [
        Self::Type,
        Self::Speed,
        Self::Force,
        Self::PotentialEnergy,
        Self::Neighbors,
        Self::Cluster,
        Self::OrderParam,
    ];

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Type => "Species Type",
            Self::Speed => "Speed |v|",
            Self::Force => "Force |F|",
            Self::PotentialEnergy => "Potential Energy",
            Self::Neighbors => "Local Neighbors",
            Self::Cluster => "Cluster ID",
            Self::OrderParam => "Order Parameter",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "type" | "species" => Some(Self::Type),
            "speed" | "velocity" => Some(Self::Speed),
            "force" => Some(Self::Force),
            "energy" | "pe" | "potentialenergy" | "potential_energy" => Some(Self::PotentialEnergy),
            "neighbors" | "coord" | "coordination" => Some(Self::Neighbors),
            "cluster" | "clusters" => Some(Self::Cluster),
            "order" | "orderparam" | "order_param" => Some(Self::OrderParam),
            _ => None,
        }
    }
}

/// 6 scientific colormaps implemented identically on CPU (legend) and GPU (WGSL).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Colormap {
    #[default]
    Inferno = 0,
    Viridis = 1,
    Plasma = 2,
    Magma = 3,
    Turbo = 4,
    Coolwarm = 5,
}

impl Colormap {
    pub const ALL: [Self; 6] = [
        Self::Inferno,
        Self::Viridis,
        Self::Plasma,
        Self::Magma,
        Self::Turbo,
        Self::Coolwarm,
    ];

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Inferno => "Inferno",
            Self::Viridis => "Viridis",
            Self::Plasma => "Plasma",
            Self::Magma => "Magma",
            Self::Turbo => "Turbo",
            Self::Coolwarm => "Coolwarm",
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "inferno" => Some(Self::Inferno),
            "viridis" => Some(Self::Viridis),
            "plasma" => Some(Self::Plasma),
            "magma" => Some(Self::Magma),
            "turbo" => Some(Self::Turbo),
            "coolwarm" => Some(Self::Coolwarm),
            _ => None,
        }
    }

    /// Evaluates the sRGB color at `t in [0, 1]` using the same polynomial/stop ramps as WGSL.
    pub fn sample_rgb(self, t: f32) -> [f32; 3] {
        let x = t.clamp(0.0, 1.0);
        let stops: &[[f32; 3]] = match self {
            Self::Inferno => &crate::shader_data::INFERNO_STOPS,
            Self::Viridis => &crate::shader_data::VIRIDIS_STOPS,
            Self::Plasma => &crate::shader_data::PLASMA_STOPS,
            Self::Magma => &crate::shader_data::MAGMA_STOPS,
            Self::Turbo => &crate::shader_data::TURBO_STOPS,
            Self::Coolwarm => &crate::shader_data::COOLWARM_STOPS,
        };
        let n = (stops.len() - 1) as f32;
        let scaled = x * n;
        let idx = (scaled.floor() as usize).min(stops.len() - 2);
        let frac = scaled - idx as f32;
        let a = stops[idx];
        let b = stops[idx + 1];
        [
            a[0] + (b[0] - a[0]) * frac,
            a[1] + (b[1] - a[1]) * frac,
            a[2] + (b[2] - a[2]) * frac,
        ]
    }
}

/// Interactive mouse brush mode applied during physics steps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum BrushMode {
    #[default]
    Off = 0,
    Attract = 1,
    Repel = 2,
    Vortex = 3,
    Heat = 4,
    Freeze = 5,
}

impl BrushMode {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Active interactive mouse brush state uploaded to GPU uniforms.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BrushState {
    pub mode: BrushMode,
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub radius: f32,
    pub strength: f32,
}

/// Visual preview ring for the interactive brush in the 3D/2D viewport.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BrushPreview {
    pub active: bool,
    pub mode: BrushMode,
    pub position: [f32; 3],
    pub radius: f32,
    pub strength: f32,
}
