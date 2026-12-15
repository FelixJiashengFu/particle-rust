use bytemuck::{Pod, Zeroable};

pub use hive_core::GpuStatsOut;

/// Maximum number of GPU-extracted bonds per frame.
pub const MAX_GPU_BONDS: u32 = 262_144;

/// Maximum number of particles tracked in the GPU trail ring buffer.
pub const MAX_TRAIL_PARTICLES: u32 = 8_192;

/// Number of history position slots per particle in the GPU trail ring buffer.
pub const TRAIL_RING_SLOTS: u32 = 128;

/// Maximum number of precomputed Stillinger-Weber neighbors stored per particle on the GPU.
/// Particles exceeding this count fall back to spatial-grid scanning without truncation.
pub const SW_MAX_BONDS_PER_PARTICLE: usize = 32;

/// 32-byte precomputed Stillinger-Weber neighbor bond record shared with `sw_three_body.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SwBondGpu {
    /// `[u_hat.x, u_hat.y, u_hat.z, inv_r]` where `u = pos_j - pos_i`.
    pub u_hat_inv_r: [f32; 4],
    pub exp_term: f32,
    pub alpha: f32,
    pub neighbor_idx: u32,
    pub type_j: u32,
}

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

/// How particles outside the locked scalar range are treated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum ScalarFilterMode {
    #[default]
    Off = 0,
    Hide = 1,
    Dim = 2,
}

impl ScalarFilterMode {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Active 2D analytics plot brush mode forwarded to the GPU shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum PlotBrushMode {
    #[default]
    None = 0,
    /// Highlight particles whose speed `|v|` lies in `[plot_brush_min, plot_brush_max]`.
    Speed = 1,
    /// Highlight particles whose cluster ID lies in `[plot_brush_min as u32, plot_brush_max as u32]`.
    ClusterIdRange = 2,
    /// Highlight particles whose X coordinate lies in `[plot_brush_min, plot_brush_max]`.
    PosX = 3,
    /// Highlight particles whose Y coordinate lies in `[plot_brush_min, plot_brush_max]`.
    PosY = 4,
    /// Highlight particles whose Z coordinate lies in `[plot_brush_min, plot_brush_max]`.
    PosZ = 5,
}

impl PlotBrushMode {
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

/// Visual configuration passed to `SceneRenderer::render_to_offscreen` and `render_to_png`.
#[derive(Debug, Clone, PartialEq)]
pub struct VisualOptions {
    pub color_mode: ColorMode,
    pub colormap: Colormap,
    pub sphere_scale: f32,
    pub bond_radius_scale: f32,
    pub show_bonds: bool,
    pub show_box: bool,
    pub show_grid: bool,
    pub show_hidden_sites: bool,
    pub show_trails: bool,
    pub trail_length: u32,
    pub ambient: f32,
    pub fog_strength: f32,
    pub background_color: [f32; 4],
    pub background: SceneBackground,
    pub selected_orig_id: Option<u32>,
    pub brush_preview: Option<BrushPreview>,
    pub color_range_min: Option<f32>,
    pub color_range_max: Option<f32>,
    /// 64-bit species visibility bitmask (bit `i` = 1 means species `i` is visible).
    pub species_visibility_mask: u64,
    /// Filtering behavior for particles outside `[scalar_filter_min, scalar_filter_max]`.
    pub scalar_filter_mode: ScalarFilterMode,
    /// Scalar metric evaluated by the independent scalar filter (`Speed`, `Force`,
    /// `PotentialEnergy`, `Neighbors`, or `OrderParam`).
    pub scalar_filter_metric: ColorMode,
    pub scalar_filter_min: f32,
    pub scalar_filter_max: f32,
    /// Hide DBSCAN noise particles (`cluster_id == u32::MAX`).
    pub hide_cluster_noise: bool,
    /// If `Some(cid)`, show only particles belonging to cluster `cid`.
    pub isolate_cluster_id: Option<u32>,
    /// Bitmask of active axis-aligned slab slices (bit 0 = X, bit 1 = Y, bit 2 = Z).
    pub slab_axis_mask: u32,
    pub slab_min: [f32; 3],
    pub slab_max: [f32; 3],
    /// Active 2D-to-3D plot brush mode and inclusive range `[plot_brush_min, plot_brush_max]`.
    pub plot_brush_mode: PlotBrushMode,
    pub plot_brush_min: f32,
    pub plot_brush_max: f32,
}

impl VisualOptions {
    /// Returns whether species `tid` is visible under `species_visibility_mask`.
    pub fn is_species_visible(&self, tid: usize) -> bool {
        if tid >= 64 {
            true
        } else {
            ((self.species_visibility_mask >> tid) & 1) != 0
        }
    }

    /// Returns whether world position `pos` lies inside all enabled slab slice intervals.
    pub fn is_in_slab(&self, pos: [f32; 3]) -> bool {
        if (self.slab_axis_mask & 1) != 0
            && (pos[0] < self.slab_min[0] || pos[0] > self.slab_max[0])
        {
            return false;
        }
        if (self.slab_axis_mask & 2) != 0
            && (pos[1] < self.slab_min[1] || pos[1] > self.slab_max[1])
        {
            return false;
        }
        if (self.slab_axis_mask & 4) != 0
            && (pos[2] < self.slab_min[2] || pos[2] > self.slab_max[2])
        {
            return false;
        }
        true
    }

    /// Unified CPU visibility predicate matching the GPU culling rules in `color_and_bonds.wgsl`,
    /// `impostor_sphere.wgsl`, and `extract_bonds.wgsl`.
    ///
    /// Checks species mask, zero-radius hidden sites, slab slice bounds, cluster noise/isolation,
    /// and `ScalarFilterMode::Hide` (including optional per-particle `order_param` lookup).
    pub fn is_particle_visible(
        &self,
        snapshot: &hive_core::ParticleSnapshot,
        idx: usize,
        order_param: Option<f32>,
    ) -> bool {
        self.is_particle_visible_with_clusters(snapshot, idx, order_param, None)
    }

    /// A fresh DBSCAN upload can be newer than the snapshot used for picking.
    pub fn is_particle_visible_with_clusters(
        &self,
        snapshot: &hive_core::ParticleSnapshot,
        idx: usize,
        order_param: Option<f32>,
        clusters_by_orig_id: Option<&[i32]>,
    ) -> bool {
        if idx >= snapshot.positions.len() {
            return false;
        }
        let tid = snapshot.types.get(idx).copied().unwrap_or(0) as usize;
        if !self.is_species_visible(tid) {
            return false;
        }
        let raw_r = snapshot.species_radii.get(tid).copied().unwrap_or(1.0);
        let r = if raw_r <= 0.0 {
            if self.show_hidden_sites {
                0.35 * self.sphere_scale
            } else {
                return false;
            }
        } else {
            raw_r * self.sphere_scale
        };
        if r <= 1e-5 {
            return false;
        }
        if !self.is_in_slab(snapshot.positions[idx]) {
            return false;
        }
        if self.hide_cluster_noise || self.isolate_cluster_id.is_some() {
            let cid = Self::resolved_cluster_id(snapshot, idx, clusters_by_orig_id);
            if (self.hide_cluster_noise && cid == u32::MAX)
                || self.isolate_cluster_id.is_some_and(|iso| cid != iso)
            {
                return false;
            }
        }
        if self.scalar_filter_mode == ScalarFilterMode::Hide {
            let val =
                Self::scalar_metric_value(snapshot, idx, self.scalar_filter_metric, order_param);
            if val < self.scalar_filter_min || val > self.scalar_filter_max {
                return false;
            }
        }
        true
    }

    fn resolved_cluster_id(
        snapshot: &hive_core::ParticleSnapshot,
        idx: usize,
        clusters_by_orig_id: Option<&[i32]>,
    ) -> u32 {
        clusters_by_orig_id
            .and_then(|ids| ids.get(*snapshot.orig_ids.get(idx)? as usize))
            .map(|&id| if id < 0 { u32::MAX } else { id as u32 })
            .or_else(|| snapshot.cluster_ids.as_ref()?.get(idx).copied())
            .unwrap_or(u32::MAX)
    }

    fn scalar_metric_value(
        snapshot: &hive_core::ParticleSnapshot,
        idx: usize,
        metric: ColorMode,
        order_param: Option<f32>,
    ) -> f32 {
        match metric {
            ColorMode::Speed => {
                let v = snapshot.velocities.get(idx).copied().unwrap_or([0.0; 3]);
                (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
            }
            ColorMode::Force => {
                let f = snapshot.forces.get(idx).copied().unwrap_or([0.0; 3]);
                (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt()
            }
            ColorMode::PotentialEnergy => {
                snapshot.potential_energies.get(idx).copied().unwrap_or(0.0)
            }
            ColorMode::Neighbors => snapshot.local_counts.get(idx).copied().unwrap_or(0.0),
            ColorMode::OrderParam => order_param.unwrap_or(0.0),
            ColorMode::Type | ColorMode::Cluster => 0.0,
        }
    }

    /// CPU plot-brush predicate mirroring `matches_plot_brush` in `common/visibility.wgsl`.
    pub fn matches_plot_brush(
        &self,
        snapshot: &hive_core::ParticleSnapshot,
        idx: usize,
        clusters_by_orig_id: Option<&[i32]>,
    ) -> bool {
        if idx >= snapshot.positions.len() {
            return false;
        }
        let bmin = self.plot_brush_min;
        let bmax = self.plot_brush_max;
        match self.plot_brush_mode {
            PlotBrushMode::None => false,
            PlotBrushMode::Speed => {
                let v = snapshot.velocities.get(idx).copied().unwrap_or([0.0; 3]);
                let spd = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                spd >= bmin && spd <= bmax
            }
            PlotBrushMode::ClusterIdRange => {
                let cid = Self::resolved_cluster_id(snapshot, idx, clusters_by_orig_id);
                if cid == u32::MAX || bmin > bmax {
                    return false;
                }
                let cid_f = cid as f32;
                cid_f >= bmin && cid_f <= bmax
            }
            PlotBrushMode::PosX => {
                let x = snapshot.positions[idx][0];
                x >= bmin && x <= bmax
            }
            PlotBrushMode::PosY => {
                let y = snapshot.positions[idx][1];
                y >= bmin && y <= bmax
            }
            PlotBrushMode::PosZ => {
                let z = snapshot.positions[idx][2];
                z >= bmin && z <= bmax
            }
        }
    }

    /// Unified active-selection predicate for subset exports and quantitative selection counts.
    ///
    /// Requires the particle to be visible (`is_particle_visible_with_clusters`), excludes
    /// out-of-range particles when `ScalarFilterMode::Dim` is active, and requires matching the
    /// active linked plot brush when `plot_brush_mode != PlotBrushMode::None`.
    pub fn matches_active_selection(
        &self,
        snapshot: &hive_core::ParticleSnapshot,
        idx: usize,
        order_param: Option<f32>,
        clusters_by_orig_id: Option<&[i32]>,
    ) -> bool {
        if !self.is_particle_visible_with_clusters(snapshot, idx, order_param, clusters_by_orig_id)
        {
            return false;
        }
        if self.scalar_filter_mode == ScalarFilterMode::Dim {
            let val =
                Self::scalar_metric_value(snapshot, idx, self.scalar_filter_metric, order_param);
            if val < self.scalar_filter_min || val > self.scalar_filter_max {
                return false;
            }
        }
        self.plot_brush_mode == PlotBrushMode::None
            || self.matches_plot_brush(snapshot, idx, clusters_by_orig_id)
    }
}

impl Default for VisualOptions {
    fn default() -> Self {
        Self {
            color_mode: ColorMode::Type,
            colormap: Colormap::Inferno,
            sphere_scale: 1.0,
            bond_radius_scale: 1.0,
            show_bonds: true,
            show_box: true,
            show_grid: false,
            show_hidden_sites: false,
            show_trails: false,
            trail_length: 24,
            ambient: 0.24,
            fog_strength: 0.16,
            background_color: [0.035, 0.045, 0.068, 1.0],
            background: SceneBackground::Solid,
            selected_orig_id: None,
            brush_preview: None,
            color_range_min: None,
            color_range_max: None,
            species_visibility_mask: u64::MAX,
            scalar_filter_mode: ScalarFilterMode::Off,
            scalar_filter_metric: ColorMode::Speed,
            scalar_filter_min: 0.0,
            scalar_filter_max: 1.0,
            hide_cluster_noise: false,
            isolate_cluster_id: None,
            slab_axis_mask: 0,
            slab_min: [0.0, 0.0, 0.0],
            slab_max: [f32::MAX, f32::MAX, f32::MAX],
            plot_brush_mode: PlotBrushMode::None,
            plot_brush_min: 0.0,
            plot_brush_max: 0.0,
        }
    }
}

/// 144-byte GPU uniform struct for coloring, filtering, slab slicing, plot brushing,
/// bond extraction, and fragment shading.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct VisualUniformsGpu {
    /// `[color_mode, colormap, show_bonds, show_hidden_sites]`
    pub modes: [u32; 4],
    /// `[selected_orig_id, has_selected, max_bonds, 0]`
    pub select_meta: [u32; 4],
    /// `[color_min, color_max, use_manual_range (0/1), bond_radius_scale]`
    pub range_params: [f32; 4],
    /// `[ambient, fog_strength, sphere_scale, cam_distance]`
    pub lighting: [f32; 4],
    /// `[r, g, b, a]` in sRGB 0..1
    pub bg_color: [f32; 4],
    /// `[species_mask_lo, species_mask_hi, filter_flags, isolate_cluster_id]`
    /// `filter_flags` layout:
    /// - bits `0..2`: `scalar_filter_mode` (0 = off, 1 = hide, 2 = dim)
    /// - bit `2`: `hide_cluster_noise`
    /// - bit `3`: `has_isolate_cluster`
    /// - bits `4..7`: `slab_axis_mask` (bit 4 = X, bit 5 = Y, bit 6 = Z)
    /// - bits `8..12`: `plot_brush_mode`
    /// - bits `12..16`: `scalar_filter_metric` (`ColorMode` discriminant)
    pub filter_meta: [u32; 4],
    /// `[scalar_filter_min, scalar_filter_max, plot_brush_min, plot_brush_max]`
    pub filter_bounds: [f32; 4],
    /// `[slab_min_x, slab_min_y, slab_min_z, 0.0]`
    pub slab_min: [f32; 4],
    /// `[slab_max_x, slab_max_y, slab_max_z, 0.0]`
    pub slab_max: [f32; 4],
}

impl VisualUniformsGpu {
    /// Packs `VisualOptions` and camera distance into the 16-byte-aligned GPU uniform buffer.
    pub fn from_options(visual: &VisualOptions, cam_distance: f32) -> Self {
        let use_manual = visual.color_range_min.is_some() && visual.color_range_max.is_some();
        let species_lo = visual.species_visibility_mask as u32;
        let species_hi = (visual.species_visibility_mask >> 32) as u32;
        let filter_flags = (visual.scalar_filter_mode.as_u32() & 0x3)
            | (u32::from(visual.hide_cluster_noise) << 2)
            | (u32::from(visual.isolate_cluster_id.is_some()) << 3)
            | ((visual.slab_axis_mask & 0x7) << 4)
            | ((visual.plot_brush_mode.as_u32() & 0xF) << 8)
            | ((visual.scalar_filter_metric.as_u32() & 0xF) << 12);
        Self {
            modes: [
                visual.color_mode.as_u32(),
                visual.colormap.as_u32(),
                u32::from(visual.show_bonds),
                u32::from(visual.show_hidden_sites),
            ],
            select_meta: [
                visual.selected_orig_id.unwrap_or(u32::MAX),
                u32::from(visual.selected_orig_id.is_some()),
                MAX_GPU_BONDS,
                0,
            ],
            range_params: [
                visual.color_range_min.unwrap_or(0.0),
                visual.color_range_max.unwrap_or(1.0),
                if use_manual { 1.0 } else { 0.0 },
                visual.bond_radius_scale.max(0.1),
            ],
            lighting: [
                visual.ambient,
                visual.fog_strength,
                visual.sphere_scale.max(0.05),
                cam_distance.max(1.0),
            ],
            bg_color: visual.background_color,
            filter_meta: [
                species_lo,
                species_hi,
                filter_flags,
                visual.isolate_cluster_id.unwrap_or(u32::MAX),
            ],
            filter_bounds: [
                visual.scalar_filter_min,
                visual.scalar_filter_max,
                visual.plot_brush_min,
                visual.plot_brush_max,
            ],
            slab_min: [
                visual.slab_min[0],
                visual.slab_min[1],
                visual.slab_min[2],
                0.0,
            ],
            slab_max: [
                visual.slab_max[0],
                visual.slab_max[1],
                visual.slab_max[2],
                0.0,
            ],
        }
    }
}

/// 336-byte GPU camera uniform struct shared across sphere, bond, and line render passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CameraUniformsGpu {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    /// `[eye_x, eye_y, eye_z, is_ortho (0/1)]`
    pub cam_pos: [f32; 4],
    /// `[right_x, right_y, right_z, ortho_half_height]`
    pub cam_right: [f32; 4],
    /// `[up_x, up_y, up_z, aspect]`
    pub cam_up: [f32; 4],
    /// `[fwd_x, fwd_y, fwd_z, sphere_scale]`
    pub cam_forward: [f32; 4],
    /// `[width, height, near, far]`
    pub viewport: [f32; 4],
}

/// 48-byte instanced GPU bond segment generated by `color_and_bonds.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BondInstanceGpu {
    /// `[ax, ay, az, radius]`
    pub pos_a_rad: [f32; 4],
    /// `[bx, by, bz, f32::from_bits(style)]`
    pub pos_b_style: [f32; 4],
    /// `[r, g, b, a]`
    pub color: [f32; 4],
}

/// 16-byte `wgpu` indirect draw arguments (`vertex_count`, `instance_count`, `first_vertex`, `first_instance`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DrawIndirectArgsGpu {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

/// 32-byte line vertex for simulation box, spatial grid, and brush ring overlays.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct LineVertexGpu {
    pub pos: [f32; 4],
    pub color: [f32; 4],
}

/// 16-byte per-particle ring metadata stored in the GPU trail buffer (`trail_update.wgsl`, `trails.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct TrailMetaGpu {
    /// Next write slot index in `0..TRAIL_RING_SLOTS`.
    pub head: u32,
    /// Number of valid recorded positions in `0..=TRAIL_RING_SLOTS`.
    pub count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// 32-byte uniform parameters for GPU trail history updates and rendering.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct TrailUniformsGpu {
    /// `[particle_count, max_particles, trail_length (clamped 2..=128), use_jump_thresh (0/1)]`
    pub counts: [u32; 4],
    /// `[jump_thresh2, 0.0, 0.0, 0.0]`
    pub params: [f32; 4],
}

/// 32-byte dynamic GPU thermostat & reduction scratch state.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ThermoStateGpu {
    /// `[nose_hoover_xi, last_scale, last_target_v2, 0.0]`
    pub state: [f32; 4],
    /// `[metric_min, metric_max, 0, 0]` (reserved / debug)
    pub bounds: [f32; 4],
}

/// 112-byte uniform of the scene backdrop pass (`background.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BackgroundUniformsGpu {
    /// `[r, g, b, mode]` sRGB colour at the top; mode 0 = solid, 1 = two stops, 2 = three.
    pub top: [f32; 4],
    /// `[r, g, b, 0]` sRGB colour in the middle (three stops).
    pub mid: [f32; 4],
    /// `[r, g, b, 1]` sRGB colour at the bottom (the solid colour).
    pub bottom: [f32; 4],
    /// `[r, g, b, strength]` radial glow.
    pub glow: [f32; 4],
    /// `[aspect, glow_x, glow_y, glow_radius]` in uv units.
    pub params: [f32; 4],
    /// `[kind, strength, scale, seed]` of the procedural pattern.
    pub pattern: [f32; 4],
    /// `[r, g, b, 0]` pattern colour.
    pub pattern_color: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visual_uniforms_gpu_packs_filters_slab_and_brush_bits() {
        let mask: u64 = (1u64 << 0) | (1u64 << 35);
        let vis = VisualOptions {
            species_visibility_mask: mask,
            scalar_filter_mode: ScalarFilterMode::Dim,
            scalar_filter_metric: ColorMode::OrderParam,
            scalar_filter_min: -5.0,
            scalar_filter_max: 2.5,
            hide_cluster_noise: true,
            isolate_cluster_id: Some(7),
            slab_axis_mask: 0b101,
            slab_min: [1.0, 2.0, 3.0],
            slab_max: [10.0, 20.0, 30.0],
            plot_brush_mode: PlotBrushMode::Speed,
            plot_brush_min: 1.5,
            plot_brush_max: 4.5,
            ..Default::default()
        };
        assert!(vis.is_species_visible(0));
        assert!(!vis.is_species_visible(1));
        assert!(vis.is_species_visible(35));
        assert!(vis.is_species_visible(64));
        assert!(vis.is_in_slab([5.0, 999.0, 15.0]));
        assert!(!vis.is_in_slab([11.0, 5.0, 15.0]));
        assert!(!vis.is_in_slab([5.0, 5.0, 2.0]));

        let u = VisualUniformsGpu::from_options(&vis, 120.0);
        assert_eq!(std::mem::size_of::<VisualUniformsGpu>(), 144);
        assert_eq!(std::mem::align_of::<VisualUniformsGpu>(), 4);
        assert_eq!(u.filter_meta[0], 1u32);
        assert_eq!(u.filter_meta[1], 1u32 << 3);
        let flags = u.filter_meta[2];
        assert_eq!(flags & 0x3, ScalarFilterMode::Dim.as_u32());
        assert_eq!((flags >> 2) & 1, 1);
        assert_eq!((flags >> 3) & 1, 1);
        assert_eq!((flags >> 4) & 0x7, 0b101);
        assert_eq!((flags >> 8) & 0xF, PlotBrushMode::Speed.as_u32());
        assert_eq!((flags >> 12) & 0xF, ColorMode::OrderParam.as_u32());
        assert_eq!(u.filter_meta[3], 7);
        assert_eq!(u.filter_bounds, [-5.0, 2.5, 1.5, 4.5]);
        assert_eq!(u.slab_min, [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(u.slab_max, [10.0, 20.0, 30.0, 0.0]);
    }

    #[test]
    fn is_particle_visible_matches_shader_rules_for_all_filters() {
        let snap = hive_core::ParticleSnapshot {
            step: 0,
            sim_time: 0.0,
            box_size: [100.0, 100.0, 100.0],
            is_3d: true,
            boundary: hive_core::BoundaryMode::Periodic,
            positions: vec![[10.0, 20.0, 30.0], [80.0, 20.0, 30.0]],
            unwrapped_positions: vec![[10.0, 20.0, 30.0], [80.0, 20.0, 30.0]],
            velocities: vec![[3.0, 4.0, 0.0], [0.0, 0.0, 0.5]],
            forces: vec![[0.0, 6.0, 8.0], [1.0, 0.0, 0.0]],
            potential_energies: vec![-2.5, 1.5],
            local_counts: vec![12.0, 2.0],
            types: vec![0, 1],
            orig_ids: vec![10, 20],
            species_names: vec!["A".into(), "M".into()].into(),
            species_radii: vec![1.0, 0.0].into(),
            species_masses: vec![1.0, 0.0].into(),
            cluster_ids: Some(vec![2, u32::MAX]),
        };

        let mut vis = VisualOptions::default();
        // Particle 0 is visible; particle 1 has radius 0.0 and is hidden unless show_hidden_sites.
        assert!(vis.is_particle_visible(&snap, 0, None));
        assert!(!vis.is_particle_visible(&snap, 1, None));
        vis.show_hidden_sites = true;
        assert!(vis.is_particle_visible(&snap, 1, None));

        // Species mask.
        vis.species_visibility_mask &= !(1u64 << 0);
        assert!(!vis.is_particle_visible(&snap, 0, None));
        assert!(vis.is_particle_visible(&snap, 1, None));
        vis.species_visibility_mask = u64::MAX;

        // Slab bounds.
        vis.slab_axis_mask = 0b001;
        vis.slab_min = [0.0, 0.0, 0.0];
        vis.slab_max = [50.0, 100.0, 100.0];
        assert!(vis.is_particle_visible(&snap, 0, None));
        assert!(!vis.is_particle_visible(&snap, 1, None));
        vis.slab_axis_mask = 0;

        // Cluster noise and isolation.
        vis.hide_cluster_noise = true;
        assert!(vis.is_particle_visible(&snap, 0, None));
        assert!(!vis.is_particle_visible(&snap, 1, None));
        vis.hide_cluster_noise = false;
        vis.isolate_cluster_id = Some(2);
        assert!(vis.is_particle_visible(&snap, 0, None));
        assert!(!vis.is_particle_visible(&snap, 1, None));
        vis.isolate_cluster_id = None;

        // A cached cluster result overrides older metadata and is indexed by original ID.
        let mut assignments = vec![-1; 21];
        assignments[20] = 4;
        vis.isolate_cluster_id = Some(4);
        assert!(vis.is_particle_visible_with_clusters(&snap, 1, None, Some(&assignments)));
        assert!(!vis.is_particle_visible_with_clusters(&snap, 0, None, Some(&assignments)));
        let mut unknown = snap.clone();
        unknown.cluster_ids = None;
        assert!(!vis.is_particle_visible(&unknown, 0, None));
        vis.isolate_cluster_id = None;

        // ScalarFilterMode::Dim keeps particles visible.
        vis.scalar_filter_mode = ScalarFilterMode::Dim;
        vis.scalar_filter_metric = ColorMode::Speed;
        vis.scalar_filter_min = 100.0;
        vis.scalar_filter_max = 200.0;
        assert!(vis.is_particle_visible(&snap, 0, None));

        // ScalarFilterMode::Hide checks all 5 scalar metrics.
        vis.scalar_filter_mode = ScalarFilterMode::Hide;
        for (metric, lo, hi, order_val, expect_p0) in [
            (ColorMode::Speed, 4.0, 6.0, None, true),
            (ColorMode::Speed, 6.0, 8.0, None, false),
            (ColorMode::Force, 9.0, 11.0, None, true),
            (ColorMode::Force, 0.0, 5.0, None, false),
            (ColorMode::PotentialEnergy, -3.0, -2.0, None, true),
            (ColorMode::PotentialEnergy, 0.0, 2.0, None, false),
            (ColorMode::Neighbors, 10.0, 15.0, None, true),
            (ColorMode::Neighbors, 0.0, 5.0, None, false),
            (ColorMode::OrderParam, 0.5, 0.9, Some(0.75), true),
            (ColorMode::OrderParam, 0.5, 0.9, Some(0.2), false),
            (ColorMode::OrderParam, 0.5, 0.9, None, false),
        ] {
            vis.scalar_filter_metric = metric;
            vis.scalar_filter_min = lo;
            vis.scalar_filter_max = hi;
            assert_eq!(
                vis.is_particle_visible(&snap, 0, order_val),
                expect_p0,
                "metric={metric:?} range=[{lo}, {hi}] order={order_val:?}"
            );
        }
    }

    #[test]
    fn matches_plot_brush_and_active_selection_mirror_wgsl_rules() {
        let snap = hive_core::ParticleSnapshot {
            step: 0,
            sim_time: 0.0,
            box_size: [100.0, 100.0, 100.0],
            is_3d: true,
            boundary: hive_core::BoundaryMode::Periodic,
            positions: vec![[10.0, 20.0, 30.0], [80.0, 60.0, 70.0]],
            unwrapped_positions: vec![[10.0, 20.0, 30.0], [80.0, 60.0, 70.0]],
            velocities: vec![[3.0, 4.0, 0.0], [0.0, 0.0, 0.5]],
            forces: vec![[0.0, 6.0, 8.0], [1.0, 0.0, 0.0]],
            potential_energies: vec![-2.5, 1.5],
            local_counts: vec![12.0, 2.0],
            types: vec![0, 1],
            orig_ids: vec![10, 20],
            species_names: vec!["A".into(), "B".into()].into(),
            species_radii: vec![1.0, 1.0].into(),
            species_masses: vec![1.0, 1.0].into(),
            cluster_ids: Some(vec![2, u32::MAX]),
        };

        let mut vis = VisualOptions::default();
        assert!(!vis.matches_plot_brush(&snap, 0, None));
        assert!(vis.matches_active_selection(&snap, 0, None, None));
        assert!(vis.matches_active_selection(&snap, 1, None, None));

        // Speed brush.
        vis.plot_brush_mode = PlotBrushMode::Speed;
        vis.plot_brush_min = 4.5;
        vis.plot_brush_max = 5.5;
        assert!(vis.matches_plot_brush(&snap, 0, None));
        assert!(!vis.matches_plot_brush(&snap, 1, None));
        assert!(vis.matches_active_selection(&snap, 0, None, None));
        assert!(!vis.matches_active_selection(&snap, 1, None, None));

        // Position brushes (PosX / PosY / PosZ).
        for (mode, lo, hi, expect0, expect1) in [
            (PlotBrushMode::PosX, 0.0, 20.0, true, false),
            (PlotBrushMode::PosY, 50.0, 70.0, false, true),
            (PlotBrushMode::PosZ, 25.0, 35.0, true, false),
        ] {
            vis.plot_brush_mode = mode;
            vis.plot_brush_min = lo;
            vis.plot_brush_max = hi;
            assert_eq!(vis.matches_plot_brush(&snap, 0, None), expect0);
            assert_eq!(vis.matches_plot_brush(&snap, 1, None), expect1);
        }

        // ClusterIdRange brush with snapshot clusters, empty range (bmin > bmax), and override.
        vis.plot_brush_mode = PlotBrushMode::ClusterIdRange;
        vis.plot_brush_min = 1.0;
        vis.plot_brush_max = 3.0;
        assert!(vis.matches_plot_brush(&snap, 0, None));
        assert!(!vis.matches_plot_brush(&snap, 1, None));
        vis.plot_brush_min = 3.0;
        vis.plot_brush_max = 1.0;
        assert!(!vis.matches_plot_brush(&snap, 0, None));

        let mut assignments = vec![-1; 21];
        assignments[20] = 5;
        vis.plot_brush_min = 4.0;
        vis.plot_brush_max = 6.0;
        assert!(!vis.matches_plot_brush(&snap, 0, Some(&assignments)));
        assert!(vis.matches_plot_brush(&snap, 1, Some(&assignments)));

        // ScalarFilterMode::Dim keeps particles visible, but excludes out-of-range from selection.
        vis.plot_brush_mode = PlotBrushMode::None;
        vis.scalar_filter_mode = ScalarFilterMode::Dim;
        vis.scalar_filter_metric = ColorMode::PotentialEnergy;
        vis.scalar_filter_min = -3.0;
        vis.scalar_filter_max = 0.0;
        assert!(vis.is_particle_visible(&snap, 1, None));
        assert!(vis.matches_active_selection(&snap, 0, None, None));
        assert!(!vis.matches_active_selection(&snap, 1, None, None));
    }
}
