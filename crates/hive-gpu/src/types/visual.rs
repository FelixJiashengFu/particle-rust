use crate::types::{BrushPreview, ColorMode, Colormap, SceneBackground};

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
