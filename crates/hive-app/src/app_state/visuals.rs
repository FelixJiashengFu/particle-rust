use crate::choices::{ColorModeChoice, ColormapChoice};

/// Persistent visual rendering preferences mirrored to `hive_gpu::VisualOptions`.
/// Carried across YAML reloads (except `show_bonds`, which follows the new config's bond rules).
#[derive(Debug, Clone)]
pub struct VisualSettingsState {
    pub color_mode: ColorModeChoice,
    pub colormap: ColormapChoice,
    pub sphere_scale: f32,
    pub ambient: f32,
    pub fog_strength: f32,
    pub show_bonds: bool,
    pub bond_radius_scale: f32,
    pub show_hidden_sites: bool,
    pub show_trails: bool,
    pub trail_length: u32,
    pub show_box: bool,
    pub show_grid: bool,
    /// Orthographic projection toggle mirrored to `Camera3D.orthographic`.
    pub orthographic: bool,
}

impl VisualSettingsState {
    pub fn for_config(has_bonds: bool) -> Self {
        Self {
            show_bonds: has_bonds,
            ..Self::default()
        }
    }
}

impl Default for VisualSettingsState {
    fn default() -> Self {
        Self {
            color_mode: ColorModeChoice::Type,
            colormap: ColormapChoice::Inferno,
            sphere_scale: 1.0,
            ambient: 0.25,
            fog_strength: 0.14,
            show_bonds: true,
            bond_radius_scale: 1.0,
            show_hidden_sites: false,
            show_trails: false,
            trail_length: 24,
            show_box: true,
            show_grid: false,
            orthographic: false,
        }
    }
}

/// Which particles Studio snapshot, trajectory, JSON, and bundle exports include.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExportScope {
    /// Export the entire system regardless of active filters or brushes.
    #[default]
    AllParticles,
    /// Export only particles matching the active filters, slab slices, and plot brush.
    ActiveSelection,
}

/// Per-simulation visual filters (scalar range lock, species visibility, cluster filter, slab).
/// Reset whenever a new YAML configuration or trajectory is loaded.
#[derive(Debug, Clone)]
pub struct VisualFilterState {
    /// Lock the colormap to `[range_min, range_max]` instead of the live data range.
    pub range_lock: bool,
    pub range_min: f32,
    pub range_max: f32,
    /// 64-bit species visibility bitmask (bit `i` = 1 means species `i` is visible).
    pub species_visibility_mask: u64,
    /// How particles outside `[scalar_filter_min, scalar_filter_max]` are filtered (`Off`, `Hide`, `Dim`).
    pub scalar_filter_mode: hive_gpu::ScalarFilterMode,
    /// Scalar metric evaluated by the independent scalar filter.
    pub scalar_filter_metric: ColorModeChoice,
    pub scalar_filter_min: f32,
    pub scalar_filter_max: f32,
    /// Hide DBSCAN noise particles (`cluster_id == u32::MAX`) in any color mode.
    pub hide_cluster_noise: bool,
    /// Optional single cluster ID to isolate in any color mode.
    pub isolate_cluster_id: Option<u32>,
    /// Per-axis slab slice enable flags `[X, Y, Z]`.
    pub slab_enabled: [bool; 3],
    /// Per-axis slab slice minimum bounds `[X, Y, Z]`.
    pub slab_min: [f32; 3],
    /// Per-axis slab slice maximum bounds `[X, Y, Z]`.
    pub slab_max: [f32; 3],
    /// Whether Studio exports include all particles or only the active selection.
    pub export_scope: ExportScope,
}

impl VisualFilterState {
    /// Builds default per-simulation visual filters with slab bounds sized to `cfg`.
    pub fn for_config(cfg: &hive_core::SimulationConfig) -> Self {
        let box_arr = cfg
            .simulation
            .size
            .as_array(cfg.simulation.three_dimensions);
        Self::for_box(box_arr)
    }

    /// Builds default per-simulation visual filters with slab bounds sized to `box_arr`.
    fn for_box(box_arr: [f32; 3]) -> Self {
        Self {
            slab_min: [0.0; 3],
            slab_max: [
                box_arr[0].max(1.0),
                box_arr[1].max(1.0),
                box_arr[2].max(1.0),
            ],
            ..Self::default()
        }
    }

    pub fn is_species_visible(&self, idx: usize) -> bool {
        if idx >= 64 {
            true
        } else {
            ((self.species_visibility_mask >> idx) & 1) != 0
        }
    }

    pub fn toggle_species(&mut self, idx: usize) {
        if idx < 64 {
            self.species_visibility_mask ^= 1u64 << idx;
        }
    }

    /// Alt-click isolation: isolates `idx` (or restores all if `idx` is already the only visible species).
    pub fn isolate_species(&mut self, idx: usize, num_species: usize) {
        if idx >= 64 {
            return;
        }
        let all_mask = if num_species >= 64 {
            u64::MAX
        } else {
            (1u64 << num_species).saturating_sub(1)
        };
        let target = 1u64 << idx;
        if (self.species_visibility_mask & all_mask) == target {
            self.species_visibility_mask = u64::MAX;
        } else {
            self.species_visibility_mask = target;
        }
    }

    pub fn any_species_hidden(&self, num_species: usize) -> bool {
        let count = num_species.min(64);
        if count == 0 {
            return false;
        }
        let all_mask = if count >= 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        (self.species_visibility_mask & all_mask) != all_mask
    }

    pub fn reset_species_visibility(&mut self) {
        self.species_visibility_mask = u64::MAX;
    }

    pub fn slab_axis_mask(&self, is_3d: bool) -> u32 {
        u32::from(self.slab_enabled[0])
            | (u32::from(self.slab_enabled[1]) << 1)
            | (u32::from(is_3d && self.slab_enabled[2]) << 2)
    }

    pub fn reset_slab(&mut self, box_size: [f32; 3]) {
        self.slab_enabled = [false; 3];
        self.slab_min = [0.0; 3];
        self.slab_max = box_size;
    }

    /// Whether any species filter, cluster filter, scalar filter, slab slice, or linked plot brush
    /// is currently active.
    pub fn has_any_selection_filter(&self, is_3d: bool, n_species: usize, has_brush: bool) -> bool {
        self.any_species_hidden(n_species)
            || self.hide_cluster_noise
            || self.isolate_cluster_id.is_some()
            || self.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            || self.slab_axis_mask(is_3d) != 0
            || has_brush
    }

    /// Whether Studio exports should filter snapshots to the active selection.
    /// When no filter, slab slice, or plot brush is active, exports default to full snapshots.
    pub fn export_uses_active_selection(
        &self,
        is_3d: bool,
        n_species: usize,
        has_brush: bool,
    ) -> bool {
        self.export_scope == ExportScope::ActiveSelection
            && self.has_any_selection_filter(is_3d, n_species, has_brush)
    }
}

impl Default for VisualFilterState {
    fn default() -> Self {
        Self {
            range_lock: false,
            range_min: 0.0,
            range_max: 1.0,
            species_visibility_mask: u64::MAX,
            scalar_filter_mode: hive_gpu::ScalarFilterMode::Off,
            scalar_filter_metric: ColorModeChoice::Speed,
            scalar_filter_min: 0.0,
            scalar_filter_max: 1.0,
            hide_cluster_noise: false,
            isolate_cluster_id: None,
            slab_enabled: [false; 3],
            slab_min: [0.0; 3],
            slab_max: [100.0; 3],
            export_scope: ExportScope::AllParticles,
        }
    }
}

/// Evaluates a scientific colormap at `t in [0, 1]` returning sRGB `[r, g, b]` in `[0, 1]`.
pub fn sample_colormap_rgb(map: ColormapChoice, t: f32) -> [f32; 3] {
    map.to_gpu().sample_rgb(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormap_sampling_bounded_and_distinct() {
        for map in ColormapChoice::ALL {
            let c0 = sample_colormap_rgb(map, 0.0);
            let c1 = sample_colormap_rgb(map, 1.0);
            for c in c0.iter().chain(c1.iter()) {
                assert!((0.0..=1.0).contains(c));
            }
            let diff = (c0[0] - c1[0]).abs() + (c0[1] - c1[1]).abs() + (c0[2] - c1[2]).abs();
            assert!(diff > 0.1, "colormap {map:?} endpoints too similar");
        }
    }

    #[test]
    fn visual_filter_for_box_clamps_small_axes() {
        let f = VisualFilterState::for_box([0.2, 24.0, 0.0]);
        assert_eq!(f.slab_min, [0.0; 3]);
        assert_eq!(f.slab_max, [1.0, 24.0, 1.0]);
    }
}
