use crate::app_state::StudioState;
use crate::studio::viewport_controller::ViewportController;

use super::AnalyticsController;

/// Cached CPU particle counts derived from `cached_snapshot` without GPU readbacks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelectionCounts {
    /// Particles visible in the viewport (species, hidden-sites, slab, cluster, scalar-hide).
    pub visible: usize,
    /// Visible particles matching the active linked 2D plot brush (0 when no brush is active).
    pub brushed: usize,
    /// Particles matching the active selection (`visible`, non-dimmed, and matching any plot brush).
    pub selected: usize,
    /// Total particles in the cached snapshot.
    pub total: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SelectionCacheKey {
    snapshot_gen: u64,
    order_gen: u64,
    cluster_gen: u64,
    show_hidden_sites: bool,
    sphere_scale_bits: u32,
    species_visibility_mask: u64,
    scalar_filter_mode: u32,
    scalar_filter_metric: u32,
    scalar_filter_min_bits: u32,
    scalar_filter_max_bits: u32,
    hide_cluster_noise: bool,
    isolate_cluster_id: Option<u32>,
    slab_axis_mask: u32,
    slab_min_bits: [u32; 3],
    slab_max_bits: [u32; 3],
    plot_brush_mode: u32,
    plot_brush_min_bits: u32,
    plot_brush_max_bits: u32,
}

impl SelectionCacheKey {
    pub(super) fn from_options(
        snapshot_gen: u64,
        order_gen: u64,
        cluster_gen: u64,
        vis: &hive_gpu::VisualOptions,
    ) -> Self {
        Self {
            snapshot_gen,
            order_gen,
            cluster_gen,
            show_hidden_sites: vis.show_hidden_sites,
            sphere_scale_bits: vis.sphere_scale.to_bits(),
            species_visibility_mask: vis.species_visibility_mask,
            scalar_filter_mode: vis.scalar_filter_mode.as_u32(),
            scalar_filter_metric: vis.scalar_filter_metric.as_u32(),
            scalar_filter_min_bits: vis.scalar_filter_min.to_bits(),
            scalar_filter_max_bits: vis.scalar_filter_max.to_bits(),
            hide_cluster_noise: vis.hide_cluster_noise,
            isolate_cluster_id: vis.isolate_cluster_id,
            slab_axis_mask: vis.slab_axis_mask,
            slab_min_bits: vis.slab_min.map(f32::to_bits),
            slab_max_bits: vis.slab_max.map(f32::to_bits),
            plot_brush_mode: vis.plot_brush_mode.as_u32(),
            plot_brush_min_bits: vis.plot_brush_min.to_bits(),
            plot_brush_max_bits: vis.plot_brush_max.to_bits(),
        }
    }
}

impl AnalyticsController {
    /// Cached CPU particle counts (`visible`, `brushed`, `selected`, `total`) computed from
    /// `cached_snapshot` keyed by snapshot, order, cluster, filter, slab, and brush state.
    pub fn selection_counts(&mut self, state: &StudioState) -> SelectionCounts {
        let vis = ViewportController::build_visual_options_for_state(
            state,
            1.0,
            None,
            self.cache.clusters.as_ref(),
        );
        let key = SelectionCacheKey::from_options(
            self.snapshot_gen,
            self.cache.order_gen,
            self.cache.cluster_gen,
            &vis,
        );
        if let Some((cached_key, counts)) = self.cached_selection_counts {
            if cached_key == key {
                return counts;
            }
        }
        let Some(snap) = &self.cached_snapshot else {
            return SelectionCounts::default();
        };
        let clusters_by_orig_id = self
            .cache
            .clusters
            .as_ref()
            .map(|c| c.assignments_by_orig_id.as_slice());
        let order_by_orig_id = &self.cache.order_by_orig_id;
        let has_brush = vis.plot_brush_mode != hive_gpu::PlotBrushMode::None;

        let mut visible = 0usize;
        let mut brushed = 0usize;
        let mut selected = 0usize;
        for idx in 0..snap.len() {
            let order_val = snap
                .orig_ids
                .get(idx)
                .and_then(|&oid| order_by_orig_id.get(oid as usize).copied());
            if vis.is_particle_visible_with_clusters(snap, idx, order_val, clusters_by_orig_id) {
                visible += 1;
                if has_brush && vis.matches_plot_brush(snap, idx, clusters_by_orig_id) {
                    brushed += 1;
                }
                if vis.matches_active_selection(snap, idx, order_val, clusters_by_orig_id) {
                    selected += 1;
                }
            }
        }
        let counts = SelectionCounts {
            visible,
            brushed,
            selected,
            total: snap.len(),
        };
        self.cached_selection_counts = Some((key, counts));
        counts
    }
}
