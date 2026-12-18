//! Resolve active filters on the exact frame being exported. A dialog may remain
//! open for several steps, so the live analysis cache is not a selection mask.
use super::*;
use crate::ui::i18n::Msg;

pub fn needs_order(state: &StudioState) -> bool {
    state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
        && state.filters.scalar_filter_metric == ColorModeChoice::Order
}

pub fn needs_clusters(state: &StudioState) -> bool {
    state.filters.hide_cluster_noise
        || state.filters.isolate_cluster_id.is_some()
        || matches!(
            state.analytics_sim.active_brush,
            Some(ActivePlotBrush::ClusterSize { .. })
        )
}

/// Never silently drop an expensive filter or use a previous frame's labels.
pub fn can_export(state: &mut StudioState, count: usize) -> bool {
    if count > DEFAULT_MAX_HEAVY_PARTICLES
        && state.export_uses_active_selection()
        && (needs_order(state) || needs_clusters(state))
    {
        state.set_status(
            state
                .chrome
                .lang
                .tr(Msg::ExportSelectionLimit)
                .replace("{limit}", &DEFAULT_MAX_HEAVY_PARTICLES.to_string()),
            true,
        );
        return false;
    }
    true
}

pub fn clusters(state: &StudioState, snapshot: &ParticleSnapshot) -> ClusterResult {
    dbscan_clusters(
        snapshot,
        &ClusterOptions {
            species_filter: state.analytics_sim.dbscan_species.map(|s| vec![s as u32]),
            radius: state.analytics_sim.dbscan_radius,
            min_points: state.analytics_sim.dbscan_min_points,
        },
    )
}

pub fn filtered_snapshot(state: &StudioState, snapshot: &ParticleSnapshot) -> ParticleSnapshot {
    let order = needs_order(state).then(|| {
        hive_analytics::compute_order_metrics_with_options(
            snapshot,
            &hive_analytics::OrderOptions {
                cutoff: state.analytics_sim.order_cutoff_override,
                species_filter: state.analytics_sim.order_species.map(|s| vec![s as u32]),
                min_neighbors: state.analytics_sim.order_min_neighbors.max(1),
            },
        )
    });
    let clusters = needs_clusters(state).then(|| clusters(state, snapshot));
    // IDs outside the bounded GPU table still have an exact sparse label.
    // Supply it via the predicate's per-particle fallback, retaining the original IDs.
    let mut annotated;
    let source = match &clusters {
        Some(c)
            if snapshot
                .orig_ids
                .iter()
                .any(|&id| id as usize >= c.assignments_by_orig_id.len()) =>
        {
            annotated = snapshot.clone();
            annotated.cluster_ids = Some(
                snapshot
                    .orig_ids
                    .iter()
                    .map(|&id| c.assignment_for_id(id).unwrap_or(-1) as u32)
                    .collect(),
            );
            &annotated
        }
        _ => snapshot,
    };
    let indices = selection_indices_for_snapshot(state, source, order.as_ref(), clusters.as_ref());
    snapshot.filter_by_indices(&indices)
}

/// Owned, `Send`-safe snapshot of the UI filter/selection state needed to run active-selection
/// filtering, DBSCAN clustering, and provenance generation on the background export worker.
#[derive(Clone)]
pub struct ExportSelectionContext {
    pub config: SimulationConfig,
    pub visuals: crate::app_state::VisualSettingsState,
    pub filters: crate::app_state::VisualFilterState,
    pub appearance: crate::ui::themes::AppearanceState,
    pub analytics_sim: AnalyticsSimState,
    pub selected_orig_id: Option<u32>,
    pub use_selection: bool,
}

impl ExportSelectionContext {
    pub fn from_state(state: &StudioState) -> Self {
        Self {
            config: state.sim.effective_config().clone(),
            visuals: state.visuals.clone(),
            filters: state.filters.clone(),
            appearance: state.appearance.clone(),
            analytics_sim: state.analytics_sim.clone(),
            selected_orig_id: state.tool.selected_orig_id,
            use_selection: state.export_uses_active_selection(),
        }
    }

    pub fn needs_order(&self) -> bool {
        self.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            && self.filters.scalar_filter_metric == ColorModeChoice::Order
    }

    pub fn needs_clusters(&self) -> bool {
        self.filters.hide_cluster_noise
            || self.filters.isolate_cluster_id.is_some()
            || matches!(
                self.analytics_sim.active_brush,
                Some(ActivePlotBrush::ClusterSize { .. })
            )
    }

    pub fn exceeds_heavy_limit(&self, count: usize) -> bool {
        count > DEFAULT_MAX_HEAVY_PARTICLES
            && self.use_selection
            && (self.needs_order() || self.needs_clusters())
    }

    pub fn clusters(&self, snapshot: &ParticleSnapshot) -> ClusterResult {
        dbscan_clusters(
            snapshot,
            &ClusterOptions {
                species_filter: self.analytics_sim.dbscan_species.map(|s| vec![s as u32]),
                radius: self.analytics_sim.dbscan_radius,
                min_points: self.analytics_sim.dbscan_min_points,
            },
        )
    }

    fn visual_options(&self, clusters: Option<&ClusterResult>) -> hive_gpu::VisualOptions {
        use crate::orchestration::{
            backdrop_from_appearance, build_visual_options as build_shared_visual_options,
        };
        use crate::studio::viewport_controller::resolve_plot_brush;

        let (bg_color, bg) = backdrop_from_appearance(&self.appearance, 1.0);
        let is_3d = self.config.simulation.three_dimensions;
        let base = build_shared_visual_options(
            &self.visuals,
            is_3d,
            bg_color,
            bg,
            self.selected_orig_id,
            None,
        );
        let v = &self.filters;
        let (plot_brush_mode, plot_brush_min, plot_brush_max) =
            resolve_plot_brush(self.analytics_sim.active_brush, clusters);
        hive_gpu::VisualOptions {
            color_range_min: v.range_lock.then_some(v.range_min),
            color_range_max: v.range_lock.then_some(v.range_max),
            species_visibility_mask: v.species_visibility_mask,
            scalar_filter_mode: v.scalar_filter_mode,
            scalar_filter_metric: v.scalar_filter_metric.to_gpu(),
            scalar_filter_min: v.scalar_filter_min,
            scalar_filter_max: v.scalar_filter_max,
            hide_cluster_noise: v.hide_cluster_noise,
            isolate_cluster_id: v.isolate_cluster_id,
            slab_axis_mask: v.slab_axis_mask(is_3d),
            slab_min: v.slab_min,
            slab_max: v.slab_max,
            plot_brush_mode,
            plot_brush_min,
            plot_brush_max,
            ..base
        }
    }

    pub fn filtered_snapshot(&self, snapshot: &ParticleSnapshot) -> ParticleSnapshot {
        let order = self
            .needs_order()
            .then(|| hive_analytics::compute_order_metrics(snapshot, None));
        let clusters = self.needs_clusters().then(|| self.clusters(snapshot));
        let mut annotated;
        let source = match &clusters {
            Some(c)
                if snapshot
                    .orig_ids
                    .iter()
                    .any(|&id| id as usize >= c.assignments_by_orig_id.len()) =>
            {
                annotated = snapshot.clone();
                annotated.cluster_ids = Some(
                    snapshot
                        .orig_ids
                        .iter()
                        .map(|&id| c.assignment_for_id(id).unwrap_or(-1) as u32)
                        .collect(),
                );
                &annotated
            }
            _ => snapshot,
        };
        let vis = self.visual_options(clusters.as_ref());
        let clusters_by_orig_id = clusters
            .as_ref()
            .map(|c| c.assignments_by_orig_id.as_slice());
        let order_slice = order.as_ref().map(|o| {
            if source.is_3d {
                o.per_particle_q6.as_slice()
            } else {
                o.per_particle_psi6.as_slice()
            }
        });
        let indices: Vec<usize> = (0..source.len())
            .filter(|&idx| {
                let order_val = order_slice.and_then(|s| s.get(idx).copied());
                vis.matches_active_selection(source, idx, order_val, clusters_by_orig_id)
            })
            .collect();
        snapshot.filter_by_indices(&indices)
    }

    pub fn selection_provenance(
        &self,
        matched_particles: usize,
        total_particles: usize,
    ) -> SelectionProvenance {
        let is_3d = self.config.simulation.three_dimensions;
        let species = &self.config.particles;
        let visible_species = self.filters.any_species_hidden(species.len()).then(|| {
            species
                .iter()
                .enumerate()
                .filter(|&(idx, _)| self.filters.is_species_visible(idx))
                .map(|(_, sp)| sp.name.clone())
                .collect()
        });
        let scalar_filter = (self.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off)
            .then(|| ScalarFilterProvenance {
                mode: match self.filters.scalar_filter_mode {
                    hive_gpu::ScalarFilterMode::Off => "off",
                    hive_gpu::ScalarFilterMode::Hide => "hide",
                    hive_gpu::ScalarFilterMode::Dim => "dim",
                }
                .to_string(),
                metric: match self.filters.scalar_filter_metric {
                    ColorModeChoice::Type => "species",
                    ColorModeChoice::Speed => "speed",
                    ColorModeChoice::Force => "force",
                    ColorModeChoice::Energy => "potential_energy",
                    ColorModeChoice::Neighbors => "neighbors",
                    ColorModeChoice::Cluster => "cluster",
                    ColorModeChoice::Order => "order_param",
                }
                .to_string(),
                min: self.filters.scalar_filter_min,
                max: self.filters.scalar_filter_max,
            });
        let slab_mask = self.filters.slab_axis_mask(is_3d);
        let slab_slices = (slab_mask != 0).then(|| {
            let axis_names = ["X", "Y", "Z"];
            (0..if is_3d { 3 } else { 2 })
                .filter(|&axis| (slab_mask & (1u32 << axis)) != 0)
                .map(|axis| SlabSliceProvenance {
                    axis: axis_names[axis].to_string(),
                    min: self.filters.slab_min[axis],
                    max: self.filters.slab_max[axis],
                })
                .collect()
        });
        let plot_brush = self.analytics_sim.active_brush.map(|b| match b {
            ActivePlotBrush::Velocity { min, max } => PlotBrushProvenance {
                kind: "velocity".to_string(),
                axis: None,
                min: min.min(max),
                max: min.max(max),
            },
            ActivePlotBrush::ClusterSize { min_size, max_size } => PlotBrushProvenance {
                kind: "cluster_size".to_string(),
                axis: None,
                min: min_size.min(max_size),
                max: min_size.max(max_size),
            },
            ActivePlotBrush::Density { axis, min, max } => PlotBrushProvenance {
                kind: "density".to_string(),
                axis: Some(
                    match axis {
                        0 => "X",
                        1 => "Y",
                        _ => "Z",
                    }
                    .to_string(),
                ),
                min: min.min(max),
                max: min.max(max),
            },
        });
        SelectionProvenance {
            scope: "active_selection".to_string(),
            matched_particles,
            total_particles,
            visible_species,
            scalar_filter,
            hide_cluster_noise: self.filters.hide_cluster_noise.then_some(true),
            isolate_cluster_id: self.filters.isolate_cluster_id,
            slab_slices,
            plot_brush,
        }
    }
}
