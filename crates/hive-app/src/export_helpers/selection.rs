//! Resolve active filters on the exact frame being exported. A dialog may remain
//! open for several steps, so the live analysis cache is not a selection mask.
use super::*;
use crate::app_state::VisualFilterState;
use crate::studio::viewport_controller::resolve_plot_brush;
#[cfg(test)]
use crate::ui::i18n::Msg;

/// Heavy per-particle observables required to evaluate the active selection filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectionRequirements {
    pub need_order: bool,
    pub need_clusters: bool,
}

impl SelectionRequirements {
    pub fn any(self) -> bool {
        self.need_order || self.need_clusters
    }
}

/// Owned, thread-safe snapshot of the active Studio selection filter configuration.
#[derive(Debug, Clone)]
pub struct SelectionSnapshot {
    pub config: SimulationConfig,
    pub filters: VisualFilterState,
    pub analytics_sim: AnalyticsSimState,
    pub use_active_selection: bool,
}

impl SelectionSnapshot {
    pub fn from_state(state: &StudioState) -> Self {
        let _ = super::selection_requirements(state);
        Self {
            config: state.sim.effective_config().clone(),
            filters: state.filters.clone(),
            analytics_sim: state.analytics_sim.clone(),
            use_active_selection: state.export_uses_active_selection(),
        }
    }

    pub fn requirements(&self) -> SelectionRequirements {
        requirements_from_parts(&self.filters, self.analytics_sim.active_brush)
    }

    pub fn exceeds_heavy_limit(&self, count: usize) -> bool {
        count > DEFAULT_MAX_HEAVY_PARTICLES
            && self.use_active_selection
            && self.requirements().any()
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
        let is_3d = self.config.simulation.three_dimensions;
        let v = &self.filters;
        let (plot_brush_mode, plot_brush_min, plot_brush_max) =
            resolve_plot_brush(self.analytics_sim.active_brush, clusters);
        hive_gpu::VisualOptions {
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
            ..hive_gpu::VisualOptions::default()
        }
    }

    pub fn matching_indices(
        &self,
        snapshot: &ParticleSnapshot,
        order: Option<&OrderMetrics>,
        clusters: Option<&ClusterResult>,
    ) -> Vec<usize> {
        let vis = self.visual_options(clusters);
        let clusters_by_orig_id = clusters.map(|c| c.assignments_by_orig_id.as_slice());
        let order_slice = order.map(|o| {
            if snapshot.is_3d {
                o.per_particle_q6.as_slice()
            } else {
                o.per_particle_psi6.as_slice()
            }
        });
        (0..snapshot.len())
            .filter(|&idx| {
                let order_val = order_slice.and_then(|s| s.get(idx).copied());
                vis.matches_active_selection(snapshot, idx, order_val, clusters_by_orig_id)
            })
            .collect()
    }

    pub fn filtered_snapshot(&self, snapshot: &ParticleSnapshot) -> ParticleSnapshot {
        let req = self.requirements();
        let order = req
            .need_order
            .then(|| hive_analytics::compute_order_metrics(snapshot, None));
        let clusters = req.need_clusters.then(|| self.clusters(snapshot));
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
        let indices = self.matching_indices(source, order.as_ref(), clusters.as_ref());
        snapshot.filter_by_indices(&indices)
    }

    pub fn provenance(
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

fn requirements_from_parts(
    filters: &VisualFilterState,
    active_brush: Option<ActivePlotBrush>,
) -> SelectionRequirements {
    SelectionRequirements {
        need_order: filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            && filters.scalar_filter_metric == ColorModeChoice::Order,
        need_clusters: filters.hide_cluster_noise
            || filters.isolate_cluster_id.is_some()
            || matches!(active_brush, Some(ActivePlotBrush::ClusterSize { .. })),
    }
}

/// Shared selection-requirement check used by XYZ, trajectory, and bundle exports.
pub fn requirements(state: &StudioState) -> SelectionRequirements {
    requirements_from_parts(&state.filters, state.analytics_sim.active_brush)
}

/// Never silently drop an expensive filter or use a previous frame's labels.
#[cfg(test)]
pub fn can_export(state: &mut StudioState, count: usize) -> bool {
    if count > DEFAULT_MAX_HEAVY_PARTICLES
        && state.export_uses_active_selection()
        && requirements(state).any()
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

#[cfg(test)]
pub fn filtered_snapshot(state: &StudioState, snapshot: &ParticleSnapshot) -> ParticleSnapshot {
    SelectionSnapshot::from_state(state).filtered_snapshot(snapshot)
}
