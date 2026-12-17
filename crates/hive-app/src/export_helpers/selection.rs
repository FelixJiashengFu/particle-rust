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
