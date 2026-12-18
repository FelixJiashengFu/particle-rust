use std::collections::BTreeMap;

use crate::bonds::{summarize_bonds, BondAnalysis};
use crate::clustering::{dbscan_clusters, ClusterOptions, ClusterResult};
use crate::materials::{materials_morphology, MaterialMorphology};
use crate::mixing::{mixing_snapshot, MixingFrame};
use crate::order::{
    compute_order_metrics_with_options, OrderMetrics, OrderOptions, DEFAULT_MIN_NEIGHBORS,
};
use crate::pair_structure::{pair_rdf_shells, pair_structure_factors};
use crate::rdf::{compute_rdf, RdfResult};
use crate::stats::{
    number_density, rdf_shells, series_stats, structure_factor, RdfShells, SeriesStats,
    StructureFactor,
};

use super::config::{AnalyticsExportInput, AnalyticsParams};
use super::guard::HeavyObservableGuard;
use super::reconcile_order_history;

pub(super) struct HeavyObservables {
    pub(super) pair_rdf_shells: BTreeMap<String, RdfShells>,
    pub(super) pair_structure_factors: BTreeMap<String, StructureFactor>,
    pub(super) order_stats: Option<SeriesStats>,
    pub(super) materials_pairs: Vec<MaterialMorphology>,
    pub(super) bonds: Option<BondAnalysis>,
    pub(super) rdf: Option<RdfResult>,
    pub(super) rho: f64,
    pub(super) shells: Option<RdfShells>,
    pub(super) structure_factor: Option<StructureFactor>,
    pub(super) order: Option<OrderMetrics>,
    pub(super) order_history: Vec<[f64; 2]>,
    pub(super) clusters: Option<ClusterResult>,
    pub(super) materials: Option<MaterialMorphology>,
    pub(super) mixing: Option<MixingFrame>,
    pub(super) omitted_reason: Option<String>,
    pub(super) omitted_observables: Vec<String>,
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn compute_heavy_observables(
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    cache_is_fresh: bool,
    is_subset: bool,
) -> HeavyObservables {
    let snap = input.snapshot;
    let cfg = input.config;
    let is_3d = snap.is_3d;

    let mut guard =
        HeavyObservableGuard::new(cache_is_fresh, snap.len(), params.max_heavy_particles);

    let rdf = guard.resolve("rdf", input.cached.rdf, || {
        compute_rdf(snap, cfg, params.rdf_r_max, params.rdf_bins)
    });

    let rho = number_density(snap);
    let shells = rdf
        .as_ref()
        .and_then(|r| rdf_shells(&r.r_bins, &r.total_gr, rho, is_3d));

    let pair_rdf_shells = rdf
        .as_ref()
        .map(|r| pair_rdf_shells(r, snap, Some(cfg)))
        .unwrap_or_default();

    let structure_factor = if let Some(ref r) = rdf {
        if cache_is_fresh {
            input
                .cached
                .structure_factor
                .filter(|s| s.q.len() == params.sq_q_points)
                .cloned()
                .or_else(|| {
                    structure_factor(&r.r_bins, &r.total_gr, rho, is_3d, params.sq_q_points)
                })
        } else {
            structure_factor(&r.r_bins, &r.total_gr, rho, is_3d, params.sq_q_points)
        }
    } else {
        if !guard.heavy_allowed {
            guard.record_guard_omission("structure_factor");
        }
        None
    };

    let pair_structure_factors = rdf
        .as_ref()
        .map(|r| pair_structure_factors(r, snap, Some(cfg), params.sq_q_points))
        .unwrap_or_default();

    let order_cutoff = if params.order_species_filter.is_some() {
        None
    } else {
        shells
            .as_ref()
            .and_then(|sh| sh.first_min_r)
            .map(|r| r as f32)
            .filter(|r| r.is_finite() && *r > 0.0)
    };
    let order_opts = OrderOptions {
        cutoff: order_cutoff,
        species_filter: params.order_species_filter.clone(),
        min_neighbors: params.order_min_neighbors.unwrap_or(DEFAULT_MIN_NEIGHBORS),
    };
    let order = guard.resolve("order_metrics", input.cached.order, || {
        compute_order_metrics_with_options(snap, &order_opts)
    });
    let order_history_input = if is_subset { None } else { input.order_history };
    let order_history =
        reconcile_order_history(order_history_input, order.as_ref(), snap.sim_time, is_3d);

    let order_stats = if !is_subset && order_history.len() >= 4 {
        let times: Vec<f64> = order_history.iter().map(|p| p[0]).collect();
        let values: Vec<f64> = order_history.iter().map(|p| p[1]).collect();
        series_stats(&times, &values, params.stats_discard)
    } else {
        None
    };

    let cluster_opts = ClusterOptions {
        species_filter: params.dbscan_species_filter.clone(),
        radius: params.dbscan_radius,
        min_points: params.dbscan_min_points,
    };
    let clusters = guard.resolve("clusters", input.cached.clusters, || {
        dbscan_clusters(snap, &cluster_opts)
    });

    let has_bond_rules = !cfg.resolve_bond_rules().is_empty();
    let bonds = if has_bond_rules {
        guard.resolve("bonds", input.cached.bonds, || summarize_bonds(snap, cfg))
    } else {
        None
    };

    let materials = params.materials.and_then(|opts| {
        let cached = input
            .cached
            .materials
            .filter(|m| m.step == snap.step && m.options == opts);
        guard.resolve_fallible("materials_morphology", cached, || {
            materials_morphology(snap, opts)
        })
    });

    let mut materials_pairs = Vec::new();
    if !params.materials_pairs.is_empty() {
        let mut pair_omitted_by_guard = false;
        for &opts in &params.materials_pairs {
            if let Some(ref primary) = materials {
                if primary.options == opts {
                    materials_pairs.push(primary.clone());
                    continue;
                }
            }
            if guard.heavy_allowed {
                match materials_morphology(snap, opts) {
                    Ok(m) => materials_pairs.push(m),
                    Err(err) => guard.record_error_omission("materials_pairs", &err),
                }
            } else if !pair_omitted_by_guard {
                guard.record_guard_omission("materials_pairs");
                pair_omitted_by_guard = true;
            }
        }
    }

    let mixing = params
        .materials
        .filter(|_| snap.species_names.len() > 1)
        .and_then(|opts| {
            let cached = input.cached.mixing.filter(|m| m.step == snap.step);
            guard.resolve_fallible("mixing", cached, || mixing_snapshot(snap, opts.cutoff))
        });

    HeavyObservables {
        pair_rdf_shells,
        pair_structure_factors,
        order_stats,
        materials_pairs,
        bonds,
        rdf,
        rho,
        shells,
        structure_factor,
        order,
        order_history,
        clusters,
        materials,
        mixing,
        omitted_reason: guard.omitted_reason,
        omitted_observables: guard.omitted_observables,
    }
}
