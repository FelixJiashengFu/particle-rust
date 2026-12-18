use std::collections::BTreeMap;

use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::bonds::{summarize_bonds, BondAnalysis};
use crate::clustering::{dbscan_clusters, ClusterOptions, ClusterResult};
use crate::materials::{materials_morphology, MaterialMorphology};
use crate::mixing::{mixing_snapshot, MixingFrame};
use crate::order::{compute_order_metrics, OrderMetrics};
use crate::rdf::{compute_rdf, RdfResult};
use crate::spatial::effective_box_volume;
use crate::stats::{
    number_density, rdf_shells, series_stats, structure_factor, RdfShells, SeriesStats,
    StructureFactor,
};

use super::config::{AnalyticsExportInput, AnalyticsParams};
use super::guard::HeavyObservableGuard;
use super::reconcile_order_history;

pub(super) struct HeavyObservables {
    pub pair_rdf_shells: BTreeMap<String, RdfShells>,
    pub order_stats: Option<SeriesStats>,
    pub materials_pairs: Vec<MaterialMorphology>,
    pub bonds: Option<BondAnalysis>,
    pub rdf: Option<RdfResult>,
    pub rho: f64,
    pub shells: Option<RdfShells>,
    pub structure_factor: Option<StructureFactor>,
    pub order: Option<OrderMetrics>,
    pub order_history: Vec<[f64; 2]>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<MaterialMorphology>,
    pub mixing: Option<MixingFrame>,
    pub omitted_reason: Option<String>,
    pub omitted_observables: Vec<String>,
}

fn compute_pair_rdf_shells(
    rdf: Option<&RdfResult>,
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    is_3d: bool,
) -> BTreeMap<String, RdfShells> {
    let mut pair_rdf_shells = BTreeMap::new();
    let Some(r) = rdf else {
        return pair_rdf_shells;
    };
    let vol = effective_box_volume(snap, cfg.simulation.size.volume(is_3d)) as f64;
    if vol <= 0.0 {
        return pair_rdf_shells;
    }
    let n_sp = snap.species_names.len().max(cfg.species_count());
    let mut names_by_id: Vec<String> = (0..n_sp)
        .map(|i| {
            snap.species_names
                .get(i)
                .or_else(|| cfg.particles.get(i).map(|s| &s.name))
                .cloned()
                .unwrap_or_else(|| format!("S{i}"))
        })
        .collect();
    let mut species_counts: BTreeMap<String, usize> = BTreeMap::new();
    for &t in &snap.types {
        let idx = t as usize;
        if idx >= names_by_id.len() {
            names_by_id.resize(idx + 1, String::new());
        }
        if names_by_id[idx].is_empty() {
            names_by_id[idx] = format!("S{idx}");
        }
        *species_counts.entry(names_by_id[idx].clone()).or_insert(0) += 1;
    }
    for (pair_name, gr) in &r.pair_gr {
        let partner_count = names_by_id
            .iter()
            .enumerate()
            .find_map(|(a, name_a)| {
                let rest = pair_name.strip_prefix(name_a)?.strip_prefix('-')?;
                names_by_id
                    .iter()
                    .skip(a)
                    .find(|name_b| name_b.as_str() == rest)
                    .and_then(|name_b| species_counts.get(name_b).copied())
            })
            .or_else(|| {
                pair_name
                    .rsplit_once('-')
                    .and_then(|(_, b)| species_counts.get(b).copied())
            })
            .unwrap_or(0);
        if partner_count > 0 {
            let rho_b = partner_count as f64 / vol;
            if let Some(sh) = rdf_shells(&r.r_bins, gr, rho_b, is_3d) {
                pair_rdf_shells.insert(pair_name.clone(), sh);
            }
        }
    }
    pair_rdf_shells
}

fn resolve_structure_factor(
    rdf: Option<&RdfResult>,
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    rho: f64,
    is_3d: bool,
    cache_is_fresh: bool,
    guard: &mut HeavyObservableGuard,
) -> Option<StructureFactor> {
    if let Some(r) = rdf {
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
    }
}

fn compute_materials_pairs(
    snap: &ParticleSnapshot,
    params: &AnalyticsParams,
    primary_materials: Option<&MaterialMorphology>,
    guard: &mut HeavyObservableGuard,
) -> Vec<MaterialMorphology> {
    let mut materials_pairs = Vec::new();
    let mut pair_omitted_by_guard = false;
    for &opts in &params.materials_pairs {
        if let Some(primary) = primary_materials {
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
    materials_pairs
}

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
    let pair_rdf_shells = compute_pair_rdf_shells(rdf.as_ref(), snap, cfg, is_3d);
    let structure_factor = resolve_structure_factor(
        rdf.as_ref(),
        input,
        params,
        rho,
        is_3d,
        cache_is_fresh,
        &mut guard,
    );

    let order_cutoff = shells
        .as_ref()
        .and_then(|sh| sh.first_min_r)
        .map(|r| r as f32)
        .filter(|r| r.is_finite() && *r > 0.0);
    let order = guard.resolve("order_metrics", input.cached.order, || {
        compute_order_metrics(snap, order_cutoff)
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

    let bonds = if !cfg.resolve_bond_rules().is_empty() {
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
    let materials_pairs = compute_materials_pairs(snap, params, materials.as_ref(), &mut guard);
    let mixing = params
        .materials
        .filter(|_| snap.species_names.len() > 1)
        .and_then(|opts| {
            let cached = input.cached.mixing.filter(|m| m.step == snap.step);
            guard.resolve_fallible("mixing", cached, || mixing_snapshot(snap, opts.cutoff))
        });

    HeavyObservables {
        pair_rdf_shells,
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
