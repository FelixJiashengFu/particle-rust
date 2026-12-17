use crate::bonds::{summarize_bonds, BondAnalysis};
use crate::spatial::effective_box_volume;
use crate::stats::{per_species_diffusion_fits, series_stats, SeriesStats};
use anyhow::Result;
use serde_json::Value;
use std::collections::BTreeMap;

use crate::clustering::{dbscan_clusters, ClusterOptions, ClusterResult};
use crate::export::to_finite_json_value;
use crate::materials::{materials_morphology, MaterialMorphology};
use crate::msd::MsdPoint;
use crate::order::{compute_order_metrics, OrderMetrics};
use crate::rdf::{compute_rdf, RdfResult};
use crate::stats::{
    density_profile, diffusion_fit_with_origin, number_density, rdf_shells, structure_factor,
    thermo_summary, DensityProfile, DiffusionFit, Ensemble, RdfShells, StructureFactor,
    ThermoSummary,
};
use crate::thermo::{compute_thermo, ThermoHistory, ThermoPoint};
use crate::velocity::{compute_velocity_histogram, VelocityHistogram};

use super::bundle::AnalyticsExportBundle;
use super::config::{
    ensemble_of, non_canonical_reason, AnalyticsExportInput, AnalyticsParams, DriftSignificance,
    ExportCaveats, RunProvenance, ANALYTICS_SCHEMA_VERSION,
};
use super::summary::{build_summary_report, SummaryReportInputs};

struct HeavyObservableGuard {
    cache_is_fresh: bool,
    heavy_allowed: bool,
    particle_count: usize,
    max_heavy_particles: usize,
    omitted_observables: Vec<String>,
    omitted_reason: Option<String>,
}

impl HeavyObservableGuard {
    fn new(cache_is_fresh: bool, particle_count: usize, max_heavy_particles: usize) -> Self {
        Self {
            cache_is_fresh,
            heavy_allowed: particle_count <= max_heavy_particles,
            particle_count,
            max_heavy_particles,
            omitted_observables: Vec::new(),
            omitted_reason: None,
        }
    }

    fn guard_reason(&self) -> String {
        format!(
            "particle count {} exceeds max_heavy_particles guard ({})",
            self.particle_count, self.max_heavy_particles
        )
    }

    fn record_guard_omission(&mut self, name: &str) {
        self.omitted_observables.push(name.to_string());
        let reason = self.guard_reason();
        self.omitted_reason.get_or_insert(reason);
    }

    fn record_error_omission(&mut self, name: &str, err: &anyhow::Error) {
        self.omitted_observables.push(name.to_string());
        let msg = format!("{name}: {err}");
        match self.omitted_reason.as_mut() {
            Some(existing) => {
                existing.push_str("; ");
                existing.push_str(&msg);
            }
            None => self.omitted_reason = Some(msg),
        }
    }

    fn resolve<T: Clone>(
        &mut self,
        name: &str,
        cached: Option<&T>,
        compute: impl FnOnce() -> T,
    ) -> Option<T> {
        self.resolve_fallible(name, cached, || Ok(compute()))
    }

    fn resolve_fallible<T: Clone>(
        &mut self,
        name: &str,
        cached: Option<&T>,
        compute: impl FnOnce() -> Result<T>,
    ) -> Option<T> {
        if self.cache_is_fresh {
            if let Some(val) = cached {
                return Some(val.clone());
            }
        }
        if self.heavy_allowed {
            match compute() {
                Ok(val) => Some(val),
                Err(err) => {
                    self.record_error_omission(name, &err);
                    None
                }
            }
        } else {
            self.record_guard_omission(name);
            None
        }
    }
}

struct LightweightObservables {
    thermo_history: ThermoHistory,
    latest_thermo: ThermoPoint,
    velocity_hist: VelocityHistogram,
    density_prof: Option<DensityProfile>,
}

struct HeavyObservables {
    pair_rdf_shells: BTreeMap<String, RdfShells>,
    order_stats: Option<SeriesStats>,
    materials_pairs: Vec<MaterialMorphology>,
    bonds: Option<BondAnalysis>,
    rdf: Option<RdfResult>,
    rho: f64,
    shells: Option<RdfShells>,
    structure_factor: Option<StructureFactor>,
    order: Option<OrderMetrics>,
    order_history: Vec<[f64; 2]>,
    clusters: Option<ClusterResult>,
    materials: Option<MaterialMorphology>,
    omitted_reason: Option<String>,
    omitted_observables: Vec<String>,
}

struct SummaryStatisticsStage {
    per_species_diffusion: BTreeMap<String, DiffusionFit>,
    msd_history: Vec<MsdPoint>,
    diffusion: Option<DiffusionFit>,
    ensemble: Ensemble,
    canonical: bool,
    thermo_stats: Option<ThermoSummary>,
    caveats: ExportCaveats,
}

fn compute_lightweight_observables(
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    cache_is_fresh: bool,
) -> LightweightObservables {
    let (snap, cfg, is_3d) = (input.snapshot, input.config, input.snapshot.is_3d);
    // Ensure thermo history has at least the latest snapshot point for export.
    let mut thermo_history = input.thermo_history.clone();
    if thermo_history.is_empty() {
        thermo_history.push(compute_thermo(snap, cfg, input.virial));
    }
    let latest_thermo = thermo_history
        .latest()
        .cloned()
        .unwrap_or_else(|| compute_thermo(snap, cfg, input.virial));

    // O(N) observables are always fast and safe to compute.
    let velocity_hist = if cache_is_fresh {
        input
            .cached
            .velocity_hist
            .filter(|vh| vh.bin_centers.len() == params.velocity_bins)
            .cloned()
            .unwrap_or_else(|| compute_velocity_histogram(snap, params.velocity_bins))
    } else {
        compute_velocity_histogram(snap, params.velocity_bins)
    };

    let density_prof = if cache_is_fresh {
        input
            .cached
            .density_profile
            .filter(|dp| {
                dp.axis == params.density_axis.min(if is_3d { 2 } else { 1 })
                    && dp.centers.len() == params.density_bins
            })
            .cloned()
            .or_else(|| density_profile(snap, params.density_axis, params.density_bins))
    } else {
        density_profile(snap, params.density_axis, params.density_bins)
    };

    LightweightObservables {
        thermo_history,
        latest_thermo,
        velocity_hist,
        density_prof,
    }
}

fn reconcile_order_history(
    input_history: Option<&[[f64; 2]]>,
    order: Option<&OrderMetrics>,
    sim_time: f64,
    is_3d: bool,
) -> Vec<[f64; 2]> {
    let mut order_history: Vec<[f64; 2]> = input_history.map(|h| h.to_vec()).unwrap_or_default();
    if let Some(ord) = order {
        let primary = if is_3d {
            ord.q6_global as f64
        } else {
            ord.psi6_global as f64
        };
        if primary.is_finite() {
            match order_history.last_mut() {
                Some(last) if (sim_time - last[0]).abs() <= 1e-12 => {
                    *last = [sim_time, primary];
                }
                Some(last) if sim_time <= last[0] + 1e-12 => {}
                _ => {
                    order_history.push([sim_time, primary]);
                }
            }
        }
    }
    order_history
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
fn compute_heavy_observables(
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    cache_is_fresh: bool,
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

    let mut pair_rdf_shells = BTreeMap::new();
    if let Some(ref r) = rdf {
        let vol = effective_box_volume(snap, cfg.simulation.size.volume(is_3d)) as f64;
        if vol > 0.0 {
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
        }
    }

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

    let order_cutoff = shells
        .as_ref()
        .and_then(|sh| sh.first_min_r)
        .map(|r| r as f32)
        .filter(|r| r.is_finite() && *r > 0.0);
    let order = guard.resolve("order_metrics", input.cached.order, || {
        compute_order_metrics(snap, order_cutoff)
    });
    let order_history =
        reconcile_order_history(input.order_history, order.as_ref(), snap.sim_time, is_3d);

    let order_stats = if order_history.len() >= 4 {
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
        omitted_reason: guard.omitted_reason,
        omitted_observables: guard.omitted_observables,
    }
}

fn compute_summary_statistics(
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    provenance: &RunProvenance,
    thermo_history: &ThermoHistory,
    omitted_reason: Option<String>,
    omitted_observables: Vec<String>,
) -> SummaryStatisticsStage {
    let (snap, cfg, is_3d) = (input.snapshot, input.config, input.snapshot.is_3d);
    let msd_history: Vec<MsdPoint> = input.msd_history.map(|m| m.to_vec()).unwrap_or_default();
    let diffusion = (!msd_history.is_empty())
        .then(|| {
            diffusion_fit_with_origin(
                &msd_history,
                is_3d,
                params.msd_fit_skip,
                input.msd_origin_time,
            )
        })
        .flatten();
    let species_names = cfg.species_names();
    let per_species_diffusion = if !msd_history.is_empty() {
        per_species_diffusion_fits(
            &msd_history,
            &species_names,
            is_3d,
            params.msd_fit_skip,
            input.msd_origin_time,
        )
    } else {
        BTreeMap::new()
    };
    let (ensemble, canonical) = ensemble_of(cfg, provenance.annealing);
    let nc_reason = non_canonical_reason(cfg, provenance.annealing);
    let selection_active = provenance.selection.is_some();
    let thermo_stats = if selection_active {
        None
    } else {
        thermo_summary(
            thermo_history.points(),
            snap.len(),
            is_3d,
            ensemble,
            params.stats_discard,
        )
    };
    let drift_significant = thermo_stats
        .as_ref()
        .map(DriftSignificance::from_thermo_summary);
    let mut caveats = ExportCaveats {
        canonical_fluctuations: canonical,
        non_canonical_reason: nc_reason,
        drift_significant,
        omitted_reason,
        omitted_observables,
    };
    if selection_active {
        caveats.record_active_selection_omissions();
    }
    SummaryStatisticsStage {
        per_species_diffusion,
        msd_history,
        diffusion,
        ensemble,
        canonical,
        thermo_stats,
        caveats,
    }
}

/// Shared pipeline that computes missing or stale observables under a single parameter set
/// and assembles versioned JSON/CSV export bundles.
pub struct AnalyticsExportPipeline;

impl AnalyticsExportPipeline {
    pub fn build(input: &AnalyticsExportInput<'_>) -> AnalyticsExportBundle {
        let params = input.export_config.params.sanitized();
        let mut export_config = input.export_config.clone();
        export_config.params = params.clone();

        let mut provenance = input.provenance.clone();
        provenance.schema_version = ANALYTICS_SCHEMA_VERSION.to_string();
        provenance.analytics_params = params.clone();

        let snap = input.snapshot;
        let cache_is_fresh = !input.force_recompute && input.cached.step == Some(snap.step);

        let light = compute_lightweight_observables(input, &params, cache_is_fresh);
        let heavy = compute_heavy_observables(input, &params, cache_is_fresh);
        let stats = compute_summary_statistics(
            input,
            &params,
            &provenance,
            &light.thermo_history,
            heavy.omitted_reason,
            heavy.omitted_observables,
        );

        let report = build_summary_report(&SummaryReportInputs {
            config: input.config,
            pair_rdf_shells: &heavy.pair_rdf_shells,
            per_species_diffusion: &stats.per_species_diffusion,
            materials_pairs: &heavy.materials_pairs,
            bonds: heavy.bonds.as_ref(),
            order_stats: heavy.order_stats,
            snapshot: snap,
            wall_secs: input.wall_secs,
            params: &params,
            include_curves: export_config.include_curves,
            provenance: &provenance,
            caveats: &stats.caveats,
            thermo_history: &light.thermo_history,
            latest_thermo: &light.latest_thermo,
            velocity_hist: &light.velocity_hist,
            rdf: heavy.rdf.as_ref(),
            shells: heavy.shells.as_ref(),
            structure_factor: heavy.structure_factor.as_ref(),
            msd_history: &stats.msd_history,
            diffusion: stats.diffusion.as_ref(),
            order: heavy.order.as_ref(),
            order_history: &heavy.order_history,
            density_profile: light.density_prof.as_ref(),
            clusters: heavy.clusters.as_ref(),
            materials: heavy.materials.as_ref(),
            thermo_stats: stats.thermo_stats.as_ref(),
            rho: heavy.rho,
            ensemble: stats.ensemble,
            canonical: stats.canonical,
        });

        let (summary_json, summary_validation_error) = match to_finite_json_value(&report) {
            Ok(val) => (val, None),
            Err(err) => (Value::Null, Some(err.to_string())),
        };

        AnalyticsExportBundle {
            thermo_history: light.thermo_history,
            pair_rdf_shells: heavy.pair_rdf_shells,
            per_species_diffusion: stats.per_species_diffusion,
            materials_pairs: heavy.materials_pairs,
            bonds: heavy.bonds,
            velocity_hist: light.velocity_hist,
            rdf: heavy.rdf,
            rdf_shells: heavy.shells,
            structure_factor: heavy.structure_factor,
            msd_history: stats.msd_history,
            diffusion: stats.diffusion,
            order: heavy.order,
            order_history: heavy.order_history,
            density_profile: light.density_prof,
            clusters: heavy.clusters,
            materials: heavy.materials,
            thermo_stats: stats.thermo_stats,
            provenance,
            caveats: stats.caveats,
            export_config,
            summary_json,
            species_names: input.config.species_names(),
            is_3d: snap.is_3d,
            summary_validation_error,
        }
    }
}
