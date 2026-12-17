use crate::bonds::BondAnalysis;
use crate::stats::SeriesStats;
use hive_core::{ParticleSnapshot, SimulationConfig};
use std::collections::BTreeMap;

use crate::clustering::ClusterResult;
use crate::materials::MaterialMorphology;
use crate::mixing::MixingFrame;
use crate::msd::MsdPoint;
use crate::order::OrderMetrics;
use crate::rdf::RdfResult;
use crate::stats::{
    DensityProfile, DiffusionFit, Ensemble, RdfShells, StructureFactor, ThermoSummary,
};
use crate::thermo::{ThermoHistory, ThermoPoint};
use crate::velocity::VelocityHistogram;

use super::config::{AnalyticsParams, ExportCaveats, RunProvenance, ANALYTICS_SCHEMA_VERSION};
use super::summary_types::{
    SummaryBonds, SummaryClusterCurves, SummaryClusters, SummaryCurves, SummaryDensityProfile,
    SummaryMaterials, SummaryMixing, SummaryMsd, SummaryOrderHistory, SummaryOrderHistoryPoint,
    SummaryOrderParameters, SummaryPeak, SummaryRdf, SummaryReport, SummarySpeciesVelocity,
    SummaryStatistics, SummaryStructureFactor, SummaryThermodynamics, SummaryVelocityHistogram,
};

pub(super) struct SummaryReportInputs<'a> {
    pub order_stats: Option<SeriesStats>,
    pub pair_rdf_shells: &'a BTreeMap<String, RdfShells>,
    pub pair_structure_factors: &'a BTreeMap<String, StructureFactor>,
    pub per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
    pub materials_pairs: &'a [MaterialMorphology],
    pub bonds: Option<&'a BondAnalysis>,
    pub config: &'a SimulationConfig,
    pub snapshot: &'a ParticleSnapshot,
    pub wall_secs: Option<f64>,
    pub params: &'a AnalyticsParams,
    pub include_curves: bool,
    pub provenance: &'a RunProvenance,
    pub caveats: &'a ExportCaveats,
    pub thermo_history: &'a ThermoHistory,
    pub latest_thermo: &'a ThermoPoint,
    pub velocity_hist: &'a VelocityHistogram,
    pub rdf: Option<&'a RdfResult>,
    pub shells: Option<&'a RdfShells>,
    pub structure_factor: Option<&'a StructureFactor>,
    pub msd_history: &'a [MsdPoint],
    pub diffusion: Option<&'a DiffusionFit>,
    pub order: Option<&'a OrderMetrics>,
    pub order_history: &'a [[f64; 2]],
    pub density_profile: Option<&'a DensityProfile>,
    pub clusters: Option<&'a ClusterResult>,
    pub materials: Option<&'a MaterialMorphology>,
    pub mixing: Option<&'a MixingFrame>,
    pub thermo_stats: Option<&'a ThermoSummary>,
    pub rho: f64,
    pub ensemble: Ensemble,
    pub canonical: bool,
}

fn collect_pair_sq_peaks(
    pair_sq: &BTreeMap<String, StructureFactor>,
) -> BTreeMap<String, SummaryPeak> {
    if pair_sq.len() <= 1 {
        return BTreeMap::new();
    }
    pair_sq
        .iter()
        .filter_map(|(name, sq)| sq.peak.map(|(q, s)| (name.clone(), SummaryPeak { q, s })))
        .collect()
}

fn summarize_order_parameters(o: &OrderMetrics) -> SummaryOrderParameters {
    SummaryOrderParameters {
        psi4_local_mean: o.psi4_local_mean,
        psi6_local_mean: o.psi6_local_mean,
        q4_local_mean: o.q4_local_mean,
        q6_local_mean: o.q6_local_mean,
        cutoff_used: o.cutoff_used,
        qualified_fraction: o.qualified_fraction,
        mean_neighbors: o.mean_neighbors,
        psi4_global: o.psi4_global,
        psi6_global: o.psi6_global,
        q4_global: o.q4_global,
        q6_global: o.q6_global,
    }
}

fn summarize_materials(m: &MaterialMorphology) -> SummaryMaterials<'_> {
    SummaryMaterials {
        species_a_id: m.options.species_a,
        species_b_id: m.options.species_b,
        axis_name: ["x", "y", "z"][m.options.axis.min(2)],
        species_a: m.options.species_a,
        species_b: m.options.species_b,
        species_a_name: &m.species_a_name,
        species_b_name: &m.species_b_name,
        cutoff: m.options.cutoff,
        axis: m.options.axis,
        bins: m.options.bins,
        count_a: m.count_a,
        count_b: m.count_b,
        pair_count: m.pair_count,
        coordination_a: m.coordination_a,
        coordination_b: m.coordination_b,
        aggregate_count: m.aggregate_count,
        largest_aggregate: m.largest_aggregate,
        overlap: m.overlap,
        axis_min: m.axis_min,
        axis_length: m.axis_length,
    }
}

fn summarize_curves<'a>(ctx: &SummaryReportInputs<'a>) -> SummaryCurves<'a> {
    SummaryCurves {
        thermodynamics: ctx.thermo_history.points(),
        velocity_histogram: ctx.velocity_hist,
        rdf: ctx.rdf,
        structure_factor: ctx.structure_factor,
        pair_structure_factors: (ctx.pair_structure_factors.len() > 1)
            .then_some(ctx.pair_structure_factors),
        msd: ctx.msd_history,
        order_history: ctx.order_history,
        density_profile: ctx.density_profile,
        clusters: ctx.clusters.map(|c| SummaryClusterCurves {
            sizes: &c.sizes,
            size_histogram: &c.size_histogram,
        }),
        materials: ctx.materials,
        materials_pairs: ctx.materials_pairs,
        mixing: ctx.mixing,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub(super) fn build_summary_report<'a>(ctx: &SummaryReportInputs<'a>) -> SummaryReport<'a> {
    let snap = ctx.snapshot;
    let cfg = ctx.config;
    let sq_peak = ctx.structure_factor.and_then(|s| s.peak);
    let order_metric_name = if snap.is_3d { "q6" } else { "psi6" };

    let latest_thermo = ctx.latest_thermo;
    let thermo_history = ctx.thermo_history;
    let species_names = cfg.species_names();
    let first_thermo = thermo_history.points().first().unwrap_or(latest_thermo);
    let count_len = latest_thermo
        .per_species_counts
        .len()
        .max(first_thermo.per_species_counts.len());
    let mut per_species_count_deltas = Vec::with_capacity(count_len);
    let mut species_counts = BTreeMap::new();
    let mut species_count_deltas = BTreeMap::new();
    for s in 0..count_len {
        let initial = first_thermo.per_species_counts.get(s).copied().unwrap_or(0);
        let latest_c = latest_thermo
            .per_species_counts
            .get(s)
            .copied()
            .unwrap_or(0);
        let delta = latest_c as i64 - initial as i64;
        per_species_count_deltas.push(delta);
        let name = species_names
            .get(s)
            .filter(|n| !n.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| format!("species_{s}"));
        species_counts.insert(name.clone(), latest_c);
        species_count_deltas.insert(name, delta);
    }

    SummaryReport {
        schema_version: ANALYTICS_SCHEMA_VERSION,
        name: &cfg.name,
        backend: &ctx.provenance.backend,
        step: snap.step,
        sim_time: snap.sim_time,
        particle_count: snap.len(),
        is_3d: snap.is_3d,
        box_size: snap.box_size,
        boundary: format!("{:?}", snap.boundary),
        integrator: format!("{:?}", cfg.simulation.integrator),
        thermostat: format!("{:?}", cfg.simulation.thermostat),
        wall_seconds: ctx.wall_secs,
        provenance: ctx.provenance,
        caveats: ctx.caveats,
        thermodynamics: SummaryThermodynamics {
            kinetic_energy: ctx.latest_thermo.kinetic_energy,
            potential_energy: ctx.latest_thermo.potential_energy,
            total_energy: ctx.latest_thermo.total_energy,
            temperature: ctx.latest_thermo.temperature,
            msqv: ctx.latest_thermo.msqv,
            pressure: ctx.latest_thermo.pressure,
            per_species_msqv: &ctx.latest_thermo.per_species_msqv,
            per_species_counts: &latest_thermo.per_species_counts,
            per_species_count_deltas,
            species_counts,
            species_count_deltas,
            samples_recorded: ctx.thermo_history.len(),
        },
        velocity_histogram: SummaryVelocityHistogram {
            mean_speed: ctx.velocity_hist.mean_speed,
            rms_speed: ctx.velocity_hist.rms_speed,
            bins: ctx.velocity_hist.bin_centers.len(),
            per_species: if ctx.velocity_hist.per_species.len() > 1 {
                ctx.velocity_hist
                    .per_species
                    .iter()
                    .map(|sp| {
                        (
                            sp.species_name.clone(),
                            SummarySpeciesVelocity {
                                count: sp.count,
                                mass: sp.mass,
                                mean_speed: sp.mean_speed,
                                rms_speed: sp.rms_speed,
                            },
                        )
                    })
                    .collect()
            } else {
                BTreeMap::new()
            },
        },
        rdf: ctx.rdf.map(|r| SummaryRdf {
            r_max: ctx.params.rdf_r_max,
            bins: r.r_bins.len(),
            pair_count: r.pair_gr.len(),
            shells: ctx.shells,
            pair_shells: ctx.pair_rdf_shells,
        }),
        structure_factor: ctx.structure_factor.map(|s| SummaryStructureFactor {
            q_points: s.q.len(),
            peak: s.peak.map(|(q, s)| SummaryPeak { q, s }),
            pair_peaks: collect_pair_sq_peaks(ctx.pair_structure_factors),
        }),
        msd: SummaryMsd {
            samples_recorded: ctx.msd_history.len(),
            latest: ctx.msd_history.last(),
            diffusion: ctx.diffusion,
            per_species_diffusion: ctx.per_species_diffusion,
        },
        order_parameters: ctx.order.map(summarize_order_parameters),
        order_history: SummaryOrderHistory {
            metric: order_metric_name,
            stats: ctx.order_stats,
            samples_recorded: ctx.order_history.len(),
            latest: ctx.order_history.last().map(|p| SummaryOrderHistoryPoint {
                time: p[0],
                value: p[1],
            }),
        },
        density_profile: ctx.density_profile.map(|d| SummaryDensityProfile {
            axis: d.axis,
            bins: d.centers.len(),
            segregation: d.segregation,
            species_count: d.per_species.len(),
        }),
        statistics: SummaryStatistics {
            equilibration_discard: ctx.params.stats_discard,
            msd_fit_skip: ctx.params.msd_fit_skip,
            number_density: ctx.rho,
            ensemble: ctx.ensemble,
            canonical_fluctuations: ctx.canonical,
            thermo: ctx.thermo_stats,
            diffusion: ctx.diffusion,
            per_species_diffusion: ctx.per_species_diffusion,
            rdf_shells: ctx.shells,
            pair_rdf_shells: ctx.pair_rdf_shells,
            structure_factor_peak: sq_peak.map(|(q, s)| SummaryPeak { q, s }),
            pair_structure_factor_peaks: collect_pair_sq_peaks(ctx.pair_structure_factors),
        },
        clusters: ctx.clusters.map(|c| SummaryClusters {
            num_clusters: c.num_clusters,
            noise_count: c.noise_count,
            mean_size: c.mean_size,
            largest_cluster: c.largest_cluster,
            size_histogram: &c.size_histogram,
        }),
        bonds: ctx.bonds.map(|b| SummaryBonds {
            total_bonds: b.total_bonds,
            periodic_wrapping_bonds: b.periodic_wrapping_bonds,
            mean_length: b.mean_length,
            min_length: b.min_length,
            max_length: b.max_length,
            std_length: b.std_length,
            per_pair: &b.per_pair,
        }),
        materials: ctx.materials.map(summarize_materials),
        materials_pairs: ctx
            .materials_pairs
            .iter()
            .map(summarize_materials)
            .collect(),
        mixing: ctx.mixing.map(|m| SummaryMixing {
            cutoff: ctx.params.materials.map_or(0.0, |o| o.cutoff),
            contacts: m.contacts,
            unlike: m.unlike,
            unlike_fraction: m.unlike_fraction,
            random_unlike: m.random_unlike,
            mixing_ratio: m.mixing_ratio,
            domains: m.domains,
            largest_domain: m.largest_domain,
            species_counts: &m.species_counts,
            largest_by_species: &m.largest_by_species,
            pairs: &m.pairs,
        }),
        curves: ctx.include_curves.then(|| summarize_curves(ctx)),
    }
}
