use crate::bonds::{BondAnalysis, BondPairSummary};
use crate::stats::SeriesStats;
use hive_core::{ParticleSnapshot, SimulationConfig};
use serde::Serialize;
use std::collections::BTreeMap;

use crate::clustering::ClusterResult;
use crate::materials::MaterialMorphology;
use crate::mixing::{MixingFrame, PairMix};
use crate::msd::MsdPoint;
use crate::order::OrderMetrics;
use crate::rdf::RdfResult;
use crate::stats::{
    DensityProfile, DiffusionFit, Ensemble, RdfShells, StructureFactor, ThermoSummary,
};
use crate::thermo::{ThermoHistory, ThermoPoint};
use crate::velocity::VelocityHistogram;

use super::config::{AnalyticsParams, ExportCaveats, RunProvenance, ANALYTICS_SCHEMA_VERSION};

#[derive(Serialize)]
struct SummaryThermodynamics<'a> {
    kinetic_energy: f32,
    potential_energy: f32,
    total_energy: f32,
    temperature: f32,
    msqv: f32,
    pressure: f32,
    per_species_msqv: &'a [f32],
    per_species_counts: &'a [usize],
    per_species_count_deltas: Vec<i64>,
    species_counts: BTreeMap<String, usize>,
    species_count_deltas: BTreeMap<String, i64>,
    samples_recorded: usize,
}

#[derive(Serialize)]
struct SummaryVelocityHistogram {
    mean_speed: f32,
    rms_speed: f32,
    bins: usize,
}

#[derive(Serialize)]
struct SummaryRdf<'a> {
    r_max: f32,
    bins: usize,
    pair_count: usize,
    shells: Option<&'a RdfShells>,
    pair_shells: &'a BTreeMap<String, RdfShells>,
}

#[derive(Serialize)]
struct SummaryPeak {
    q: f64,
    s: f64,
}

#[derive(Serialize)]
struct SummaryStructureFactor {
    q_points: usize,
    peak: Option<SummaryPeak>,
}

#[derive(Serialize)]
struct SummaryMsd<'a> {
    samples_recorded: usize,
    latest: Option<&'a MsdPoint>,
    diffusion: Option<&'a DiffusionFit>,
    per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
}

#[derive(Serialize)]
struct SummaryOrderParameters {
    psi4_local_mean: f32,
    psi6_local_mean: f32,
    q4_local_mean: f32,
    q6_local_mean: f32,
    cutoff_used: f32,
    qualified_fraction: f32,
    mean_neighbors: f32,

    psi4_global: f32,
    psi6_global: f32,
    q4_global: f32,
    q6_global: f32,
}

#[derive(Serialize)]
struct SummaryOrderHistoryPoint {
    time: f64,
    value: f64,
}

#[derive(Serialize)]
struct SummaryOrderHistory {
    metric: &'static str,
    samples_recorded: usize,
    latest: Option<SummaryOrderHistoryPoint>,
    stats: Option<SeriesStats>,
}

#[derive(Serialize)]
struct SummaryDensityProfile {
    axis: usize,
    bins: usize,
    segregation: f64,
    species_count: usize,
}

#[derive(Serialize)]
struct SummaryStatistics<'a> {
    equilibration_discard: f64,
    msd_fit_skip: f64,
    number_density: f64,
    ensemble: Ensemble,
    canonical_fluctuations: bool,
    thermo: Option<&'a ThermoSummary>,
    diffusion: Option<&'a DiffusionFit>,
    per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
    rdf_shells: Option<&'a RdfShells>,
    pair_rdf_shells: &'a BTreeMap<String, RdfShells>,
    structure_factor_peak: Option<SummaryPeak>,
}

#[derive(Serialize)]
struct SummaryBonds<'a> {
    total_bonds: usize,
    periodic_wrapping_bonds: usize,
    mean_length: Option<f64>,
    min_length: Option<f64>,
    max_length: Option<f64>,
    std_length: Option<f64>,
    per_pair: &'a [BondPairSummary],
}

#[derive(Serialize)]
struct SummaryClusters<'a> {
    num_clusters: usize,
    noise_count: usize,
    mean_size: f32,
    largest_cluster: usize,
    size_histogram: &'a [(usize, usize)],
}

#[derive(Serialize)]
struct SummaryMaterials<'a> {
    species_a_id: usize,
    species_b_id: usize,
    axis_name: &'static str,
    species_a: usize,
    species_b: usize,
    species_a_name: &'a str,
    species_b_name: &'a str,
    cutoff: f32,
    axis: usize,
    bins: usize,
    count_a: usize,
    count_b: usize,
    pair_count: u64,
    coordination_a: Option<f64>,
    coordination_b: Option<f64>,
    aggregate_count: Option<usize>,
    largest_aggregate: Option<usize>,
    overlap: Option<f64>,
    axis_min: f64,
    axis_length: f64,
}

#[derive(Serialize)]
struct SummaryMixing<'a> {
    cutoff: f32,
    contacts: u64,
    unlike: u64,
    unlike_fraction: Option<f64>,
    random_unlike: Option<f64>,
    mixing_ratio: Option<f64>,
    domains: usize,
    largest_domain: usize,
    species_counts: &'a [usize],
    largest_by_species: &'a [usize],
    pairs: &'a [PairMix],
}

#[derive(Serialize)]
struct SummaryClusterCurves<'a> {
    sizes: &'a [usize],
    size_histogram: &'a [(usize, usize)],
}

fn slice_is_empty<T>(s: &&[T]) -> bool {
    s.is_empty()
}

#[derive(Serialize)]
struct SummaryCurves<'a> {
    thermodynamics: &'a [ThermoPoint],
    velocity_histogram: &'a VelocityHistogram,
    rdf: Option<&'a RdfResult>,
    structure_factor: Option<&'a StructureFactor>,
    msd: &'a [MsdPoint],
    order_history: &'a [[f64; 2]],
    density_profile: Option<&'a DensityProfile>,
    clusters: Option<SummaryClusterCurves<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    materials: Option<&'a MaterialMorphology>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    materials_pairs: &'a [MaterialMorphology],
    #[serde(skip_serializing_if = "Option::is_none")]
    mixing: Option<&'a MixingFrame>,
}

#[derive(Serialize)]
pub(super) struct SummaryReport<'a> {
    schema_version: &'static str,
    name: &'a str,
    backend: &'a str,
    step: u64,
    sim_time: f64,
    particle_count: usize,
    is_3d: bool,
    box_size: [f32; 3],
    boundary: String,
    integrator: String,
    thermostat: String,
    wall_seconds: Option<f64>,
    provenance: &'a RunProvenance,
    caveats: &'a ExportCaveats,
    thermodynamics: SummaryThermodynamics<'a>,
    velocity_histogram: SummaryVelocityHistogram,
    rdf: Option<SummaryRdf<'a>>,
    structure_factor: Option<SummaryStructureFactor>,
    msd: SummaryMsd<'a>,
    order_parameters: Option<SummaryOrderParameters>,
    order_history: SummaryOrderHistory,
    density_profile: Option<SummaryDensityProfile>,
    statistics: SummaryStatistics<'a>,
    clusters: Option<SummaryClusters<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bonds: Option<SummaryBonds<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    materials: Option<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    materials_pairs: Vec<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mixing: Option<SummaryMixing<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    curves: Option<SummaryCurves<'a>>,
}

pub(super) struct SummaryReportInputs<'a> {
    pub order_stats: Option<SeriesStats>,
    pub pair_rdf_shells: &'a BTreeMap<String, RdfShells>,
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
