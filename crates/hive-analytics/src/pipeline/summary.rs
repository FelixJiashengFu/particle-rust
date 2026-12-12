use hive_core::{ParticleSnapshot, SimulationConfig};
use serde::Serialize;

use crate::clustering::ClusterResult;
use crate::materials::MaterialMorphology;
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
pub(super) struct SummaryThermodynamics<'a> {
    pub kinetic_energy: f32,
    pub potential_energy: f32,
    pub total_energy: f32,
    pub temperature: f32,
    pub msqv: f32,
    pub pressure: f32,
    pub per_species_msqv: &'a [f32],
    pub samples_recorded: usize,
}

#[derive(Serialize)]
pub(super) struct SummaryVelocityHistogram {
    pub mean_speed: f32,
    pub rms_speed: f32,
    pub bins: usize,
}

#[derive(Serialize)]
pub(super) struct SummaryRdf<'a> {
    pub r_max: f32,
    pub bins: usize,
    pub pair_count: usize,
    pub shells: Option<&'a RdfShells>,
}

#[derive(Serialize)]
pub(super) struct SummaryPeak {
    pub q: f64,
    pub s: f64,
}

#[derive(Serialize)]
pub(super) struct SummaryStructureFactor {
    pub q_points: usize,
    pub peak: Option<SummaryPeak>,
}

#[derive(Serialize)]
pub(super) struct SummaryMsd<'a> {
    pub samples_recorded: usize,
    pub latest: Option<&'a MsdPoint>,
    pub diffusion: Option<&'a DiffusionFit>,
}

#[derive(Serialize)]
pub(super) struct SummaryOrderParameters {
    pub psi4_local_mean: f32,
    pub psi6_local_mean: f32,
    pub q4_local_mean: f32,
    pub q6_local_mean: f32,
    pub cutoff_used: f32,
    pub qualified_fraction: f32,
    pub mean_neighbors: f32,

    pub psi4_global: f32,
    pub psi6_global: f32,
    pub q4_global: f32,
    pub q6_global: f32,
}

#[derive(Serialize)]
pub(super) struct SummaryOrderHistoryPoint {
    pub time: f64,
    pub value: f64,
}

#[derive(Serialize)]
pub(super) struct SummaryOrderHistory {
    pub metric: &'static str,
    pub samples_recorded: usize,
    pub latest: Option<SummaryOrderHistoryPoint>,
}

#[derive(Serialize)]
pub(super) struct SummaryDensityProfile {
    pub axis: usize,
    pub bins: usize,
    pub segregation: f64,
    pub species_count: usize,
}

#[derive(Serialize)]
pub(super) struct SummaryStatistics<'a> {
    pub equilibration_discard: f64,
    pub msd_fit_skip: f64,
    pub number_density: f64,
    pub ensemble: Ensemble,
    pub canonical_fluctuations: bool,
    pub thermo: Option<&'a ThermoSummary>,
    pub diffusion: Option<&'a DiffusionFit>,
    pub rdf_shells: Option<&'a RdfShells>,
    pub structure_factor_peak: Option<SummaryPeak>,
}

#[derive(Serialize)]
pub(super) struct SummaryClusters<'a> {
    pub num_clusters: usize,
    pub noise_count: usize,
    pub mean_size: f32,
    pub largest_cluster: usize,
    pub size_histogram: &'a [(usize, usize)],
}

#[derive(Serialize)]
pub(super) struct SummaryMaterials<'a> {
    pub species_a_id: usize,
    pub species_b_id: usize,
    pub axis_name: &'static str,
    pub species_a: usize,
    pub species_b: usize,
    pub species_a_name: &'a str,
    pub species_b_name: &'a str,
    pub cutoff: f32,
    pub axis: usize,
    pub bins: usize,
    pub count_a: usize,
    pub count_b: usize,
    pub pair_count: u64,
    pub coordination_a: Option<f64>,
    pub coordination_b: Option<f64>,
    pub aggregate_count: Option<usize>,
    pub largest_aggregate: Option<usize>,
    pub overlap: Option<f64>,
    pub axis_min: f64,
    pub axis_length: f64,
}

#[derive(Serialize)]
pub(super) struct SummaryClusterCurves<'a> {
    pub sizes: &'a [usize],
    pub size_histogram: &'a [(usize, usize)],
}

#[derive(Serialize)]
pub(super) struct SummaryCurves<'a> {
    pub thermodynamics: &'a [ThermoPoint],
    pub velocity_histogram: &'a VelocityHistogram,
    pub rdf: Option<&'a RdfResult>,
    pub structure_factor: Option<&'a StructureFactor>,
    pub msd: &'a [MsdPoint],
    pub order_history: &'a [[f64; 2]],
    pub density_profile: Option<&'a DensityProfile>,
    pub clusters: Option<SummaryClusterCurves<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub materials: Option<&'a MaterialMorphology>,
}

#[derive(Serialize)]
pub(super) struct SummaryReport<'a> {
    pub schema_version: &'static str,
    pub name: &'a str,
    pub backend: &'a str,
    pub step: u64,
    pub sim_time: f64,
    pub particle_count: usize,
    pub is_3d: bool,
    pub box_size: [f32; 3],
    pub boundary: String,
    pub integrator: String,
    pub thermostat: String,
    pub wall_seconds: Option<f64>,
    pub provenance: &'a RunProvenance,
    pub caveats: &'a ExportCaveats,
    pub thermodynamics: SummaryThermodynamics<'a>,
    pub velocity_histogram: SummaryVelocityHistogram,
    pub rdf: Option<SummaryRdf<'a>>,
    pub structure_factor: Option<SummaryStructureFactor>,
    pub msd: SummaryMsd<'a>,
    pub order_parameters: Option<SummaryOrderParameters>,
    pub order_history: SummaryOrderHistory,
    pub density_profile: Option<SummaryDensityProfile>,
    pub statistics: SummaryStatistics<'a>,
    pub clusters: Option<SummaryClusters<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub materials: Option<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curves: Option<SummaryCurves<'a>>,
}

pub(super) struct SummaryReportInputs<'a> {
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
    }
}

pub(super) fn build_summary_report<'a>(ctx: &SummaryReportInputs<'a>) -> SummaryReport<'a> {
    let snap = ctx.snapshot;
    let cfg = ctx.config;
    let sq_peak = ctx.structure_factor.and_then(|s| s.peak);
    let order_metric_name = if snap.is_3d { "q6" } else { "psi6" };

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
        }),
        structure_factor: ctx.structure_factor.map(|s| SummaryStructureFactor {
            q_points: s.q.len(),
            peak: s.peak.map(|(q, s)| SummaryPeak { q, s }),
        }),
        msd: SummaryMsd {
            samples_recorded: ctx.msd_history.len(),
            latest: ctx.msd_history.last(),
            diffusion: ctx.diffusion,
        },
        order_parameters: ctx.order.map(summarize_order_parameters),
        order_history: SummaryOrderHistory {
            metric: order_metric_name,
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
            rdf_shells: ctx.shells,
            structure_factor_peak: sq_peak.map(|(q, s)| SummaryPeak { q, s }),
        },
        clusters: ctx.clusters.map(|c| SummaryClusters {
            num_clusters: c.num_clusters,
            noise_count: c.noise_count,
            mean_size: c.mean_size,
            largest_cluster: c.largest_cluster,
            size_histogram: &c.size_histogram,
        }),
        materials: ctx.materials.map(summarize_materials),
        curves: ctx.include_curves.then(|| summarize_curves(ctx)),
    }
}
