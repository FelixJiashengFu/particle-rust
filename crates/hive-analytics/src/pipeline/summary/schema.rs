use std::collections::BTreeMap;

use hive_core::{ParticleSnapshot, SimulationConfig};
use serde::Serialize;

use crate::bonds::{BondAnalysis, BondPairSummary};
use crate::clustering::ClusterResult;
use crate::materials::MaterialMorphology;
use crate::mixing::{MixingFrame, PairMix};
use crate::msd::MsdPoint;
use crate::order::OrderMetrics;
use crate::rdf::RdfResult;
use crate::stats::{
    DensityProfile, DiffusionFit, Ensemble, RdfShells, SeriesStats, StructureFactor, ThermoSummary,
};
use crate::thermo::{ThermoHistory, ThermoPoint};
use crate::velocity::VelocityHistogram;

use super::super::config::{AnalyticsParams, ExportCaveats, RunProvenance};

#[derive(Serialize)]
pub(super) struct SummaryThermodynamics<'a> {
    pub(super) kinetic_energy: f32,
    pub(super) potential_energy: f32,
    pub(super) total_energy: f32,
    pub(super) temperature: f32,
    pub(super) msqv: f32,
    pub(super) pressure: f32,
    pub(super) per_species_msqv: &'a [f32],
    pub(super) per_species_counts: &'a [usize],
    pub(super) per_species_count_deltas: Vec<i64>,
    pub(super) species_counts: BTreeMap<String, usize>,
    pub(super) species_count_deltas: BTreeMap<String, i64>,
    pub(super) samples_recorded: usize,
}

#[derive(Serialize)]
pub(super) struct SummaryVelocityHistogram {
    pub(super) mean_speed: f32,
    pub(super) rms_speed: f32,
    pub(super) bins: usize,
}

#[derive(Serialize)]
pub(super) struct SummaryRdf<'a> {
    pub(super) r_max: f32,
    pub(super) bins: usize,
    pub(super) pair_count: usize,
    pub(super) shells: Option<&'a RdfShells>,
    pub(super) pair_shells: &'a BTreeMap<String, RdfShells>,
}

#[derive(Serialize)]
pub(super) struct SummaryPeak {
    pub(super) q: f64,
    pub(super) s: f64,
}

#[derive(Serialize)]
pub(super) struct SummaryStructureFactor {
    pub(super) q_points: usize,
    pub(super) peak: Option<SummaryPeak>,
}

#[derive(Serialize)]
pub(super) struct SummaryMsd<'a> {
    pub(super) samples_recorded: usize,
    pub(super) latest: Option<&'a MsdPoint>,
    pub(super) diffusion: Option<&'a DiffusionFit>,
    pub(super) per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
}

#[derive(Serialize)]
pub(super) struct SummaryOrderParameters {
    pub(super) psi4_local_mean: f32,
    pub(super) psi6_local_mean: f32,
    pub(super) q4_local_mean: f32,
    pub(super) q6_local_mean: f32,
    pub(super) cutoff_used: f32,
    pub(super) qualified_fraction: f32,
    pub(super) mean_neighbors: f32,

    pub(super) psi4_global: f32,
    pub(super) psi6_global: f32,
    pub(super) q4_global: f32,
    pub(super) q6_global: f32,
}

#[derive(Serialize)]
pub(super) struct SummaryOrderHistoryPoint {
    pub(super) time: f64,
    pub(super) value: f64,
}

#[derive(Serialize)]
pub(super) struct SummaryOrderHistory {
    pub(super) metric: &'static str,
    pub(super) samples_recorded: usize,
    pub(super) latest: Option<SummaryOrderHistoryPoint>,
    pub(super) stats: Option<SeriesStats>,
}

#[derive(Serialize)]
pub(super) struct SummaryDensityProfile {
    pub(super) axis: usize,
    pub(super) bins: usize,
    pub(super) segregation: f64,
    pub(super) species_count: usize,
}

#[derive(Serialize)]
pub(super) struct SummaryStatistics<'a> {
    pub(super) equilibration_discard: f64,
    pub(super) msd_fit_skip: f64,
    pub(super) number_density: f64,
    pub(super) ensemble: Ensemble,
    pub(super) canonical_fluctuations: bool,
    pub(super) thermo: Option<&'a ThermoSummary>,
    pub(super) diffusion: Option<&'a DiffusionFit>,
    pub(super) per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
    pub(super) rdf_shells: Option<&'a RdfShells>,
    pub(super) pair_rdf_shells: &'a BTreeMap<String, RdfShells>,
    pub(super) structure_factor_peak: Option<SummaryPeak>,
}

#[derive(Serialize)]
pub(super) struct SummaryBonds<'a> {
    pub(super) total_bonds: usize,
    pub(super) periodic_wrapping_bonds: usize,
    pub(super) mean_length: Option<f64>,
    pub(super) min_length: Option<f64>,
    pub(super) max_length: Option<f64>,
    pub(super) std_length: Option<f64>,
    pub(super) per_pair: &'a [BondPairSummary],
}

#[derive(Serialize)]
pub(super) struct SummaryClusters<'a> {
    pub(super) num_clusters: usize,
    pub(super) noise_count: usize,
    pub(super) mean_size: f32,
    pub(super) largest_cluster: usize,
    pub(super) size_histogram: &'a [(usize, usize)],
}

#[derive(Serialize)]
pub(super) struct SummaryMaterials<'a> {
    pub(super) species_a_id: usize,
    pub(super) species_b_id: usize,
    pub(super) axis_name: &'static str,
    pub(super) species_a: usize,
    pub(super) species_b: usize,
    pub(super) species_a_name: &'a str,
    pub(super) species_b_name: &'a str,
    pub(super) cutoff: f32,
    pub(super) axis: usize,
    pub(super) bins: usize,
    pub(super) count_a: usize,
    pub(super) count_b: usize,
    pub(super) pair_count: u64,
    pub(super) coordination_a: Option<f64>,
    pub(super) coordination_b: Option<f64>,
    pub(super) aggregate_count: Option<usize>,
    pub(super) largest_aggregate: Option<usize>,
    pub(super) overlap: Option<f64>,
    pub(super) axis_min: f64,
    pub(super) axis_length: f64,
}

#[derive(Serialize)]
pub(super) struct SummaryMixing<'a> {
    pub(super) cutoff: f32,
    pub(super) contacts: u64,
    pub(super) unlike: u64,
    pub(super) unlike_fraction: Option<f64>,
    pub(super) random_unlike: Option<f64>,
    pub(super) mixing_ratio: Option<f64>,
    pub(super) domains: usize,
    pub(super) largest_domain: usize,
    pub(super) species_counts: &'a [usize],
    pub(super) largest_by_species: &'a [usize],
    pub(super) pairs: &'a [PairMix],
}

#[derive(Serialize)]
pub(super) struct SummaryClusterCurves<'a> {
    pub(super) sizes: &'a [usize],
    pub(super) size_histogram: &'a [(usize, usize)],
}

fn slice_is_empty<T>(s: &&[T]) -> bool {
    s.is_empty()
}

#[derive(Serialize)]
pub(super) struct SummaryCurves<'a> {
    pub(super) thermodynamics: &'a [ThermoPoint],
    pub(super) velocity_histogram: &'a VelocityHistogram,
    pub(super) rdf: Option<&'a RdfResult>,
    pub(super) structure_factor: Option<&'a StructureFactor>,
    pub(super) msd: &'a [MsdPoint],
    pub(super) order_history: &'a [[f64; 2]],
    pub(super) density_profile: Option<&'a DensityProfile>,
    pub(super) clusters: Option<SummaryClusterCurves<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) materials: Option<&'a MaterialMorphology>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    pub(super) materials_pairs: &'a [MaterialMorphology],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) mixing: Option<&'a MixingFrame>,
}

#[derive(Serialize)]
pub(in crate::pipeline) struct SummaryReport<'a> {
    pub(super) schema_version: &'static str,
    pub(super) name: &'a str,
    pub(super) backend: &'a str,
    pub(super) step: u64,
    pub(super) sim_time: f64,
    pub(super) particle_count: usize,
    pub(super) is_3d: bool,
    pub(super) box_size: [f32; 3],
    pub(super) boundary: String,
    pub(super) integrator: String,
    pub(super) thermostat: String,
    pub(super) wall_seconds: Option<f64>,
    pub(super) provenance: &'a RunProvenance,
    pub(super) caveats: &'a ExportCaveats,
    pub(super) thermodynamics: SummaryThermodynamics<'a>,
    pub(super) velocity_histogram: SummaryVelocityHistogram,
    pub(super) rdf: Option<SummaryRdf<'a>>,
    pub(super) structure_factor: Option<SummaryStructureFactor>,
    pub(super) msd: SummaryMsd<'a>,
    pub(super) order_parameters: Option<SummaryOrderParameters>,
    pub(super) order_history: SummaryOrderHistory,
    pub(super) density_profile: Option<SummaryDensityProfile>,
    pub(super) statistics: SummaryStatistics<'a>,
    pub(super) clusters: Option<SummaryClusters<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) bonds: Option<SummaryBonds<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) materials: Option<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) materials_pairs: Vec<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) mixing: Option<SummaryMixing<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) curves: Option<SummaryCurves<'a>>,
}

pub(in crate::pipeline) struct SummaryReportInputs<'a> {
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
