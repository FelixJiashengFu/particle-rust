use std::collections::BTreeMap;

use serde::Serialize;

use crate::bonds::BondPairSummary;
use crate::materials::MaterialMorphology;
use crate::mixing::{MixingFrame, PairMix};
use crate::msd::MsdPoint;
use crate::rdf::RdfResult;
use crate::stats::{
    DensityProfile, DiffusionFit, Ensemble, RdfShells, SeriesStats, StructureFactor, ThermoSummary,
};
use crate::thermo::ThermoPoint;
use crate::velocity::VelocityHistogram;

use super::config::{ExportCaveats, RunProvenance};

#[derive(Serialize)]
pub(super) struct SummaryThermodynamics<'a> {
    pub kinetic_energy: f32,
    pub potential_energy: f32,
    pub total_energy: f32,
    pub temperature: f32,
    pub msqv: f32,
    pub pressure: f32,
    pub per_species_msqv: &'a [f32],
    pub per_species_counts: &'a [usize],
    pub per_species_count_deltas: Vec<i64>,
    pub species_counts: BTreeMap<String, usize>,
    pub species_count_deltas: BTreeMap<String, i64>,
    pub samples_recorded: usize,
}

#[derive(Serialize)]
pub(super) struct SummarySpeciesVelocity {
    pub count: usize,
    pub mass: f32,
    pub mean_speed: f32,
    pub rms_speed: f32,
}

#[derive(Serialize)]
pub(super) struct SummaryVelocityHistogram {
    pub mean_speed: f32,
    pub rms_speed: f32,
    pub bins: usize,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub per_species: BTreeMap<String, SummarySpeciesVelocity>,
}

#[derive(Serialize)]
pub(super) struct SummaryRdf<'a> {
    pub r_max: f32,
    pub bins: usize,
    pub pair_count: usize,
    pub shells: Option<&'a RdfShells>,
    pub pair_shells: &'a BTreeMap<String, RdfShells>,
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
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub pair_peaks: BTreeMap<String, SummaryPeak>,
}

#[derive(Serialize)]
pub(super) struct SummaryMsd<'a> {
    pub samples_recorded: usize,
    pub latest: Option<&'a MsdPoint>,
    pub diffusion: Option<&'a DiffusionFit>,
    pub per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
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
    pub stats: Option<SeriesStats>,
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
    pub per_species_diffusion: &'a BTreeMap<String, DiffusionFit>,
    pub rdf_shells: Option<&'a RdfShells>,
    pub pair_rdf_shells: &'a BTreeMap<String, RdfShells>,
    pub structure_factor_peak: Option<SummaryPeak>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub pair_structure_factor_peaks: BTreeMap<String, SummaryPeak>,
}

#[derive(Serialize)]
pub(super) struct SummaryBonds<'a> {
    pub total_bonds: usize,
    pub periodic_wrapping_bonds: usize,
    pub mean_length: Option<f64>,
    pub min_length: Option<f64>,
    pub max_length: Option<f64>,
    pub std_length: Option<f64>,
    pub per_pair: &'a [BondPairSummary],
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
pub(super) struct SummaryMixing<'a> {
    pub cutoff: f32,
    pub contacts: u64,
    pub unlike: u64,
    pub unlike_fraction: Option<f64>,
    pub random_unlike: Option<f64>,
    pub mixing_ratio: Option<f64>,
    pub domains: usize,
    pub largest_domain: usize,
    pub species_counts: &'a [usize],
    pub largest_by_species: &'a [usize],
    pub pairs: &'a [PairMix],
}

#[derive(Serialize)]
pub(super) struct SummaryClusterCurves<'a> {
    pub sizes: &'a [usize],
    pub size_histogram: &'a [(usize, usize)],
}

fn slice_is_empty<T>(s: &&[T]) -> bool {
    s.is_empty()
}

#[derive(Serialize)]
pub(super) struct SummaryCurves<'a> {
    pub thermodynamics: &'a [ThermoPoint],
    pub velocity_histogram: &'a VelocityHistogram,
    pub rdf: Option<&'a RdfResult>,
    pub structure_factor: Option<&'a StructureFactor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pair_structure_factors: Option<&'a BTreeMap<String, StructureFactor>>,
    pub msd: &'a [MsdPoint],
    pub order_history: &'a [[f64; 2]],
    pub density_profile: Option<&'a DensityProfile>,
    pub clusters: Option<SummaryClusterCurves<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub materials: Option<&'a MaterialMorphology>,
    #[serde(skip_serializing_if = "slice_is_empty")]
    pub materials_pairs: &'a [MaterialMorphology],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixing: Option<&'a MixingFrame>,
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
    pub bonds: Option<SummaryBonds<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub materials: Option<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub materials_pairs: Vec<SummaryMaterials<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mixing: Option<SummaryMixing<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub curves: Option<SummaryCurves<'a>>,
}
