use hive_core::{
    ForceKind, IntegratorMode, ParticleSnapshot, RuntimeOverrides, SimulationConfig, ThermostatMode,
};
use serde::{Deserialize, Serialize};

use crate::bonds::BondAnalysis;
use crate::clustering::{default_cluster_radius, ClusterResult};
use crate::materials::{MaterialMorphology, MaterialsOptions};
use crate::mixing::MixingFrame;
use crate::msd::MsdPoint;
use crate::order::OrderMetrics;
use crate::rdf::RdfResult;
use crate::stats::{DensityProfile, Ensemble, SeriesStats, StructureFactor, ThermoSummary};
use crate::thermo::ThermoHistory;
use crate::velocity::VelocityHistogram;

/// Current schema version for `summary.json` and `manifest.json`.
pub const ANALYTICS_SCHEMA_VERSION: &str = "2.0.0";

/// Default particle-count threshold above which heavy O(N*k) analytics are omitted during export.
pub const DEFAULT_MAX_HEAVY_PARTICLES: usize = 20_000;

fn has_nonzero_gravity(cfg: &SimulationConfig) -> bool {
    cfg.individual.iter().any(|rule| {
        if rule.kind != ForceKind::Gravity {
            return false;
        }
        let has_xyz = rule
            .params
            .keys()
            .any(|k| matches!(k.as_str(), "fx" | "fy" | "fz" | "gx" | "gy" | "gz"));
        if has_xyz {
            ["fx", "gx", "fy", "gy", "fz", "gz", "force"]
                .iter()
                .filter_map(|k| rule.params.get(*k).copied())
                .any(|v| v.is_finite() && v != 0.0)
        } else {
            let g = rule
                .params
                .get("force")
                .or_else(|| rule.params.get("g"))
                .copied()
                .unwrap_or(-0.05);
            g.is_finite() && g != 0.0
        }
    })
}

/// Exact analysis parameters applied when computing observables and statistics for export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyticsParams {
    pub stats_discard: f64,
    pub msd_fit_skip: f64,
    pub rdf_r_max: f32,
    pub rdf_bins: usize,
    pub sq_q_points: usize,
    pub density_axis: usize,
    pub density_bins: usize,
    pub velocity_bins: usize,
    pub dbscan_radius: f32,
    pub dbscan_min_points: usize,
    pub dbscan_species_filter: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_species_filter: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order_min_neighbors: Option<usize>,
    pub max_heavy_particles: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub materials: Option<MaterialsOptions>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub materials_pairs: Vec<MaterialsOptions>,
}

impl AnalyticsParams {
    /// Builds default unique species pairs `(a, b)` with `a < b` for multi-species configs
    /// with 2..=4 species, inheriting `cutoff`, `axis`, and `bins` from `template`.
    pub fn default_materials_pairs(
        cfg: &SimulationConfig,
        template: MaterialsOptions,
    ) -> Vec<MaterialsOptions> {
        if (2..=4).contains(&cfg.particles.len()) {
            let mut pairs = Vec::new();
            for a in 0..cfg.particles.len() {
                for b in (a + 1)..cfg.particles.len() {
                    pairs.push(MaterialsOptions {
                        species_a: a,
                        species_b: b,
                        ..template
                    });
                }
            }
            pairs
        } else {
            Vec::new()
        }
    }

    /// Computes the aligned default analysis parameters for a given simulation configuration.
    /// Both the GUI (`StudioState::from_yaml`) and headless CLI (`cmd_run`) use this constructor.
    pub fn for_config(cfg: &SimulationConfig) -> Self {
        let box_min = if cfg.simulation.three_dimensions {
            cfg.simulation
                .size
                .width
                .min(cfg.simulation.size.height)
                .min(cfg.simulation.size.depth)
        } else {
            cfg.simulation.size.width.min(cfg.simulation.size.height)
        };
        let materials_pairs = Self::default_materials_pairs(cfg, MaterialsOptions::default());
        Self {
            stats_discard: 0.2,
            msd_fit_skip: 0.3,
            rdf_r_max: (box_min * 0.45).clamp(8.0, 28.0),
            rdf_bins: 80,
            sq_q_points: 140,
            density_axis: usize::from(has_nonzero_gravity(cfg)),
            density_bins: 40,
            velocity_bins: 32,
            dbscan_radius: default_cluster_radius(cfg),
            dbscan_min_points: 3,
            dbscan_species_filter: None,
            order_species_filter: None,
            order_min_neighbors: None,
            max_heavy_particles: DEFAULT_MAX_HEAVY_PARTICLES,
            materials: Some(MaterialsOptions {
                species_b: usize::from(cfg.particles.len() > 1),
                ..Default::default()
            }),
            materials_pairs,
        }
    }

    /// Returns a sanitized copy with bounds clamped to valid ranges.
    pub fn sanitized(&self) -> Self {
        let sanitize_materials = |m: MaterialsOptions| MaterialsOptions {
            cutoff: if m.cutoff.is_finite() {
                m.cutoff
            } else {
                MaterialsOptions::default().cutoff
            },
            ..m
        };
        Self {
            stats_discard: if self.stats_discard.is_finite() {
                self.stats_discard.clamp(0.0, 0.9)
            } else {
                0.2
            },
            msd_fit_skip: if self.msd_fit_skip.is_finite() {
                self.msd_fit_skip.clamp(0.0, 0.9)
            } else {
                0.3
            },
            rdf_r_max: if self.rdf_r_max.is_finite() && self.rdf_r_max > 0.0 {
                self.rdf_r_max
            } else {
                16.0
            },
            rdf_bins: self.rdf_bins.clamp(8, 2000),
            sq_q_points: self.sq_q_points.clamp(16, 2000),
            density_axis: self.density_axis.min(2),
            density_bins: self.density_bins.clamp(4, 400),
            velocity_bins: self.velocity_bins.clamp(8, 512),
            dbscan_radius: if self.dbscan_radius.is_finite() && self.dbscan_radius > 0.0 {
                self.dbscan_radius
            } else {
                3.6
            },
            dbscan_min_points: self.dbscan_min_points.max(1),
            dbscan_species_filter: self.dbscan_species_filter.clone(),
            order_species_filter: self.order_species_filter.clone(),
            order_min_neighbors: self.order_min_neighbors.map(|n| n.max(1)),
            max_heavy_particles: self.max_heavy_particles,
            materials: self.materials.map(sanitize_materials),
            materials_pairs: self
                .materials_pairs
                .iter()
                .copied()
                .map(sanitize_materials)
                .collect(),
        }
    }
}

/// Shared export configuration used by both GUI and headless CLI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyticsExportConfig {
    pub params: AnalyticsParams,
    /// When true, embed raw curve arrays directly inside `summary.json` under `"curves"`.
    pub include_curves: bool,
    /// When true, prepend `#` provenance comments to exported CSV files (off by default for pandas/R/figwright).
    pub csv_comment_headers: bool,
}

impl AnalyticsExportConfig {
    pub fn for_config(cfg: &SimulationConfig) -> Self {
        Self {
            params: AnalyticsParams::for_config(cfg),
            include_curves: false,
            csv_comment_headers: false,
        }
    }
}

/// Structured inputs for constructing a [`RunProvenance`].
#[derive(Debug, Clone, PartialEq)]
pub struct RunProvenanceInit {
    pub app_version: String,
    pub seed: u64,
    pub preset_id: Option<String>,
    pub config_path: Option<String>,
    pub dt: f32,
    pub backend: String,
    pub annealing: bool,
    pub overrides: RuntimeOverrides,
    pub analytics_params: AnalyticsParams,
}

/// Scalar filter criteria captured in export provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarFilterProvenance {
    pub mode: String,
    pub metric: String,
    pub min: f32,
    pub max: f32,
}

/// Active axis-aligned slab slice bounds captured in export provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlabSliceProvenance {
    pub axis: String,
    pub min: f32,
    pub max: f32,
}

/// Active linked 2D plot brush captured in export provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlotBrushProvenance {
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<String>,
    pub min: f32,
    pub max: f32,
}

/// Active filter, slab, and plot-brush selection metadata recorded when exporting a subset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionProvenance {
    pub scope: String,
    pub matched_particles: usize,
    pub total_particles: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_species: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scalar_filter: Option<ScalarFilterProvenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hide_cluster_noise: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub isolate_cluster_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slab_slices: Option<Vec<SlabSliceProvenance>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plot_brush: Option<PlotBrushProvenance>,
}

/// Full run provenance recorded in `summary.json`, `manifest.json`, and copied Markdown tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunProvenance {
    /// Last retained step whose pressure excludes the interaction virial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinetic_only_pressure_through_step: Option<u64>,
    /// Active filter/slab/brush subset provenance when exported with "Active selection" scope.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<SelectionProvenance>,
    pub schema_version: String,
    pub app_version: String,
    pub seed: u64,
    pub preset_id: Option<String>,
    pub config_path: Option<String>,
    pub dt: f32,
    pub backend: String,
    pub annealing: bool,
    pub overrides: RuntimeOverrides,
    pub analytics_params: AnalyticsParams,
}

impl RunProvenance {
    pub fn new(init: RunProvenanceInit) -> Self {
        Self {
            kinetic_only_pressure_through_step: None,
            selection: None,
            schema_version: ANALYTICS_SCHEMA_VERSION.to_string(),
            app_version: init.app_version,
            seed: init.seed,
            preset_id: init.preset_id,
            config_path: init.config_path,
            dt: init.dt,
            backend: init.backend,
            annealing: init.annealing,
            overrides: init.overrides,
            analytics_params: init.analytics_params,
        }
    }

    /// Compact single-line provenance string for optional CSV comments or Markdown notes.
    pub fn compact_summary(&self) -> String {
        let source = self
            .preset_id
            .as_deref()
            .map(|id| format!("preset={id}"))
            .or_else(|| self.config_path.as_deref().map(|p| format!("config={p}")))
            .unwrap_or_else(|| "config=custom".to_string());
        let mut s = format!(
            "schema={} app={} {} seed={} dt={:.6} backend={} annealing={} discard={:.2} msd_skip={:.2}",
            self.schema_version,
            self.app_version,
            source,
            self.seed,
            self.dt,
            self.backend,
            self.annealing,
            self.analytics_params.stats_discard,
            self.analytics_params.msd_fit_skip,
        );
        if let Some(step) = self.kinetic_only_pressure_through_step {
            s.push_str(&format!(" kinetic_only_pressure_through_step={step}"));
        }
        if let Some(sel) = &self.selection {
            s.push_str(&format!(
                " selection={}/{}",
                sel.matched_particles, sel.total_particles
            ));
        }
        if !self.overrides.is_empty() {
            s.push_str(&format!(
                " overrides_params={}",
                self.overrides.params.len()
            ));
        }
        s
    }
}

/// Per-observable drift significance flags (`|drift| > 3 * drift_err`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DriftSignificance {
    pub temperature: bool,
    pub kinetic: bool,
    pub potential: bool,
    pub total: bool,
    pub pressure: bool,
}

impl DriftSignificance {
    pub fn from_thermo_summary(sum: &ThermoSummary) -> Self {
        Self {
            temperature: is_drift_significant(&sum.temperature),
            kinetic: is_drift_significant(&sum.kinetic),
            potential: is_drift_significant(&sum.potential),
            total: is_drift_significant(&sum.total),
            pressure: is_drift_significant(&sum.pressure),
        }
    }
}

/// Returns true when the linear drift exceeds three standard errors (`|drift| > 3 * drift_err`).
pub fn is_drift_significant(st: &SeriesStats) -> bool {
    st.drift.is_finite()
        && st
            .drift_err
            .is_some_and(|err| err.is_finite() && st.drift.abs() > 3.0 * err)
}

/// Structured statistical and computational caveats included in exports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportCaveats {
    pub canonical_fluctuations: bool,
    pub non_canonical_reason: Option<String>,
    pub drift_significant: Option<DriftSignificance>,
    pub omitted_reason: Option<String>,
    pub omitted_observables: Vec<String>,
}

/// The ensemble a configuration samples, and whether its energy fluctuations are canonical
/// enough for a heat capacity: Berendsen damps them, annealing moves the target.
pub fn ensemble_of(cfg: &SimulationConfig, annealing: bool) -> (Ensemble, bool) {
    let sim = &cfg.simulation;
    let nve = sim.integrator == IntegratorMode::VelocityVerlet
        && sim.thermostat == ThermostatMode::None
        && !annealing;
    if nve {
        return (Ensemble::Nve, true);
    }
    let canonical = !annealing
        && match sim.integrator {
            IntegratorMode::Langevin => sim.langevin_gamma > 0.0,
            IntegratorMode::VelocityVerlet => match sim.thermostat {
                ThermostatMode::Langevin => sim.langevin_gamma > 0.0,
                ThermostatMode::NoseHoover => true,
                ThermostatMode::None | ThermostatMode::Berendsen => false,
            },
            IntegratorMode::Minimize => false,
        };
    (Ensemble::Nvt, canonical)
}

/// Explains why energy fluctuations are non-canonical, or `None` when canonical.
pub fn non_canonical_reason(cfg: &SimulationConfig, annealing: bool) -> Option<String> {
    let (_, canonical) = ensemble_of(cfg, annealing);
    if canonical {
        return None;
    }
    let sim = &cfg.simulation;
    if sim.integrator == IntegratorMode::Minimize {
        return Some("energy minimization does not sample thermal fluctuations".to_string());
    }
    let berendsen = sim.integrator == IntegratorMode::VelocityVerlet
        && sim.thermostat == ThermostatMode::Berendsen;
    match (annealing, berendsen) {
        (true, true) => Some(
            "annealing schedule moves target temperature and Berendsen thermostat suppresses canonical energy fluctuations"
                .to_string(),
        ),
        (true, false) => Some("annealing schedule moves target temperature".to_string()),
        (false, true) => {
            Some("Berendsen thermostat suppresses canonical energy fluctuations".to_string())
        }
        (false, false) => Some(format!(
            "integrator {:?} with thermostat {:?} does not sample canonical fluctuations",
            sim.integrator, sim.thermostat
        )),
    }
}

/// Optional cached observables from an interactive session.
/// If `step` does not match `snapshot.step`, cached snapshot observables are treated as stale
/// and recomputed by [`super::AnalyticsExportPipeline::build`] under the configured parameter set.
#[derive(Default)]
pub struct CachedObservables<'a> {
    pub step: Option<u64>,
    pub velocity_hist: Option<&'a VelocityHistogram>,
    pub rdf: Option<&'a RdfResult>,
    pub structure_factor: Option<&'a StructureFactor>,
    pub density_profile: Option<&'a DensityProfile>,
    pub order: Option<&'a OrderMetrics>,
    pub clusters: Option<&'a ClusterResult>,
    pub materials: Option<&'a MaterialMorphology>,
    pub mixing: Option<&'a MixingFrame>,
    pub bonds: Option<&'a BondAnalysis>,
}

/// Inputs to [`super::AnalyticsExportPipeline::build`].
pub struct AnalyticsExportInput<'a> {
    pub config: &'a SimulationConfig,
    pub snapshot: &'a ParticleSnapshot,
    /// Full-system thermodynamic time series, or `None` when exporting a particle subset.
    pub thermo_history: Option<&'a ThermoHistory>,
    /// Full-system instantaneous virial, or `None` when exporting a particle subset (kinetic-only pressure).
    pub virial: Option<f32>,
    pub msd_history: Option<&'a [MsdPoint]>,
    /// Simulation time of the MSD origin (keeps the anomalous exponent correct once the MSD ring buffer wrapped).
    pub msd_origin_time: Option<f64>,
    pub order_history: Option<&'a [[f64; 2]]>,
    pub wall_secs: Option<f64>,
    pub export_config: AnalyticsExportConfig,
    pub provenance: RunProvenance,
    pub cached: CachedObservables<'a>,
    /// If true, always recompute snapshot observables regardless of `cached` (still guarded by `max_heavy_particles`).
    pub force_recompute: bool,
}

impl AnalyticsExportInput<'_> {
    /// Returns true when this export targets an active particle selection subset rather than the full system.
    pub fn is_subset_export(&self) -> bool {
        self.provenance.selection.is_some()
    }
}

/// Entry describing a single file written by [`super::AnalyticsExportBundle::write_bundle_dir`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFileEntry {
    pub dataset: String,
    pub path: String,
    pub format: String,
    pub rows: Option<usize>,
}

/// Versioned manifest written as `manifest.json` in bundle export mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleManifest {
    pub schema_version: String,
    pub provenance: RunProvenance,
    pub caveats: ExportCaveats,
    pub files: Vec<ManifestFileEntry>,
}
