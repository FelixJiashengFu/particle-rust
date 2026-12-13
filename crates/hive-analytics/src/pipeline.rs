//! Unified analytics export pipeline shared between GUI and headless CLI.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use hive_core::{
    ForceKind, IntegratorMode, ParticleSnapshot, RuntimeOverrides, SimulationConfig, ThermostatMode,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::bonds::{summarize_bonds, BondAnalysis, BondPairSummary};
use crate::clustering::{dbscan_clusters, default_cluster_radius, ClusterOptions, ClusterResult};
use crate::export::{
    write_bonds_csv_with_header, write_clusters_csv_with_header,
    write_density_profile_csv_with_header, write_json_pretty,
    write_materials_pairs_csv_with_header, write_msd_csv_with_header,
    write_order_history_csv_with_header, write_rdf_csv_with_header,
    write_structure_factor_csv_with_header, write_thermo_csv_with_header,
    write_velocity_histogram_csv_with_header,
};
use crate::materials::{materials_morphology, MaterialMorphology, MaterialsOptions};
use crate::msd::MsdPoint;
use crate::order::{compute_order_metrics, OrderMetrics};
use crate::rdf::{compute_rdf, RdfResult};
use crate::spatial::effective_box_volume;
use crate::stats::{
    density_profile, diffusion_fit_with_origin, number_density, per_species_diffusion_fits,
    rdf_shells, series_stats, structure_factor, thermo_summary, DensityProfile, DiffusionFit,
    Ensemble, RdfShells, SeriesStats, StructureFactor, ThermoSummary,
};
use crate::thermo::{compute_thermo, ThermoHistory, ThermoPoint};
use crate::velocity::{compute_velocity_histogram, VelocityHistogram};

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

/// Full run provenance recorded in `summary.json`, `manifest.json`, and copied Markdown tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunProvenance {
    /// Last retained imported XYZ step whose pressure excludes the interaction virial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kinetic_only_pressure_through_step: Option<u64>,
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
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        app_version: impl Into<String>,
        seed: u64,
        preset_id: Option<String>,
        config_path: Option<String>,
        dt: f32,
        backend: impl Into<String>,
        annealing: bool,
        overrides: RuntimeOverrides,
        analytics_params: AnalyticsParams,
    ) -> Self {
        Self {
            kinetic_only_pressure_through_step: None,
            schema_version: ANALYTICS_SCHEMA_VERSION.to_string(),
            app_version: app_version.into(),
            seed,
            preset_id,
            config_path,
            dt,
            backend: backend.into(),
            annealing,
            overrides,
            analytics_params,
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
/// and recomputed by [`AnalyticsExportPipeline::build`] under the configured parameter set.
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
    pub bonds: Option<&'a BondAnalysis>,
}

/// Inputs to [`AnalyticsExportPipeline::build`].
pub struct AnalyticsExportInput<'a> {
    pub config: &'a SimulationConfig,
    pub snapshot: &'a ParticleSnapshot,
    pub thermo_history: &'a ThermoHistory,
    pub virial: f32,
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

/// Entry describing a single file written by [`AnalyticsExportBundle::write_bundle_dir`].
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

/// Complete, self-consistent analytics export payload produced by [`AnalyticsExportPipeline`].
pub struct AnalyticsExportBundle {
    pub thermo_history: ThermoHistory,
    pub velocity_hist: VelocityHistogram,
    pub rdf: Option<RdfResult>,
    pub rdf_shells: Option<RdfShells>,
    pub pair_rdf_shells: BTreeMap<String, RdfShells>,
    pub structure_factor: Option<StructureFactor>,
    pub msd_history: Vec<MsdPoint>,
    pub diffusion: Option<DiffusionFit>,
    pub per_species_diffusion: BTreeMap<String, DiffusionFit>,
    pub order: Option<OrderMetrics>,
    pub order_history: Vec<[f64; 2]>,
    pub density_profile: Option<DensityProfile>,
    pub clusters: Option<ClusterResult>,
    pub bonds: Option<BondAnalysis>,
    pub materials: Option<MaterialMorphology>,
    pub materials_pairs: Vec<MaterialMorphology>,
    pub thermo_stats: Option<ThermoSummary>,
    pub provenance: RunProvenance,
    pub caveats: ExportCaveats,
    pub export_config: AnalyticsExportConfig,
    pub summary_json: Value,
    /// Configured species names, used for per-species CSV column headers.
    pub species_names: Vec<String>,
    /// Whether the exported system is three-dimensional (selects `q6` vs `psi6` columns).
    pub is_3d: bool,
    summary_validation_error: Option<String>,
}

impl AnalyticsExportBundle {
    /// Writes `summary.json` to `path`.
    pub fn write_summary_json(&self, path: &Path) -> Result<()> {
        if let Some(ref err) = self.summary_validation_error {
            bail!("cannot export summary JSON: {err}");
        }
        write_json_pretty(path, &self.summary_json)
    }

    /// Writes a self-contained export directory containing `manifest.json`, `summary.json`,
    /// and tabular CSV files for all available observables.
    pub fn write_bundle_dir(&self, dir: &Path) -> Result<BundleManifest> {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create export directory {}", dir.display()))?;

        let comment = self
            .export_config
            .csv_comment_headers
            .then(|| self.provenance.compact_summary());
        let comment_ref = comment.as_deref();

        let mut files = Vec::new();

        let summary_path = dir.join("summary.json");
        self.write_summary_json(&summary_path)?;
        files.push(ManifestFileEntry {
            dataset: "summary".to_string(),
            path: "summary.json".to_string(),
            format: "json".to_string(),
            rows: None,
        });

        let thermo_path = dir.join("thermodynamics.csv");
        write_thermo_csv_with_header(
            &thermo_path,
            &self.thermo_history,
            &self.species_names,
            comment_ref,
        )?;
        files.push(ManifestFileEntry {
            dataset: "thermodynamics".to_string(),
            path: "thermodynamics.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.thermo_history.len()),
        });

        let vel_path = dir.join("velocity_histogram.csv");
        write_velocity_histogram_csv_with_header(&vel_path, &self.velocity_hist, comment_ref)?;
        files.push(ManifestFileEntry {
            dataset: "velocity_histogram".to_string(),
            path: "velocity_histogram.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.velocity_hist.bin_centers.len()),
        });

        if let Some(ref rdf) = self.rdf {
            let rdf_path = dir.join("rdf.csv");
            write_rdf_csv_with_header(&rdf_path, rdf, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "rdf".to_string(),
                path: "rdf.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(rdf.r_bins.len()),
            });
        }

        if let Some(ref sq) = self.structure_factor {
            let sq_path = dir.join("structure_factor.csv");
            write_structure_factor_csv_with_header(&sq_path, sq, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "structure_factor".to_string(),
                path: "structure_factor.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(sq.q.len()),
            });
        }

        let msd_path = dir.join("msd.csv");
        write_msd_csv_with_header(
            &msd_path,
            &self.msd_history,
            &self.species_names,
            comment_ref,
        )?;
        files.push(ManifestFileEntry {
            dataset: "msd".to_string(),
            path: "msd.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.msd_history.len()),
        });

        let order_path = dir.join("order_history.csv");
        write_order_history_csv_with_header(
            &order_path,
            &self.order_history,
            self.is_3d,
            comment_ref,
        )?;
        files.push(ManifestFileEntry {
            dataset: "order_history".to_string(),
            path: "order_history.csv".to_string(),
            format: "csv".to_string(),
            rows: Some(self.order_history.len()),
        });

        if let Some(ref density) = self.density_profile {
            let density_path = dir.join("density_profile.csv");
            write_density_profile_csv_with_header(&density_path, density, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "density_profile".to_string(),
                path: "density_profile.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(density.centers.len()),
            });
        }

        if let Some(ref clusters) = self.clusters {
            let clusters_path = dir.join("clusters.csv");
            write_clusters_csv_with_header(&clusters_path, clusters, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "clusters".to_string(),
                path: "clusters.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(clusters.assignments_by_orig_id.len()),
            });
        }

        if let Some(ref bonds) = self.bonds {
            let bonds_path = dir.join("bonds.csv");
            write_bonds_csv_with_header(&bonds_path, bonds, comment_ref)?;
            files.push(ManifestFileEntry {
                dataset: "bonds".to_string(),
                path: "bonds.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(bonds.bonds.len()),
            });
        }

        let mut all_materials: Vec<MaterialMorphology> = Vec::new();
        if let Some(ref materials) = self.materials {
            all_materials.push(materials.clone());
        }
        for pair_mat in &self.materials_pairs {
            if !all_materials.iter().any(|m| m.options == pair_mat.options) {
                all_materials.push(pair_mat.clone());
            }
        }
        if !all_materials.is_empty() {
            let materials_path = dir.join("materials.csv");
            write_materials_pairs_csv_with_header(&materials_path, &all_materials, comment_ref)?;
            let total_rows: usize = all_materials
                .iter()
                .map(|m| m.bins_a.len().min(m.bins_b.len()))
                .sum();
            files.push(ManifestFileEntry {
                dataset: "materials".to_string(),
                path: "materials.csv".to_string(),
                format: "csv".to_string(),
                rows: Some(total_rows),
            });
        }

        let manifest = BundleManifest {
            schema_version: ANALYTICS_SCHEMA_VERSION.to_string(),
            provenance: self.provenance.clone(),
            caveats: self.caveats.clone(),
            files,
        };
        write_json_pretty(&dir.join("manifest.json"), &manifest)?;

        Ok(manifest)
    }
}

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
}

#[derive(Serialize)]
struct SummaryReport<'a> {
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
    curves: Option<SummaryCurves<'a>>,
}

fn check_f32(val: f32, path: &str) -> Result<()> {
    if !val.is_finite() {
        bail!("non-finite float ({val}) at '{path}'");
    }
    Ok(())
}

fn check_f64(val: f64, path: &str) -> Result<()> {
    if !val.is_finite() {
        bail!("non-finite float ({val}) at '{path}'");
    }
    Ok(())
}

fn check_opt_f64(val: Option<f64>, path: &str) -> Result<()> {
    if let Some(v) = val {
        check_f64(v, path)?;
    }
    Ok(())
}

fn check_series_stats(st: &SeriesStats, prefix: &str) -> Result<()> {
    check_f64(st.mean, &format!("{prefix}.mean"))?;
    check_f64(st.std, &format!("{prefix}.std"))?;
    check_f64(st.sem, &format!("{prefix}.sem"))?;
    check_f64(st.inefficiency, &format!("{prefix}.inefficiency"))?;
    check_f64(st.drift, &format!("{prefix}.drift"))?;
    check_opt_f64(st.drift_err, &format!("{prefix}.drift_err"))?;
    Ok(())
}

fn check_diffusion_fit(df: &DiffusionFit, prefix: &str) -> Result<()> {
    check_f64(df.d, &format!("{prefix}.d"))?;
    check_f64(df.slope, &format!("{prefix}.slope"))?;
    check_f64(df.intercept, &format!("{prefix}.intercept"))?;
    check_f64(df.r2, &format!("{prefix}.r2"))?;
    check_opt_f64(df.alpha, &format!("{prefix}.alpha"))?;
    check_f64(df.t_from, &format!("{prefix}.t_from"))?;
    check_f64(df.t_to, &format!("{prefix}.t_to"))?;
    Ok(())
}

fn check_rdf_shells(sh: &RdfShells, prefix: &str) -> Result<()> {
    check_f64(sh.first_peak_r, &format!("{prefix}.first_peak_r"))?;
    check_f64(sh.first_peak_g, &format!("{prefix}.first_peak_g"))?;
    check_opt_f64(sh.first_min_r, &format!("{prefix}.first_min_r"))?;
    check_opt_f64(sh.coordination, &format!("{prefix}.coordination"))?;
    Ok(())
}

fn check_thermo_point(pt: &ThermoPoint, prefix: &str) -> Result<()> {
    check_f64(pt.time, &format!("{prefix}.time"))?;
    check_f32(pt.kinetic_energy, &format!("{prefix}.kinetic_energy"))?;
    check_f32(pt.potential_energy, &format!("{prefix}.potential_energy"))?;
    check_f32(pt.total_energy, &format!("{prefix}.total_energy"))?;
    check_f32(pt.temperature, &format!("{prefix}.temperature"))?;
    check_f32(pt.msqv, &format!("{prefix}.msqv"))?;
    check_f32(pt.pressure, &format!("{prefix}.pressure"))?;
    for (i, &v) in pt.per_species_msqv.iter().enumerate() {
        check_f32(v, &format!("{prefix}.per_species_msqv[{i}]"))?;
    }
    Ok(())
}

impl SummaryReport<'_> {
    fn validate_finite(&self) -> Result<()> {
        check_f64(self.sim_time, "sim_time")?;
        for (i, &b) in self.box_size.iter().enumerate() {
            check_f32(b, &format!("box_size[{i}]"))?;
        }
        check_opt_f64(self.wall_seconds, "wall_seconds")?;
        check_f32(self.provenance.dt, "provenance.dt")?;
        check_f64(
            self.provenance.analytics_params.stats_discard,
            "provenance.analytics_params.stats_discard",
        )?;
        check_f64(
            self.provenance.analytics_params.msd_fit_skip,
            "provenance.analytics_params.msd_fit_skip",
        )?;
        check_f32(
            self.provenance.analytics_params.rdf_r_max,
            "provenance.analytics_params.rdf_r_max",
        )?;
        check_f32(
            self.provenance.analytics_params.dbscan_radius,
            "provenance.analytics_params.dbscan_radius",
        )?;
        if let Some(mat) = self.provenance.analytics_params.materials {
            check_f32(mat.cutoff, "provenance.analytics_params.materials.cutoff")?;
        }
        for (i, mat) in self
            .provenance
            .analytics_params
            .materials_pairs
            .iter()
            .enumerate()
        {
            check_f32(
                mat.cutoff,
                &format!("provenance.analytics_params.materials_pairs[{i}].cutoff"),
            )?;
        }

        check_f32(
            self.thermodynamics.kinetic_energy,
            "thermodynamics.kinetic_energy",
        )?;
        check_f32(
            self.thermodynamics.potential_energy,
            "thermodynamics.potential_energy",
        )?;
        check_f32(
            self.thermodynamics.total_energy,
            "thermodynamics.total_energy",
        )?;
        check_f32(
            self.thermodynamics.temperature,
            "thermodynamics.temperature",
        )?;
        check_f32(self.thermodynamics.msqv, "thermodynamics.msqv")?;
        check_f32(self.thermodynamics.pressure, "thermodynamics.pressure")?;
        for (i, &v) in self.thermodynamics.per_species_msqv.iter().enumerate() {
            check_f32(v, &format!("thermodynamics.per_species_msqv[{i}]"))?;
        }

        check_f32(
            self.velocity_histogram.mean_speed,
            "velocity_histogram.mean_speed",
        )?;
        check_f32(
            self.velocity_histogram.rms_speed,
            "velocity_histogram.rms_speed",
        )?;

        if let Some(ref rdf) = self.rdf {
            check_f32(rdf.r_max, "rdf.r_max")?;
            if let Some(sh) = rdf.shells {
                check_rdf_shells(sh, "rdf.shells")?;
            }
            for (pair, sh) in rdf.pair_shells {
                check_rdf_shells(sh, &format!("rdf.pair_shells.{pair}"))?;
            }
        }
        if let Some(ref sq) = self.structure_factor {
            if let Some(ref peak) = sq.peak {
                check_f64(peak.q, "structure_factor.peak.q")?;
                check_f64(peak.s, "structure_factor.peak.s")?;
            }
        }
        if let Some(latest) = self.msd.latest {
            check_f64(latest.time, "msd.latest.time")?;
            check_f32(latest.msd, "msd.latest.msd")?;
            check_f32(latest.diffusion_coeff, "msd.latest.diffusion_coeff")?;
            for (i, &v) in latest.per_species_msd.iter().enumerate() {
                check_f32(v, &format!("msd.latest.per_species_msd[{i}]"))?;
            }
            for (i, &v) in latest.per_species_diffusion.iter().enumerate() {
                check_f32(v, &format!("msd.latest.per_species_diffusion[{i}]"))?;
            }
        }
        if let Some(df) = self.msd.diffusion {
            check_diffusion_fit(df, "msd.diffusion")?;
        }
        for (sp, df) in self.msd.per_species_diffusion {
            check_diffusion_fit(df, &format!("msd.per_species_diffusion.{sp}"))?;
        }
        if let Some(ref ord) = self.order_parameters {
            check_f32(ord.psi4_local_mean, "order_parameters.psi4_local_mean")?;
            check_f32(ord.psi6_local_mean, "order_parameters.psi6_local_mean")?;
            check_f32(ord.q4_local_mean, "order_parameters.q4_local_mean")?;
            check_f32(ord.q6_local_mean, "order_parameters.q6_local_mean")?;
            check_f32(ord.cutoff_used, "order_parameters.cutoff_used")?;
            check_f32(
                ord.qualified_fraction,
                "order_parameters.qualified_fraction",
            )?;
            check_f32(ord.mean_neighbors, "order_parameters.mean_neighbors")?;

            check_f32(ord.psi4_global, "order_parameters.psi4_global")?;
            check_f32(ord.psi6_global, "order_parameters.psi6_global")?;
            check_f32(ord.q4_global, "order_parameters.q4_global")?;
            check_f32(ord.q6_global, "order_parameters.q6_global")?;
        }
        if let Some(ref latest) = self.order_history.latest {
            check_f64(latest.time, "order_history.latest.time")?;
            check_f64(latest.value, "order_history.latest.value")?;
        }
        if let Some(ref stats) = self.order_history.stats {
            check_series_stats(stats, "order_history.stats")?;
        }
        if let Some(ref dp) = self.density_profile {
            check_f64(dp.segregation, "density_profile.segregation")?;
        }

        check_f64(
            self.statistics.equilibration_discard,
            "statistics.equilibration_discard",
        )?;
        check_f64(self.statistics.msd_fit_skip, "statistics.msd_fit_skip")?;
        check_f64(self.statistics.number_density, "statistics.number_density")?;
        if let Some(th) = self.statistics.thermo {
            check_series_stats(&th.temperature, "statistics.thermo.temperature")?;
            check_series_stats(&th.kinetic, "statistics.thermo.kinetic")?;
            check_series_stats(&th.potential, "statistics.thermo.potential")?;
            check_series_stats(&th.total, "statistics.thermo.total")?;
            check_series_stats(&th.pressure, "statistics.thermo.pressure")?;
            check_opt_f64(th.cv_per_particle, "statistics.thermo.cv_per_particle")?;
        }
        if let Some(df) = self.statistics.diffusion {
            check_diffusion_fit(df, "statistics.diffusion")?;
        }
        for (sp, df) in self.statistics.per_species_diffusion {
            check_diffusion_fit(df, &format!("statistics.per_species_diffusion.{sp}"))?;
        }
        if let Some(sh) = self.statistics.rdf_shells {
            check_rdf_shells(sh, "statistics.rdf_shells")?;
        }
        for (pair, sh) in self.statistics.pair_rdf_shells {
            check_rdf_shells(sh, &format!("statistics.pair_rdf_shells.{pair}"))?;
        }
        if let Some(ref peak) = self.statistics.structure_factor_peak {
            check_f64(peak.q, "statistics.structure_factor_peak.q")?;
            check_f64(peak.s, "statistics.structure_factor_peak.s")?;
        }
        if let Some(ref cl) = self.clusters {
            check_f32(cl.mean_size, "clusters.mean_size")?;
        }
        if let Some(ref bonds) = self.bonds {
            check_opt_f64(bonds.mean_length, "bonds.mean_length")?;
            check_opt_f64(bonds.min_length, "bonds.min_length")?;
            check_opt_f64(bonds.max_length, "bonds.max_length")?;
            check_opt_f64(bonds.std_length, "bonds.std_length")?;
            for (i, pair) in bonds.per_pair.iter().enumerate() {
                check_f64(
                    pair.mean_length,
                    &format!("bonds.per_pair[{i}].mean_length"),
                )?;
                check_f64(pair.min_length, &format!("bonds.per_pair[{i}].min_length"))?;
                check_f64(pair.max_length, &format!("bonds.per_pair[{i}].max_length"))?;
                check_f64(pair.std_length, &format!("bonds.per_pair[{i}].std_length"))?;
            }
        }
        if let Some(ref mat) = self.materials {
            check_f32(mat.cutoff, "materials.cutoff")?;
            check_opt_f64(mat.coordination_a, "materials.coordination_a")?;
            check_opt_f64(mat.coordination_b, "materials.coordination_b")?;
            check_opt_f64(mat.overlap, "materials.overlap")?;
            check_f64(mat.axis_min, "materials.axis_min")?;
            check_f64(mat.axis_length, "materials.axis_length")?;
        }
        for (i, mat) in self.materials_pairs.iter().enumerate() {
            check_f32(mat.cutoff, &format!("materials_pairs[{i}].cutoff"))?;
            check_opt_f64(
                mat.coordination_a,
                &format!("materials_pairs[{i}].coordination_a"),
            )?;
            check_opt_f64(
                mat.coordination_b,
                &format!("materials_pairs[{i}].coordination_b"),
            )?;
            check_opt_f64(mat.overlap, &format!("materials_pairs[{i}].overlap"))?;
            check_f64(mat.axis_min, &format!("materials_pairs[{i}].axis_min"))?;
            check_f64(
                mat.axis_length,
                &format!("materials_pairs[{i}].axis_length"),
            )?;
        }

        if let Some(ref curves) = self.curves {
            for (i, pt) in curves.thermodynamics.iter().enumerate() {
                check_thermo_point(pt, &format!("curves.thermodynamics[{i}]"))?;
            }
            check_f32(
                curves.velocity_histogram.mean_speed,
                "curves.velocity_histogram.mean_speed",
            )?;
            check_f32(
                curves.velocity_histogram.rms_speed,
                "curves.velocity_histogram.rms_speed",
            )?;
            for (i, &v) in curves.velocity_histogram.bin_centers.iter().enumerate() {
                check_f32(v, &format!("curves.velocity_histogram.bin_centers[{i}]"))?;
            }
            for (i, &v) in curves.velocity_histogram.densities.iter().enumerate() {
                check_f32(v, &format!("curves.velocity_histogram.densities[{i}]"))?;
            }
            for (i, &v) in curves
                .velocity_histogram
                .maxwell_boltzmann
                .iter()
                .enumerate()
            {
                check_f32(
                    v,
                    &format!("curves.velocity_histogram.maxwell_boltzmann[{i}]"),
                )?;
            }
            if let Some(rdf) = curves.rdf {
                for (i, &v) in rdf.r_bins.iter().enumerate() {
                    check_f32(v, &format!("curves.rdf.r_bins[{i}]"))?;
                }
                for (i, &v) in rdf.total_gr.iter().enumerate() {
                    check_f32(v, &format!("curves.rdf.total_gr[{i}]"))?;
                }
                for (name, vals) in &rdf.pair_gr {
                    for (i, &v) in vals.iter().enumerate() {
                        check_f32(v, &format!("curves.rdf.pair_gr[{name}][{i}]"))?;
                    }
                }
            }
            if let Some(sq) = curves.structure_factor {
                for (i, &v) in sq.q.iter().enumerate() {
                    check_f64(v, &format!("curves.structure_factor.q[{i}]"))?;
                }
                for (i, &v) in sq.s.iter().enumerate() {
                    check_f64(v, &format!("curves.structure_factor.s[{i}]"))?;
                }
                if let Some((q, s)) = sq.peak {
                    check_f64(q, "curves.structure_factor.peak.0")?;
                    check_f64(s, "curves.structure_factor.peak.1")?;
                }
            }
            for (i, pt) in curves.msd.iter().enumerate() {
                check_f64(pt.time, &format!("curves.msd[{i}].time"))?;
                check_f32(pt.msd, &format!("curves.msd[{i}].msd"))?;
                check_f32(
                    pt.diffusion_coeff,
                    &format!("curves.msd[{i}].diffusion_coeff"),
                )?;
                for (s, &v) in pt.per_species_msd.iter().enumerate() {
                    check_f32(v, &format!("curves.msd[{i}].per_species_msd[{s}]"))?;
                }
                for (s, &v) in pt.per_species_diffusion.iter().enumerate() {
                    check_f32(v, &format!("curves.msd[{i}].per_species_diffusion[{s}]"))?;
                }
            }
            for (i, &[t, val]) in curves.order_history.iter().enumerate() {
                check_f64(t, &format!("curves.order_history[{i}][0]"))?;
                check_f64(val, &format!("curves.order_history[{i}][1]"))?;
            }
            if let Some(dp) = curves.density_profile {
                check_f64(dp.segregation, "curves.density_profile.segregation")?;
                for (i, &v) in dp.centers.iter().enumerate() {
                    check_f64(v, &format!("curves.density_profile.centers[{i}]"))?;
                }
                for (i, &v) in dp.total.iter().enumerate() {
                    check_f64(v, &format!("curves.density_profile.total[{i}]"))?;
                }
                for (name, vals) in &dp.per_species {
                    for (i, &v) in vals.iter().enumerate() {
                        check_f64(
                            v,
                            &format!("curves.density_profile.per_species[{name}][{i}]"),
                        )?;
                    }
                }
            }
            if let Some(mat) = curves.materials {
                check_f64(mat.sim_time, "curves.materials.sim_time")?;
                check_f32(mat.options.cutoff, "curves.materials.options.cutoff")?;
                check_opt_f64(mat.coordination_a, "curves.materials.coordination_a")?;
                check_opt_f64(mat.coordination_b, "curves.materials.coordination_b")?;
                check_opt_f64(mat.overlap, "curves.materials.overlap")?;
                check_f64(mat.axis_min, "curves.materials.axis_min")?;
                check_f64(mat.axis_length, "curves.materials.axis_length")?;
            }
            for (i, mat) in curves.materials_pairs.iter().enumerate() {
                check_f64(
                    mat.sim_time,
                    &format!("curves.materials_pairs[{i}].sim_time"),
                )?;
                check_f32(
                    mat.options.cutoff,
                    &format!("curves.materials_pairs[{i}].options.cutoff"),
                )?;
                check_opt_f64(
                    mat.coordination_a,
                    &format!("curves.materials_pairs[{i}].coordination_a"),
                )?;
                check_opt_f64(
                    mat.coordination_b,
                    &format!("curves.materials_pairs[{i}].coordination_b"),
                )?;
                check_opt_f64(mat.overlap, &format!("curves.materials_pairs[{i}].overlap"))?;
                check_f64(
                    mat.axis_min,
                    &format!("curves.materials_pairs[{i}].axis_min"),
                )?;
                check_f64(
                    mat.axis_length,
                    &format!("curves.materials_pairs[{i}].axis_length"),
                )?;
            }
        }

        Ok(())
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
        let cfg = input.config;
        let is_3d = snap.is_3d;
        let cache_is_fresh = !input.force_recompute && input.cached.step == Some(snap.step);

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

        // Heavy O(N*k) observables respect the configurable particle-count guard.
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

        let sq = if let Some(ref r) = rdf {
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

        let mut order_history: Vec<[f64; 2]> =
            input.order_history.map(|h| h.to_vec()).unwrap_or_default();
        if let Some(ref ord) = order {
            let primary = if is_3d {
                ord.q6_global as f64
            } else {
                ord.psi6_global as f64
            };
            if primary.is_finite() {
                match order_history.last_mut() {
                    Some(last) if (snap.sim_time - last[0]).abs() <= 1e-12 => {
                        *last = [snap.sim_time, primary];
                    }
                    Some(last) if snap.sim_time <= last[0] + 1e-12 => {}
                    _ => {
                        order_history.push([snap.sim_time, primary]);
                    }
                }
            }
        }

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

        let species_names = cfg.species_names();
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
        let thermo_stats = thermo_summary(
            thermo_history.points(),
            snap.len(),
            is_3d,
            ensemble,
            params.stats_discard,
        );
        let drift_significant = thermo_stats
            .as_ref()
            .map(DriftSignificance::from_thermo_summary);

        let caveats = ExportCaveats {
            canonical_fluctuations: canonical,
            non_canonical_reason: nc_reason,
            drift_significant,
            omitted_reason: guard.omitted_reason,
            omitted_observables: guard.omitted_observables,
        };

        let sq_peak = sq.as_ref().and_then(|s| s.peak);
        let order_metric_name = if is_3d { "q6" } else { "psi6" };

        let first_thermo = thermo_history.points().first().unwrap_or(&latest_thermo);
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

        fn summary_materials(m: &MaterialMorphology) -> SummaryMaterials<'_> {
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

        let summary_report = SummaryReport {
            schema_version: ANALYTICS_SCHEMA_VERSION,
            name: &cfg.name,
            backend: &provenance.backend,
            step: snap.step,
            sim_time: snap.sim_time,
            particle_count: snap.len(),
            is_3d: snap.is_3d,
            box_size: snap.box_size,
            boundary: format!("{:?}", snap.boundary),
            integrator: format!("{:?}", cfg.simulation.integrator),
            thermostat: format!("{:?}", cfg.simulation.thermostat),
            wall_seconds: input.wall_secs,
            provenance: &provenance,
            caveats: &caveats,
            thermodynamics: SummaryThermodynamics {
                kinetic_energy: latest_thermo.kinetic_energy,
                potential_energy: latest_thermo.potential_energy,
                total_energy: latest_thermo.total_energy,
                temperature: latest_thermo.temperature,
                msqv: latest_thermo.msqv,
                pressure: latest_thermo.pressure,
                per_species_msqv: &latest_thermo.per_species_msqv,
                per_species_counts: &latest_thermo.per_species_counts,
                per_species_count_deltas,
                species_counts,
                species_count_deltas,
                samples_recorded: thermo_history.len(),
            },
            velocity_histogram: SummaryVelocityHistogram {
                mean_speed: velocity_hist.mean_speed,
                rms_speed: velocity_hist.rms_speed,
                bins: velocity_hist.bin_centers.len(),
            },
            rdf: rdf.as_ref().map(|r| SummaryRdf {
                r_max: params.rdf_r_max,
                bins: r.r_bins.len(),
                pair_count: r.pair_gr.len(),
                shells: shells.as_ref(),
                pair_shells: &pair_rdf_shells,
            }),
            structure_factor: sq.as_ref().map(|s| SummaryStructureFactor {
                q_points: s.q.len(),
                peak: s.peak.map(|(q, s)| SummaryPeak { q, s }),
            }),
            msd: SummaryMsd {
                samples_recorded: msd_history.len(),
                latest: msd_history.last(),
                diffusion: diffusion.as_ref(),
                per_species_diffusion: &per_species_diffusion,
            },
            order_parameters: order.as_ref().map(|o| SummaryOrderParameters {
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
            }),
            order_history: SummaryOrderHistory {
                metric: order_metric_name,
                samples_recorded: order_history.len(),
                latest: order_history.last().map(|p| SummaryOrderHistoryPoint {
                    time: p[0],
                    value: p[1],
                }),
                stats: order_stats,
            },
            density_profile: density_prof.as_ref().map(|d| SummaryDensityProfile {
                axis: d.axis,
                bins: d.centers.len(),
                segregation: d.segregation,
                species_count: d.per_species.len(),
            }),
            statistics: SummaryStatistics {
                equilibration_discard: params.stats_discard,
                msd_fit_skip: params.msd_fit_skip,
                number_density: rho,
                ensemble,
                canonical_fluctuations: canonical,
                thermo: thermo_stats.as_ref(),
                diffusion: diffusion.as_ref(),
                per_species_diffusion: &per_species_diffusion,
                rdf_shells: shells.as_ref(),
                pair_rdf_shells: &pair_rdf_shells,
                structure_factor_peak: sq_peak.map(|(q, s)| SummaryPeak { q, s }),
            },
            clusters: clusters.as_ref().map(|c| SummaryClusters {
                num_clusters: c.num_clusters,
                noise_count: c.noise_count,
                mean_size: c.mean_size,
                largest_cluster: c.largest_cluster,
                size_histogram: &c.size_histogram,
            }),
            bonds: bonds.as_ref().map(|b| SummaryBonds {
                total_bonds: b.total_bonds,
                periodic_wrapping_bonds: b.periodic_wrapping_bonds,
                mean_length: b.mean_length,
                min_length: b.min_length,
                max_length: b.max_length,
                std_length: b.std_length,
                per_pair: &b.per_pair,
            }),
            materials: materials.as_ref().map(summary_materials),
            materials_pairs: materials_pairs.iter().map(summary_materials).collect(),
            curves: export_config.include_curves.then(|| SummaryCurves {
                thermodynamics: thermo_history.points(),
                velocity_histogram: &velocity_hist,
                rdf: rdf.as_ref(),
                structure_factor: sq.as_ref(),
                msd: &msd_history,
                order_history: &order_history,
                density_profile: density_prof.as_ref(),
                clusters: clusters.as_ref().map(|c| SummaryClusterCurves {
                    sizes: &c.sizes,
                    size_histogram: &c.size_histogram,
                }),
                materials: materials.as_ref(),
                materials_pairs: &materials_pairs,
            }),
        };

        let summary_validation_error = summary_report
            .validate_finite()
            .err()
            .map(|e| e.to_string());
        let summary_json = serde_json::to_value(&summary_report).unwrap_or(Value::Null);

        AnalyticsExportBundle {
            thermo_history,
            velocity_hist,
            rdf,
            rdf_shells: shells,
            pair_rdf_shells,
            structure_factor: sq,
            msd_history,
            diffusion,
            per_species_diffusion,
            order,
            order_history,
            density_profile: density_prof,
            clusters,
            bonds,
            materials,
            materials_pairs,
            thermo_stats,
            provenance,
            caveats,
            export_config,
            summary_json,
            species_names,
            is_3d,
            summary_validation_error,
        }
    }
}

/// Formats a thermodynamic summary into a Markdown table preserving `drift_err`,
/// drift significance flags (`|drift| > 3 * drift_err`), non-canonical `C_V` warnings,
/// equilibration discard fraction, and compact run provenance.
pub fn format_thermo_markdown_table(
    sum: &ThermoSummary,
    provenance: &RunProvenance,
    caveats: &ExportCaveats,
) -> String {
    let mut md = String::from(
        "| quantity | mean | SEM | σ | drift/t | drift_err | drift_sig | n | g |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    for (name, st) in [
        ("T", &sum.temperature),
        ("KE", &sum.kinetic),
        ("PE", &sum.potential),
        ("Etot", &sum.total),
        ("P", &sum.pressure),
    ] {
        let sig = is_drift_significant(st);
        let drift_err_str = match st.drift_err {
            Some(err) if err.is_finite() => format!("{err:.2e}"),
            _ => "—".to_string(),
        };
        let sig_str = if sig { "⚠ yes" } else { "no" };
        md.push_str(&format!(
            "| {name} | {:.6} | {:.2e} | {:.4e} | {:.3e} | {drift_err_str} | {sig_str} | {} | {:.1} |\n",
            st.mean, st.sem, st.std, st.drift, st.n, st.inefficiency
        ));
    }

    let ens = match sum.ensemble {
        Ensemble::Nve => "NVE · kinetic fluctuations (Lebowitz)",
        Ensemble::Nvt => "NVT · total-energy fluctuations",
    };
    let cv = sum
        .cv_per_particle
        .map_or("—".to_string(), |v| format!("{v:.3}"));

    if caveats.canonical_fluctuations {
        md.push_str(&format!("\nC_V/(N k_B) = {cv} ({ens})\n"));
    } else {
        let reason = caveats
            .non_canonical_reason
            .as_deref()
            .unwrap_or("non-canonical ensemble");
        md.push_str(&format!(
            "\nC_V/(N k_B) = {cv} ({ens}) — ⚠ WARNING: not canonical, indicative only ({reason})\n"
        ));
    }

    md.push_str(&format!(
        "Equilibration discard: {:.0}% (stats_discard={:.2})\n",
        provenance.analytics_params.stats_discard * 100.0,
        provenance.analytics_params.stats_discard
    ));
    md.push_str(&format!("Provenance: {}\n", provenance.compact_summary()));
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides};

    fn make_test_fixture() -> (SimulationConfig, ParticleSnapshot, ThermoHistory, f32) {
        let preset = &builtin_presets()[0];
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        cfg.simulation.count = 32;
        let mut sim = CpuSimulation::new(&cfg, 42);
        let mut history = ThermoHistory::new(32);
        for i in 0..6 {
            if i > 0 {
                sim.step(3);
            }
            let snap = sim.snapshot();
            history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
        }
        let snap = sim.snapshot();
        let virial = sim.stats().sum_virial;
        (cfg, snap, history, virial)
    }

    fn make_provenance(cfg: &SimulationConfig, params: &AnalyticsParams) -> RunProvenance {
        RunProvenance::new(
            "0.6.0",
            42,
            Some("test_preset".to_string()),
            None,
            cfg.simulation.dt,
            "cpu",
            false,
            RuntimeOverrides::default(),
            params.clone(),
        )
    }

    #[test]
    fn fresh_cache_reuses_heavy_observables_even_above_particle_guard() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let mat_opts = export_cfg.params.materials.expect("default materials");

        // Build sentinel cached values with unmistakable fields so we can prove reuse.
        let mut cached_rdf = compute_rdf(&snap, &cfg, export_cfg.params.rdf_r_max, 12);
        cached_rdf.total_gr[0] = 999.25;
        let mut cached_order = compute_order_metrics(&snap, None);
        cached_order.psi6_global = 0.777;
        let mut cached_clusters = dbscan_clusters(
            &snap,
            &ClusterOptions {
                species_filter: None,
                radius: export_cfg.params.dbscan_radius,
                min_points: export_cfg.params.dbscan_min_points,
            },
        );
        cached_clusters.num_clusters = 1234;
        let mut cached_materials = materials_morphology(&snap, mat_opts).expect("materials");
        cached_materials.pair_count = 98765;
        let mut cached_bonds = summarize_bonds(&snap, &cfg);
        cached_bonds.total_bonds = 54321;

        // Set particle guard smaller than snap.len() to prove cache hits bypass recomputation.
        export_cfg.params.max_heavy_particles = 4;
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: Some(0.1),
            export_config: export_cfg,
            provenance,
            cached: CachedObservables {
                step: Some(snap.step),
                velocity_hist: None,
                rdf: Some(&cached_rdf),
                structure_factor: None,
                density_profile: None,
                order: Some(&cached_order),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                bonds: Some(&cached_bonds),
            },
            force_recompute: false,
        });

        assert_eq!(bundle.rdf.as_ref().unwrap().total_gr[0], 999.25);
        assert_eq!(bundle.order.as_ref().unwrap().psi6_global, 0.777);
        assert_eq!(bundle.clusters.as_ref().unwrap().num_clusters, 1234);
        assert_eq!(bundle.bonds.as_ref().unwrap().total_bonds, 54321);
        assert_eq!(bundle.materials.as_ref().unwrap().pair_count, 98765);
        assert!(bundle.caveats.omitted_observables.is_empty());
        assert!(bundle.caveats.omitted_reason.is_none());
    }

    #[test]
    fn stale_cache_and_mismatched_materials_options_recompute() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let mat_opts = export_cfg.params.materials.expect("default materials");

        let mut cached_clusters = dbscan_clusters(
            &snap,
            &ClusterOptions {
                species_filter: None,
                radius: export_cfg.params.dbscan_radius,
                min_points: export_cfg.params.dbscan_min_points,
            },
        );
        cached_clusters.num_clusters = 1234;
        let mut cached_materials = materials_morphology(&snap, mat_opts).expect("materials");
        cached_materials.pair_count = 98765;

        // 1. Stale step triggers recomputation of both clusters and materials.
        let provenance = make_provenance(&cfg, &export_cfg.params);
        let stale_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: export_cfg.clone(),
            provenance: provenance.clone(),
            cached: CachedObservables {
                step: Some(snap.step.saturating_add(1)),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                ..Default::default()
            },
            force_recompute: false,
        });
        assert_ne!(stale_bundle.clusters.as_ref().unwrap().num_clusters, 1234);
        assert_ne!(stale_bundle.materials.as_ref().unwrap().pair_count, 98765);

        // Per-observable steps must agree even when the shared cache step is fresh.
        cached_materials.step = snap.step.saturating_add(1);
        let stale_material_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: export_cfg.clone(),
            provenance: provenance.clone(),
            cached: CachedObservables {
                step: Some(snap.step),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                ..Default::default()
            },
            force_recompute: false,
        });
        assert_eq!(
            stale_material_bundle
                .clusters
                .as_ref()
                .unwrap()
                .num_clusters,
            1234
        );
        assert_ne!(
            stale_material_bundle.materials.as_ref().unwrap().pair_count,
            98765
        );

        cached_materials.step = snap.step;

        // 2. Fresh step with different materials options recomputes materials only.
        let mut alt_cfg = export_cfg;
        let mut alt_mat = mat_opts;
        alt_mat.bins = 12;
        alt_cfg.params.materials = Some(alt_mat);
        let alt_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: alt_cfg,
            provenance,
            cached: CachedObservables {
                step: Some(snap.step),
                clusters: Some(&cached_clusters),
                materials: Some(&cached_materials),
                ..Default::default()
            },
            force_recompute: false,
        });
        assert_eq!(alt_bundle.clusters.as_ref().unwrap().num_clusters, 1234);
        assert_eq!(alt_bundle.materials.as_ref().unwrap().options.bins, 12);
        assert_ne!(alt_bundle.materials.as_ref().unwrap().pair_count, 98765);
    }

    #[test]
    fn particle_guard_omits_all_heavy_observables_including_materials() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
        export_cfg.params.max_heavy_particles = 4;
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: export_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        assert!(bundle.rdf.is_none());
        assert!(bundle.structure_factor.is_none());
        assert!(bundle.order.is_none());
        assert!(bundle.clusters.is_none());
        assert!(bundle.bonds.is_none());
        assert!(bundle.materials.is_none());
        assert!(bundle.materials_pairs.is_empty());
        assert!(bundle.density_profile.is_some());
        assert_eq!(
            bundle.caveats.omitted_observables,
            vec![
                "rdf",
                "structure_factor",
                "order_metrics",
                "clusters",
                "bonds",
                "materials_morphology",
                "materials_pairs"
            ]
        );
        assert!(bundle
            .caveats
            .omitted_reason
            .as_deref()
            .is_some_and(|r| r.contains("max_heavy_particles")));
        assert!(bundle.summary_json.get("materials").is_none());
    }

    #[test]
    fn materials_integration_writes_csv_manifest_and_handles_invalid_selection_as_caveat() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
        export_cfg.include_curves = true;
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: Some(0.2),
            export_config: export_cfg.clone(),
            provenance: provenance.clone(),
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        assert!(bundle.materials.is_some());
        assert!(bundle.summary_json["materials"]["count_a"].is_number());
        assert!(bundle.summary_json["curves"]["materials"]["bins_a"].is_array());

        let dir = std::env::temp_dir().join(format!(
            "hive_pipeline_materials_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let manifest = bundle.write_bundle_dir(&dir).expect("write bundle");
        assert!(dir.join("materials.csv").exists());
        assert!(manifest
            .files
            .iter()
            .any(|f| f.dataset == "materials" && f.path == "materials.csv"));
        let _ = fs::remove_dir_all(&dir);

        // Invalid species selection records a caveat without aborting the bundle.
        let mut bad_cfg = export_cfg;
        bad_cfg.params.materials = Some(MaterialsOptions {
            species_a: 0,
            species_b: 99,
            ..Default::default()
        });
        let bad_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: None,
            export_config: bad_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });
        assert!(bad_bundle.materials.is_none());
        assert!(bad_bundle
            .caveats
            .omitted_observables
            .contains(&"materials_morphology".to_string()));
        assert!(bad_bundle
            .caveats
            .omitted_reason
            .as_deref()
            .is_some_and(|r| r.contains("materials_morphology")));
    }

    #[test]
    fn typed_summary_validation_rejects_non_finite_floats() {
        let (cfg, snap, history, virial) = make_test_fixture();
        let export_cfg = AnalyticsExportConfig::for_config(&cfg);
        let provenance = make_provenance(&cfg, &export_cfg.params);

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &snap,
            thermo_history: &history,
            virial,
            msd_history: None,
            msd_origin_time: None,
            order_history: None,
            wall_secs: Some(f64::NAN),
            export_config: export_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        let path = std::env::temp_dir().join(format!(
            "hive_pipeline_nan_summary_{}.json",
            std::process::id()
        ));
        let err = bundle
            .write_summary_json(&path)
            .expect_err("NaN wall_seconds must fail validation");
        assert!(err.to_string().contains("wall_seconds"));
        let _ = fs::remove_file(&path);
    }
}
