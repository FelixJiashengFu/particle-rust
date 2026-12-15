use std::path::Path;

use anyhow::{bail, Result};
use hive_analytics::{
    compute_rdf, compute_velocity_histogram, dbscan_clusters, density_profile,
    materials_morphology, number_density, structure_factor, write_clusters_csv,
    write_density_profile_csv, write_extended_xyz, write_extended_xyz_trajectory,
    write_materials_csv, write_msd_csv, write_order_history_csv, write_rdf_csv,
    write_structure_factor_csv, write_thermo_csv, write_velocity_csv, AnalyticsExportBundle,
    AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, AnalyticsParams,
    CachedObservables, ClusterOptions, ClusterResult, DensityProfile, MaterialMorphology,
    MaterialsOptions, MsdPoint, OrderMetrics, RdfResult, RunProvenance, StructureFactor,
    ThermoHistory, VelocityHistogram, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::app_state::StudioState;
use crate::cli::{AnalyzeArgs, RunArgs, WindowFractionArgs};
use crate::trajectory::BundleArgs;
use crate::ui::analytics_tab::AnalyticsCache;

/// Application version string recorded in `RunProvenance`.
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Share of the history treated as equilibration in exported statistics.
pub const EXPORT_DISCARD: f64 = 0.2;
/// Share of the MSD time span skipped before fitting the diffusive slope.
pub const EXPORT_MSD_FIT_SKIP: f64 = 0.3;

fn parse_species_index(cfg: &SimulationConfig, raw: &str, flag: &str) -> Result<usize> {
    let trimmed = raw.trim();
    if let Some(idx) = cfg.particles.iter().position(|sp| sp.name == trimmed) {
        return Ok(idx);
    }
    if let Some(idx) = cfg
        .particles
        .iter()
        .position(|sp| sp.name.eq_ignore_ascii_case(trimmed))
    {
        return Ok(idx);
    }
    if let Ok(idx) = trimmed.parse::<usize>() {
        if idx < cfg.particles.len() {
            return Ok(idx);
        }
        bail!(
            "{flag} index {idx} is out of range (simulation has {} species)",
            cfg.particles.len()
        );
    }
    let known: Vec<&str> = cfg.particles.iter().map(|s| s.name.as_str()).collect();
    bail!(
        "Unknown {flag} `{trimmed}` (available species: {})",
        known.join(", ")
    );
}

fn parse_axis_index(cfg: &SimulationConfig, raw: &str, flag: &str) -> Result<usize> {
    let axis = match raw.trim().to_ascii_lowercase().as_str() {
        "x" | "0" => 0,
        "y" | "1" => 1,
        "z" | "2" => 2,
        other => bail!("Invalid {flag} `{other}` (expected x, y, z, 0, 1, or 2)"),
    };
    let dim = if cfg.simulation.three_dimensions {
        3
    } else {
        2
    };
    if axis >= dim {
        bail!("Invalid {flag} `{raw}` for {dim}D simulation");
    }
    Ok(axis)
}

/// Resolves CLI material morphology overrides against `cfg`, returning `None` only when the
/// configuration defines no particle species.
pub fn resolve_materials_options(
    cfg: &SimulationConfig,
    cli: &crate::cli::MaterialsCliArgs,
) -> Result<Option<MaterialsOptions>> {
    let Some(mut opts) = AnalyticsParams::for_config(cfg).materials else {
        if cli.materials_species_a.is_some()
            || cli.materials_species_b.is_some()
            || cli.materials_cutoff.is_some()
            || cli.materials_axis.is_some()
            || cli.materials_slabs.is_some()
        {
            bail!("Cannot configure material morphology: simulation has no species.");
        }
        return Ok(None);
    };

    if let Some(ref a) = cli.materials_species_a {
        opts.species_a = parse_species_index(cfg, a, "--materials-species-a")?;
    }
    if let Some(ref b) = cli.materials_species_b {
        opts.species_b = parse_species_index(cfg, b, "--materials-species-b")?;
    }
    if let Some(cutoff) = cli.materials_cutoff {
        if !cutoff.is_finite() || cutoff <= 0.0 {
            bail!("--materials-cutoff must be positive and finite (got {cutoff})");
        }
        opts.cutoff = cutoff;
    }
    if let Some(ref axis_str) = cli.materials_axis {
        opts.axis = parse_axis_index(cfg, axis_str, "--materials-axis")?;
    }
    if let Some(slabs) = cli.materials_slabs {
        if !(2..=400).contains(&slabs) {
            bail!("--materials-slabs must be in 2..=400 (got {slabs})");
        }
        opts.bins = slabs;
    }
    Ok(Some(opts))
}

/// Resolves CLI analytics and analysis window overrides against `cfg`, validating all ranges.
pub fn resolve_analytics_params(
    cfg: &SimulationConfig,
    analysis: &crate::cli::AnalysisWindowArgs,
    cli: &crate::cli::AnalyticsCliArgs,
    materials: Option<MaterialsOptions>,
) -> Result<AnalyticsParams> {
    let mut params = AnalyticsParams::for_config(cfg);
    params.stats_discard = analysis.equilibration_discard;
    params.msd_fit_skip = analysis.msd_fit_skip;
    params.materials = materials;
    params.materials_pairs = materials
        .map(|opts| AnalyticsParams::default_materials_pairs(cfg, opts))
        .unwrap_or_default();

    if let Some(r_max) = cli.rdf_r_max {
        if !r_max.is_finite() || r_max <= 0.0 {
            bail!("--rdf-r-max must be positive and finite (got {r_max})");
        }
        params.rdf_r_max = r_max;
    }
    if let Some(bins) = cli.rdf_bins {
        if !(8..=2000).contains(&bins) {
            bail!("--rdf-bins must be in 8..=2000 (got {bins})");
        }
        params.rdf_bins = bins;
    }
    if let Some(q_points) = cli.sq_q_points {
        if !(16..=2000).contains(&q_points) {
            bail!("--sq-q-points must be in 16..=2000 (got {q_points})");
        }
        params.sq_q_points = q_points;
    }
    if let Some(ref axis_str) = cli.density_axis {
        params.density_axis = parse_axis_index(cfg, axis_str, "--density-axis")?;
    }
    if let Some(bins) = cli.density_bins {
        if !(4..=400).contains(&bins) {
            bail!("--density-bins must be in 4..=400 (got {bins})");
        }
        params.density_bins = bins;
    }
    if let Some(bins) = cli.velocity_bins {
        if !(8..=512).contains(&bins) {
            bail!("--velocity-bins must be in 8..=512 (got {bins})");
        }
        params.velocity_bins = bins;
    }
    if let Some(radius) = cli.dbscan_radius {
        if !radius.is_finite() || radius <= 0.0 {
            bail!("--dbscan-radius must be positive and finite (got {radius})");
        }
        params.dbscan_radius = radius;
    }
    if let Some(min_points) = cli.dbscan_min_points {
        if min_points < 1 {
            bail!("--dbscan-min-points must be at least 1 (got {min_points})");
        }
        params.dbscan_min_points = min_points;
    }
    if let Some(ref species_list) = cli.dbscan_species {
        if cfg.particles.is_empty() {
            bail!("Cannot filter DBSCAN species: simulation has no species.");
        }
        if species_list.is_empty() {
            bail!("--dbscan-species requires at least one species name or index");
        }
        let mut ids = Vec::with_capacity(species_list.len());
        for raw in species_list {
            if raw.trim().is_empty() {
                bail!("--dbscan-species contains an empty species entry");
            }
            let idx = parse_species_index(cfg, raw, "--dbscan-species")? as u32;
            if !ids.contains(&idx) {
                ids.push(idx);
            }
        }
        params.dbscan_species_filter = Some(ids);
    }
    if let Some(limit) = cli.max_heavy_particles {
        params.max_heavy_particles = limit;
    }

    Ok(params.sanitized())
}

/// Builds an [`AnalyticsExportConfig`] from window-fraction and materials CLI options
/// (shared by `analyze` and `trajectory bundle`).
pub fn build_window_export_config(
    cfg: &SimulationConfig,
    analysis: &WindowFractionArgs,
    materials_opts: Option<MaterialsOptions>,
    include_curves: bool,
) -> AnalyticsExportConfig {
    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params.stats_discard = analysis.equilibration_discard;
    export_cfg.params.msd_fit_skip = analysis.msd_fit_skip;
    export_cfg.params.materials = materials_opts;
    export_cfg.params.materials_pairs = materials_opts
        .map(|opts| AnalyticsParams::default_materials_pairs(cfg, opts))
        .unwrap_or_default();
    export_cfg.params = export_cfg.params.sanitized();
    export_cfg.include_curves = include_curves;
    export_cfg
}

/// Optional precomputed observables supplied to [`ExportTargets::write_all`].
///
/// Any requested standalone observable not already present is computed on demand using
/// `export_config.params`. When building the analytics bundle (`--out-json` / `--out-dir`),
/// heavy observables (`rdf`, `structure_factor`, `order`, `clusters`) are only forwarded to
/// [`AnalyticsExportPipeline::build`] when `snapshot.len() <= export_config.params.max_heavy_particles`.
#[derive(Default)]
pub struct PrecomputedExportObservables<'a> {
    pub velocity_hist: Option<&'a VelocityHistogram>,
    pub rdf: Option<&'a RdfResult>,
    pub structure_factor: Option<&'a StructureFactor>,
    pub density_profile: Option<&'a DensityProfile>,
    pub order: Option<&'a OrderMetrics>,
    pub clusters: Option<&'a ClusterResult>,
}

/// Inputs required to execute the shared CLI export fan-out across `run`, `analyze`,
/// and `trajectory bundle`.
pub struct ExportFanoutInput<'a> {
    pub config: &'a SimulationConfig,
    pub snapshot: &'a ParticleSnapshot,
    pub thermo_history: &'a ThermoHistory,
    pub virial: f32,
    pub msd_history: &'a [MsdPoint],
    pub msd_origin_time: Option<f64>,
    pub order_history: &'a [[f64; 2]],
    pub wall_secs: Option<f64>,
    pub export_config: &'a AnalyticsExportConfig,
    pub provenance: RunProvenance,
    pub precomputed: PrecomputedExportObservables<'a>,
}

/// Shared standalone CSV, summary JSON, materials CSV, and bundle directory targets
/// across `run`, `analyze`, and `trajectory bundle`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ExportTargets<'a> {
    pub out_csv: Option<&'a Path>,
    pub out_speeds: Option<&'a Path>,
    pub out_rdf: Option<&'a Path>,
    pub out_msd: Option<&'a Path>,
    pub out_clusters: Option<&'a Path>,
    pub out_sq: Option<&'a Path>,
    pub out_density: Option<&'a Path>,
    pub out_materials: Option<&'a Path>,
    pub out_json: Option<&'a Path>,
    pub out_dir: Option<&'a Path>,
}

impl<'a> ExportTargets<'a> {
    pub fn from_run_args(args: &'a RunArgs) -> Self {
        Self {
            out_csv: args.out_csv.as_deref(),
            out_speeds: args.out_speeds.as_deref(),
            out_rdf: args.out_rdf.as_deref(),
            out_msd: args.out_msd.as_deref(),
            out_clusters: args.out_clusters.as_deref(),
            out_sq: args.out_sq.as_deref(),
            out_density: args.out_density.as_deref(),
            out_materials: args.out_materials.as_deref(),
            out_json: args.out_json.as_deref(),
            out_dir: args.out_dir.as_deref(),
        }
    }

    pub fn from_analyze_args(args: &'a AnalyzeArgs) -> Self {
        Self {
            out_csv: args.out_csv.as_deref(),
            out_speeds: args.out_speeds.as_deref(),
            out_rdf: args.out_rdf.as_deref(),
            out_msd: args.out_msd.as_deref(),
            out_clusters: args.out_clusters.as_deref(),
            out_sq: args.out_sq.as_deref(),
            out_density: args.out_density.as_deref(),
            out_materials: args.out_materials.as_deref(),
            out_json: args.out_json.as_deref(),
            out_dir: args.out_dir.as_deref(),
        }
    }

    pub fn from_bundle_args(args: &'a BundleArgs) -> Self {
        Self {
            out_csv: args.out_csv.as_deref(),
            out_speeds: args.out_speeds.as_deref(),
            out_rdf: args.out_rdf.as_deref(),
            out_msd: args.out_msd.as_deref(),
            out_clusters: args.out_clusters.as_deref(),
            out_sq: args.out_sq.as_deref(),
            out_density: args.out_density.as_deref(),
            out_materials: args.out_materials.as_deref(),
            out_json: args.out_json.as_deref(),
            out_dir: args.out_dir.as_deref(),
        }
    }

    pub fn needs_bundle(&self) -> bool {
        self.out_json.is_some() || self.out_dir.is_some()
    }

    /// Writes all requested standalone CSVs, summary JSON, bundle directory, and materials CSV,
    /// computing missing standalone observables on demand and enforcing `max_heavy_particles`
    /// identically for bundle exports.
    pub fn write_all(&self, input: ExportFanoutInput<'_>) -> Result<()> {
        let params = &input.export_config.params;

        if let Some(csv_path) = self.out_csv {
            save_thermo_csv(
                csv_path,
                input.thermo_history,
                &input.config.species_names(),
            )?;
            println!("Wrote Thermodynamics CSV: {}", csv_path.display());
        }

        let owned_velocity = (self.out_speeds.is_some()
            && input.precomputed.velocity_hist.is_none())
        .then(|| compute_velocity_histogram(input.snapshot, params.velocity_bins));
        let velocity_ref = input.precomputed.velocity_hist.or(owned_velocity.as_ref());

        if let Some(speeds_path) = self.out_speeds {
            if let Some(vh) = velocity_ref {
                save_velocity_csv(speeds_path, vh)?;
                println!("Wrote Speed Distribution CSV: {}", speeds_path.display());
            }
        }

        let need_rdf = self.out_rdf.is_some() || self.out_sq.is_some();
        let owned_rdf = (need_rdf && input.precomputed.rdf.is_none()).then(|| {
            compute_rdf(
                input.snapshot,
                input.config,
                params.rdf_r_max,
                params.rdf_bins,
            )
        });
        let rdf_ref = input.precomputed.rdf.or(owned_rdf.as_ref());

        if let Some(rdf_path) = self.out_rdf {
            if let Some(rdf) = rdf_ref {
                save_rdf_csv(rdf_path, rdf)?;
                println!("Wrote RDF CSV: {}", rdf_path.display());
            }
        }

        if let Some(msd_path) = self.out_msd {
            save_msd_csv(msd_path, input.msd_history, &input.config.species_names())?;
            println!("Wrote MSD CSV: {}", msd_path.display());
        }

        let owned_clusters = (self.out_clusters.is_some() && input.precomputed.clusters.is_none())
            .then(|| {
                let opts = ClusterOptions {
                    species_filter: params.dbscan_species_filter.clone(),
                    radius: params.dbscan_radius,
                    min_points: params.dbscan_min_points,
                };
                dbscan_clusters(input.snapshot, &opts)
            });
        let clusters_ref = input.precomputed.clusters.or(owned_clusters.as_ref());

        if let Some(clusters_path) = self.out_clusters {
            if let Some(cl) = clusters_ref {
                save_clusters_csv(clusters_path, cl)?;
                println!("Wrote Clusters CSV: {}", clusters_path.display());
            }
        }

        let owned_sq = if self.out_sq.is_some() && input.precomputed.structure_factor.is_none() {
            let rho = number_density(input.snapshot);
            rdf_ref.and_then(|rdf| {
                structure_factor(
                    &rdf.r_bins,
                    &rdf.total_gr,
                    rho,
                    input.snapshot.is_3d,
                    params.sq_q_points,
                )
            })
        } else {
            None
        };
        let sq_ref = input.precomputed.structure_factor.or(owned_sq.as_ref());

        if let Some(sq_path) = self.out_sq {
            let empty = StructureFactor {
                q: Vec::new(),
                s: Vec::new(),
                peak: None,
            };
            save_structure_factor_csv(sq_path, sq_ref.unwrap_or(&empty))?;
            println!("Wrote Structure Factor CSV: {}", sq_path.display());
        }

        let owned_density =
            if self.out_density.is_some() && input.precomputed.density_profile.is_none() {
                density_profile(input.snapshot, params.density_axis, params.density_bins)
            } else {
                None
            };
        let density_ref = input.precomputed.density_profile.or(owned_density.as_ref());

        if let Some(density_path) = self.out_density {
            let empty = DensityProfile {
                axis: params.density_axis,
                centers: Vec::new(),
                total: Vec::new(),
                per_species: Vec::new(),
                segregation: 0.0,
            };
            save_density_profile_csv(density_path, density_ref.unwrap_or(&empty))?;
            println!("Wrote Density Profile CSV: {}", density_path.display());
        }

        let mut bundle_materials = None;
        if self.needs_bundle() {
            let heavy_allowed = input.snapshot.len() <= params.max_heavy_particles;
            let cached = CachedObservables {
                step: Some(input.snapshot.step),
                velocity_hist: velocity_ref,
                density_profile: density_ref,
                rdf: heavy_allowed.then_some(rdf_ref).flatten(),
                structure_factor: heavy_allowed.then_some(sq_ref).flatten(),
                order: heavy_allowed.then_some(input.precomputed.order).flatten(),
                clusters: heavy_allowed.then_some(clusters_ref).flatten(),
                materials: None,
                bonds: None,
            };
            let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
                config: input.config,
                snapshot: input.snapshot,
                thermo_history: input.thermo_history,
                virial: input.virial,
                msd_history: Some(input.msd_history),
                msd_origin_time: input.msd_origin_time,
                order_history: Some(input.order_history),
                wall_secs: input.wall_secs,
                export_config: input.export_config.clone(),
                provenance: input.provenance,
                cached,
                force_recompute: false,
            });
            if let Some(json_path) = self.out_json {
                bundle.write_summary_json(json_path)?;
                println!("Wrote Summary JSON: {}", json_path.display());
            }
            if let Some(out_dir) = self.out_dir {
                let manifest = bundle.write_bundle_dir(out_dir)?;
                println!(
                    "Wrote Analytics Bundle ({} files): {}",
                    manifest.files.len(),
                    out_dir.display()
                );
            }
            bundle_materials = bundle.materials;
        }

        if let Some(materials_path) = self.out_materials {
            resolve_and_save_materials_csv(
                materials_path,
                bundle_materials.as_ref(),
                input.snapshot,
                params.materials,
            )?;
            println!("Wrote Materials CSV: {}", materials_path.display());
        }

        Ok(())
    }
}
/// Builds an [`AnalyticsExportConfig`] matching the current GUI Analytics tab controls.
pub fn export_config_from_ui(state: &StudioState, include_curves: bool) -> AnalyticsExportConfig {
    let ui = &state.analytics;
    let sim = &state.analytics_sim;
    let round4 = |v: f32| ((v as f64) * 10_000.0).round() / 10_000.0;
    AnalyticsExportConfig {
        params: AnalyticsParams {
            stats_discard: round4(ui.stats_discard),
            msd_fit_skip: round4(ui.msd_fit_skip),
            rdf_r_max: sim.rdf_r_max,
            rdf_bins: ui.rdf_bins,
            sq_q_points: 140,
            density_axis: sim.density_axis,
            density_bins: ui.density_bins,
            velocity_bins: ui.velocity_bins.max(8),
            dbscan_radius: sim.dbscan_radius,
            dbscan_min_points: sim.dbscan_min_points,
            dbscan_species_filter: sim.dbscan_species.map(|idx| vec![idx as u32]),
            max_heavy_particles: DEFAULT_MAX_HEAVY_PARTICLES,
            materials: Some(sim.materials),
            materials_pairs: Vec::new(),
        }
        .sanitized(),
        include_curves,
        csv_comment_headers: false,
    }
}

/// Builds [`RunProvenance`] from the current interactive [`StudioState`].
pub fn provenance_from_studio(
    state: &StudioState,
    export_config: &AnalyticsExportConfig,
    backend: &str,
    kinetic_only_pressure_through_step: Option<u64>,
) -> RunProvenance {
    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: state.sim.seed,
        preset_id: state.sim.active_preset_id.clone(),
        config_path: state
            .sim
            .active_file_path
            .as_ref()
            .map(|p| p.display().to_string()),
        dt: state.sim.effective_config.simulation.dt,
        backend: backend.to_string(),
        annealing: state.sim.annealing_enabled,
        overrides: state.sim.overrides.clone(),
        analytics_params: export_config.params.clone(),
    });
    provenance.kinetic_only_pressure_through_step = kinetic_only_pressure_through_step;
    provenance
}

/// Builds a complete [`AnalyticsExportBundle`] from GUI state and cache, refreshing any
/// missing or stale observables on demand (even when the Analytics tab is closed).
pub fn build_studio_export_bundle(
    state: &StudioState,
    cache: &AnalyticsCache,
    snapshot: &ParticleSnapshot,
    virial: f32,
    backend: &str,
    include_curves: bool,
) -> AnalyticsExportBundle {
    let mut export_config = export_config_from_ui(state, include_curves);
    export_config.params.materials_pairs = AnalyticsParams::default_materials_pairs(
        &state.sim.effective_config,
        state.analytics_sim.materials,
    );
    export_config.params = export_config.params.sanitized();
    let provenance = provenance_from_studio(
        state,
        &export_config,
        backend,
        cache.kinetic_only_pressure_through_step,
    );
    let cached = CachedObservables {
        step: cache.last_heavy_step,
        velocity_hist: cache.velocity_hist.as_ref(),
        rdf: cache.rdf.as_ref(),
        structure_factor: cache.structure.as_ref(),
        density_profile: cache.density.as_ref(),
        order: cache.order.as_ref(),
        clusters: cache.clusters.as_ref(),
        materials: cache.materials.as_ref().filter(|m| m.step == snapshot.step),
        bonds: None,
    };
    AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &state.sim.effective_config,
        snapshot,
        thermo_history: &cache.thermo_history,
        virial,
        msd_history: Some(cache.msd_tracker.history()),
        msd_origin_time: Some(cache.msd_tracker.origin_time()),
        order_history: Some(&cache.order_history),
        wall_secs: None,
        export_config,
        provenance,
        cached,
        force_recompute: false,
    })
}

pub fn save_xyz(
    path: &Path,
    snapshot: &ParticleSnapshot,
    config: &SimulationConfig,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
    append: bool,
) -> Result<()> {
    write_extended_xyz(path, snapshot, config, order, clusters, append)
}

/// Writes every buffered history frame as one multi-frame Extended XYZ trajectory.
pub fn save_trajectory_xyz(
    path: &Path,
    snapshots: &[impl std::borrow::Borrow<ParticleSnapshot>],
    config: &SimulationConfig,
) -> Result<()> {
    write_extended_xyz_trajectory(path, snapshots, config)
}

pub fn save_thermo_csv(
    path: &Path,
    history: &ThermoHistory,
    species_names: &[String],
) -> Result<()> {
    write_thermo_csv(path, history, species_names)
}

pub fn save_velocity_csv(path: &Path, hist: &VelocityHistogram) -> Result<()> {
    write_velocity_csv(path, hist)
}

pub fn save_rdf_csv(path: &Path, rdf: &RdfResult) -> Result<()> {
    write_rdf_csv(path, rdf)
}

pub fn save_msd_csv(path: &Path, history: &[MsdPoint], species_names: &[String]) -> Result<()> {
    write_msd_csv(path, history, species_names)
}

pub fn save_order_history_csv(path: &Path, history: &[[f64; 2]], is_3d: bool) -> Result<()> {
    write_order_history_csv(path, history, is_3d)
}

pub fn save_clusters_csv(path: &Path, result: &ClusterResult) -> Result<()> {
    write_clusters_csv(path, result)
}

pub fn save_structure_factor_csv(path: &Path, sq: &StructureFactor) -> Result<()> {
    write_structure_factor_csv(path, sq)
}

pub fn save_density_profile_csv(path: &Path, profile: &DensityProfile) -> Result<()> {
    write_density_profile_csv(path, profile)
}

pub fn save_materials_csv(path: &Path, morphology: &MaterialMorphology) -> Result<()> {
    write_materials_csv(path, morphology)
}

/// Resolves material morphology from a precomputed value or computes it on demand from
/// `snapshot`, then writes the materials CSV to `path`.
pub fn resolve_and_save_materials_csv(
    path: &Path,
    precomputed: Option<&MaterialMorphology>,
    snapshot: &ParticleSnapshot,
    options: Option<MaterialsOptions>,
) -> Result<()> {
    match precomputed {
        Some(morphology) => save_materials_csv(path, morphology),
        None => {
            let opts = options.ok_or_else(|| {
                anyhow::anyhow!("No particle species available for material morphology")
            })?;
            let morphology = materials_morphology(snapshot, opts)?;
            save_materials_csv(path, &morphology)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::i18n::UiLang;
    use hive_analytics::{compute_thermo, MsdTracker, ThermoPoint, ANALYTICS_SCHEMA_VERSION};
    use hive_core::{
        builtin_presets, parse_yaml_config, CpuSimulation, RuntimeOverrides, ValidatedConfig,
    };

    fn build_test_pipeline_bundle(
        cfg: &SimulationConfig,
        snap: &ParticleSnapshot,
        history: &ThermoHistory,
        msd: Option<&[MsdPoint]>,
        stats_discard: f64,
        msd_fit_skip: f64,
        wall_secs: Option<f64>,
    ) -> AnalyticsExportBundle {
        let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
        export_cfg.params.stats_discard = stats_discard;
        export_cfg.params.msd_fit_skip = msd_fit_skip;
        let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
            app_version: APP_VERSION.to_string(),
            seed: 42,
            preset_id: Some("01_morse_liquids".to_string()),
            config_path: None,
            dt: cfg.simulation.dt,
            backend: "cpu".to_string(),
            annealing: false,
            overrides: RuntimeOverrides::default(),
            analytics_params: export_cfg.params.clone(),
        });
        AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: cfg,
            snapshot: snap,
            thermo_history: history,
            virial: 0.0,
            msd_history: msd,
            msd_origin_time: None,
            order_history: None,
            wall_secs,
            export_config: export_cfg,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: false,
        })
    }

    #[test]
    fn summary_json_contains_expected_sections() {
        let cfg = ValidatedConfig::try_from(
            parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset"),
        )
        .expect("valid preset");
        let sim = CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();
        let history = ThermoHistory::new(64);
        let bundle = build_test_pipeline_bundle(
            &cfg,
            &snap,
            &history,
            None,
            EXPORT_DISCARD,
            EXPORT_MSD_FIT_SKIP,
            Some(0.12),
        );
        let val = &bundle.summary_json;
        assert_eq!(val["schema_version"], ANALYTICS_SCHEMA_VERSION);
        assert_eq!(val["backend"], "cpu");
        assert_eq!(val["provenance"]["seed"], 42);
        assert_eq!(val["provenance"]["preset_id"], "01_morse_liquids");
        assert!(val["provenance"]["overrides"].is_object());
        assert_eq!(val["particle_count"], cfg.simulation.count);
        assert!(val["thermodynamics"]["temperature"].is_number());
        assert!(val["velocity_histogram"]["mean_speed"].is_number());
        assert!(val["velocity_histogram"]["rms_speed"].is_number());
        assert!(val["density_profile"]["segregation"].is_number());
        assert!(val["order_history"]["latest"]["value"].is_number());
        for field in [
            "psi4_global",
            "psi6_global",
            "q4_global",
            "q6_global",
            "psi4_local_mean",
            "psi6_local_mean",
            "q4_local_mean",
            "q6_local_mean",
            "cutoff_used",
            "qualified_fraction",
            "mean_neighbors",
        ] {
            assert!(
                val["order_parameters"][field].is_number(),
                "expected numeric order_parameters.{field}"
            );
        }
        assert_eq!(val["statistics"]["equilibration_discard"], EXPORT_DISCARD);
        assert_eq!(val["statistics"]["msd_fit_skip"], EXPORT_MSD_FIT_SKIP);
    }

    #[test]
    fn gui_and_headless_export_builders_produce_identical_stats_and_curves() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            UiLang::En,
        )
        .expect("init state");
        // Customize sliders in GUI
        state.analytics.stats_discard = 0.25;
        state.analytics.msd_fit_skip = 0.35;

        let cfg = state.sim.effective_config.clone();
        let mut sim = CpuSimulation::new(&cfg, 42);
        let mut cache = AnalyticsCache::new();
        let mut history = ThermoHistory::new(2048);
        let mut msd = MsdTracker::new();
        let mut order_history = Vec::new();

        for i in 0..10 {
            if i > 0 {
                sim.step(5);
            }
            let snap = sim.snapshot();
            let virial = sim.stats().sum_virial;
            let pt = compute_thermo(&snap, &cfg, virial);
            cache.thermo_history.push(pt.clone());
            history.push(pt);
            cache.msd_tracker.sample(&snap);
            msd.sample(&snap);
            let ord = hive_analytics::compute_order_metrics(&snap, None);
            let val = if snap.is_3d {
                ord.q6_global as f64
            } else {
                ord.psi6_global as f64
            };
            cache.set_order(ord, &snap);
            order_history.push([snap.sim_time, val]);
        }

        let final_snap = sim.snapshot();
        let final_virial = sim.stats().sum_virial;

        // Simulate closed Analytics tab: cache has NO velocity_hist, rdf, structure, density, clusters
        assert!(cache.velocity_hist.is_none());
        assert!(cache.rdf.is_none());
        assert!(cache.structure.is_none());
        assert!(cache.density.is_none());
        assert!(cache.clusters.is_none());

        let gui_bundle =
            build_studio_export_bundle(&state, &cache, &final_snap, final_virial, "cpu", true);

        let mut headless_cfg = AnalyticsExportConfig::for_config(&cfg);
        headless_cfg.params.stats_discard = 0.25;
        headless_cfg.params.msd_fit_skip = 0.35;
        headless_cfg.include_curves = true;
        let headless_prov = RunProvenance::new(hive_analytics::RunProvenanceInit {
            app_version: APP_VERSION.to_string(),
            seed: 42,
            preset_id: Some(preset.id.to_string()),
            config_path: None,
            dt: cfg.simulation.dt,
            backend: "cpu".to_string(),
            annealing: false,
            overrides: RuntimeOverrides::default(),
            analytics_params: headless_cfg.params.clone(),
        });
        let headless_bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: &final_snap,
            thermo_history: &history,
            virial: final_virial,
            msd_history: Some(msd.history()),
            msd_origin_time: Some(msd.origin_time()),
            order_history: Some(&order_history),
            wall_secs: None,
            export_config: headless_cfg,
            provenance: headless_prov,
            cached: CachedObservables::default(),
            force_recompute: false,
        });

        // Closed Analytics tab must still compute all observables on export
        assert!(gui_bundle.rdf.is_some());
        assert!(gui_bundle.structure_factor.is_some());
        assert!(gui_bundle.density_profile.is_some());
        assert!(gui_bundle.clusters.is_some());
        assert!(gui_bundle.materials.is_some());
        assert!(gui_bundle.diffusion.is_some());

        // Exact schema and value parity between GUI and headless
        assert_eq!(gui_bundle.summary_json, headless_bundle.summary_json);
        assert!(gui_bundle.summary_json["materials"]["count_a"].is_number());

        let base =
            std::env::temp_dir().join(format!("hive_gui_headless_parity_{}", std::process::id()));
        let gui_dir = base.join("gui");
        let cli_dir = base.join("cli");
        let _ = std::fs::remove_dir_all(&base);
        gui_bundle
            .write_bundle_dir(&gui_dir)
            .expect("write gui bundle");
        headless_bundle
            .write_bundle_dir(&cli_dir)
            .expect("write cli bundle");
        assert_eq!(
            std::fs::read_to_string(gui_dir.join("materials.csv")).expect("gui materials.csv"),
            std::fs::read_to_string(cli_dir.join("materials.csv")).expect("cli materials.csv"),
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn changing_gui_sliders_updates_exported_statistics() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            7,
            UiLang::En,
        )
        .expect("init state");
        let cfg = state.sim.effective_config.clone();
        let mut sim = CpuSimulation::new(&cfg, 7);
        let mut cache = AnalyticsCache::new();
        for i in 0..16 {
            if i > 0 {
                sim.step(4);
            }
            let snap = sim.snapshot();
            cache
                .thermo_history
                .push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
            cache.msd_tracker.sample(&snap);
        }
        let final_snap = sim.snapshot();
        let virial = sim.stats().sum_virial;

        state.analytics.stats_discard = 0.1;
        state.analytics.msd_fit_skip = 0.1;
        let b1 = build_studio_export_bundle(&state, &cache, &final_snap, virial, "cpu", false);

        state.analytics.stats_discard = 0.5;
        state.analytics.msd_fit_skip = 0.5;
        let b2 = build_studio_export_bundle(&state, &cache, &final_snap, virial, "cpu", false);

        assert!(
            (b1.summary_json["statistics"]["equilibration_discard"]
                .as_f64()
                .unwrap()
                - 0.1)
                .abs()
                < 1e-6
        );
        assert!(
            (b2.summary_json["statistics"]["equilibration_discard"]
                .as_f64()
                .unwrap()
                - 0.5)
                .abs()
                < 1e-6
        );
        assert_ne!(
            b1.summary_json["statistics"]["thermo"]["temperature"]["n"],
            b2.summary_json["statistics"]["thermo"]["temperature"]["n"]
        );
        assert_ne!(
            b1.summary_json["statistics"]["diffusion"]["n"],
            b2.summary_json["statistics"]["diffusion"]["n"]
        );
    }

    #[test]
    fn summary_json_applies_custom_window_fractions() {
        let cfg = ValidatedConfig::try_from(
            parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset"),
        )
        .expect("valid preset");
        let sim = CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();

        let mut history = ThermoHistory::new(64);
        for i in 0..20 {
            history.push(ThermoPoint {
                step: i as u64,
                time: i as f64,
                kinetic_energy: 10.0,
                potential_energy: -5.0,
                total_energy: 5.0,
                temperature: if i < 10 { 100.0 } else { 1.0 },
                msqv: 1.0,
                pressure: 0.5,
                per_species_msqv: vec![],
                per_species_counts: vec![],
            });
        }

        // First half has slope 1.0, second half has slope 4.0 so changing skip alters the fit.
        let msd: Vec<MsdPoint> = (0..21)
            .map(|i| {
                let t = i as f64;
                let m = if i <= 10 { t } else { 10.0 + 4.0 * (t - 10.0) };
                MsdPoint {
                    time: t,
                    msd: m as f32,
                    diffusion_coeff: 0.0,
                    per_species_msd: vec![],
                    per_species_diffusion: vec![],
                }
            })
            .collect();

        let bundle =
            build_test_pipeline_bundle(&cfg, &snap, &history, Some(&msd), 0.5, 0.5, Some(0.1));
        let val = &bundle.summary_json;

        assert_eq!(val["statistics"]["equilibration_discard"], 0.5);
        assert_eq!(val["statistics"]["msd_fit_skip"], 0.5);
        assert_eq!(val["statistics"]["thermo"]["temperature"]["n"], 10);
        let mean_t = val["statistics"]["thermo"]["temperature"]["mean"]
            .as_f64()
            .expect("mean temperature");
        assert!((mean_t - 1.0).abs() < 1e-9);

        let diff = &val["statistics"]["diffusion"];
        assert!(diff.is_object(), "diffusion should be populated");
        let slope = diff["slope"].as_f64().expect("diffusion slope");
        assert!((slope - 4.0).abs() < 1e-6);
        assert_eq!(diff["n"], 11);
    }

    #[test]
    fn summary_json_sanitizes_non_finite_and_out_of_range_window_fractions() {
        let cfg = ValidatedConfig::try_from(
            parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset"),
        )
        .expect("valid preset");
        let sim = CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();
        let history = ThermoHistory::new(64);

        let non_finite =
            build_test_pipeline_bundle(&cfg, &snap, &history, None, f64::NAN, f64::INFINITY, None);
        assert_eq!(
            non_finite.summary_json["statistics"]["equilibration_discard"],
            EXPORT_DISCARD
        );
        assert_eq!(
            non_finite.summary_json["statistics"]["msd_fit_skip"],
            EXPORT_MSD_FIT_SKIP
        );

        let clamped = build_test_pipeline_bundle(&cfg, &snap, &history, None, -0.25, 1.5, None);
        assert_eq!(
            clamped.summary_json["statistics"]["equilibration_discard"],
            0.0
        );
        assert_eq!(clamped.summary_json["statistics"]["msd_fit_skip"], 0.9);
    }

    #[test]
    fn summary_json_rejects_non_finite_inputs() {
        let cfg = parse_yaml_config(builtin_presets()[0].yaml).expect("parse preset");
        let sim = CpuSimulation::new(&cfg, 42);
        let mut snap = sim.snapshot();
        snap.sim_time = f64::NAN;
        let history = ThermoHistory::new(64);
        let out_path = std::env::temp_dir().join(format!(
            "hive_app_non_finite_summary_{}.json",
            std::process::id()
        ));

        let bundle = build_test_pipeline_bundle(
            &cfg,
            &snap,
            &history,
            None,
            EXPORT_DISCARD,
            EXPORT_MSD_FIT_SKIP,
            Some(0.12),
        );
        assert!(bundle.write_summary_json(&out_path).is_err());

        let mut snap_box = sim.snapshot();
        snap_box.box_size[0] = f32::INFINITY;
        let bundle_box = build_test_pipeline_bundle(
            &cfg,
            &snap_box,
            &history,
            None,
            EXPORT_DISCARD,
            EXPORT_MSD_FIT_SKIP,
            Some(0.12),
        );
        assert!(bundle_box.write_summary_json(&out_path).is_err());
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn studio_export_bundle_includes_materials_csv_and_summary() {
        let preset = hive_core::find_preset("18_oled_host_guest").expect("oled preset");
        let state = StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.to_string()),
            None,
            42,
            crate::ui::i18n::UiLang::En,
        )
        .expect("studio state");
        let mut cfg = state.sim.effective_config.clone();
        cfg.simulation.count = 48;
        let sim = hive_core::CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();
        let cache = AnalyticsCache::new();

        let bundle = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
        assert!(bundle.materials.is_some());
        assert!(bundle.summary_json["materials"].is_object());

        let dir = std::env::temp_dir().join(format!(
            "hive_studio_bundle_materials_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let manifest = bundle.write_bundle_dir(&dir).expect("write bundle dir");
        assert!(dir.join("materials.csv").is_file());
        assert!(manifest
            .files
            .iter()
            .any(|f| f.dataset == "materials" && f.path == "materials.csv"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_and_save_materials_csv_handles_precomputed_fallback_and_missing_options() {
        let preset = hive_core::find_preset("18_oled_host_guest").expect("oled preset");
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        cfg.simulation.count = 48;
        let sim = CpuSimulation::new(&cfg, 42);
        let snap = sim.snapshot();
        let opts = AnalyticsParams::for_config(&cfg)
            .materials
            .expect("materials opts");

        let dir = std::env::temp_dir().join(format!(
            "hive_resolve_save_materials_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let precomputed_path = dir.join("precomputed.csv");
        let fallback_path = dir.join("fallback.csv");
        let missing_opts_path = dir.join("missing_opts.csv");

        let precomputed = materials_morphology(&snap, opts).expect("compute morphology");
        resolve_and_save_materials_csv(&precomputed_path, Some(&precomputed), &snap, None)
            .expect("save precomputed morphology");
        resolve_and_save_materials_csv(&fallback_path, None, &snap, Some(opts))
            .expect("compute and save fallback morphology");

        assert_eq!(
            std::fs::read_to_string(&precomputed_path).expect("read precomputed"),
            std::fs::read_to_string(&fallback_path).expect("read fallback"),
        );

        let err = resolve_and_save_materials_csv(&missing_opts_path, None, &snap, None)
            .expect_err("missing options should error");
        assert!(err.to_string().contains("No particle species available"));
        assert!(!missing_opts_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_analytics_params_validates_and_applies_overrides() {
        use crate::cli::{AnalysisWindowArgs, AnalyticsCliArgs};

        let nacl_preset = hive_core::find_preset("07_ionic_nacl_crystal").expect("nacl preset");
        let nacl_cfg = parse_yaml_config(nacl_preset.yaml).expect("parse nacl");
        let analysis = AnalysisWindowArgs {
            order_every: Default::default(),
            thermo_every: None,
            equilibration_discard: 0.25,
            msd_fit_skip: 0.35,
        };

        let defaults = resolve_analytics_params(
            &nacl_cfg,
            &analysis,
            &AnalyticsCliArgs::default(),
            AnalyticsParams::for_config(&nacl_cfg).materials,
        )
        .expect("default analytics params");
        assert!((defaults.dbscan_radius - 3.25).abs() < 1e-6);
        assert_eq!(defaults.stats_discard, 0.25);
        assert_eq!(defaults.msd_fit_skip, 0.35);

        let custom = AnalyticsCliArgs {
            rdf_r_max: Some(11.5),
            rdf_bins: Some(48),
            sq_q_points: Some(64),
            density_axis: Some("z".to_string()),
            density_bins: Some(20),
            velocity_bins: Some(16),
            dbscan_radius: Some(4.2),
            dbscan_min_points: Some(5),
            dbscan_species: Some(vec![
                nacl_cfg.particles[0].name.to_ascii_lowercase(),
                "1".to_string(),
                "0".to_string(),
            ]),
            max_heavy_particles: Some(1234),
        };
        let resolved =
            resolve_analytics_params(&nacl_cfg, &analysis, &custom, None).expect("custom params");
        assert_eq!(resolved.rdf_r_max, 11.5);
        assert_eq!(resolved.rdf_bins, 48);
        assert_eq!(resolved.sq_q_points, 64);
        assert_eq!(resolved.density_axis, 2);
        assert_eq!(resolved.density_bins, 20);
        assert_eq!(resolved.velocity_bins, 16);
        assert_eq!(resolved.dbscan_radius, 4.2);
        assert_eq!(resolved.dbscan_min_points, 5);
        assert_eq!(resolved.dbscan_species_filter, Some(vec![0, 1]));
        assert_eq!(resolved.max_heavy_particles, 1234);

        // 2D simulation rejects z / 2 axis.
        let cfg_2d = parse_yaml_config(builtin_presets()[0].yaml).expect("parse 2d preset");
        assert!(!cfg_2d.simulation.three_dimensions);
        for bad_axis in ["z", "2", "w"] {
            let cli = AnalyticsCliArgs {
                density_axis: Some(bad_axis.to_string()),
                ..Default::default()
            };
            assert!(
                resolve_analytics_params(&cfg_2d, &analysis, &cli, None).is_err(),
                "expected --density-axis {bad_axis} to fail on 2D config"
            );
        }

        // Invalid numeric ranges and unknown species.
        let bad_cases = [
            AnalyticsCliArgs {
                rdf_r_max: Some(0.0),
                ..Default::default()
            },
            AnalyticsCliArgs {
                rdf_r_max: Some(-2.0),
                ..Default::default()
            },
            AnalyticsCliArgs {
                rdf_r_max: Some(f32::NAN),
                ..Default::default()
            },
            AnalyticsCliArgs {
                rdf_r_max: Some(f32::INFINITY),
                ..Default::default()
            },
            AnalyticsCliArgs {
                rdf_bins: Some(4),
                ..Default::default()
            },
            AnalyticsCliArgs {
                sq_q_points: Some(8),
                ..Default::default()
            },
            AnalyticsCliArgs {
                density_bins: Some(2),
                ..Default::default()
            },
            AnalyticsCliArgs {
                velocity_bins: Some(4),
                ..Default::default()
            },
            AnalyticsCliArgs {
                dbscan_radius: Some(0.0),
                ..Default::default()
            },
            AnalyticsCliArgs {
                dbscan_radius: Some(f32::NEG_INFINITY),
                ..Default::default()
            },
            AnalyticsCliArgs {
                dbscan_min_points: Some(0),
                ..Default::default()
            },
            AnalyticsCliArgs {
                dbscan_species: Some(vec!["NoSuchSpecies".to_string()]),
                ..Default::default()
            },
            AnalyticsCliArgs {
                dbscan_species: Some(vec!["99".to_string()]),
                ..Default::default()
            },
        ];
        for (i, bad) in bad_cases.iter().enumerate() {
            assert!(
                resolve_analytics_params(&nacl_cfg, &analysis, bad, None).is_err(),
                "expected invalid case {i} ({bad:?}) to be rejected"
            );
        }
    }

    #[test]
    fn resolve_structural_options_validates_and_resolves_overrides() {
        use crate::cli::AnalyticsCliArgs;
        let resolve_structural_options =
            |cfg: &hive_core::SimulationConfig, cli: &AnalyticsCliArgs| {
                resolve_analytics_params(cfg, &Default::default(), cli, None)
            };

        let cfg_2d = parse_yaml_config(builtin_presets()[0].yaml).expect("parse 2d preset");
        assert!(!cfg_2d.simulation.three_dimensions);
        let cfg_3d = parse_yaml_config(
            hive_core::find_preset("19_oled_bilayer_interface")
                .expect("oled bilayer preset")
                .yaml,
        )
        .expect("parse 3d preset");
        assert!(cfg_3d.simulation.three_dimensions);

        // Valid 3D overrides with case-insensitive species name + numeric index deduplication
        let resolved = resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                density_axis: Some("Z".to_string()),
                density_bins: Some(64),
                dbscan_radius: Some(2.75),
                dbscan_min_points: Some(5),
                dbscan_species: Some(vec!["htl".to_string(), "0".to_string(), "ETL".to_string()]),
                ..Default::default()
            },
        )
        .expect("valid structural overrides");
        assert_eq!(resolved.density_axis, 2);
        assert_eq!(resolved.density_bins, 64);
        assert_eq!(resolved.dbscan_radius, 2.75);
        assert_eq!(resolved.dbscan_min_points, 5);
        assert_eq!(resolved.dbscan_species_filter, Some(vec![0, 1]));

        // Reject z / 2 axis on 2D config
        for bad_axis in ["z", "2", "w"] {
            let err = resolve_structural_options(
                &cfg_2d,
                &AnalyticsCliArgs {
                    density_axis: Some(bad_axis.to_string()),
                    ..Default::default()
                },
            );
            assert!(err.is_err(), "expected error for --density-axis {bad_axis}");
        }

        // Reject out-of-range density_bins
        for bad_bins in [0, 3, 401] {
            let err = resolve_structural_options(
                &cfg_3d,
                &AnalyticsCliArgs {
                    density_bins: Some(bad_bins),
                    ..Default::default()
                },
            );
            assert!(err.is_err(), "expected error for --density-bins {bad_bins}");
        }

        // Reject non-positive or non-finite dbscan_radius
        for bad_r in [0.0, -1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let err = resolve_structural_options(
                &cfg_3d,
                &AnalyticsCliArgs {
                    dbscan_radius: Some(bad_r),
                    ..Default::default()
                },
            );
            assert!(err.is_err(), "expected error for --dbscan-radius {bad_r}");
        }

        // Reject dbscan_min_points < 1
        assert!(resolve_structural_options(
            &cfg_3d,
            &AnalyticsCliArgs {
                dbscan_min_points: Some(0),
                ..Default::default()
            },
        )
        .is_err());

        // Reject unknown species name, out-of-range index, empty entry
        for bad_species in [vec!["NoSuch"], vec!["99"], vec![""]] {
            let err = resolve_structural_options(
                &cfg_3d,
                &AnalyticsCliArgs {
                    dbscan_species: Some(bad_species.into_iter().map(str::to_string).collect()),
                    ..Default::default()
                },
            );
            assert!(err.is_err());
        }
    }

    #[test]
    fn export_targets_writes_all_outputs_and_respects_heavy_particle_guard() {
        let preset = &builtin_presets()[0];
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        cfg.simulation.count = 32;
        let mut sim = CpuSimulation::new(&cfg, 11);
        let mut history = ThermoHistory::new(16);
        let mut msd = MsdTracker::new();
        for i in 0..4 {
            if i > 0 {
                sim.step(3);
            }
            let snap = sim.snapshot();
            history.push(compute_thermo(&snap, &cfg, sim.stats().sum_virial));
            msd.sample(&snap);
        }
        let final_snap = sim.snapshot();
        let dir = tempfile::tempdir().expect("tempdir");

        // Enforce heavy-particle guard below snapshot particle count (32)
        let mut export_cfg = build_window_export_config(
            &cfg,
            &WindowFractionArgs::default(),
            AnalyticsParams::for_config(&cfg).materials,
            false,
        );
        export_cfg.params.max_heavy_particles = 8;
        export_cfg.params = export_cfg.params.sanitized();

        let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
            app_version: APP_VERSION.to_string(),
            seed: 11,
            preset_id: Some(preset.id.to_string()),
            config_path: None,
            dt: cfg.simulation.dt,
            backend: "cpu".to_string(),
            annealing: false,
            overrides: RuntimeOverrides::default(),
            analytics_params: export_cfg.params.clone(),
        });

        let out_csv = dir.path().join("thermo.csv");
        let out_speeds = dir.path().join("speeds.csv");
        let out_rdf = dir.path().join("rdf.csv");
        let out_msd = dir.path().join("msd.csv");
        let out_clusters = dir.path().join("clusters.csv");
        let out_sq = dir.path().join("sq.csv");
        let out_density = dir.path().join("density.csv");
        let out_materials = dir.path().join("materials.csv");
        let out_json = dir.path().join("summary.json");
        let out_dir = dir.path().join("bundle");

        let targets = ExportTargets {
            out_csv: Some(&out_csv),
            out_speeds: Some(&out_speeds),
            out_rdf: Some(&out_rdf),
            out_msd: Some(&out_msd),
            out_clusters: Some(&out_clusters),
            out_sq: Some(&out_sq),
            out_density: Some(&out_density),
            out_materials: Some(&out_materials),
            out_json: Some(&out_json),
            out_dir: Some(&out_dir),
        };

        targets
            .write_all(ExportFanoutInput {
                config: &cfg,
                snapshot: &final_snap,
                thermo_history: &history,
                virial: sim.stats().sum_virial,
                msd_history: msd.history(),
                msd_origin_time: Some(msd.origin_time()),
                order_history: &[],
                wall_secs: Some(0.05),
                export_config: &export_cfg,
                provenance,
                precomputed: PrecomputedExportObservables::default(),
            })
            .expect("write_all");

        for p in [
            &out_csv,
            &out_speeds,
            &out_rdf,
            &out_msd,
            &out_clusters,
            &out_sq,
            &out_density,
            &out_materials,
            &out_json,
        ] {
            assert!(p.is_file(), "expected output {}", p.display());
        }
        assert!(out_dir.join("manifest.json").is_file());
        assert!(out_dir.join("summary.json").is_file());

        // Heavy observables were guarded out of summary.json / bundle even though standalone RDF/clusters were written
        let summary: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out_json).expect("read summary"))
                .expect("parse summary");
        assert!(summary["rdf"].is_null());
        assert!(summary["clusters"].is_null());
        assert!(summary["order_parameters"].is_null());
    }
}
