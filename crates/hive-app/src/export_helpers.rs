use std::path::Path;

use anyhow::{bail, Result};
use hive_analytics::{
    materials_morphology, write_clusters_csv, write_density_profile_csv, write_extended_xyz,
    write_extended_xyz_trajectory, write_materials_csv, write_msd_csv, write_order_history_csv,
    write_rdf_csv, write_structure_factor_csv, write_thermo_csv, write_velocity_csv,
    AnalyticsExportBundle, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    AnalyticsParams, CachedObservables, ClusterResult, DensityProfile, MaterialMorphology,
    MaterialsOptions, MsdPoint, OrderMetrics, RdfResult, RunProvenance, StructureFactor,
    ThermoHistory, VelocityHistogram, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::app_state::StudioState;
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
    analysis: impl Into<crate::cli::WindowFractionArgs>,
    cli: &crate::cli::AnalyticsCliArgs,
    materials: Option<MaterialsOptions>,
) -> Result<AnalyticsParams> {
    let analysis = analysis.into();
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
mod tests;
