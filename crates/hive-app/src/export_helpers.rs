use std::path::Path;

use anyhow::{bail, Result};
use hive_analytics::{
    materials_morphology, write_clusters_csv, write_density_profile_csv, write_extended_xyz,
    write_extended_xyz_trajectory, write_materials_csv, write_msd_csv, write_order_history_csv,
    write_rdf_csv, write_structure_factor_csv, write_thermo_csv, write_velocity_csv,
    AnalyticsExportBundle, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    AnalyticsParams, CachedObservables, ClusterResult, DensityProfile, MaterialMorphology,
    MaterialsOptions, MsdPoint, OrderMetrics, PlotBrushProvenance, RdfResult, RunProvenance,
    ScalarFilterProvenance, SelectionProvenance, SlabSliceProvenance, StructureFactor,
    ThermoHistory, VelocityHistogram, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::app_state::{ActivePlotBrush, StudioState};
use crate::choices::ColorModeChoice;
use crate::studio::viewport_controller::ViewportController;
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

/// Collects snapshot indices matching the active visual filters, slab slices, and plot brush.
pub fn selection_indices_for_snapshot(
    state: &StudioState,
    snapshot: &ParticleSnapshot,
    order: Option<&OrderMetrics>,
    clusters: Option<&ClusterResult>,
) -> Vec<usize> {
    let vis = ViewportController::build_visual_options_for_state(state, 1.0, None, clusters);
    let clusters_by_orig_id = clusters.map(|c| c.assignments_by_orig_id.as_slice());
    let order_slice = order.map(|o| {
        if snapshot.is_3d {
            o.per_particle_q6.as_slice()
        } else {
            o.per_particle_psi6.as_slice()
        }
    });
    (0..snapshot.len())
        .filter(|&idx| {
            let order_val = order_slice.and_then(|s| s.get(idx).copied());
            vis.matches_active_selection(snapshot, idx, order_val, clusters_by_orig_id)
        })
        .collect()
}

/// Filters per-particle order arrays in `order` to stay aligned with a filtered snapshot.
pub fn filter_order_metrics_by_indices(order: &OrderMetrics, indices: &[usize]) -> OrderMetrics {
    let gather = |src: &[f32]| -> Vec<f32> {
        indices
            .iter()
            .filter_map(|&i| src.get(i).copied())
            .collect()
    };
    let mut filtered = order.clone();
    filtered.per_particle_psi4 = gather(&order.per_particle_psi4);
    filtered.per_particle_psi6 = gather(&order.per_particle_psi6);
    filtered.per_particle_q4 = gather(&order.per_particle_q4);
    filtered.per_particle_q6 = gather(&order.per_particle_q6);
    filtered
}

/// Captures active filter, slab slice, and linked plot-brush criteria for subset export provenance.
pub fn selection_provenance_from_studio(
    state: &StudioState,
    matched_particles: usize,
    total_particles: usize,
) -> SelectionProvenance {
    let is_3d = state.sim.effective_config.simulation.three_dimensions;
    let species = &state.sim.effective_config.particles;
    let visible_species = state.filters.any_species_hidden(species.len()).then(|| {
        species
            .iter()
            .enumerate()
            .filter(|&(idx, _)| state.filters.is_species_visible(idx))
            .map(|(_, sp)| sp.name.clone())
            .collect()
    });
    let scalar_filter =
        (state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off).then(|| {
            ScalarFilterProvenance {
                mode: match state.filters.scalar_filter_mode {
                    hive_gpu::ScalarFilterMode::Off => "off",
                    hive_gpu::ScalarFilterMode::Hide => "hide",
                    hive_gpu::ScalarFilterMode::Dim => "dim",
                }
                .to_string(),
                metric: match state.filters.scalar_filter_metric {
                    ColorModeChoice::Type => "species",
                    ColorModeChoice::Speed => "speed",
                    ColorModeChoice::Force => "force",
                    ColorModeChoice::Energy => "potential_energy",
                    ColorModeChoice::Neighbors => "neighbors",
                    ColorModeChoice::Cluster => "cluster",
                    ColorModeChoice::Order => "order_param",
                }
                .to_string(),
                min: state.filters.scalar_filter_min,
                max: state.filters.scalar_filter_max,
            }
        });
    let slab_mask = state.filters.slab_axis_mask(is_3d);
    let slab_slices = (slab_mask != 0).then(|| {
        let axis_names = ["X", "Y", "Z"];
        (0..if is_3d { 3 } else { 2 })
            .filter(|&axis| (slab_mask & (1u32 << axis)) != 0)
            .map(|axis| SlabSliceProvenance {
                axis: axis_names[axis].to_string(),
                min: state.filters.slab_min[axis],
                max: state.filters.slab_max[axis],
            })
            .collect()
    });
    let plot_brush = state.analytics_sim.active_brush.map(|b| match b {
        ActivePlotBrush::Velocity { min, max } => PlotBrushProvenance {
            kind: "velocity".to_string(),
            axis: None,
            min: min.min(max),
            max: min.max(max),
        },
        ActivePlotBrush::ClusterSize { min_size, max_size } => PlotBrushProvenance {
            kind: "cluster_size".to_string(),
            axis: None,
            min: min_size.min(max_size),
            max: min_size.max(max_size),
        },
        ActivePlotBrush::Density { axis, min, max } => PlotBrushProvenance {
            kind: "density".to_string(),
            axis: Some(
                match axis {
                    0 => "X",
                    1 => "Y",
                    _ => "Z",
                }
                .to_string(),
            ),
            min: min.min(max),
            max: min.max(max),
        },
    });
    SelectionProvenance {
        scope: "active_selection".to_string(),
        matched_particles,
        total_particles,
        visible_species,
        scalar_filter,
        hide_cluster_noise: state.filters.hide_cluster_noise.then_some(true),
        isolate_cluster_id: state.filters.isolate_cluster_id,
        slab_slices,
        plot_brush,
    }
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
    let mut provenance = provenance_from_studio(
        state,
        &export_config,
        backend,
        cache.kinetic_only_pressure_through_step,
    );
    if state.export_uses_active_selection() {
        let within_guard = snapshot.len() <= DEFAULT_MAX_HEAVY_PARTICLES;
        let need_order = state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            && state.filters.scalar_filter_metric == ColorModeChoice::Order;
        let fresh_order = (need_order && within_guard)
            .then(|| hive_analytics::compute_order_metrics(snapshot, None));
        let order_ref = fresh_order.as_ref().or(cache.order.as_ref());
        let need_clusters = state.filters.hide_cluster_noise
            || state.filters.isolate_cluster_id.is_some()
            || matches!(
                state.analytics_sim.active_brush,
                Some(ActivePlotBrush::ClusterSize { .. })
            );
        let fresh_clusters =
            (need_clusters && cache.clusters.is_none() && within_guard).then(|| {
                hive_analytics::dbscan_clusters(
                    snapshot,
                    &hive_analytics::ClusterOptions {
                        species_filter: state.analytics_sim.dbscan_species.map(|s| vec![s as u32]),
                        radius: state.analytics_sim.dbscan_radius,
                        min_points: state.analytics_sim.dbscan_min_points,
                    },
                )
            });
        let clusters_ref = fresh_clusters.as_ref().or(cache.clusters.as_ref());
        let indices = selection_indices_for_snapshot(state, snapshot, order_ref, clusters_ref);
        let filtered_snap = snapshot.filter_by_indices(&indices);
        provenance.selection = Some(selection_provenance_from_studio(
            state,
            filtered_snap.len(),
            snapshot.len(),
        ));
        return AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &state.sim.effective_config,
            snapshot: &filtered_snap,
            thermo_history: &cache.thermo_history,
            virial,
            msd_history: Some(cache.msd_tracker.history()),
            msd_origin_time: Some(cache.msd_tracker.origin_time()),
            order_history: Some(&cache.order_history),
            wall_secs: None,
            export_config,
            provenance,
            cached: CachedObservables::default(),
            force_recompute: true,
        });
    }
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
    fn active_selection_export_filters_bundle_records_provenance_and_handles_empty() {
        let yaml = r#"
simulation:
  count: 3
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
        let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).expect("state");
        let cache = AnalyticsCache::new();
        let snap = ParticleSnapshot {
            step: 10,
            sim_time: 1.0,
            box_size: [40.0, 40.0, 40.0],
            is_3d: false,
            boundary: hive_core::BoundaryMode::Periodic,
            positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
            unwrapped_positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
            velocities: vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
            forces: vec![[0.0; 3]; 3],
            types: vec![0, 0, 1],
            cluster_ids: None,
            species_names: vec!["A".into(), "B".into()].into(),
            species_masses: vec![1.0, 1.0].into(),
            species_radii: vec![1.0, 1.0].into(),
            orig_ids: vec![0, 1, 2],
            potential_energies: vec![-1.0, -2.0, -5.0],
            local_counts: vec![1.0, 2.0, 3.0],
        };

        // 1. Default AllParticles scope -> full snapshot, provenance.selection is None.
        let full = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
        assert_eq!(full.summary_json["particle_count"].as_u64(), Some(3));
        assert!(full.provenance.selection.is_none());

        // 2. ActiveSelection scope with ScalarFilterMode::Dim + slab + plot brush ->
        //    excludes dimmed outlier and records full SelectionProvenance.
        state.filters.export_scope = crate::app_state::ExportScope::ActiveSelection;
        state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Dim;
        state.filters.scalar_filter_metric = ColorModeChoice::Speed;
        state.filters.scalar_filter_min = 0.0;
        state.filters.scalar_filter_max = 5.0;
        state.filters.slab_enabled[0] = true;
        state.filters.slab_min[0] = 0.0;
        state.filters.slab_max[0] = 20.0;
        state.analytics_sim.active_brush = Some(ActivePlotBrush::Velocity { min: 0.0, max: 5.0 });

        let subset = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
        assert_eq!(subset.summary_json["particle_count"].as_u64(), Some(2));
        let sel = subset
            .provenance
            .selection
            .as_ref()
            .expect("selection provenance");
        assert_eq!(sel.scope, "active_selection");
        assert_eq!(sel.matched_particles, 2);
        assert_eq!(sel.total_particles, 3);
        assert!(sel.scalar_filter.is_some());
        assert!(sel.slab_slices.is_some());
        assert!(sel.plot_brush.is_some());

        let json = serde_json::to_string(&subset.summary_json).expect("serialize summary");
        assert!(json.contains("\"selection\""));
        assert!(json.contains("\"matched_particles\":2"));

        // 3. Empty selection (0 matching particles) produces valid summary + XYZ without panicking.
        state.filters.species_visibility_mask = 0;
        let empty = build_studio_export_bundle(&state, &cache, &snap, 0.0, "cpu", false);
        assert_eq!(empty.summary_json["particle_count"].as_u64(), Some(0));
        let empty_sel = empty
            .provenance
            .selection
            .as_ref()
            .expect("empty selection provenance");
        assert_eq!(empty_sel.matched_particles, 0);
        assert_eq!(empty_sel.total_particles, 3);

        let dir = tempfile::tempdir().expect("tempdir");
        let xyz_path = dir.path().join("empty_subset.xyz");
        let indices = selection_indices_for_snapshot(&state, &snap, None, None);
        assert!(indices.is_empty());
        let empty_snap = snap.filter_by_indices(&indices);
        save_xyz(
            &xyz_path,
            &empty_snap,
            &state.sim.effective_config,
            None,
            None,
            false,
        )
        .expect("write empty xyz");
        let content = std::fs::read_to_string(&xyz_path).expect("read empty xyz");
        assert!(content.starts_with("0\n"));
    }
}
