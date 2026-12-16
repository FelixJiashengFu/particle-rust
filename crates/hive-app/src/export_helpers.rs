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
    MaterialsOptions, MsdPoint, OrderMetrics, PlotBrushProvenance, RdfResult, RunProvenance,
    ScalarFilterProvenance, SelectionProvenance, SlabSliceProvenance, StructureFactor,
    ThermoHistory, VelocityHistogram, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::app_state::{
    ActivePlotBrush, AnalyticsSimState, AnalyticsUiState, SimConfigState, StudioState,
};
use crate::choices::ColorModeChoice;
use crate::cli::{AnalyzeArgs, RunArgs};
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

    pub fn needs_bundle(&self) -> bool {
        self.out_json.is_some() || self.out_dir.is_some()
    }

    /// Writes all requested standalone CSVs, summary JSON, bundle directory, and materials CSV,
    /// computing missing standalone observables on demand and enforcing `max_heavy_particles`
    /// identically for bundle exports.
    #[expect(
        clippy::too_many_lines,
        reason = "legacy function predating workspace too_many_lines gate"
    )]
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
pub fn export_config_from_ui(
    ui: &AnalyticsUiState,
    sim: &AnalyticsSimState,
    include_curves: bool,
) -> AnalyticsExportConfig {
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

/// Builds [`RunProvenance`] from the current interactive [`SimConfigState`].
pub fn provenance_from_studio(
    sim: &SimConfigState,
    export_config: &AnalyticsExportConfig,
    backend: &str,
    kinetic_only_pressure_through_step: Option<u64>,
) -> RunProvenance {
    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: sim.seed,
        preset_id: sim.active_preset_id.clone(),
        config_path: sim
            .active_file_path
            .as_ref()
            .map(|p| p.display().to_string()),
        dt: sim.effective_config().simulation.dt,
        backend: backend.to_string(),
        annealing: sim.annealing_enabled,
        overrides: sim.overrides().clone(),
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
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let species = &state.sim.effective_config().particles;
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
    let mut export_config =
        export_config_from_ui(&state.analytics, &state.analytics_sim, include_curves);
    export_config.params.materials_pairs = AnalyticsParams::default_materials_pairs(
        state.sim.effective_config(),
        state.analytics_sim.materials,
    );
    export_config.params = export_config.params.sanitized();
    let mut provenance = provenance_from_studio(
        &state.sim,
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
            config: state.sim.effective_config(),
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
        config: state.sim.effective_config(),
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
