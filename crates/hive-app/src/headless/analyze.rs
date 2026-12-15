use crate::cli::{AnalyzeArgs, FrameSelector, OfflineTrajectoryArgs};
use crate::config_io::{load_config_source, LoadedConfig};
use crate::export_helpers::{
    resolve_analytics_params, resolve_and_save_materials_csv, resolve_materials_options,
    save_clusters_csv, save_density_profile_csv, save_msd_csv, save_rdf_csv,
    save_structure_factor_csv, save_thermo_csv, save_velocity_csv, APP_VERSION,
};
use anyhow::{Context, Result};
use hive_analytics::{
    compute_rdf, compute_thermo, compute_velocity_histogram, config_from_trajectory_frame,
    dbscan_clusters, density_profile, hydrate_trajectory, number_density, read_extended_xyz_frames,
    reconcile_config_to_snapshot, structure_factor, AnalyticsExportConfig, AnalyticsExportInput,
    AnalyticsExportPipeline, CachedObservables, ClusterOptions, ClusterResult, DensityProfile,
    HydratedTrajectory, RdfResult, RunProvenance, StructureFactor, TrajectoryHydrationOptions,
    VelocityHistogram, DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::{ensure_valid_config, ParticleSnapshot, RuntimeOverrides, SimulationConfig};
use std::path::Path;

pub(super) struct ResolvedTrajectoryConfig {
    pub(super) config: SimulationConfig,
}

pub(super) fn resolve_trajectory_config(
    config: Option<&Path>,
    preset: Option<&str>,
    trajectory_path: &Path,
    snapshot: &ParticleSnapshot,
) -> Result<ResolvedTrajectoryConfig> {
    if config.is_some() || preset.is_some() {
        let loaded = load_config_source(config, preset, "01_morse_liquids")?;
        let cfg = reconcile_config_to_snapshot(&loaded.config, snapshot)?;
        return Ok(ResolvedTrajectoryConfig { config: cfg });
    }

    let name = trajectory_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz")
        .to_string();
    let cfg = config_from_trajectory_frame(snapshot, name);
    ensure_valid_config(&cfg)?;
    Ok(ResolvedTrajectoryConfig { config: cfg })
}

struct SnapshotExports {
    velocity_hist: Option<VelocityHistogram>,
    rdf: Option<RdfResult>,
    structure_factor: Option<StructureFactor>,
    density_profile: Option<DensityProfile>,
    clusters: Option<ClusterResult>,
}

fn write_standalone_exports(
    args: &OfflineTrajectoryArgs,
    cfg: &SimulationConfig,
    export_cfg: &AnalyticsExportConfig,
    target_snap: &ParticleSnapshot,
    hydrated: &HydratedTrajectory,
) -> Result<SnapshotExports> {
    let params = &export_cfg.params;
    let need_rdf = args.out_rdf.is_some() || args.out_sq.is_some();
    let rdf = need_rdf.then(|| compute_rdf(target_snap, cfg, params.rdf_r_max, params.rdf_bins));

    let clusters = args.out_clusters.is_some().then(|| {
        let cluster_opts = ClusterOptions {
            species_filter: params.dbscan_species_filter.clone(),
            radius: params.dbscan_radius,
            min_points: params.dbscan_min_points,
        };
        dbscan_clusters(target_snap, &cluster_opts)
    });

    let velocity_hist = args
        .out_speeds
        .is_some()
        .then(|| compute_velocity_histogram(target_snap, params.velocity_bins));

    let sq = if args.out_sq.is_some() {
        let rho = number_density(target_snap);
        rdf.as_ref().and_then(|r| {
            structure_factor(
                &r.r_bins,
                &r.total_gr,
                rho,
                target_snap.is_3d,
                params.sq_q_points,
            )
        })
    } else {
        None
    };

    let density = if args.out_density.is_some() {
        density_profile(target_snap, params.density_axis, params.density_bins)
    } else {
        None
    };

    if let Some(csv_path) = &args.out_csv {
        save_thermo_csv(csv_path, &hydrated.thermo_history, &cfg.species_names())?;
        println!("Wrote Thermodynamics CSV: {}", csv_path.display());
    }
    if let Some(speeds_path) = &args.out_speeds {
        if let Some(vh) = &velocity_hist {
            save_velocity_csv(speeds_path, vh)?;
            println!("Wrote Speed Distribution CSV: {}", speeds_path.display());
        }
    }
    if let Some(rdf_path) = &args.out_rdf {
        if let Some(r) = &rdf {
            save_rdf_csv(rdf_path, r)?;
            println!("Wrote RDF CSV: {}", rdf_path.display());
        }
    }
    if let Some(msd_path) = &args.out_msd {
        save_msd_csv(
            msd_path,
            hydrated.msd_tracker.history(),
            &cfg.species_names(),
        )?;
        println!("Wrote MSD CSV: {}", msd_path.display());
    }
    if let Some(clusters_path) = &args.out_clusters {
        if let Some(cl) = &clusters {
            save_clusters_csv(clusters_path, cl)?;
            println!("Wrote Clusters CSV: {}", clusters_path.display());
        }
    }
    if let Some(sq_path) = &args.out_sq {
        let empty = StructureFactor {
            q: Vec::new(),
            s: Vec::new(),
            peak: None,
        };
        save_structure_factor_csv(sq_path, sq.as_ref().unwrap_or(&empty))?;
        println!("Wrote Structure Factor CSV: {}", sq_path.display());
    }
    if let Some(density_path) = &args.out_density {
        let empty = DensityProfile {
            axis: params.density_axis,
            centers: Vec::new(),
            total: Vec::new(),
            per_species: Vec::new(),
            segregation: 0.0,
        };
        save_density_profile_csv(density_path, density.as_ref().unwrap_or(&empty))?;
        println!("Wrote Density Profile CSV: {}", density_path.display());
    }

    Ok(SnapshotExports {
        velocity_hist,
        rdf,
        structure_factor: sq,
        density_profile: density,
        clusters,
    })
}

fn build_offline_provenance(
    args: &OfflineTrajectoryArgs,
    loaded_cfg: Option<&LoadedConfig>,
    cfg: &SimulationConfig,
    export_cfg: &AnalyticsExportConfig,
    kinetic_only_pressure_through_step: Option<u64>,
) -> RunProvenance {
    let (preset_id, config_path) = match loaded_cfg {
        Some(loaded) => (
            loaded.preset_id.clone(),
            loaded.file_path.as_ref().map(|p| p.display().to_string()),
        ),
        None => (None, Some(args.trajectory.display().to_string())),
    };
    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 0,
        preset_id,
        config_path,
        dt: cfg.simulation.dt,
        backend: "trajectory".to_string(),
        annealing: !cfg.annealing.is_empty(),
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    provenance.kinetic_only_pressure_through_step = kinetic_only_pressure_through_step;
    provenance
}

#[allow(clippy::too_many_arguments)]
fn write_offline_bundle(
    args: &OfflineTrajectoryArgs,
    loaded_cfg: Option<&LoadedConfig>,
    cfg: &SimulationConfig,
    export_cfg: &AnalyticsExportConfig,
    target_snap: &ParticleSnapshot,
    hydrated: &HydratedTrajectory,
    standalone: &SnapshotExports,
) -> Result<Option<hive_analytics::MaterialMorphology>> {
    if args.out_json.is_none() && args.out_dir.is_none() {
        return Ok(None);
    }

    let provenance = build_offline_provenance(
        args,
        loaded_cfg,
        cfg,
        export_cfg,
        hydrated.kinetic_only_pressure_through_step,
    );
    let heavy_allowed = target_snap.len() <= export_cfg.params.max_heavy_particles;
    let cached = CachedObservables {
        step: Some(target_snap.step),
        velocity_hist: standalone.velocity_hist.as_ref(),
        density_profile: standalone.density_profile.as_ref(),
        rdf: heavy_allowed.then_some(standalone.rdf.as_ref()).flatten(),
        structure_factor: heavy_allowed
            .then_some(standalone.structure_factor.as_ref())
            .flatten(),
        order: heavy_allowed
            .then(|| {
                hydrated
                    .last_order_complete
                    .then_some(hydrated.last_order.as_ref())
                    .flatten()
            })
            .flatten(),
        clusters: heavy_allowed
            .then_some(standalone.clusters.as_ref())
            .flatten(),
        ..Default::default()
    };

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: cfg,
        snapshot: target_snap,
        thermo_history: &hydrated.thermo_history,
        virial: 0.0,
        msd_history: Some(hydrated.msd_tracker.history()),
        msd_origin_time: Some(hydrated.msd_tracker.origin_time()),
        order_history: Some(&hydrated.order_history),
        wall_secs: None,
        export_config: export_cfg.clone(),
        provenance,
        cached,
        force_recompute: false,
    });
    super::export::write_bundle_outputs(
        &bundle,
        args.out_json.as_deref(),
        args.out_dir.as_deref(),
    )?;
    Ok(bundle.materials)
}

/// Shared offline trajectory analysis pipeline used by both `analyze` and `trajectory bundle`.
pub(crate) fn run_offline_trajectory_analysis(args: &OfflineTrajectoryArgs) -> Result<()> {
    let loaded_cfg = if args.config.is_some() || args.preset.is_some() {
        Some(load_config_source(
            args.config.as_deref(),
            args.preset.as_deref(),
            "01_morse_liquids",
        )?)
    } else {
        None
    };

    let parsed_frames = read_extended_xyz_frames(&args.trajectory)?;
    let fallback_name = args
        .trajectory
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz");
    let max_frame_index = match args.frame {
        FrameSelector::Last => None,
        FrameSelector::Index(idx) => Some(idx),
    };
    let fallback_order_max_particles = Some(
        args.analytics
            .max_heavy_particles
            .unwrap_or(DEFAULT_MAX_HEAVY_PARTICLES),
    );

    let hydrated = hydrate_trajectory(
        parsed_frames,
        &TrajectoryHydrationOptions {
            name: Some(fallback_name),
            config: loaded_cfg.as_ref().map(|c| &c.config),
            start_step: args.start_step,
            stop_step: args.stop_step,
            max_frame_index,
            thermo_capacity: None,
            msd_capacity: None,
            order_history_capacity: None,
            fallback_order_max_particles,
        },
    )?;

    let cfg = &hydrated.config;
    let target_snap = hydrated
        .frames
        .last()
        .context("hydrated trajectory contains no frames")?;
    let target_idx = hydrated.frames.len() - 1;

    let materials_opts = resolve_materials_options(cfg, &args.materials)?;
    let analytics_params =
        resolve_analytics_params(cfg, &args.analysis, &args.analytics, materials_opts)?;
    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params = analytics_params;
    export_cfg.include_curves = args.include_curves;

    let standalone = write_standalone_exports(args, cfg, &export_cfg, target_snap, &hydrated)?;
    let bundle_materials = write_offline_bundle(
        args,
        loaded_cfg.as_ref(),
        cfg,
        &export_cfg,
        target_snap,
        &hydrated,
        &standalone,
    )?;

    if let Some(materials_path) = &args.out_materials {
        resolve_and_save_materials_csv(
            materials_path,
            bundle_materials.as_ref(),
            target_snap,
            materials_opts,
        )?;
        println!("Wrote Materials CSV: {}", materials_path.display());
    }

    let target_thermo = hydrated
        .thermo_history
        .latest()
        .cloned()
        .unwrap_or_else(|| compute_thermo(target_snap, cfg, 0.0));
    println!(
        "Analyzed `{}` ({} frames, target frame {} at step {}, N={}) | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
        cfg.name,
        hydrated.frames.len(),
        target_idx,
        target_snap.step,
        target_snap.len(),
        target_thermo.temperature,
        target_thermo.kinetic_energy,
        target_thermo.potential_energy,
        target_thermo.total_energy
    );
    Ok(())
}

/// Executes the `analyze` subcommand over a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`).
pub fn cmd_analyze(args: AnalyzeArgs) -> Result<()> {
    run_offline_trajectory_analysis(&args.offline)
}
