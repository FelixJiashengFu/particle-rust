use super::driver::OrderCutoffCache;
use crate::cli::{AnalyzeArgs, FrameSelector};
use crate::config_io::load_config_source;
use crate::export_helpers::{
    resolve_analytics_params, resolve_and_save_materials_csv, resolve_materials_options,
    save_clusters_csv, save_density_profile_csv, save_msd_csv, save_rdf_csv,
    save_structure_factor_csv, save_thermo_csv, save_velocity_csv, APP_VERSION,
};
use anyhow::Result;
use hive_analytics::{
    compute_rdf, compute_thermo, compute_velocity_histogram, config_from_trajectory_frame,
    dbscan_clusters, density_profile, hydrate_trajectory, number_density, read_extended_xyz_frames,
    reconcile_config_to_snapshot, structure_factor, AnalyticsExportConfig, AnalyticsExportInput,
    AnalyticsExportPipeline, CachedObservables, ClusterOptions, ClusterResult, DensityProfile,
    HydratedTrajectory, MsdTracker, RdfResult, RunProvenance, StructureFactor, ThermoHistory,
    TrajectoryHydrationOptions,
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
    computed_rdf: Option<RdfResult>,
    computed_clusters: Option<ClusterResult>,
}

fn write_series(
    args: &AnalyzeArgs,
    cfg: &SimulationConfig,
    export_cfg: &AnalyticsExportConfig,
    target_snap: &ParticleSnapshot,
    history: &ThermoHistory,
    msd: &MsdTracker,
) -> Result<SnapshotExports> {
    let need_rdf = args.out_rdf.is_some() || args.out_sq.is_some();
    let computed_rdf = need_rdf.then(|| {
        compute_rdf(
            target_snap,
            cfg,
            export_cfg.params.rdf_r_max,
            export_cfg.params.rdf_bins,
        )
    });
    let cluster_opts = ClusterOptions {
        species_filter: export_cfg.params.dbscan_species_filter.clone(),
        radius: export_cfg.params.dbscan_radius,
        min_points: export_cfg.params.dbscan_min_points,
    };
    let computed_clusters = args
        .out_clusters
        .is_some()
        .then(|| dbscan_clusters(target_snap, &cluster_opts));

    if let Some(csv_path) = &args.out_csv {
        save_thermo_csv(csv_path, history, &cfg.species_names())?;
        println!("Wrote Thermodynamics CSV: {}", csv_path.display());
    }

    if let Some(speeds_path) = &args.out_speeds {
        let vh = compute_velocity_histogram(target_snap, export_cfg.params.velocity_bins);
        save_velocity_csv(speeds_path, &vh)?;
        println!("Wrote Speed Distribution CSV: {}", speeds_path.display());
    }

    if let Some(rdf_path) = &args.out_rdf {
        if let Some(rdf) = &computed_rdf {
            save_rdf_csv(rdf_path, rdf)?;
            println!("Wrote RDF CSV: {}", rdf_path.display());
        }
    }

    if let Some(msd_path) = &args.out_msd {
        save_msd_csv(msd_path, msd.history(), &cfg.species_names())?;
        println!("Wrote MSD CSV: {}", msd_path.display());
    }

    if let Some(clusters_path) = &args.out_clusters {
        if let Some(cl) = &computed_clusters {
            save_clusters_csv(clusters_path, cl)?;
            println!("Wrote Clusters CSV: {}", clusters_path.display());
        }
    }

    if let Some(sq_path) = &args.out_sq {
        let rho = number_density(target_snap);
        let sq = computed_rdf
            .as_ref()
            .and_then(|rdf| {
                structure_factor(
                    &rdf.r_bins,
                    &rdf.total_gr,
                    rho,
                    target_snap.is_3d,
                    export_cfg.params.sq_q_points,
                )
            })
            .unwrap_or(StructureFactor {
                q: Vec::new(),
                s: Vec::new(),
                peak: None,
            });
        save_structure_factor_csv(sq_path, &sq)?;
        println!("Wrote Structure Factor CSV: {}", sq_path.display());
    }

    if let Some(density_path) = &args.out_density {
        let prof = density_profile(
            target_snap,
            export_cfg.params.density_axis,
            export_cfg.params.density_bins,
        )
        .unwrap_or(DensityProfile {
            axis: export_cfg.params.density_axis,
            centers: Vec::new(),
            total: Vec::new(),
            per_species: Vec::new(),
            segregation: 0.0,
        });
        save_density_profile_csv(density_path, &prof)?;
        println!("Wrote Density Profile CSV: {}", density_path.display());
    }

    Ok(SnapshotExports {
        computed_rdf,
        computed_clusters,
    })
}

struct HydratedAnalysis {
    hydrated: HydratedTrajectory,
    preset_id: Option<String>,
    config_path: Option<String>,
}

fn hydrate_analysis(args: &AnalyzeArgs) -> Result<HydratedAnalysis> {
    let loaded = if args.config.is_some() || args.preset.is_some() {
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
        FrameSelector::Index(idx) => Some(idx),
        FrameSelector::Last => None,
    };

    let hydrated = hydrate_trajectory(
        parsed_frames,
        &TrajectoryHydrationOptions {
            name: Some(fallback_name),
            config: loaded.as_ref().map(|c| &c.config),
            start_step: args.start_step,
            stop_step: args.stop_step,
            max_frame_index,
            ..Default::default()
        },
    )?;

    let (preset_id, config_path) = match loaded {
        Some(loaded) => (
            loaded.preset_id,
            loaded.file_path.map(|p| p.display().to_string()),
        ),
        None => (None, Some(args.trajectory.display().to_string())),
    };

    Ok(HydratedAnalysis {
        hydrated,
        preset_id,
        config_path,
    })
}

fn write_analysis_bundle(
    args: &AnalyzeArgs,
    cfg: &SimulationConfig,
    export_cfg: &AnalyticsExportConfig,
    hydrated: &mut HydratedTrajectory,
    preset_id: Option<String>,
    config_path: Option<String>,
    exports: &SnapshotExports,
) -> Result<Option<hive_analytics::MaterialMorphology>> {
    if hydrated.order_history.is_empty() {
        let mut order_cache = OrderCutoffCache::new();
        for frame in &hydrated.frames {
            order_cache.record_sample(
                &mut hydrated.order_history,
                frame,
                export_cfg.params.max_heavy_particles,
            );
        }
    }

    let target_snap = hydrated
        .frames
        .last()
        .expect("hydrated trajectory is non-empty");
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
    provenance.kinetic_only_pressure_through_step = hydrated.kinetic_only_pressure_through_step;

    let heavy_allowed = target_snap.len() <= export_cfg.params.max_heavy_particles;
    let cached = CachedObservables {
        step: Some(target_snap.step),
        rdf: heavy_allowed
            .then_some(exports.computed_rdf.as_ref())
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
            .then_some(exports.computed_clusters.as_ref())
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

/// Executes the `analyze` subcommand over a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`).
pub fn cmd_analyze(args: AnalyzeArgs) -> Result<()> {
    let HydratedAnalysis {
        mut hydrated,
        preset_id,
        config_path,
    } = hydrate_analysis(&args)?;

    let cfg = hydrated.config.clone();
    let frame_idx = hydrated.frames.len() - 1;
    let materials_opts = resolve_materials_options(&cfg, &args.materials)?;
    let analytics_params =
        resolve_analytics_params(&cfg, &args.analysis, &args.analytics, materials_opts)?;
    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = analytics_params;
    export_cfg.include_curves = args.include_curves;

    let exports = write_series(
        &args,
        &cfg,
        &export_cfg,
        &hydrated.frames[frame_idx],
        &hydrated.thermo_history,
        &hydrated.msd_tracker,
    )?;

    let need_bundle = args.out_json.is_some() || args.out_dir.is_some();
    let bundle_materials = if need_bundle {
        write_analysis_bundle(
            &args,
            &cfg,
            &export_cfg,
            &mut hydrated,
            preset_id,
            config_path,
            &exports,
        )?
    } else {
        None
    };

    let target_snap = &hydrated.frames[frame_idx];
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
        .unwrap_or_else(|| compute_thermo(target_snap, &cfg, 0.0));
    println!(
        "Analyzed `{}` ({} frames, target frame {} at step {}, N={}) | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
        cfg.name,
        hydrated.frames.len(),
        frame_idx,
        target_snap.step,
        target_snap.len(),
        target_thermo.temperature,
        target_thermo.kinetic_energy,
        target_thermo.potential_energy,
        target_thermo.total_energy
    );
    Ok(())
}
