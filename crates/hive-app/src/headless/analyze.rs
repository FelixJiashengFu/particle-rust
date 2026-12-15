use super::driver::OrderCutoffCache;
use crate::cli::AnalyzeArgs;
use crate::config_io::load_config_source;
use crate::export_helpers::{
    resolve_and_save_materials_csv, resolve_materials_options, save_clusters_csv,
    save_density_profile_csv, save_msd_csv, save_rdf_csv, save_structure_factor_csv,
    save_thermo_csv, save_velocity_csv, APP_VERSION,
};
use crate::orchestration::default_cluster_options;
use anyhow::Result;
use hive_analytics::{
    compute_rdf, compute_thermo, compute_velocity_histogram, config_from_trajectory_frame,
    dbscan_clusters, density_profile, number_density, read_extended_xyz_frames, structure_factor,
    AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
    ClusterResult, DensityProfile, ExtendedXyzFrame, MsdTracker, RdfResult, RunProvenance,
    StructureFactor, ThermoHistory,
};
use hive_core::{ensure_valid_config, ParticleSnapshot, RuntimeOverrides, SimulationConfig};
use std::path::Path;

pub(super) struct ResolvedTrajectoryConfig {
    pub(super) config: SimulationConfig,
    preset_id: Option<String>,
    config_path: Option<String>,
}

pub(super) fn resolve_trajectory_config(
    config: Option<&Path>,
    preset: Option<&str>,
    trajectory_path: &Path,
    snapshot: &ParticleSnapshot,
) -> Result<ResolvedTrajectoryConfig> {
    if config.is_some() || preset.is_some() {
        let loaded = load_config_source(config, preset, "01_morse_liquids")?;
        let mut cfg = loaded.config;
        let is_3d = snapshot.is_3d;
        let width = snapshot.box_size[0].max(1.0);
        let height = snapshot.box_size[1].max(1.0);
        let depth = if is_3d {
            snapshot.box_size[2].max(1.0)
        } else {
            1.0
        };
        cfg.simulation.count = snapshot.len() as u32;
        cfg.simulation.initial_cell = None;
        cfg.simulation.initial_lattice = false;
        cfg.simulation.three_dimensions = is_3d;
        cfg.simulation.boundary = snapshot.boundary;
        cfg.simulation.size.width = width;
        cfg.simulation.size.height = height;
        cfg.simulation.size.depth = depth;
        let max_dim = if is_3d {
            width.max(height).max(depth)
        } else {
            width.max(height)
        };
        if ensure_valid_config(&cfg).is_err() {
            cfg.simulation.min_grid_size =
                cfg.simulation.min_grid_size.max((max_dim / 32.0).max(2.0));
        }
        ensure_valid_config(&cfg)?;
        return Ok(ResolvedTrajectoryConfig {
            config: cfg,
            preset_id: loaded.preset_id,
            config_path: loaded.file_path.map(|p| p.display().to_string()),
        });
    }

    let name = trajectory_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz")
        .to_string();
    let cfg = config_from_trajectory_frame(snapshot, name);
    ensure_valid_config(&cfg)?;
    Ok(ResolvedTrajectoryConfig {
        config: cfg,
        preset_id: None,
        config_path: Some(trajectory_path.display().to_string()),
    })
}

struct Series {
    history: ThermoHistory,
    msd: MsdTracker,
    order_history: Vec<[f64; 2]>,
}

fn collect_series(
    parsed_frames: &[ExtendedXyzFrame],
    cfg: &SimulationConfig,
    max_heavy_particles: usize,
) -> Series {
    // Hydrate thermodynamic time series with zero virial across all loaded frames.
    let mut history = ThermoHistory::new(parsed_frames.len().max(1));
    for frame in parsed_frames {
        history.push(compute_thermo(&frame.snapshot, cfg, 0.0));
    }

    // Hydrate MSD time series from frame 0 as the reference origin across all loaded frames.
    let mut msd = MsdTracker::with_capacity(parsed_frames.len().max(1));
    for frame in parsed_frames {
        msd.sample(&frame.snapshot);
    }

    // Build order_history from embedded per-frame order metrics or recompute when absent.
    let mut order_history: Vec<[f64; 2]> = Vec::with_capacity(parsed_frames.len());
    let mut order_cache = OrderCutoffCache::new();
    for frame in parsed_frames {
        if let Some(ref ord) = frame.order {
            let value = if frame.snapshot.is_3d {
                ord.q6_global
            } else {
                ord.psi6_global
            } as f64;
            if value.is_finite()
                && order_history
                    .last()
                    .is_none_or(|p| frame.snapshot.sim_time > p[0] + 1e-12)
            {
                order_history.push([frame.snapshot.sim_time, value]);
            }
        } else {
            order_cache.record_sample(&mut order_history, &frame.snapshot, max_heavy_particles);
        }
    }

    Series {
        history,
        msd,
        order_history,
    }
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
    series: &Series,
) -> Result<SnapshotExports> {
    let Series { history, msd, .. } = series;
    let need_rdf = args.out_rdf.is_some() || args.out_sq.is_some();
    let computed_rdf = need_rdf.then(|| {
        compute_rdf(
            target_snap,
            cfg,
            export_cfg.params.rdf_r_max,
            export_cfg.params.rdf_bins,
        )
    });
    let computed_clusters = args
        .out_clusters
        .is_some()
        .then(|| dbscan_clusters(target_snap, &default_cluster_options(cfg)));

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

fn load_analysis_frames(
    args: &AnalyzeArgs,
) -> Result<(Vec<ExtendedXyzFrame>, usize, ResolvedTrajectoryConfig)> {
    let mut parsed_frames = read_extended_xyz_frames(&args.trajectory)?;
    let frame_idx = args.frame.resolve(parsed_frames.len())?;
    let resolved = resolve_trajectory_config(
        args.config.as_deref(),
        args.preset.as_deref(),
        &args.trajectory,
        &parsed_frames[frame_idx].snapshot,
    )?;
    if args.config.is_some() || args.preset.is_some() {
        hive_analytics::hydrate::align_frames_to_config(&mut parsed_frames, &resolved.config)?;
    }
    Ok((parsed_frames, frame_idx, resolved))
}

fn build_analyze_export_config(
    cfg: &SimulationConfig,
    args: &AnalyzeArgs,
    materials_opts: Option<hive_analytics::MaterialsOptions>,
) -> AnalyticsExportConfig {
    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params.stats_discard = args.analysis.equilibration_discard;
    export_cfg.params.msd_fit_skip = args.analysis.msd_fit_skip;
    export_cfg.params.materials = materials_opts;
    export_cfg.params.materials_pairs = materials_opts
        .map(|opts| hive_analytics::AnalyticsParams::default_materials_pairs(cfg, opts))
        .unwrap_or_default();
    export_cfg.params = export_cfg.params.sanitized();
    export_cfg.include_curves = args.include_curves;
    export_cfg
}

/// Executes the `analyze` subcommand over a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`).
pub fn cmd_analyze(args: AnalyzeArgs) -> Result<()> {
    let (parsed_frames, frame_idx, resolved) = load_analysis_frames(&args)?;
    let cfg = resolved.config;
    let target_frame = &parsed_frames[frame_idx];
    let target_snap = &target_frame.snapshot;
    let materials_opts = resolve_materials_options(&cfg, &args.materials)?;
    let export_cfg = build_analyze_export_config(&cfg, &args, materials_opts);

    let series = collect_series(&parsed_frames, &cfg, export_cfg.params.max_heavy_particles);
    let SnapshotExports {
        computed_rdf,
        computed_clusters,
    } = write_series(&args, &cfg, &export_cfg, target_snap, &series)?;
    let Series {
        history,
        msd,
        order_history,
    } = series;
    let kinetic_only_pressure_through_step = history.latest().map(|p| p.step);

    let need_bundle = args.out_json.is_some() || args.out_dir.is_some();
    let mut bundle_materials = None;
    if need_bundle {
        let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
            app_version: APP_VERSION.to_string(),
            seed: 0,
            preset_id: resolved.preset_id,
            config_path: resolved.config_path,
            dt: cfg.simulation.dt,
            backend: "trajectory".to_string(),
            annealing: !cfg.annealing.is_empty(),
            overrides: RuntimeOverrides::default(),
            analytics_params: export_cfg.params.clone(),
        });
        provenance.kinetic_only_pressure_through_step = kinetic_only_pressure_through_step;

        let heavy_allowed = target_snap.len() <= export_cfg.params.max_heavy_particles;
        let cached = CachedObservables {
            step: Some(target_snap.step),
            rdf: heavy_allowed.then_some(computed_rdf.as_ref()).flatten(),
            order: heavy_allowed
                .then(|| {
                    target_frame
                        .order_complete
                        .then_some(target_frame.order.as_ref())
                        .flatten()
                })
                .flatten(),
            clusters: heavy_allowed
                .then_some(computed_clusters.as_ref())
                .flatten(),
            ..Default::default()
        };

        let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
            config: &cfg,
            snapshot: target_snap,
            thermo_history: &history,
            virial: 0.0,
            msd_history: Some(msd.history()),
            msd_origin_time: Some(msd.origin_time()),
            order_history: Some(&order_history),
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
        bundle_materials = bundle.materials;
    }

    if let Some(materials_path) = &args.out_materials {
        resolve_and_save_materials_csv(
            materials_path,
            bundle_materials.as_ref(),
            target_snap,
            materials_opts,
        )?;
        println!("Wrote Materials CSV: {}", materials_path.display());
    }

    let target_thermo = compute_thermo(target_snap, &cfg, 0.0);
    println!(
        "Analyzed `{}` ({} frames, target frame {} at step {}, N={}) | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
        cfg.name,
        parsed_frames.len(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::BoundaryMode;

    fn make_snapshot(count: usize, is_3d: bool, box_size: [f32; 3]) -> ParticleSnapshot {
        ParticleSnapshot {
            positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
            velocities: vec![[0.0; 3]; count],
            forces: vec![[0.0; 3]; count],
            potential_energies: vec![0.0; count],
            unwrapped_positions: vec![[1.0, 1.0, if is_3d { 1.0 } else { 0.0 }]; count],
            types: vec![0; count],
            orig_ids: (0..count as u32).collect(),
            local_counts: vec![0.0; count],
            cluster_ids: None,
            step: 0,
            sim_time: 0.0,
            box_size,
            is_3d,
            boundary: BoundaryMode::Periodic,
            species_names: vec!["C".into()].into(),
            species_masses: vec![1.0].into(),
            species_radii: vec![0.5].into(),
        }
    }

    #[test]
    fn resolve_trajectory_config_clears_initial_cell_for_cropped_crystal_snapshots() {
        let traj_path = Path::new("cropped_graphene.xyz");
        let snap = make_snapshot(100, false, [20.0, 20.0, 1.0]);
        let resolved = resolve_trajectory_config(None, Some("21_graphene"), traj_path, &snap)
            .expect("cropped graphene snapshot should resolve cleanly");

        assert_eq!(resolved.config.simulation.count, 100);
        assert!(resolved.config.simulation.initial_cell.is_none());
        assert!(!resolved.config.simulation.initial_lattice);
        ensure_valid_config(&resolved.config).expect("resolved graphene config should be valid");

        // Also verify a 3D multi-species crystal preset with mismatched count.
        let snap_3d = make_snapshot(100, true, [12.0, 12.0, 12.0]);
        let resolved_nial = resolve_trajectory_config(
            None,
            Some("30_nial_b2"),
            Path::new("cropped_nial.xyz"),
            &snap_3d,
        )
        .expect("cropped NiAl snapshot should resolve cleanly");
        assert_eq!(resolved_nial.config.simulation.count, 100);
        assert!(resolved_nial.config.simulation.initial_cell.is_none());
        assert!(!resolved_nial.config.simulation.initial_lattice);
        ensure_valid_config(&resolved_nial.config).expect("resolved NiAl config should be valid");
    }

    #[test]
    fn resolve_trajectory_config_clears_initial_lattice_for_non_square_and_non_cube_snapshots() {
        let dir = std::env::temp_dir().join(format!(
            "hive_app_analyze_lattice_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let cfg_2d_path = dir.join("lattice_2d.yml");
        std::fs::write(
            &cfg_2d_path,
            r#"
name: "2D Lattice Config"
simulation:
  count: 64
  threeDimensions: false
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#,
        )
        .expect("write 2D lattice yaml");

        let snap_2d = make_snapshot(99, false, [40.0, 40.0, 1.0]);
        let resolved_2d = resolve_trajectory_config(
            Some(&cfg_2d_path),
            None,
            Path::new("non_square_2d.xyz"),
            &snap_2d,
        )
        .expect("non-square 2D lattice snapshot should resolve cleanly");
        assert_eq!(resolved_2d.config.simulation.count, 99);
        assert!(resolved_2d.config.simulation.initial_cell.is_none());
        assert!(!resolved_2d.config.simulation.initial_lattice);
        ensure_valid_config(&resolved_2d.config).expect("resolved 2D config should be valid");

        let cfg_3d_path = dir.join("lattice_3d.yml");
        std::fs::write(
            &cfg_3d_path,
            r#"
name: "3D Lattice Config"
simulation:
  count: 64
  threeDimensions: true
  initialLattice: true
  minGridSize: 5.0
  size: { width: 40.0, height: 40.0, depth: 40.0 }
particles:
  A: { mass: 1.0, radius: 0.5 }
"#,
        )
        .expect("write 3D lattice yaml");

        let snap_3d = make_snapshot(100, true, [40.0, 40.0, 40.0]);
        let resolved_3d = resolve_trajectory_config(
            Some(&cfg_3d_path),
            None,
            Path::new("non_cube_3d.xyz"),
            &snap_3d,
        )
        .expect("non-cube 3D lattice snapshot should resolve cleanly");
        assert_eq!(resolved_3d.config.simulation.count, 100);
        assert!(resolved_3d.config.simulation.initial_cell.is_none());
        assert!(!resolved_3d.config.simulation.initial_lattice);
        ensure_valid_config(&resolved_3d.config).expect("resolved 3D config should be valid");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
