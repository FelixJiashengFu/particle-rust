use super::driver::OrderCutoffCache;
use crate::cli::AnalyzeArgs;
use crate::config_io::load_config_source;
use crate::export_helpers::{
    build_window_export_config, resolve_materials_options, ExportFanoutInput, ExportTargets,
    PrecomputedExportObservables, APP_VERSION,
};
use anyhow::Result;
use hive_analytics::{
    compute_thermo, config_from_trajectory_frame, read_extended_xyz_frames, ExtendedXyzFrame,
    MsdTracker, RunProvenance, ThermoHistory,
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

/// Executes the `analyze` subcommand over a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`).
pub fn cmd_analyze(args: AnalyzeArgs) -> Result<()> {
    let (parsed_frames, frame_idx, resolved) = load_analysis_frames(&args)?;
    let cfg = resolved.config;
    let target_frame = &parsed_frames[frame_idx];
    let target_snap = &target_frame.snapshot;
    let materials_opts = resolve_materials_options(&cfg, &args.materials)?;
    let export_cfg =
        build_window_export_config(&cfg, &args.analysis, materials_opts, args.include_curves);

    let series = collect_series(&parsed_frames, &cfg, export_cfg.params.max_heavy_particles);
    let kinetic_only_pressure_through_step = series.history.latest().map(|p| p.step);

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

    let precomputed = PrecomputedExportObservables {
        order: target_frame
            .order_complete
            .then_some(target_frame.order.as_ref())
            .flatten(),
        ..Default::default()
    };

    ExportTargets::from_analyze_args(&args).write_all(ExportFanoutInput {
        config: &cfg,
        snapshot: target_snap,
        thermo_history: &series.history,
        virial: 0.0,
        msd_history: series.msd.history(),
        msd_origin_time: Some(series.msd.origin_time()),
        order_history: &series.order_history,
        wall_secs: None,
        export_config: &export_cfg,
        provenance,
        precomputed,
    })?;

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
