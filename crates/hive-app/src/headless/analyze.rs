use crate::cli::{AnalyzeArgs, FrameSelector};
use crate::config_io::{load_config_source, parse_and_validate_set_overrides};
use crate::export_helpers::{
    resolve_analytics_params, resolve_materials_options, ExportFanoutInput, ExportTargets,
    PrecomputedExportObservables, APP_VERSION,
};
use anyhow::Result;
use hive_analytics::{
    compute_thermo, hydrate_trajectory, read_extended_xyz_frames, AnalyticsExportConfig,
    HydratedTrajectory, OrderHydrationPolicy, RunProvenance, TrajectoryHydrationOptions,
    DEFAULT_MAX_HEAVY_PARTICLES,
};
use hive_core::{ensure_valid_config, RuntimeOverrides, SimulationConfig};

pub(crate) struct HydratedAnalysis {
    pub(crate) hydrated: HydratedTrajectory,
    pub(crate) frame_idx: usize,
    pub(crate) preset_id: Option<String>,
    pub(crate) config_path: Option<String>,
    pub(crate) overrides: RuntimeOverrides,
}

pub(crate) fn hydrate_analysis_trajectory(args: &AnalyzeArgs) -> Result<HydratedAnalysis> {
    let mut loaded_cfg = if args.config.is_some() || args.preset.is_some() {
        Some(load_config_source(
            args.config.as_deref(),
            args.preset.as_deref(),
            "01_morse_liquids",
        )?)
    } else {
        None
    };
    let mut pre_overrides = None;
    if let Some(ref mut loaded) = loaded_cfg {
        if !args.set.is_empty() {
            let ov = parse_and_validate_set_overrides(&args.set, &loaded.config)?;
            loaded.config = loaded.config.apply_overrides(&ov);
            ensure_valid_config(&loaded.config)?;
            pre_overrides = Some(ov);
        }
    }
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
    let need_bundle = ExportTargets::from_analyze_args(args).needs_bundle();
    let order_policy = if need_bundle {
        let max_heavy_particles = args
            .analytics
            .max_heavy_particles
            .unwrap_or(DEFAULT_MAX_HEAVY_PARTICLES);
        OrderHydrationPolicy::EmbeddedOrRecompute {
            max_heavy_particles,
        }
    } else {
        OrderHydrationPolicy::Skip
    };
    let mut hydrated = hydrate_trajectory(
        parsed_frames,
        &TrajectoryHydrationOptions {
            name: Some(fallback_name),
            config: loaded_cfg.as_ref().map(|c| &c.config),
            start_step: args.start_step,
            stop_step: args.stop_step,
            max_frame_index,
            order_policy,
            ..Default::default()
        },
    )?;
    let overrides = match pre_overrides {
        Some(ov) => ov,
        None if !args.set.is_empty() => {
            let ov = parse_and_validate_set_overrides(&args.set, &hydrated.config)?;
            hydrated.config = hydrated.config.apply_overrides(&ov);
            ensure_valid_config(&hydrated.config)?;
            ov
        }
        None => RuntimeOverrides::default(),
    };
    let frame_idx = hydrated.frames.len() - 1;
    let (preset_id, config_path) = match loaded_cfg {
        Some(loaded) => (
            loaded.preset_id,
            loaded.file_path.map(|p| p.display().to_string()),
        ),
        None => (None, Some(args.trajectory.display().to_string())),
    };
    Ok(HydratedAnalysis {
        hydrated,
        frame_idx,
        preset_id,
        config_path,
        overrides,
    })
}

fn build_analyze_export_config(
    cfg: &SimulationConfig,
    args: &AnalyzeArgs,
    materials_opts: Option<hive_analytics::MaterialsOptions>,
) -> Result<AnalyticsExportConfig> {
    let params = resolve_analytics_params(cfg, &args.analysis, &args.analytics, materials_opts)?;
    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params = params;
    export_cfg.include_curves = args.include_curves;
    Ok(export_cfg)
}

/// Executes the `analyze` subcommand over a saved Extended XYZ trajectory (`.xyz` or `.xyz.gz`).
pub fn cmd_analyze(args: AnalyzeArgs) -> Result<()> {
    let analysis = hydrate_analysis_trajectory(&args)?;
    let hydrated = &analysis.hydrated;
    let frame_idx = analysis.frame_idx;
    let cfg = &hydrated.config;
    let target_snap = &hydrated.frames[frame_idx];
    let target_order = hydrated
        .frame_orders
        .get(frame_idx)
        .and_then(|o| o.as_ref());
    let target_order_complete = hydrated
        .frame_order_complete
        .get(frame_idx)
        .copied()
        .unwrap_or(false);
    let materials_opts = resolve_materials_options(cfg, &args.materials)?;
    let export_cfg = build_analyze_export_config(cfg, &args, materials_opts)?;

    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: args.seed.unwrap_or(0),
        preset_id: analysis.preset_id.clone(),
        config_path: analysis.config_path.clone(),
        dt: cfg.simulation.dt,
        backend: "trajectory".to_string(),
        annealing: !cfg.annealing.is_empty(),
        overrides: analysis.overrides.clone(),
        analytics_params: export_cfg.params.clone(),
    });
    provenance.kinetic_only_pressure_through_step = hydrated.kinetic_only_pressure_through_step;

    let precomputed = PrecomputedExportObservables {
        order: target_order_complete.then_some(target_order).flatten(),
        ..Default::default()
    };

    ExportTargets::from_analyze_args(&args).write_all(ExportFanoutInput {
        config: cfg,
        snapshot: target_snap,
        thermo_history: &hydrated.thermo_history,
        virial: 0.0,
        msd_history: hydrated.msd_tracker.history(),
        msd_origin_time: Some(hydrated.msd_tracker.origin_time()),
        order_history: &hydrated.order_history,
        wall_secs: None,
        export_config: &export_cfg,
        provenance,
        precomputed,
    })?;

    let target_thermo = hydrated
        .thermo_history
        .latest()
        .cloned()
        .unwrap_or_else(|| compute_thermo(target_snap, cfg, 0.0));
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
