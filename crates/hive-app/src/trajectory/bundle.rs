//! CLI adapter for `trajectory bundle`.
use std::path::PathBuf;

use anyhow::{Context, Result};
use hive_analytics::{
    hydrate_trajectory, read_extended_xyz_frames, RunProvenance, TrajectoryHydrationOptions,
};
use hive_core::RuntimeOverrides;

use crate::cli::{MaterialsCliArgs, WindowFractionArgs};
use crate::config_io::load_config_source;
use crate::export_helpers::{
    build_window_export_config, resolve_materials_options, ExportFanoutInput, ExportTargets,
    PrecomputedExportObservables, APP_VERSION,
};

#[derive(Debug, Clone, clap::Args)]
pub struct BundleArgs {
    /// Extended XYZ trajectory file (plain or gzipped, periodic or non-periodic)
    pub trajectory: PathBuf,
    /// Inclusive lower simulation step bound
    #[arg(long)]
    pub start_step: Option<u64>,
    /// Inclusive upper simulation step bound
    #[arg(long)]
    pub stop_step: Option<u64>,
    /// Optional YAML simulation configuration file to recover ensemble and species metadata
    #[arg(long, value_name = "CONFIG_YML")]
    pub config: Option<PathBuf>,
    #[command(flatten)]
    pub analysis: WindowFractionArgs,
    #[command(flatten)]
    pub materials: MaterialsCliArgs,
    /// Embed raw curve arrays directly inside summary.json under "curves"
    #[arg(long, default_value_t = false)]
    pub include_curves: bool,
    /// Export complete analytics bundle directory (manifest.json, summary.json, and all curve CSVs)
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,
    /// Export run summary JSON path
    #[arg(long, value_name = "PATH")]
    pub out_json: Option<PathBuf>,
    /// Export thermodynamics time-series CSV path
    #[arg(long, value_name = "PATH")]
    pub out_csv: Option<PathBuf>,
    /// Export speed distribution and Maxwell-Boltzmann CSV path
    #[arg(long, value_name = "PATH")]
    pub out_speeds: Option<PathBuf>,
    /// Export radial distribution function g(r) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_rdf: Option<PathBuf>,
    /// Export mean-squared displacement MSD(t) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_msd: Option<PathBuf>,
    /// Export per-particle DBSCAN cluster assignments CSV path
    #[arg(long, value_name = "PATH")]
    pub out_clusters: Option<PathBuf>,
    /// Export static structure factor S(q) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_sq: Option<PathBuf>,
    /// Export slab density profile CSV path
    #[arg(long, value_name = "PATH")]
    pub out_density: Option<PathBuf>,
    /// Export material morphology slab table CSV path
    #[arg(long, value_name = "PATH")]
    pub out_materials: Option<PathBuf>,
}

pub(super) fn run(args: BundleArgs) -> Result<()> {
    let loaded_cfg = match &args.config {
        Some(path) => Some(load_config_source(
            Some(path.as_path()),
            None,
            "01_morse_liquids",
        )?),
        None => None,
    };

    let parsed_frames = read_extended_xyz_frames(&args.trajectory)?;
    let fallback_name = args
        .trajectory
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz");

    let hydrated = hydrate_trajectory(
        parsed_frames,
        &TrajectoryHydrationOptions {
            name: Some(fallback_name),
            config: loaded_cfg.as_ref().map(|c| &c.config),
            start_step: args.start_step,
            stop_step: args.stop_step,
            thermo_capacity: None,
            msd_capacity: None,
            order_history_capacity: None,
        },
    )?;

    let cfg = &hydrated.config;
    let materials_opts = resolve_materials_options(cfg, &args.materials)?;
    let export_cfg =
        build_window_export_config(cfg, &args.analysis, materials_opts, args.include_curves);

    let mut provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: 0,
        preset_id: None,
        config_path: args
            .config
            .as_ref()
            .map(|p| p.display().to_string())
            .or_else(|| Some(args.trajectory.display().to_string())),
        dt: cfg.simulation.dt,
        backend: "trajectory".to_string(),
        annealing: !cfg.annealing.is_empty(),
        overrides: RuntimeOverrides::default(),
        analytics_params: export_cfg.params.clone(),
    });
    provenance.kinetic_only_pressure_through_step = hydrated.kinetic_only_pressure_through_step;

    let final_snap = hydrated
        .frames
        .last()
        .context("hydrated trajectory contains no frames")?;

    ExportTargets::from_bundle_args(&args).write_all(ExportFanoutInput {
        config: cfg,
        snapshot: final_snap,
        thermo_history: &hydrated.thermo_history,
        virial: 0.0,
        msd_history: hydrated.msd_tracker.history(),
        msd_origin_time: Some(hydrated.msd_tracker.origin_time()),
        order_history: &hydrated.order_history,
        wall_secs: None,
        export_config: &export_cfg,
        provenance,
        precomputed: PrecomputedExportObservables::default(),
    })?;

    let first_step = hydrated.frames.first().map_or(0, |f| f.step);
    let last_step = final_snap.step;
    if let Some(latest) = hydrated.thermo_history.latest() {
        println!(
            "Hydrated {} frames (steps {first_step}..={last_step}) | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
            hydrated.frames.len(),
            latest.temperature,
            latest.kinetic_energy,
            latest.potential_energy,
            latest.total_energy
        );
    }

    Ok(())
}
