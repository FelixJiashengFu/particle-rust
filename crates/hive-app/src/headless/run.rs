use std::path::Path;

use anyhow::Result;
use hive_analytics::{
    compute_thermo, health_warnings, AnalyticsExportConfig, ClusterOptions, ThermoPoint,
};
use hive_core::{ensure_valid_config, ParticleSnapshot, SimulationConfig};

use crate::app_state::VisualSettingsState;
use crate::choices::BackdropChoice;
use crate::cli::{BackendChoice, RunArgs};
use crate::config_io::{config_warnings, parse_and_validate_set_overrides, print_warnings};
use crate::export_helpers::{resolve_analytics_params, resolve_materials_options};
use crate::process_lock::ProcessLock;

use super::backend::SimBackend;
use super::checkpoint::{exists, Checkpoint, Checkpointer, RunIdentity};
use super::driver::{drive_session, HeadlessDriverOptions, SamplingPlan, Session};
use super::export::{write_run_exports, ComputedObservables};
use super::outputs::{check_outputs, Failures};
use super::progress::Progress;
use super::render::{render_backend_to_png, OffscreenRenderRequest};
use super::start::start_frame;

fn print_run_banner(sim: &SimBackend, cfg: &SimulationConfig, steps: u64) {
    if let SimBackend::Gpu(gs) = sim {
        println!(
            "Running GPU simulation `{}` on `{}` (N={}, steps={})",
            cfg.name,
            gs.adapter_name(),
            cfg.simulation.count,
            steps
        );
    } else {
        println!(
            "Running CPU simulation `{}` (N={}, steps={})",
            cfg.name, cfg.simulation.count, steps
        );
    }
}

fn print_completion(steps: u64, wall_secs: f64, latest: &ThermoPoint) {
    println!(
        "Completed {steps} steps in {wall_secs:.3}s | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
        latest.temperature, latest.kinetic_energy, latest.potential_energy, latest.total_energy
    );
}

/// Reports the moves of a run at constant pressure. Other runs made none.
fn print_volume_moves(sim: &SimBackend, volume: Option<f64>) {
    let moves = sim.barostat_counts();
    let (Some(acceptance), Some(volume)) = (moves.acceptance(), volume) else {
        return;
    };
    println!(
        "Constant pressure: {:.0} % of {} volume moves accepted | V={volume:.4} | density={:.5}",
        100.0 * acceptance,
        moves.attempted,
        sim.particle_count() as f64 / volume
    );
    if moves.too_small > 0 {
        println!(
            "Warning: {} moves were refused because the box would become smaller than twice the interaction range.",
            moves.too_small
        );
    }
}

fn render_final_frame(
    args: &RunArgs,
    cfg: &SimulationConfig,
    sim: &mut SimBackend<'_>,
    snapshot: &ParticleSnapshot,
    path: &Path,
) -> Result<()> {
    render_backend_to_png(
        sim,
        snapshot,
        &OffscreenRenderRequest {
            cfg,
            out_path: path,
            width: args.width,
            height: args.height,
            camera: None,
            backdrop: BackdropChoice::Solid,
            theme: None,
            vis_settings: VisualSettingsState {
                show_bonds: !cfg.bond_rules.is_empty(),
                ..Default::default()
            },
        },
    )
}

/// Puts `sim` back to the checkpoint that the run continues from, if there is one.
fn open_session(
    steps: u64,
    sim: &mut SimBackend<'_>,
    checkpoints: Option<(Checkpointer, Option<Checkpoint>)>,
    trajectory: Option<&Path>,
) -> Result<Session> {
    let (checkpoints, interrupted) = checkpoints.unzip();
    let Some(checkpoint) = interrupted.flatten() else {
        return Ok(Session {
            progress: Progress::new(steps, 0),
            checkpoints,
            start: None,
        });
    };
    let planned = checkpoint.planned_steps();
    let (done, record) = checkpoint.restore(sim, trajectory)?;
    println!("Continuing after step {done} from the checkpoint");
    if planned != steps {
        println!("The run had {planned} steps before and now has {steps}");
    }
    Ok(Session {
        progress: Progress::new(steps, done),
        checkpoints,
        start: Some((done, record)),
    })
}

/// Executes the `run` headless simulation subcommand.
pub fn cmd_run(args: RunArgs) -> Result<()> {
    let loaded = args.source.require_and_load("run", "01_morse_liquids")?;
    let overrides = parse_and_validate_set_overrides(&args.set, &loaded.config)?;
    let mut cfg = loaded.config.apply_overrides(&overrides);
    let start = start_frame(&args, &mut cfg, &overrides)?;
    ensure_valid_config(&cfg)?;
    print_warnings(config_warnings(&cfg));

    let materials_opts = resolve_materials_options(&cfg, &args.materials)?;
    let analytics_params =
        resolve_analytics_params(&cfg, &args.analysis, &args.analytics, materials_opts)?;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params = analytics_params;
    export_cfg.include_curves = args.include_curves;
    let need_bundle = args.out_json.is_some() || args.out_dir.is_some();

    let need_thermo = args.out_csv.is_some() || need_bundle;
    let need_msd = need_bundle || args.out_msd.is_some();
    let xyz_stride = args
        .out_xyz
        .is_some()
        .then(|| args.xyz_every.filter(|&k| k > 0))
        .flatten();

    let cluster_opts = ClusterOptions {
        species_filter: export_cfg.params.dbscan_species_filter.clone(),
        radius: export_cfg.params.dbscan_radius,
        min_points: export_cfg.params.dbscan_min_points,
    };
    let options = HeadlessDriverOptions {
        steps: args.steps,
        thermo_every: args.analysis.thermo_every,
        order_every: args.analysis.order_every,
        need_thermo,
        need_msd,
        record_order_history: need_bundle,
        max_heavy_particles: export_cfg.params.max_heavy_particles,
        out_xyz: args.out_xyz.as_deref(),
        xyz_stride,
        xyz_clusters: args.xyz_include_analytics.then_some(&cluster_opts),
    };
    let plan = SamplingPlan::new(&cfg, &options);
    print_warnings(plan.memory_warning(cfg.species_count(), &options));
    let start_frame = start.as_ref().map(|start| &start.provenance);
    let identity = RunIdentity {
        backend: match args.backend {
            BackendChoice::Gpu => "gpu",
            BackendChoice::Cpu => "cpu",
        },
        seed: args.seed,
        start_frame: start_frame.map(|start| (start.sha256.as_str(), start.frame, start.step)),
        overrides: &overrides,
        configuration: &cfg,
        sampling: plan.describe(&options),
    };
    let trajectory = plan.trajectory(&options);
    let checkpoint = args.restart.checkpoint.as_deref();
    check_outputs(&args, args.restart.resume && checkpoint.is_some_and(exists))?;
    let _lock = checkpoint.map(ProcessLock::acquire).transpose()?;
    let out_xyz = args.out_xyz.as_deref();
    let checkpoints = Checkpointer::open(&args.restart, &identity, args.steps, out_xyz)?;

    let mut sim = match &start {
        Some(start) => {
            SimBackend::try_from_frame(&cfg, args.backend, args.seed, &start.snapshot, &overrides)?
        }
        None => SimBackend::try_new(&cfg, args.backend, args.seed, &overrides)?,
    };

    print_run_banner(&sim, &cfg, args.steps);
    let session = open_session(args.steps, &mut sim, checkpoints, trajectory)?;
    let mut run = drive_session(&mut sim, &cfg, &options, session)?;

    let computed =
        ComputedObservables::compute_for_run(&args, &cfg, &run.final_snap, &export_cfg, xyz_stride);
    let mut failures = write_run_exports(
        &args,
        &loaded,
        &cfg,
        &overrides,
        sim.backend_label(),
        &export_cfg,
        xyz_stride,
        start.map(|start| start.provenance),
        &mut run,
        &computed,
    );
    if let Some(png_path) = &args.render_png {
        let result = render_final_frame(&args, &cfg, &mut sim, &run.final_snap, png_path);
        failures.finish("PNG render", png_path, result);
    }

    let latest = run
        .history
        .latest()
        .cloned()
        .unwrap_or_else(|| compute_thermo(&run.final_snap, &cfg, run.final_virial));
    print_volume_moves(&sim, latest.volume);
    print_completion(args.steps, run.wall_secs, &latest);
    print_warnings(health_warnings(
        &run.history,
        &cfg,
        !cfg.annealing.is_empty(),
        export_cfg.params.stats_discard,
    ));
    report_missing_results(failures, args.restart.checkpoint.is_some())
}

fn report_missing_results(failures: Failures, resumable: bool) -> Result<()> {
    failures.into_result().map_err(|err| {
        if resumable {
            err.context("some results are missing. Once this is solved, --resume writes them")
        } else {
            err
        }
    })
}
