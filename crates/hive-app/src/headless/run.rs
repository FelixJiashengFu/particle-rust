use anyhow::Result;
use hive_analytics::{compute_thermo, AnalyticsExportConfig, ClusterOptions};
use hive_core::ensure_valid_config;

use crate::app_state::VisualSettingsState;
use crate::choices::BackdropChoice;
use crate::cli::RunArgs;
use crate::config_io::parse_and_validate_set_overrides;
use crate::export_helpers::{resolve_analytics_params, resolve_materials_options};

use super::backend::SimBackend;
use super::driver::{drive_headless_simulation, HeadlessDriverOptions};
use super::export::{
    write_analytics_bundle, write_materials_export, write_standalone_exports, ComputedObservables,
};
use super::render::{render_backend_to_png, OffscreenRenderRequest};

fn print_run_banner(sim: &SimBackend, cfg: &hive_core::SimulationConfig, steps: u64) {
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

/// Executes the `run` headless simulation subcommand.
pub fn cmd_run(args: RunArgs) -> Result<()> {
    let loaded = args.source.require_and_load("run", "01_morse_liquids")?;
    let overrides = parse_and_validate_set_overrides(&args.set, &loaded.config)?;
    let cfg = loaded.config.apply_overrides(&overrides);
    ensure_valid_config(&cfg)?;

    let materials_opts = resolve_materials_options(&cfg, &args.materials)?;
    let analytics_params = resolve_analytics_params(
        &cfg,
        &args.analysis.window_fractions(),
        &args.analytics,
        materials_opts,
    )?;

    let mut sim = SimBackend::try_new(&cfg, args.backend, args.seed, &overrides)?;

    print_run_banner(&sim, &cfg, args.steps);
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
    let mut run = drive_headless_simulation(
        &mut sim,
        &cfg,
        &HeadlessDriverOptions {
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
        },
    )?;

    let computed =
        ComputedObservables::compute_for_run(&args, &cfg, &run.final_snap, &export_cfg, xyz_stride);
    write_standalone_exports(&args, &cfg, &export_cfg, xyz_stride, &mut run, &computed)?;

    let bundle_materials = write_analytics_bundle(
        &args,
        &loaded,
        &cfg,
        &overrides,
        sim.backend_label(),
        &export_cfg,
        &run,
        &computed,
    )?;
    write_materials_export(&args, &run.final_snap, materials_opts, bundle_materials)?;

    if let Some(png_path) = &args.render_png {
        render_backend_to_png(
            &mut sim,
            &run.final_snap,
            &OffscreenRenderRequest {
                cfg: &cfg,
                out_path: png_path,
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
        )?;
        println!("Wrote PNG render: {}", png_path.display());
    }

    let latest = run
        .history
        .latest()
        .cloned()
        .unwrap_or_else(|| compute_thermo(&run.final_snap, &cfg, run.final_virial));
    println!(
        "Completed {} steps in {:.3}s | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
        run.final_snap.step,
        run.wall_secs,
        latest.temperature,
        latest.kinetic_energy,
        latest.potential_energy,
        latest.total_energy
    );
    Ok(())
}
