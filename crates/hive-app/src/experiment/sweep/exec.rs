use super::super::*;
use super::plan::{SweepJob, SweepPlan};

pub(in crate::experiment) struct SweepRunOutcome {
    pub(in crate::experiment) condition_index: usize,
    pub(in crate::experiment) seed: u64,
    pub(in crate::experiment) file_name: String,
    pub(in crate::experiment) bundle_dir: Option<String>,
    pub(in crate::experiment) thermo_file_name: String,
    pub(in crate::experiment) xyz_file_name: Option<String>,
    pub(in crate::experiment) wall_secs: f64,
    pub(in crate::experiment) observables: BTreeMap<String, f64>,
    pub(in crate::experiment) provenance: RunProvenance,
    pub(in crate::experiment) caveats: ExportCaveats,
    pub(in crate::experiment) potential_series: DiagnosticSeriesInput,
}

pub(in crate::experiment) struct SweepExecContext<'a> {
    pub(in crate::experiment) base_cfg: &'a SimulationConfig,
    pub(in crate::experiment) preset_id: Option<&'a str>,
    pub(in crate::experiment) config_path: Option<&'a str>,
    pub(in crate::experiment) backend: BackendChoice,
    pub(in crate::experiment) steps: u64,
    pub(in crate::experiment) include_curves: bool,
    pub(in crate::experiment) xyz_every: Option<u64>,
    pub(in crate::experiment) xyz_include_analytics: bool,
    pub(in crate::experiment) materials_opts: Option<MaterialsOptions>,
    pub(in crate::experiment) analytics: &'a AnalyticsCliArgs,
    pub(in crate::experiment) analysis: &'a AnalysisWindowArgs,
}

pub(in crate::experiment) fn execute_sweep_job(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    reusable_gpu: Option<&mut GpuSimulation>,
) -> Result<SweepRunOutcome> {
    execute_sweep_job_with_gpu(ctx, job, reusable_gpu, false)
}

fn prepare_run_config(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
) -> Result<(SimulationConfig, RuntimeOverrides, AnalyticsExportConfig)> {
    let overrides = RuntimeOverrides {
        params: job.applied_overrides.clone(),
        ..Default::default()
    };
    let cfg = ctx.base_cfg.apply_overrides(&overrides);
    ensure_valid_config(&cfg).with_context(|| {
        let overrides_desc = format_overrides_for_error(&job.applied_overrides);
        format!(
            "Invalid configuration for sweep condition {} ({overrides_desc})",
            job.condition_index
        )
    })?;

    let mut export_cfg = AnalyticsExportConfig::for_config(&cfg);
    export_cfg.params =
        resolve_analytics_params(&cfg, ctx.analysis, ctx.analytics, ctx.materials_opts)?;
    export_cfg.include_curves = ctx.include_curves;
    Ok((cfg, overrides, export_cfg))
}

fn write_run_artifacts(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    cfg: &SimulationConfig,
    run: &crate::headless::HeadlessDriverOutput,
    xyz_stride: Option<u64>,
    bundle: &hive_analytics::AnalyticsExportBundle,
) -> Result<()> {
    // Stream per-run JSON and optional bundle directory directly to disk so full snapshots and
    // curve arrays are never retained in RAM after execute_sweep_job returns.
    if let Some(xyz_path) = &job.xyz_path {
        if run.last_xyz_step != Some(run.final_snap.step) {
            let (ord_ref, cl_ref) = if xyz_stride.is_none() || ctx.xyz_include_analytics {
                (bundle.order.as_ref(), bundle.clusters.as_ref())
            } else {
                (None, None)
            };
            save_xyz(
                xyz_path,
                &run.final_snap,
                cfg,
                ord_ref,
                cl_ref,
                run.last_xyz_step.is_some(),
            )?;
        }
    }
    bundle.write_summary_json(&job.out_path)?;
    if let Some(ref bundle_dir) = job.bundle_dir {
        bundle.write_bundle_dir(bundle_dir)?;
    }
    save_thermo_csv(&job.thermo_csv_path, &run.history, &cfg.species_names())?;
    if let Some(mat_path) = &job.materials_csv_path {
        resolve_and_save_materials_csv(
            mat_path,
            bundle.materials.as_ref(),
            &run.final_snap,
            ctx.materials_opts,
        )
        .with_context(|| {
            format!(
                "Failed to export materials CSV for sweep condition {} (seed {}) to {}",
                job.condition_index,
                job.seed,
                mat_path.display()
            )
        })?;
    }
    Ok(())
}

fn build_run_outcome(
    job: &SweepJob,
    run: &crate::headless::HeadlessDriverOutput,
    observables: BTreeMap<String, f64>,
    provenance: RunProvenance,
    caveats: ExportCaveats,
) -> SweepRunOutcome {
    let file_name = job
        .out_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run.json")
        .to_string();
    let bundle_dir = job.bundle_dir.as_ref().and_then(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .map(ToString::to_string)
    });
    let thermo_file_name = job
        .thermo_csv_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("run_thermo.csv")
        .to_string();
    let xyz_file_name = job.xyz_path.as_ref().and_then(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .map(ToString::to_string)
    });
    let potential_series = sweep_potential_series(
        job.seed,
        &thermo_file_name,
        &run.history,
        provenance.analytics_params.stats_discard,
    );

    SweepRunOutcome {
        condition_index: job.condition_index,
        seed: job.seed,
        file_name,
        bundle_dir,
        thermo_file_name,
        xyz_file_name,
        wall_secs: run.wall_secs,
        observables,
        provenance,
        caveats,
        potential_series,
    }
}

fn execute_sweep_job_with_gpu(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    reusable_gpu: Option<&mut GpuSimulation>,
    gpu_already_initialized: bool,
) -> Result<SweepRunOutcome> {
    let (cfg, overrides, export_cfg) = prepare_run_config(ctx, job)?;

    let mut sim = match reusable_gpu {
        Some(gpu) if gpu_already_initialized => SimBackend::from_ready_gpu(gpu),
        Some(gpu) => SimBackend::reuse_gpu(gpu, ctx.base_cfg, job.seed, &overrides)?,
        None => SimBackend::try_new(&cfg, ctx.backend, job.seed, &overrides)?,
    };
    let backend_label = sim.backend_label();
    let xyz_stride = job
        .xyz_path
        .is_some()
        .then(|| ctx.xyz_every.filter(|&k| k > 0))
        .flatten();
    let cluster_opts = ClusterOptions {
        species_filter: export_cfg.params.dbscan_species_filter.clone(),
        radius: export_cfg.params.dbscan_radius,
        min_points: export_cfg.params.dbscan_min_points,
    };
    let run = drive_headless_simulation(
        &mut sim,
        &cfg,
        &HeadlessDriverOptions {
            steps: ctx.steps,
            thermo_every: ctx.analysis.thermo_every,
            order_every: ctx.analysis.order_every,
            need_thermo: true,
            need_msd: true,
            // Summary-only sweeps retain the final order metric. An explicit
            // sampling stride still requests the entire series and its statistics.
            record_order_history: job.bundle_dir.is_some()
                || export_cfg.include_curves
                || ctx.analysis.order_every.is_some(),
            max_heavy_particles: export_cfg.params.max_heavy_particles,
            out_xyz: job.xyz_path.as_deref(),
            xyz_stride,
            xyz_clusters: ctx.xyz_include_analytics.then_some(&cluster_opts),
        },
    )?;

    let provenance = RunProvenance::new(hive_analytics::RunProvenanceInit {
        app_version: APP_VERSION.to_string(),
        seed: job.seed,
        preset_id: ctx.preset_id.map(str::to_string),
        config_path: ctx.config_path.map(str::to_string),
        dt: cfg.simulation.dt,
        backend: backend_label.to_string(),
        annealing: !cfg.annealing.is_empty(),
        overrides,
        analytics_params: export_cfg.params.clone(),
    });
    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: &cfg,
        snapshot: &run.final_snap,
        thermo_history: Some(&run.history),
        virial: Some(run.final_virial),
        msd_history: Some(run.msd.history()),
        msd_origin_time: Some(run.msd.origin_time()),
        order_history: Some(&run.order_history),
        wall_secs: Some(run.wall_secs),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    write_run_artifacts(ctx, job, &cfg, &run, xyz_stride, &bundle)?;
    let observables = extract_numeric_observables(&bundle.summary_json);
    Ok(build_run_outcome(
        job,
        &run,
        observables,
        bundle.provenance,
        bundle.caveats,
    ))
}

pub(super) fn execute_sweep_plan(
    plan: &SweepPlan,
    args: &SweepArgs,
) -> Result<(Vec<SweepRunOutcome>, f64)> {
    println!(
        "Running sweep `{}`: {} condition(s) x {} seed(s) = {} runs ({:?}, steps={})",
        plan.preset_id.as_deref().unwrap_or(&plan.base_cfg.name),
        plan.conditions.len(),
        plan.seeds.len(),
        plan.jobs.len(),
        args.backend,
        args.steps
    );

    let preset_id = plan.preset_id.as_deref();
    let config_path = plan.file_path.as_deref().and_then(|p| p.to_str());
    let exec_ctx = SweepExecContext {
        base_cfg: &plan.base_cfg,
        preset_id,
        config_path,
        backend: args.backend,
        steps: args.steps,
        include_curves: args.include_curves,
        xyz_every: args.xyz_every,
        xyz_include_analytics: args.xyz_include_analytics,
        materials_opts: plan.materials_opts,
        analytics: &args.analytics,
        analysis: &args.analysis,
    };
    let t_all = Instant::now();

    let outcomes: Vec<SweepRunOutcome> = match args.backend {
        BackendChoice::Cpu => plan
            .jobs
            .par_iter()
            .map(|job| execute_sweep_job(&exec_ctx, job, None))
            .collect::<Result<Vec<_>>>()?,
        BackendChoice::Gpu => {
            if plan.jobs.is_empty() {
                Vec::new()
            } else {
                let first_overrides = RuntimeOverrides {
                    params: plan.jobs[0].applied_overrides.clone(),
                    ..Default::default()
                };
                let first_cfg = plan.base_cfg.apply_overrides(&first_overrides);
                let mut gpu_sim = GpuSimulation::new_headless_with_capacity(
                    &first_cfg,
                    plan.jobs[0].seed,
                    plan.max_particle_count,
                )?;
                gpu_sim.update_overrides(&first_overrides)?;
                println!("Using GPU adapter: {}", gpu_sim.adapter_name());
                plan.jobs
                    .iter()
                    .enumerate()
                    .map(|(idx, job)| {
                        execute_sweep_job_with_gpu(&exec_ctx, job, Some(&mut gpu_sim), idx == 0)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
        }
    };

    Ok((outcomes, t_all.elapsed().as_secs_f64()))
}
