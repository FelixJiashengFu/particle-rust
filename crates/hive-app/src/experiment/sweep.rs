use super::*;
pub(super) struct SweepJob {
    pub(super) condition_index: usize,
    pub(super) seed: u64,
    pub(super) applied_overrides: BTreeMap<String, f32>,
    pub(super) out_path: PathBuf,
    pub(super) bundle_dir: Option<PathBuf>,
    pub(super) thermo_csv_path: PathBuf,
    pub(super) materials_csv_path: Option<PathBuf>,
}

pub(super) struct SweepRunOutcome {
    pub(super) condition_index: usize,
    pub(super) seed: u64,
    pub(super) file_name: String,
    pub(super) bundle_dir: Option<String>,
    pub(super) thermo_file_name: String,
    pub(super) wall_secs: f64,
    pub(super) observables: BTreeMap<String, f64>,
    pub(super) provenance: RunProvenance,
    pub(super) caveats: ExportCaveats,
}

pub(super) fn format_overrides_for_error(overrides: &BTreeMap<String, f32>) -> String {
    if overrides.is_empty() {
        return "no overrides".to_string();
    }
    overrides
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(super) struct SweepExecContext<'a> {
    pub(super) base_cfg: &'a SimulationConfig,
    pub(super) preset_id: Option<&'a str>,
    pub(super) config_path: Option<&'a str>,
    pub(super) backend: BackendChoice,
    pub(super) steps: u64,
    pub(super) include_curves: bool,
    pub(super) materials_opts: Option<MaterialsOptions>,
    pub(super) analytics: &'a AnalyticsCliArgs,
    pub(super) analysis: &'a AnalysisWindowArgs,
}

pub(super) fn execute_sweep_job(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    reusable_gpu: Option<&mut GpuSimulation>,
) -> Result<SweepRunOutcome> {
    execute_sweep_job_with_gpu(ctx, job, reusable_gpu, false)
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
fn execute_sweep_job_with_gpu(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    reusable_gpu: Option<&mut GpuSimulation>,
    gpu_already_initialized: bool,
) -> Result<SweepRunOutcome> {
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

    let mut sim = match reusable_gpu {
        Some(gpu) if gpu_already_initialized => SimBackend::from_ready_gpu(gpu),
        Some(gpu) => SimBackend::reuse_gpu(gpu, ctx.base_cfg, job.seed, &overrides)?,
        None => SimBackend::try_new(&cfg, ctx.backend, job.seed, &overrides)?,
    };
    let backend_label = sim.backend_label();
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
            out_xyz: None,
            xyz_stride: None,
            xyz_clusters: None,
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
        thermo_history: &run.history,
        virial: run.final_virial,
        msd_history: Some(run.msd.history()),
        msd_origin_time: Some(run.msd.origin_time()),
        order_history: Some(&run.order_history),
        wall_secs: Some(run.wall_secs),
        export_config: export_cfg,
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    // Stream per-run JSON and optional bundle directory directly to disk so full snapshots and
    // curve arrays are never retained in RAM after execute_sweep_job returns.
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
    let observables = extract_numeric_observables(&bundle.summary_json);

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

    Ok(SweepRunOutcome {
        condition_index: job.condition_index,
        seed: job.seed,
        file_name,
        bundle_dir,
        thermo_file_name,
        wall_secs: run.wall_secs,
        observables,
        provenance: bundle.provenance,
        caveats: bundle.caveats,
    })
}

pub(super) fn format_optional_fixed(value: Option<f64>, decimals: usize) -> String {
    value.map(|v| format!("{v:.decimals$}")).unwrap_or_default()
}

pub(super) fn write_sweep_table_csv(
    path: &Path,
    axes: &[SweepAxis],
    condition_params: &[BTreeMap<String, f32>],
    condition_stats: &[BTreeMap<String, EnsembleStats>],
    condition_caveats: &[CaveatsSummary],
    seed_counts: &[usize],
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);

    let mut obs_keys = BTreeSet::new();
    for map in condition_stats {
        for k in map.keys() {
            obs_keys.insert(k.clone());
        }
    }
    let obs_keys: Vec<String> = obs_keys.into_iter().collect();

    write!(w, "condition_index")?;
    for axis in axes {
        write!(w, ",{}", format_csv_field(&axis.path))?;
    }
    write!(w, ",n_seeds")?;
    for key in &obs_keys {
        write!(
            w,
            ",{},{},{}",
            format_csv_field(&format!("{key}_mean")),
            format_csv_field(&format!("{key}_std")),
            format_csv_field(&format!("{key}_sem"))
        )?;
    }
    writeln!(w, ",canonical_fluctuations,any_drift_significant")?;

    for (idx, params) in condition_params.iter().enumerate() {
        write!(w, "{idx}")?;
        for axis in axes {
            let v = params.get(&axis.path).copied().unwrap_or(f32::NAN);
            write!(w, ",{v}")?;
        }
        write!(w, ",{}", seed_counts[idx])?;
        let stats_map = &condition_stats[idx];
        for key in &obs_keys {
            if let Some(st) = stats_map.get(key) {
                write!(
                    w,
                    ",{:.8},{},{}",
                    st.mean,
                    format_optional_fixed(st.std, 8),
                    format_optional_fixed(st.sem, 8)
                )?;
            } else {
                write!(w, ",,,")?;
            }
        }
        let cav = &condition_caveats[idx];
        writeln!(
            w,
            ",{},{}",
            cav.canonical_fluctuations, cav.any_drift_significant
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Executes the `sweep` subcommand.
#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
pub fn cmd_sweep(args: SweepArgs) -> Result<()> {
    if args.source.is_empty() {
        bail!("`sweep` requires either <CONFIG_YML> or --preset <id>.");
    }
    let loaded = args.source.load("01_morse_liquids")?;
    let base_cfg = loaded.config;

    // Validate all --set, --param, --linspace, and seed arguments before launching any simulation.
    let fixed_overrides = parse_and_validate_set_overrides(&args.set, &base_cfg)?;
    let mut axes = Vec::new();
    let mut seen_axes = BTreeSet::new();
    for spec in &args.params {
        let axis = parse_param_axis(spec, &base_cfg)?;
        if !seen_axes.insert(axis.path.clone()) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        axes.push(axis);
    }
    for spec in &args.linspace {
        let axis = parse_linspace_axis(spec, &base_cfg)?;
        if !seen_axes.insert(axis.path.clone()) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        axes.push(axis);
    }
    let seeds = resolve_seeds(args.seeds.as_deref(), args.seed_count, args.seed_start)?;
    let materials_opts = resolve_materials_options(&base_cfg, &args.materials)?;
    let _ = resolve_analytics_params(&base_cfg, &args.analysis, &args.analytics, materials_opts)?;

    let condition_count = checked_grid_len(&axes)?;
    let total_jobs = checked_total_jobs(condition_count, seeds.len())?;
    let conditions = expand_cartesian_grid(&axes)?;

    // Validate every condition's overridden configuration upfront before creating --out-dir or launching jobs.
    let mut condition_overrides = Vec::with_capacity(conditions.len());
    let mut max_particle_count = 0usize;
    for (cond_idx, cond_params) in conditions.iter().enumerate() {
        let mut applied = fixed_overrides.params.clone();
        for (k, &v) in cond_params {
            applied.insert(k.clone(), v);
        }
        let overrides = RuntimeOverrides {
            params: applied.clone(),
            ..Default::default()
        };
        let cfg = base_cfg.apply_overrides(&overrides);
        ensure_valid_config(&cfg).with_context(|| {
            let overrides_desc = format_overrides_for_error(&applied);
            format!("Invalid configuration for sweep condition {cond_idx} ({overrides_desc})")
        })?;
        max_particle_count = max_particle_count.max(cfg.simulation.count as usize);
        condition_overrides.push(applied);
    }

    let abs_out_dir = std::path::absolute(&args.out_dir)
        .with_context(|| format!("failed to resolve output dir {}", args.out_dir.display()))?;
    if let Ok(cwd) = std::env::current_dir() {
        let abs_cwd = fs::canonicalize(&cwd)
            .or_else(|_| std::path::absolute(&cwd))
            .unwrap_or(cwd);
        let resolved_out = fs::canonicalize(&abs_out_dir).unwrap_or_else(|_| abs_out_dir.clone());
        if abs_cwd == resolved_out || abs_cwd.starts_with(&resolved_out) {
            bail!(
                "Output directory `{}` cannot be the current working directory or an ancestor of it; choose a new subdirectory instead.",
                args.out_dir.display()
            );
        }
    }
    let parent = abs_out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Output directory `{}` must have a parent directory.",
                args.out_dir.display()
            )
        })?;
    validate_output_dir(&abs_out_dir, true)?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
    let staging = tempfile::tempdir_in(parent)
        .with_context(|| format!("failed to create staging dir in {}", parent.display()))?;
    let stage_dir = staging.path();

    let mut jobs = Vec::with_capacity(total_jobs);
    for (cond_idx, applied) in condition_overrides.into_iter().enumerate() {
        for &seed in &seeds {
            let out_path = stage_dir.join(sweep_run_filename(cond_idx, seed));
            let thermo_csv_path = stage_dir.join(format!("run_c{cond_idx:03}_s{seed}_thermo.csv"));
            let materials_csv_path = args
                .out_materials
                .then(|| stage_dir.join(sweep_run_materials_filename(cond_idx, seed)));
            let bundle_dir = args
                .out_bundles
                .then(|| stage_dir.join(format!("run_c{cond_idx:03}_s{seed}")));
            jobs.push(SweepJob {
                condition_index: cond_idx,
                seed,
                applied_overrides: applied.clone(),
                out_path,
                bundle_dir,
                thermo_csv_path,
                materials_csv_path,
            });
        }
    }

    println!(
        "Running sweep `{}`: {} condition(s) x {} seed(s) = {} runs ({:?}, steps={})",
        loaded.preset_id.as_deref().unwrap_or(&base_cfg.name),
        conditions.len(),
        seeds.len(),
        jobs.len(),
        args.backend,
        args.steps
    );

    let preset_id = loaded.preset_id.as_deref();
    let config_path = loaded.file_path.as_deref().and_then(|p| p.to_str());
    let exec_ctx = SweepExecContext {
        base_cfg: &base_cfg,
        preset_id,
        config_path,
        backend: args.backend,
        steps: args.steps,
        include_curves: args.include_curves,
        materials_opts,
        analytics: &args.analytics,
        analysis: &args.analysis,
    };
    let t_all = Instant::now();

    let outcomes: Vec<SweepRunOutcome> = match args.backend {
        BackendChoice::Cpu => jobs
            .par_iter()
            .map(|job| execute_sweep_job(&exec_ctx, job, None))
            .collect::<Result<Vec<_>>>()?,
        BackendChoice::Gpu => {
            if jobs.is_empty() {
                Vec::new()
            } else {
                let first_overrides = RuntimeOverrides {
                    params: jobs[0].applied_overrides.clone(),
                    ..Default::default()
                };
                let first_cfg = base_cfg.apply_overrides(&first_overrides);
                let mut gpu_sim = GpuSimulation::new_headless_with_capacity(
                    &first_cfg,
                    jobs[0].seed,
                    max_particle_count,
                )?;
                gpu_sim.update_overrides(&first_overrides)?;
                println!("Using GPU adapter: {}", gpu_sim.adapter_name());
                jobs.iter()
                    .enumerate()
                    .map(|(idx, job)| {
                        execute_sweep_job_with_gpu(&exec_ctx, job, Some(&mut gpu_sim), idx == 0)
                    })
                    .collect::<Result<Vec<_>>>()?
            }
        }
    };

    let total_wall_secs = t_all.elapsed().as_secs_f64();

    // Group outcomes by condition_index and compute ensemble statistics and caveat summaries.
    let mut condition_stats: Vec<BTreeMap<String, EnsembleStats>> =
        Vec::with_capacity(conditions.len());
    let mut condition_caveats: Vec<CaveatsSummary> = Vec::with_capacity(conditions.len());
    let mut condition_files: Vec<Vec<String>> = vec![Vec::new(); conditions.len()];
    let mut condition_thermo_files: Vec<Vec<String>> = vec![Vec::new(); conditions.len()];
    let mut seed_counts: Vec<usize> = vec![0; conditions.len()];

    for cond_idx in 0..conditions.len() {
        let mut per_obs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut cond_run_caveats = Vec::new();
        for o in outcomes.iter().filter(|o| o.condition_index == cond_idx) {
            condition_files[cond_idx].push(o.file_name.clone());
            condition_thermo_files[cond_idx].push(o.thermo_file_name.clone());
            seed_counts[cond_idx] += 1;
            cond_run_caveats.push(Some(&o.caveats));
            for (k, &v) in &o.observables {
                per_obs.entry(k.clone()).or_default().push(v);
            }
        }
        let mut agg = BTreeMap::new();
        for (k, vals) in per_obs {
            if let Some(st) = ensemble_stats(&vals) {
                agg.insert(k, st);
            }
        }
        condition_stats.push(agg);
        condition_caveats.push(summarize_caveats(cond_run_caveats));
    }

    let overall_caveats = summarize_caveats(outcomes.iter().map(|o| Some(&o.caveats)));
    let first_prov = outcomes.first().map(|o| &o.provenance);
    let mut unique_dts: Vec<f32> = Vec::new();
    for o in &outcomes {
        if !unique_dts
            .iter()
            .any(|&v| (v - o.provenance.dt).abs() <= 1e-9)
        {
            unique_dts.push(o.provenance.dt);
        }
    }
    let backend_str = match args.backend {
        BackendChoice::Cpu => "cpu",
        BackendChoice::Gpu => "gpu",
    };
    let summary_dt = first_prov.map(|p| p.dt).unwrap_or(base_cfg.simulation.dt);
    let provenance_summary = json!({
        "schema_version": first_prov.map(|p| p.schema_version.as_str()).unwrap_or(ANALYTICS_SCHEMA_VERSION),
        "app_version": first_prov.map(|p| p.app_version.as_str()).unwrap_or(APP_VERSION),
        "preset_id": preset_id,
        "config_path": config_path,
        "dt": to_finite_json_value(&summary_dt)?,
        "dt_varies": unique_dts.len() > 1,
        "backend": first_prov.map(|p| p.backend.as_str()).unwrap_or(backend_str),
        "annealing": !base_cfg.annealing.is_empty(),
        "canonical_fluctuations": overall_caveats.canonical_fluctuations,
        "non_canonical_runs": overall_caveats.non_canonical_runs,
        "non_canonical_reason": overall_caveats.non_canonical_reason,
        "runs_with_drift": overall_caveats.runs_with_drift,
        "omitted_observables": overall_caveats.omitted_observables,
    });
    #[derive(serde::Serialize)]
    struct SweepConditionSummary<'a> {
        condition_index: usize,
        params: &'a BTreeMap<String, f32>,
        n_seeds: usize,
        run_files: &'a [String],
        caveats: &'a CaveatsSummary,
        observables: &'a BTreeMap<String, EnsembleStats>,
    }

    #[derive(serde::Serialize)]
    struct SweepRunSummary<'a> {
        condition_index: usize,
        seed: u64,
        file: &'a str,
        thermo_file: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        bundle_dir: Option<&'a str>,
        wall_seconds: f64,
    }

    #[derive(serde::Serialize)]
    struct SweepSummary<'a> {
        name: &'a str,
        preset: Option<&'a str>,
        config: Option<&'a str>,
        backend: &'static str,
        steps: u64,
        seeds: &'a [u64],
        fixed_overrides: &'a BTreeMap<String, f32>,
        axes: &'a [SweepAxis],
        total_runs: usize,
        wall_seconds: f64,
        provenance_summary: Value,
        analytics_params: Option<&'a hive_analytics::AnalyticsParams>,
        conditions: Vec<SweepConditionSummary<'a>>,
        runs: Vec<SweepRunSummary<'a>>,
    }

    let sweep_summary = SweepSummary {
        name: &base_cfg.name,
        preset: preset_id,
        config: config_path,
        backend: backend_str,
        steps: args.steps,
        seeds: &seeds,
        fixed_overrides: &fixed_overrides.params,
        axes: &axes,
        total_runs: outcomes.len(),
        wall_seconds: total_wall_secs,
        provenance_summary,
        analytics_params: first_prov.map(|p| &p.analytics_params),
        conditions: conditions
            .iter()
            .enumerate()
            .map(|(idx, params)| SweepConditionSummary {
                condition_index: idx,
                params,
                n_seeds: seed_counts[idx],
                run_files: &condition_files[idx],
                caveats: &condition_caveats[idx],
                observables: &condition_stats[idx],
            })
            .collect(),
        runs: outcomes
            .iter()
            .map(|o| SweepRunSummary {
                condition_index: o.condition_index,
                seed: o.seed,
                file: &o.file_name,
                thermo_file: &o.thermo_file_name,
                bundle_dir: o.bundle_dir.as_deref(),
                wall_seconds: o.wall_secs,
            })
            .collect(),
    };

    let summary_path = stage_dir.join(SWEEP_SUMMARY_FILENAME);
    write_finite_json_pretty(&summary_path, &sweep_summary)?;

    let table_path = stage_dir.join("sweep_table.csv");
    write_sweep_table_csv(
        &table_path,
        &axes,
        &conditions,
        &condition_stats,
        &condition_caveats,
        &seed_counts,
    )?;

    let config_sha256 = loaded.file_path.as_deref().map(sha256_file).transpose()?;
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Sweep,
        name: base_cfg.name.clone(),
        preset: preset_id.map(str::to_string),
        backend: match args.backend {
            BackendChoice::Cpu => "cpu".to_string(),
            BackendChoice::Gpu => "gpu".to_string(),
        },
        seeds: seeds.clone(),
        steps: args.steps,
        units: "reduced".to_string(),
        binary_version: APP_VERSION.to_string(),
        config_sha256,
        parameter_axes: axes
            .iter()
            .map(|a| ParameterAxisRef {
                path: a.path.clone(),
                values: a.values.iter().map(|&v| v as f64).collect(),
            })
            .collect(),
        conditions: conditions
            .iter()
            .enumerate()
            .map(|(idx, params)| ConditionRef {
                condition_index: idx,
                params: params.iter().map(|(k, &v)| (k.clone(), v as f64)).collect(),
                run_files: Some(condition_files[idx].clone()),
                thermo_files: Some(condition_thermo_files[idx].clone()),
                config_file: None,
            })
            .collect(),
        artifacts: StudyArtifacts {
            sweep_summary: Some("sweep_summary.json".to_string()),
            sweep_table: Some("sweep_table.csv".to_string()),
            diagnostics: None,
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::unavailable(),
        openmm_passed: None,
    };
    write_manifest_json(stage_dir, &manifest)?;
    seal_bundle(
        stage_dir,
        &base_cfg.name,
        "Particle/Dance parameter sweep with per-run summaries, thermodynamic series, and ensemble statistics.",
    )?;
    publish_staged_dir(stage_dir, &abs_out_dir, true)?;

    println!(
        "Sweep complete: {} runs in {:.2}s -> {}, {}",
        outcomes.len(),
        total_wall_secs,
        args.out_dir.join(SWEEP_SUMMARY_FILENAME).display(),
        args.out_dir.join("sweep_table.csv").display()
    );
    Ok(())
}
