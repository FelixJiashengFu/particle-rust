//! One run of a sweep, from its configuration to its files.

use hive_analytics::Ensemble;

use super::progress::run_stem;
use super::*;

/// One condition with one seed, and where its results go.
pub(in crate::experiment) struct SweepJob {
    pub(in crate::experiment) condition_index: usize,
    pub(in crate::experiment) seed: u64,
    pub(in crate::experiment) params: BTreeMap<String, f32>,
    pub(in crate::experiment) applied_overrides: BTreeMap<String, f32>,
    pub(in crate::experiment) steps: u64,
    pub(in crate::experiment) out_path: PathBuf,
    pub(in crate::experiment) bundle_dir: Option<PathBuf>,
    pub(in crate::experiment) thermo_csv_path: PathBuf,
    pub(in crate::experiment) materials_csv_path: Option<PathBuf>,
    pub(in crate::experiment) xyz_path: Option<PathBuf>,
}

impl SweepJob {
    pub(in crate::experiment) fn new(
        args: &SweepArgs,
        dir: &Path,
        condition: &Condition,
        seed: u64,
    ) -> Self {
        let index = condition.index;
        let optional = |wanted: bool, name: String| wanted.then(|| dir.join(name));
        Self {
            condition_index: index,
            seed,
            params: condition.params.clone(),
            applied_overrides: condition.overrides.clone(),
            steps: condition.steps,
            out_path: dir.join(sweep_run_filename(index, seed)),
            thermo_csv_path: dir.join(sweep_run_thermo_filename(index, seed)),
            materials_csv_path: optional(
                args.out_materials,
                sweep_run_materials_filename(index, seed),
            ),
            xyz_path: optional(args.out_xyz, sweep_run_xyz_filename(index, seed)),
            bundle_dir: optional(args.out_bundles, run_stem(index, seed)),
        }
    }

    /// Files and directories that the finished run consists of.
    pub(in crate::experiment) fn files(&self) -> impl Iterator<Item = &Path> {
        [Some(&self.out_path), Some(&self.thermo_csv_path)]
            .into_iter()
            .chain([&self.materials_csv_path, &self.xyz_path, &self.bundle_dir].map(Option::as_ref))
            .flatten()
            .map(PathBuf::as_path)
    }
}

/// Canonical name of the thermodynamic series of a run.
pub(in crate::experiment) fn sweep_run_thermo_filename(
    condition_index: usize,
    seed: u64,
) -> String {
    format!("{}_thermo.csv", run_stem(condition_index, seed))
}

pub(in crate::experiment) struct SweepExecContext<'a> {
    pub(in crate::experiment) base_cfg: &'a SimulationConfig,
    pub(in crate::experiment) preset_id: Option<&'a str>,
    pub(in crate::experiment) config_path: Option<&'a str>,
    pub(in crate::experiment) backend: BackendChoice,
    pub(in crate::experiment) include_curves: bool,
    pub(in crate::experiment) xyz_every: Option<u64>,
    pub(in crate::experiment) xyz_include_analytics: bool,
    pub(in crate::experiment) materials_opts: Option<MaterialsOptions>,
    pub(in crate::experiment) analytics: &'a AnalyticsCliArgs,
    pub(in crate::experiment) analysis: &'a AnalysisWindowArgs,
}

/// What the aggregation needs to know about a finished run.
pub(in crate::experiment) struct SweepRunOutcome {
    pub(in crate::experiment) wall_secs: f64,
    pub(in crate::experiment) observables: BTreeMap<String, f64>,
    pub(in crate::experiment) provenance: RunProvenance,
    pub(in crate::experiment) caveats: ExportCaveats,
    pub(in crate::experiment) constant_energy: bool,
}

impl SweepRunOutcome {
    /// Always reads the saved summary, so that it makes no difference whether a run was computed
    /// just now, before an interruption or on another machine.
    pub(in crate::experiment) fn read(summary: &Path) -> Result<Self> {
        // Curves of a densely sampled run can exceed what `compare` accepts for one run.
        let text = read_study_json_bounded_no_follow(summary, "run summary")?;
        let mut summary_json: Value = serde_json::from_str(&text)
            .with_context(|| format!("invalid run summary `{}`", summary.display()))?;
        let observables = extract_numeric_observables(&summary_json);
        let ensemble = &summary_json["statistics"]["thermo"]["ensemble"];
        let constant_energy = *ensemble == serde_json::to_value(Ensemble::Nve)?;
        let mut section = |name: &str| {
            summary_json
                .get_mut(name)
                .map(Value::take)
                .unwrap_or_default()
        };
        Ok(Self {
            wall_secs: section("wall_seconds").as_f64().unwrap_or(0.0),
            observables,
            provenance: serde_json::from_value(section("provenance"))
                .with_context(|| format!("provenance in {}", summary.display()))?,
            caveats: serde_json::from_value(section("caveats"))
                .with_context(|| format!("caveats in {}", summary.display()))?,
            constant_energy,
        })
    }
}

/// Runs `job` and writes all its files.
pub(in crate::experiment) fn execute_sweep_job(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    reusable_gpu: Option<&mut GpuSimulation>,
) -> Result<()> {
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
            steps: job.steps,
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
    write_run_files(ctx, job, &cfg, &run, &bundle)
}

fn write_run_files(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    cfg: &SimulationConfig,
    run: &HeadlessDriverOutput,
    bundle: &AnalyticsExportBundle,
) -> Result<()> {
    if let Some(xyz_path) = &job.xyz_path {
        if run.last_xyz_step != Some(run.final_snap.step) {
            let final_frame_only = ctx.xyz_every.unwrap_or(0) == 0;
            let (ord_ref, cl_ref) = if final_frame_only || ctx.xyz_include_analytics {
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
