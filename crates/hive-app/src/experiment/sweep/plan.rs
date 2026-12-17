use super::super::*;

pub(in crate::experiment) struct SweepJob {
    pub(in crate::experiment) condition_index: usize,
    pub(in crate::experiment) seed: u64,
    pub(in crate::experiment) applied_overrides: BTreeMap<String, f32>,
    pub(in crate::experiment) out_path: PathBuf,
    pub(in crate::experiment) bundle_dir: Option<PathBuf>,
    pub(in crate::experiment) thermo_csv_path: PathBuf,
    pub(in crate::experiment) materials_csv_path: Option<PathBuf>,
}

pub(super) struct SweepPlan {
    pub(super) base_cfg: SimulationConfig,
    pub(super) preset_id: Option<String>,
    pub(super) file_path: Option<PathBuf>,
    pub(super) fixed_overrides: RuntimeOverrides,
    pub(super) axes: Vec<SweepAxis>,
    pub(super) seeds: Vec<u64>,
    pub(super) materials_opts: Option<MaterialsOptions>,
    pub(super) conditions: Vec<BTreeMap<String, f32>>,
    pub(super) max_particle_count: usize,
    pub(super) abs_out_dir: PathBuf,
    pub(super) staging: tempfile::TempDir,
    pub(super) jobs: Vec<SweepJob>,
}

pub(in crate::experiment) fn format_overrides_for_error(
    overrides: &BTreeMap<String, f32>,
) -> String {
    if overrides.is_empty() {
        return "no overrides".to_string();
    }
    overrides
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_sweep_axes(args: &SweepArgs, base_cfg: &SimulationConfig) -> Result<Vec<SweepAxis>> {
    let mut axes = Vec::new();
    let mut seen_axes = BTreeSet::new();
    for spec in &args.params {
        let axis = parse_param_axis(spec, base_cfg)?;
        if !seen_axes.insert(axis.path.clone()) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        axes.push(axis);
    }
    for spec in &args.linspace {
        let axis = parse_linspace_axis(spec, base_cfg)?;
        if !seen_axes.insert(axis.path.clone()) {
            bail!("Duplicate sweep axis for parameter `{}`.", axis.path);
        }
        axes.push(axis);
    }
    Ok(axes)
}

fn validate_condition_configs(
    base_cfg: &SimulationConfig,
    fixed_overrides: &RuntimeOverrides,
    conditions: &[BTreeMap<String, f32>],
) -> Result<(Vec<BTreeMap<String, f32>>, usize)> {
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
    Ok((condition_overrides, max_particle_count))
}

fn prepare_staging_dir(out_dir: &Path) -> Result<(PathBuf, tempfile::TempDir)> {
    let abs_out_dir = std::path::absolute(out_dir)
        .with_context(|| format!("failed to resolve output dir {}", out_dir.display()))?;
    if let Ok(cwd) = std::env::current_dir() {
        let abs_cwd = fs::canonicalize(&cwd)
            .or_else(|_| std::path::absolute(&cwd))
            .unwrap_or(cwd);
        let resolved_out = fs::canonicalize(&abs_out_dir).unwrap_or_else(|_| abs_out_dir.clone());
        if abs_cwd == resolved_out || abs_cwd.starts_with(&resolved_out) {
            bail!(
                "Output directory `{}` cannot be the current working directory or an ancestor of it; choose a new subdirectory instead.",
                out_dir.display()
            );
        }
    }
    let parent = abs_out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Output directory `{}` must have a parent directory.",
                out_dir.display()
            )
        })?;
    validate_output_dir(&abs_out_dir, true)?;
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
    let staging = tempfile::tempdir_in(parent)
        .with_context(|| format!("failed to create staging dir in {}", parent.display()))?;
    Ok((abs_out_dir, staging))
}

fn build_sweep_jobs(
    condition_overrides: Vec<BTreeMap<String, f32>>,
    seeds: &[u64],
    stage_dir: &Path,
    out_materials: bool,
    out_bundles: bool,
    total_jobs: usize,
) -> Vec<SweepJob> {
    let mut jobs = Vec::with_capacity(total_jobs);
    for (cond_idx, applied) in condition_overrides.into_iter().enumerate() {
        for &seed in seeds {
            let out_path = stage_dir.join(sweep_run_filename(cond_idx, seed));
            let thermo_csv_path = stage_dir.join(format!("run_c{cond_idx:03}_s{seed}_thermo.csv"));
            let materials_csv_path =
                out_materials.then(|| stage_dir.join(sweep_run_materials_filename(cond_idx, seed)));
            let bundle_dir =
                out_bundles.then(|| stage_dir.join(format!("run_c{cond_idx:03}_s{seed}")));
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
    jobs
}

pub(super) fn plan_sweep(args: &SweepArgs) -> Result<SweepPlan> {
    if args.source.is_empty() {
        bail!("`sweep` requires either <CONFIG_YML> or --preset <id>.");
    }
    let loaded = args.source.load("01_morse_liquids")?;
    let base_cfg = loaded.config;

    // Validate all --set, --param, --linspace, and seed arguments before launching any simulation.
    let fixed_overrides = parse_and_validate_set_overrides(&args.set, &base_cfg)?;
    let axes = parse_sweep_axes(args, &base_cfg)?;
    let seeds = resolve_seeds(args.seeds.as_deref(), args.seed_count, args.seed_start)?;
    let materials_opts = resolve_materials_options(&base_cfg, &args.materials)?;
    let _ = resolve_analytics_params(&base_cfg, &args.analysis, &args.analytics, materials_opts)?;

    let condition_count = checked_grid_len(&axes)?;
    let total_jobs = checked_total_jobs(condition_count, seeds.len())?;
    let conditions = expand_cartesian_grid(&axes)?;

    // Validate every condition's overridden configuration upfront before creating --out-dir or launching jobs.
    let (condition_overrides, max_particle_count) =
        validate_condition_configs(&base_cfg, &fixed_overrides, &conditions)?;

    let (abs_out_dir, staging) = prepare_staging_dir(&args.out_dir)?;
    let jobs = build_sweep_jobs(
        condition_overrides,
        &seeds,
        staging.path(),
        args.out_materials,
        args.out_bundles,
        total_jobs,
    );

    Ok(SweepPlan {
        base_cfg,
        preset_id: loaded.preset_id,
        file_path: loaded.file_path,
        fixed_overrides,
        axes,
        seeds,
        materials_opts,
        conditions,
        max_particle_count,
        abs_out_dir,
        staging,
        jobs,
    })
}
