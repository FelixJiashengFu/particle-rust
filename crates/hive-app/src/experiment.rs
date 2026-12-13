use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hive_analytics::sweep::{
    self as sweep_schema, sweep_run_filename, sweep_run_materials_filename, SweepCondition,
    SweepManifest, SweepRun, SWEEP_SUMMARY_FILENAME,
};
use hive_analytics::{
    ensemble_stats, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    CachedObservables, EnsembleStats, MaterialsOptions, RunProvenance,
};
use hive_core::{canonicalize_param_path, ensure_valid_config, RuntimeOverrides, SimulationConfig};
use hive_gpu::GpuSimulation;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::cli::{AnalysisWindowArgs, BackendChoice, CompareArgs, SweepArgs};
use crate::config_io::load_config_source;
use crate::export_helpers::{
    resolve_and_save_materials_csv, resolve_materials_options, save_summary_json, APP_VERSION,
};
use crate::headless::{drive_headless_simulation, HeadlessDriverOptions, SimBackend};

/// Maximum number of discrete values allowed on a single sweep axis (`--param` or `--linspace`).
pub const MAX_SWEEP_AXIS_VALUES: usize = 10_000;

/// Maximum number of seeds allowed in a single sweep (`--seeds` or `--seed-count`).
pub const MAX_SWEEP_SEEDS: usize = 10_000;

/// Maximum total number of sweep jobs (Cartesian grid conditions × seeds) allowed in one sweep.
pub const MAX_SWEEP_JOBS: usize = 100_000;

/// Maximum byte size allowed for a single JSON summary or sweep manifest file in `compare`.
pub const MAX_SUMMARY_JSON_BYTES: usize = 16 * 1024 * 1024;

/// One validated parameter sweep axis with its canonical path and ordered values.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepAxis {
    pub path: String,
    pub values: Vec<f32>,
}

fn validate_and_canonicalize_path(
    raw_path: &str,
    sample_value: f32,
    base_cfg: &SimulationConfig,
    flag_desc: &str,
) -> Result<String> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        bail!("Empty parameter path in `{flag_desc}`.");
    }
    let canon = canonicalize_param_path(trimmed, base_cfg).unwrap_or_else(|| trimmed.to_string());
    let mut probe = base_cfg.clone();
    if !probe.set_param_by_path(&canon, sample_value) {
        bail!(
            "Unknown or unsupported parameter path `{trimmed}` in `{flag_desc}`. \
             Expected `simulation.<field>`, `simulation.size.<x|y|z>`, \
             `particles.<species>.<field>`, or `interactions.<force>.<scope>.<param>`."
        );
    }
    Ok(canon)
}

fn parse_finite_f32(raw: &str, context_desc: &str) -> Result<f32> {
    let val: f32 = raw
        .trim()
        .parse()
        .with_context(|| format!("Invalid numeric value `{raw}` in `{context_desc}`"))?;
    if !val.is_finite() {
        bail!("Non-finite numeric value `{raw}` in `{context_desc}`.");
    }
    Ok(val)
}

/// Parses and validates repeatable `--set PATH=VALUE` arguments against `base_cfg`.
pub fn parse_and_validate_set_overrides(
    specs: &[String],
    base_cfg: &SimulationConfig,
) -> Result<RuntimeOverrides> {
    let mut overrides = RuntimeOverrides::default();
    for spec in specs {
        let Some((raw_path, raw_val)) = spec.split_once('=') else {
            bail!("Invalid `--set` argument `{spec}`: expected `PATH=VALUE`.");
        };
        let flag_desc = format!("--set {spec}");
        let val = parse_finite_f32(raw_val, &flag_desc)?;
        let path = validate_and_canonicalize_path(raw_path, val, base_cfg, &flag_desc)?;
        overrides.params.insert(path, val);
    }
    Ok(overrides)
}

/// Parses and validates `--param PATH=V1,V2,...`.
pub fn parse_param_axis(spec: &str, base_cfg: &SimulationConfig) -> Result<SweepAxis> {
    let Some((raw_path, raw_vals)) = spec.split_once('=') else {
        bail!("Invalid `--param` argument `{spec}`: expected `PATH=V1,V2,...`.");
    };
    let flag_desc = format!("--param {spec}");
    let count = raw_vals
        .split(',')
        .filter(|item| !item.trim().is_empty())
        .count();
    if count == 0 {
        bail!("No numeric values provided in `{flag_desc}`.");
    }
    if count > MAX_SWEEP_AXIS_VALUES {
        bail!(
            "`--param` value count ({count}) exceeds maximum allowed per axis ({MAX_SWEEP_AXIS_VALUES}) in `{flag_desc}`."
        );
    }
    let mut values = Vec::with_capacity(count);
    for item in raw_vals.split(',') {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        values.push(parse_finite_f32(trimmed, &flag_desc)?);
    }
    let path = validate_and_canonicalize_path(raw_path, values[0], base_cfg, &flag_desc)?;
    Ok(SweepAxis { path, values })
}

/// Parses and validates `--linspace PATH=START:END:N`.
pub fn parse_linspace_axis(spec: &str, base_cfg: &SimulationConfig) -> Result<SweepAxis> {
    let Some((raw_path, raw_range)) = spec.split_once('=') else {
        bail!("Invalid `--linspace` argument `{spec}`: expected `PATH=START:END:N`.");
    };
    let flag_desc = format!("--linspace {spec}");
    let parts: Vec<&str> = raw_range.split(':').collect();
    if parts.len() != 3 {
        bail!("Invalid `--linspace` range `{raw_range}` in `{flag_desc}`: expected `START:END:N`.");
    }
    let start = parse_finite_f32(parts[0], &flag_desc)?;
    let end = parse_finite_f32(parts[1], &flag_desc)?;
    let count: usize = parts[2]
        .trim()
        .parse()
        .with_context(|| format!("Invalid count `{}` in `{flag_desc}`", parts[2]))?;
    if count == 0 {
        bail!("`--linspace` count N must be >= 1 in `{flag_desc}`.");
    }
    if count > MAX_SWEEP_AXIS_VALUES {
        bail!(
            "`--linspace` count ({count}) exceeds maximum allowed per axis ({MAX_SWEEP_AXIS_VALUES}) in `{flag_desc}`."
        );
    }
    let path = validate_and_canonicalize_path(raw_path, start, base_cfg, &flag_desc)?;
    let values = if count == 1 {
        vec![start]
    } else {
        let denom = (count - 1) as f64;
        (0..count)
            .map(|i| (start as f64 + (end as f64 - start as f64) * (i as f64 / denom)) as f32)
            .collect()
    };
    Ok(SweepAxis { path, values })
}

/// Resolves deterministic PRNG seeds from `--seeds` or `--seed-count` / `--seed-start`.
pub fn resolve_seeds(
    seeds: Option<&[u64]>,
    seed_count: Option<usize>,
    seed_start: u64,
) -> Result<Vec<u64>> {
    if let Some(list) = seeds {
        if list.is_empty() {
            bail!("`--seeds` must contain at least one seed.");
        }
        if list.len() > MAX_SWEEP_SEEDS {
            bail!(
                "`--seeds` count ({}) exceeds maximum allowed seeds ({MAX_SWEEP_SEEDS}).",
                list.len()
            );
        }
        let unique: BTreeSet<_> = list.iter().copied().collect();
        if unique.len() != list.len() {
            bail!(
                "`--seeds` must not contain duplicate seeds (each run needs a unique output file)."
            );
        }
        return Ok(list.to_vec());
    }
    if let Some(n) = seed_count {
        if n == 0 {
            bail!("`--seed-count` must be >= 1.");
        }
        if n > MAX_SWEEP_SEEDS {
            bail!("`--seed-count` ({n}) exceeds maximum allowed seeds ({MAX_SWEEP_SEEDS}).");
        }
        let last_offset =
            u64::try_from(n - 1).context("`--seed-count` exceeds the supported seed range")?;
        seed_start
            .checked_add(last_offset)
            .context("`--seed-start` + `--seed-count` exceeds the u64 seed range")?;
        return Ok((0..n).map(|i| seed_start + i as u64).collect());
    }
    Ok(vec![42])
}

/// Computes the Cartesian grid cardinality using checked arithmetic and enforces `MAX_SWEEP_JOBS`.
fn checked_grid_len(axes: &[SweepAxis]) -> Result<usize> {
    let mut total: usize = 1;
    for axis in axes {
        if axis.values.len() > MAX_SWEEP_AXIS_VALUES {
            bail!(
                "Sweep axis `{}` has {} values, exceeding maximum allowed per axis ({MAX_SWEEP_AXIS_VALUES}).",
                axis.path,
                axis.values.len()
            );
        }
        let Some(next) = total.checked_mul(axis.values.len()) else {
            bail!(
                "Sweep grid size overflows usize while expanding axis `{}` ({} * {}); maximum allowed jobs is {MAX_SWEEP_JOBS}.",
                axis.path,
                total,
                axis.values.len()
            );
        };
        if next > MAX_SWEEP_JOBS {
            bail!(
                "Sweep grid has {next} conditions (at axis `{}`), exceeding maximum allowed jobs ({MAX_SWEEP_JOBS}).",
                axis.path
            );
        }
        total = next;
    }
    Ok(total)
}

/// Computes total sweep jobs (`conditions * seeds`) using checked arithmetic and enforces `MAX_SWEEP_JOBS`.
fn checked_total_jobs(condition_count: usize, seed_count: usize) -> Result<usize> {
    let Some(total) = condition_count.checked_mul(seed_count) else {
        bail!(
            "Total sweep jobs ({condition_count} conditions x {seed_count} seeds) overflows usize; maximum allowed jobs is {MAX_SWEEP_JOBS}."
        );
    };
    if total > MAX_SWEEP_JOBS {
        bail!(
            "Total sweep jobs ({condition_count} conditions x {seed_count} seeds = {total}) exceeds maximum allowed jobs ({MAX_SWEEP_JOBS})."
        );
    }
    Ok(total)
}

/// Expands the deterministic Cartesian product of sweep axes.
pub fn expand_cartesian_grid(axes: &[SweepAxis]) -> Result<Vec<BTreeMap<String, f32>>> {
    checked_grid_len(axes)?;
    let mut grid: Vec<BTreeMap<String, f32>> = vec![BTreeMap::new()];
    for axis in axes {
        let next_len = grid
            .len()
            .checked_mul(axis.values.len())
            .filter(|&n| n <= MAX_SWEEP_JOBS)
            .with_context(|| {
                format!(
                    "Sweep grid size at axis `{}` exceeds maximum allowed jobs ({MAX_SWEEP_JOBS}).",
                    axis.path
                )
            })?;
        let mut next = Vec::with_capacity(next_len);
        for existing in &grid {
            for &val in &axis.values {
                let mut point = existing.clone();
                point.insert(axis.path.clone(), val);
                next.push(point);
            }
        }
        grid = next;
    }
    Ok(grid)
}

fn collect_numeric_leaves(prefix: &str, val: &Value, out: &mut BTreeMap<String, f64>) {
    match val {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if f.is_finite() {
                    out.insert(prefix.to_string(), f);
                }
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                // Skip non-observable metadata keys across summary sections
                if matches!(
                    k.as_str(),
                    "equilibration_discard"
                        | "msd_fit_skip"
                        | "samples_recorded"
                        | "n"
                        | "per_species_msqv"
                        | "size_histogram"
                        | "species_a"
                        | "species_b"
                        | "axis_min"
                        | "axis_length"
                        | "species_a_id"
                        | "species_b_id"
                        | "cutoff"
                        | "axis"
                        | "bins"
                        | "species_count"
                        | "time"
                ) {
                    continue;
                }
                let child = format!("{prefix}.{k}");
                collect_numeric_leaves(&child, v, out);
            }
        }
        _ => {}
    }
}

/// Extracts flat numeric observables from `thermodynamics`, `order_parameters`, `statistics`,
/// `clusters`, `materials`, `density_profile`, `velocity_histogram`, and `order_history` sections
/// of a summary JSON (supporting both schema v2.0.0 and legacy pre-v2.0.0 summaries).
pub fn extract_numeric_observables(summary: &Value) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    for section in [
        "thermodynamics",
        "order_parameters",
        "statistics",
        "clusters",
        "materials",
        "density_profile",
        "velocity_histogram",
        "order_history",
    ] {
        if let Some(val) = summary.get(section) {
            collect_numeric_leaves(section, val, &mut out);
        }
    }
    out
}

struct SweepJob {
    condition_index: usize,
    seed: u64,
    applied_overrides: BTreeMap<String, f32>,
    out_path: PathBuf,
    materials_csv_path: Option<PathBuf>,
}

struct SweepRunOutcome {
    condition_index: usize,
    seed: u64,
    file_name: String,
    wall_secs: f64,
    observables: BTreeMap<String, f64>,
}

fn format_overrides_for_error(overrides: &BTreeMap<String, f32>) -> String {
    if overrides.is_empty() {
        return "no overrides".to_string();
    }
    overrides
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

struct SweepExecContext<'a> {
    base_cfg: &'a SimulationConfig,
    preset_id: Option<&'a str>,
    config_path: Option<&'a str>,
    backend: BackendChoice,
    steps: u64,
    materials_opts: Option<MaterialsOptions>,
    analysis: &'a AnalysisWindowArgs,
}

fn execute_sweep_job(
    ctx: &SweepExecContext<'_>,
    job: &SweepJob,
    reusable_gpu: Option<&mut GpuSimulation>,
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
    export_cfg.params.stats_discard = ctx.analysis.equilibration_discard;
    export_cfg.params.msd_fit_skip = ctx.analysis.msd_fit_skip;
    export_cfg.params.materials = ctx.materials_opts;
    export_cfg.params = export_cfg.params.sanitized();
    export_cfg.include_curves = false;

    let mut sim = match reusable_gpu {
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
            record_order_history: export_cfg.include_curves || ctx.analysis.order_every.is_some(),
            max_heavy_particles: export_cfg.params.max_heavy_particles,
            out_xyz: None,
            xyz_stride: None,
        },
    )?;

    let provenance = RunProvenance::new(
        APP_VERSION,
        job.seed,
        ctx.preset_id.map(str::to_string),
        ctx.config_path.map(str::to_string),
        cfg.simulation.dt,
        backend_label,
        !cfg.annealing.is_empty(),
        overrides,
        export_cfg.params.clone(),
    );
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

    // Stream per-run JSON directly to disk so full snapshots are never retained in RAM.
    bundle.write_summary_json(&job.out_path)?;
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

    Ok(SweepRunOutcome {
        condition_index: job.condition_index,
        seed: job.seed,
        file_name,
        wall_secs: run.wall_secs,
        observables,
    })
}

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    Ok(())
}

fn write_sweep_table_csv(
    path: &Path,
    axes: &[SweepAxis],
    condition_params: &[BTreeMap<String, f32>],
    condition_stats: &[BTreeMap<String, EnsembleStats>],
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
        write!(w, ",{}", axis.path)?;
    }
    write!(w, ",n_seeds")?;
    for key in &obs_keys {
        write!(w, ",{key}_mean,{key}_std,{key}_sem")?;
    }
    writeln!(w)?;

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
                write!(w, ",{:.8},{:.8},{:.8}", st.mean, st.std, st.sem)?;
            } else {
                write!(w, ",,,")?;
            }
        }
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

/// Executes the `sweep` subcommand.
pub fn cmd_sweep(args: SweepArgs) -> Result<()> {
    if args.config.is_none() && args.preset.is_none() {
        bail!("`sweep` requires either <CONFIG_YML> or --preset <id>.");
    }
    let loaded = load_config_source(
        args.config.as_deref(),
        args.preset.as_deref(),
        "01_morse_liquids",
    )?;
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

    fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("failed to create output dir {}", args.out_dir.display()))?;

    let mut jobs = Vec::with_capacity(total_jobs);
    for (cond_idx, applied) in condition_overrides.into_iter().enumerate() {
        for &seed in &seeds {
            let out_path = args.out_dir.join(sweep_run_filename(cond_idx, seed));
            let materials_csv_path = args.out_materials.then(|| {
                args.out_dir
                    .join(sweep_run_materials_filename(cond_idx, seed))
            });
            jobs.push(SweepJob {
                condition_index: cond_idx,
                seed,
                applied_overrides: applied.clone(),
                out_path,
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
        materials_opts,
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
                jobs.iter()
                    .map(|job| execute_sweep_job(&exec_ctx, job, Some(&mut gpu_sim)))
                    .collect::<Result<Vec<_>>>()?
            }
        }
    };

    let total_wall_secs = t_all.elapsed().as_secs_f64();

    // Group outcomes by condition_index and compute ensemble statistics across seeds.
    let mut condition_stats: Vec<BTreeMap<String, EnsembleStats>> =
        Vec::with_capacity(conditions.len());
    let mut condition_files: Vec<Vec<String>> = vec![Vec::new(); conditions.len()];
    let mut seed_counts: Vec<usize> = vec![0; conditions.len()];

    for cond_idx in 0..conditions.len() {
        let mut per_obs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for o in outcomes.iter().filter(|o| o.condition_index == cond_idx) {
            condition_files[cond_idx].push(o.file_name.clone());
            seed_counts[cond_idx] += 1;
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
    }

    let manifest_conditions: Vec<SweepCondition> = conditions
        .iter()
        .enumerate()
        .map(|(idx, params)| {
            let params_map = params
                .iter()
                .map(|(k, &v)| Ok((k.clone(), serde_json::to_value(v)?)))
                .collect::<Result<_>>()?;
            Ok(SweepCondition {
                condition_index: idx,
                params: params_map,
                n_seeds: seed_counts[idx],
                run_files: condition_files[idx].clone(),
                observables: condition_stats[idx].clone(),
            })
        })
        .collect::<Result<_>>()?;

    let manifest_runs: Vec<SweepRun> = outcomes
        .iter()
        .map(|o| SweepRun {
            condition_index: o.condition_index,
            seed: o.seed,
            file: o.file_name.clone(),
            wall_seconds: o.wall_secs,
        })
        .collect();

    let manifest_axes: Vec<sweep_schema::SweepAxis> = axes
        .iter()
        .map(|a| {
            let values = a
                .values
                .iter()
                .map(|&v| Ok(serde_json::to_value(v)?))
                .collect::<Result<_>>()?;
            Ok(sweep_schema::SweepAxis {
                path: a.path.clone(),
                values,
            })
        })
        .collect::<Result<_>>()?;

    let manifest_fixed_overrides = fixed_overrides
        .params
        .iter()
        .map(|(k, &v)| Ok((k.clone(), serde_json::to_value(v)?)))
        .collect::<Result<_>>()?;

    let sweep_summary = serde_json::to_value(SweepManifest {
        name: base_cfg.name.clone(),
        preset: preset_id.map(str::to_owned),
        config: config_path.map(str::to_owned),
        backend: match args.backend {
            BackendChoice::Cpu => "cpu",
            BackendChoice::Gpu => "gpu",
        }
        .to_owned(),
        steps: args.steps,
        seeds,
        fixed_overrides: manifest_fixed_overrides,
        axes: manifest_axes,
        total_runs: outcomes.len(),
        wall_seconds: total_wall_secs,
        conditions: manifest_conditions,
        runs: manifest_runs,
    })?;

    let summary_path = args.out_dir.join(SWEEP_SUMMARY_FILENAME);
    save_summary_json(&summary_path, &sweep_summary)?;

    let table_path = args.out_dir.join("sweep_table.csv");
    write_sweep_table_csv(
        &table_path,
        &axes,
        &conditions,
        &condition_stats,
        &seed_counts,
    )?;

    println!(
        "Sweep complete: {} runs in {:.2}s -> {}, {}",
        outcomes.len(),
        total_wall_secs,
        summary_path.display(),
        table_path.display()
    );
    Ok(())
}

#[derive(Debug)]
struct CompareInputFile {
    path: PathBuf,
    required: bool,
}

/// Reads a JSON summary or sweep manifest file from disk while enforcing `MAX_SUMMARY_JSON_BYTES`,
/// rejecting non-regular files and oversized inputs without exhausting memory.
fn read_json_file_bounded(path: &Path, label: &str) -> Result<String> {
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to inspect {label} JSON `{}`", path.display()))?;
    if !meta.is_file() {
        bail!("{label} JSON `{}` is not a regular file.", path.display());
    }
    let file = File::open(path)
        .with_context(|| format!("failed to open {label} JSON `{}`", path.display()))?;
    if !file
        .metadata()
        .with_context(|| format!("failed to inspect {label} JSON `{}`", path.display()))?
        .is_file()
    {
        bail!("{label} JSON `{}` is not a regular file.", path.display());
    }
    let mut buf = Vec::new();
    let limit = (MAX_SUMMARY_JSON_BYTES as u64).saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {label} JSON `{}`", path.display()))?;
    if buf.len() > MAX_SUMMARY_JSON_BYTES {
        bail!(
            "{label} JSON `{}` exceeds maximum allowed size of {} bytes.",
            path.display(),
            MAX_SUMMARY_JSON_BYTES
        );
    }
    String::from_utf8(buf)
        .with_context(|| format!("{label} JSON `{}` is not valid UTF-8", path.display()))
}

fn resolve_directory_summary_files(
    dir: &Path,
    label: &str,
    condition: Option<usize>,
    pool: bool,
) -> Result<Vec<CompareInputFile>> {
    let manifest_path = dir.join(SWEEP_SUMMARY_FILENAME);
    if !manifest_path.try_exists()? {
        if let Some(idx) = condition {
            bail!("{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.", dir.display());
        }
        let mut files = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path.is_file()
                && path.extension().is_some_and(|ext| ext == "json")
                && path.file_name().is_some_and(|name| name != "manifest.json")
            {
                files.push(CompareInputFile {
                    path,
                    required: false,
                });
            }
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        return Ok(files);
    }

    let manifest_text = read_json_file_bounded(&manifest_path, &format!("{label} sweep manifest"))?;
    let manifest: SweepManifest = serde_json::from_str(&manifest_text).with_context(|| {
        format!(
            "Invalid {label} sweep manifest `{}`",
            manifest_path.display()
        )
    })?;
    let mut ids = BTreeSet::new();
    for cond in &manifest.conditions {
        if !ids.insert(cond.condition_index) {
            bail!(
                "Duplicate {label} condition {} in `{}`.",
                cond.condition_index,
                manifest_path.display()
            );
        }
    }
    let available = || {
        manifest
            .conditions
            .iter()
            .map(|c| {
                let params = c
                    .params
                    .iter()
                    .map(|(k, v)| format!("{k}={v}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                if params.is_empty() {
                    c.condition_index.to_string()
                } else {
                    format!("{} ({params})", c.condition_index)
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    if ids.is_empty() {
        bail!(
            "{label} sweep manifest `{}` contains no conditions.",
            manifest_path.display()
        );
    }
    if let Some(id) = condition {
        if !ids.contains(&id) {
            bail!(
                "{label} condition {id} not found in `{}`. Available conditions: [{}].",
                manifest_path.display(),
                available()
            );
        }
    } else if ids.len() > 1 && !pool {
        bail!("{label} directory `{}` contains a multi-condition sweep. Available conditions: [{}]. Specify `--baseline-condition <INDEX>` / `--against-condition <INDEX>` or pass `--pool-conditions`.", dir.display(), available());
    }
    let canonical_dir = dir.canonicalize()?;
    let mut files = Vec::new();
    for cond in manifest
        .conditions
        .iter()
        .filter(|c| condition.is_none_or(|id| id == c.condition_index))
    {
        if cond.run_files.is_empty() {
            bail!(
                "{label} condition {} in `{}` has no run files.",
                cond.condition_index,
                dir.display()
            );
        }
        for name in &cond.run_files {
            let name = Path::new(name);
            if name.components().any(|c| {
                !matches!(
                    c,
                    std::path::Component::Normal(_) | std::path::Component::CurDir
                )
            }) {
                bail!(
                    "{label} condition {} references a path outside its sweep directory: `{}`.",
                    cond.condition_index,
                    name.display()
                );
            }
            let path = dir.join(name);
            let canonical = path.canonicalize().with_context(|| {
                format!(
                    "{label} condition {} references missing run file `{}`.",
                    cond.condition_index,
                    path.display()
                )
            })?;
            if !canonical.starts_with(&canonical_dir) || !canonical.is_file() {
                bail!("{label} condition {} must reference a run file inside its sweep directory: `{}`.", cond.condition_index, path.display());
            }
            files.push(CompareInputFile {
                path,
                required: true,
            });
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

fn resolve_summary_json_files(
    inputs: &[PathBuf],
    label: &str,
    condition: Option<usize>,
    pool: bool,
) -> Result<Vec<CompareInputFile>> {
    let mut files = Vec::new();
    for path in inputs {
        let meta = fs::metadata(path)
            .with_context(|| format!("failed to inspect {label} input `{}`", path.display()))?;
        if meta.is_dir() {
            files.extend(resolve_directory_summary_files(
                path, label, condition, pool,
            )?);
        } else if meta.is_file() {
            if let Some(idx) = condition {
                bail!("{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, but `{}` is a file.", path.display());
            }
            files.push(CompareInputFile {
                path: path.clone(),
                required: true,
            });
        } else {
            bail!(
                "{label} input `{}` is not a regular file or directory.",
                path.display()
            );
        }
    }
    Ok(files)
}

/// Extracts finite, non-negative blocked SEMs from `statistics.thermo.<metric>.sem`
/// keyed by the corresponding thermodynamic mean observable `statistics.thermo.<metric>.mean`.
fn extract_blocked_thermo_sems(summary: &Value) -> BTreeMap<String, f64> {
    let mut out = BTreeMap::new();
    let Some(thermo) = summary
        .get("statistics")
        .and_then(|s| s.get("thermo"))
        .and_then(Value::as_object)
    else {
        return out;
    };
    for (metric, stats) in thermo {
        let Some(obj) = stats.as_object() else {
            continue;
        };
        let has_finite_mean = obj
            .get("mean")
            .and_then(Value::as_f64)
            .is_some_and(f64::is_finite);
        if !has_finite_mean {
            continue;
        }
        if let Some(sem) = obj.get("sem").and_then(Value::as_f64) {
            if sem.is_finite() && sem >= 0.0 {
                out.insert(format!("statistics.thermo.{metric}.mean"), sem);
            }
        }
    }
    out
}

struct EnsembleInput {
    files: Vec<PathBuf>,
    observables: BTreeMap<String, Vec<f64>>,
    blocked_sems: BTreeMap<String, Vec<f64>>,
}

fn load_ensemble_observables(files: Vec<CompareInputFile>, label: &str) -> Result<EnsembleInput> {
    let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut blocked_sems: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut valid_files = Vec::new();
    let mut seen = BTreeSet::new();
    for CompareInputFile { path, required } in files {
        let text = read_json_file_bounded(&path, label)?;
        let val: Value = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {label} JSON `{}`", path.display()))?;
        if !val.get("thermodynamics").is_some_and(Value::is_object) {
            if required || val.get("thermodynamics").is_some() {
                bail!(
                    "Invalid {label} run summary `{}`: expected a thermodynamics object.",
                    path.display()
                );
            }
            continue;
        }
        if !seen.insert(path.canonicalize()?) {
            bail!("Duplicate {label} run file `{}`.", path.display());
        }
        let observables = extract_numeric_observables(&val);
        if observables.is_empty() {
            bail!(
                "Invalid {label} run summary `{}`: no numeric observables.",
                path.display()
            );
        }
        valid_files.push(path);
        for (k, v) in observables {
            acc.entry(k).or_default().push(v);
        }
        for (k, sem) in extract_blocked_thermo_sems(&val) {
            blocked_sems.entry(k).or_default().push(sem);
        }
    }
    if valid_files.is_empty() {
        bail!("No valid run summary JSON files (containing `thermodynamics`) found for {label}.");
    }
    Ok(EnsembleInput {
        files: valid_files,
        observables: acc,
        blocked_sems,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum SemSource {
    Ensemble,
    BlockedSingleRun,
    Unavailable,
}

impl SemSource {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ensemble => "ensemble",
            Self::BlockedSingleRun => "blocked_single_run",
            Self::Unavailable => "unavailable",
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
struct ComparisonStats {
    n: usize,
    mean: f64,
    std: f64,
    sem: Option<f64>,
    min: f64,
    max: f64,
}

impl ComparisonStats {
    fn from_runs(stats: EnsembleStats, blocked: Option<&[f64]>) -> (Self, SemSource) {
        let (sem, source) = if stats.n > 1 {
            (Some(stats.sem), SemSource::Ensemble)
        } else if let Some([sem]) = blocked {
            (Some(*sem), SemSource::BlockedSingleRun)
        } else {
            (None, SemSource::Unavailable)
        };
        (
            Self {
                n: stats.n,
                mean: stats.mean,
                std: stats.std,
                min: stats.min,
                max: stats.max,
                sem,
            },
            source,
        )
    }
}

#[derive(Debug, Clone)]
struct ObservableComparison {
    observable: String,
    baseline: ComparisonStats,
    candidate: ComparisonStats,
    delta: f64,
    rel_delta: Option<f64>,
    combined_sem: Option<f64>,
    z_score: Option<f64>,
    baseline_sem_source: SemSource,
    candidate_sem_source: SemSource,
}

impl ObservableComparison {
    fn sem_source(&self) -> &'static str {
        if self.baseline_sem_source == self.candidate_sem_source {
            self.baseline_sem_source.as_str()
        } else {
            "mixed"
        }
    }
}

fn format_optional(value: Option<f64>, decimals: usize) -> String {
    value
        .map(|v| {
            if v != 0.0 && v.abs() < 10f64.powi(-(decimals as i32)) {
                format!("{v:.decimals$e}")
            } else {
                format!("{v:.decimals$}")
            }
        })
        .unwrap_or_default()
}

fn write_compare_csv(path: &Path, rows: &[ObservableComparison]) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source"
    )?;
    for r in rows {
        let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
        let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
        writeln!(
            w,
            "{},{},{:.8},{:.8},{},{},{:.8},{:.8},{},{:.8},{},{},{},{},{},{}",
            r.observable,
            r.baseline.n,
            r.baseline.mean,
            r.baseline.std,
            format_optional(r.baseline.sem, 8),
            r.candidate.n,
            r.candidate.mean,
            r.candidate.std,
            format_optional(r.candidate.sem, 8),
            r.delta,
            rel,
            format_optional(r.combined_sem, 8),
            z,
            r.sem_source(),
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str()
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Executes the `compare` subcommand.
pub fn cmd_compare(args: CompareArgs) -> Result<()> {
    let base_files = resolve_summary_json_files(
        &args.baseline,
        "baseline",
        args.baseline_condition,
        args.pool_conditions,
    )?;
    let cand_files = resolve_summary_json_files(
        &args.against,
        "candidate",
        args.against_condition,
        args.pool_conditions,
    )?;

    let EnsembleInput {
        files: base_files,
        observables: base_obs,
        blocked_sems: base_blocked_sems,
    } = load_ensemble_observables(base_files, "baseline")?;
    let EnsembleInput {
        files: cand_files,
        observables: cand_obs,
        blocked_sems: cand_blocked_sems,
    } = load_ensemble_observables(cand_files, "candidate")?;

    let mut rows = Vec::new();
    for (key, b_vals) in &base_obs {
        let Some(c_vals) = cand_obs.get(key) else {
            continue;
        };
        let (Some(b_st), Some(c_st)) = (ensemble_stats(b_vals), ensemble_stats(c_vals)) else {
            continue;
        };
        if ![b_st.mean, b_st.std, c_st.mean, c_st.std]
            .iter()
            .all(|v| v.is_finite())
        {
            bail!("Comparison statistics overflow for observable `{key}`.");
        }
        let (b_st, baseline_sem_source) =
            ComparisonStats::from_runs(b_st, base_blocked_sems.get(key).map(Vec::as_slice));
        let (c_st, candidate_sem_source) =
            ComparisonStats::from_runs(c_st, cand_blocked_sems.get(key).map(Vec::as_slice));
        let delta = c_st.mean - b_st.mean;
        let rel_delta = if b_st.mean.abs() > 1e-12 {
            Some(delta / b_st.mean.abs())
        } else {
            None
        };
        let combined_sem = b_st.sem.zip(c_st.sem).map(|(a, b)| a.hypot(b));
        let z_score = combined_sem.filter(|&v| v > 0.0).map(|v| delta / v);
        if !delta.is_finite()
            || [rel_delta, combined_sem, z_score]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            bail!("Comparison statistics overflow for observable `{key}`.");
        }
        rows.push(ObservableComparison {
            observable: key.clone(),
            baseline: b_st,
            candidate: c_st,
            delta,
            rel_delta,
            combined_sem,
            z_score,
            baseline_sem_source,
            candidate_sem_source,
        });
    }

    if rows.is_empty() {
        bail!("No shared numeric observables found between baseline and candidate summaries.");
    }

    println!(
        "Comparing baseline (n={}) vs candidate (n={}) across {} shared observables:",
        base_files.len(),
        cand_files.len(),
        rows.len()
    );
    println!(
        "{:<42} {:>22} {:>22} {:>13} {:>10} {:>12} {:>10} {:<18}",
        "OBSERVABLE",
        "BASELINE (mean±sem)",
        "CANDIDATE (mean±sem)",
        "DELTA",
        "REL %",
        "COMB SEM",
        "Z-SCORE",
        "SEM SRC (base/cand)"
    );
    println!("{}", "-".repeat(156));
    for r in &rows {
        let base_str = format!(
            "{:.4} ± {}",
            r.baseline.mean,
            r.baseline
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into())
        );
        let cand_str = format!(
            "{:.4} ± {}",
            r.candidate.mean,
            r.candidate
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into())
        );
        let rel_str = match r.rel_delta {
            Some(v) => format!("{:+.2}%", v * 100.0),
            None => "n/a".to_string(),
        };
        let z_str = match r.z_score {
            Some(v) => format!("{v:+.2}"),
            None => "n/a".to_string(),
        };
        println!(
            "{:<42} {:>22} {:>22} {:>+13.4} {:>10} {:>12} {:>10} {}",
            r.observable,
            base_str,
            cand_str,
            r.delta,
            rel_str,
            r.combined_sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "n/a".into()),
            z_str,
            format_args!(
                "{}/{}",
                r.baseline_sem_source.as_str(),
                r.candidate_sem_source.as_str()
            )
        );
    }

    if let Some(json_path) = &args.out_json {
        let obs_json: Vec<Value> = rows
            .iter()
            .map(|r| {
                json!({
                    "observable": r.observable,
                    "baseline": r.baseline,
                    "candidate": r.candidate,
                    "delta": r.delta,
                    "rel_delta": r.rel_delta,
                    "combined_sem": r.combined_sem,
                    "z_score": r.z_score,
                    "sem_source": r.sem_source(),
                    "baseline_sem_source": r.baseline_sem_source,
                    "candidate_sem_source": r.candidate_sem_source,
                })
            })
            .collect();
        let report = json!({
            "baseline_files": base_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "candidate_files": cand_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "baseline_count": base_files.len(),
            "candidate_count": cand_files.len(),
            "observables": obs_json,
        });
        save_summary_json(json_path, &report)?;
        println!("Wrote Comparison JSON: {}", json_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        write_compare_csv(csv_path, &rows)?;
        println!("Wrote Comparison CSV: {}", csv_path.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn seed_sequences_are_unique_and_do_not_overflow() {
        assert!(super::resolve_seeds(Some(&[7, 7]), None, 1).is_err());
        assert!(super::resolve_seeds(None, Some(2), u64::MAX).is_err());
        assert_eq!(
            super::resolve_seeds(None, Some(1), u64::MAX).unwrap(),
            vec![u64::MAX]
        );
        assert_eq!(
            super::resolve_seeds(None, Some(2), u64::MAX - 1).unwrap(),
            vec![u64::MAX - 1, u64::MAX]
        );
        assert_eq!(
            super::resolve_seeds(Some(&[9, 2]), None, 1).unwrap(),
            vec![9, 2]
        );
    }
    use super::*;
    use hive_core::{find_preset, parse_yaml_config};

    #[test]
    fn validate_set_overrides_accepts_valid_and_rejects_unknown() {
        let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
        let overrides = parse_and_validate_set_overrides(
            &[
                "interactions.stillinger_weber.Si-Si-Si.lambda=30".to_string(),
                "simulation.targetVelocity=2.5".to_string(),
                "simulation.count=64".to_string(),
            ],
            &cfg,
        )
        .expect("valid overrides");
        let applied = cfg.apply_overrides(&overrides);
        assert_eq!(applied.simulation.count, 64);
        assert!((applied.simulation.target_velocity - 2.5).abs() < 1e-5);
        assert!(
            (applied
                .get_param_by_path("interactions.stillinger_weber.Si-Si-Si.lambda")
                .unwrap()
                - 30.0)
                .abs()
                < 1e-5
        );

        let err =
            parse_and_validate_set_overrides(&["interactions.unknown.path=1.0".to_string()], &cfg)
                .unwrap_err();
        assert!(err
            .to_string()
            .contains("Unknown or unsupported parameter path"));
    }

    #[test]
    fn linspace_and_cartesian_product_are_deterministic() {
        let cfg = parse_yaml_config(find_preset("06_stillinger_weber_3d").unwrap().yaml).unwrap();
        let a1 = parse_linspace_axis(
            "interactions.stillinger_weber.Si-Si-Si.lambda=10:30:3",
            &cfg,
        )
        .expect("linspace");
        assert_eq!(a1.values, vec![10.0, 20.0, 30.0]);
        let a2 = parse_param_axis("simulation.targetVelocity=0.5,1.5", &cfg).expect("param");
        let grid = expand_cartesian_grid(&[a1, a2]).expect("cartesian grid");
        assert_eq!(grid.len(), 6);
        assert_eq!(
            grid[0].get("interactions.stillinger_weber.Si-Si-Si.lambda"),
            Some(&10.0)
        );
        assert_eq!(grid[0].get("simulation.targetVelocity"), Some(&0.5));
        assert_eq!(
            grid[5].get("interactions.stillinger_weber.Si-Si-Si.lambda"),
            Some(&30.0)
        );
        assert_eq!(grid[5].get("simulation.targetVelocity"), Some(&1.5));
    }

    #[test]
    fn sweep_and_compare_end_to_end_cpu() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_compare_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");
        let base_dir = tmp_root.join("base");
        let cand_dir = tmp_root.join("cand");
        let diff_json = tmp_root.join("diff.json");
        let diff_csv = tmp_root.join("diff.csv");

        // 2 values x 2 seeds = 4 runs on CPU
        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec!["simulation.targetVelocity=1.0,4.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 20,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep");

        assert!(sweep_dir.join("run_c000_s1.json").is_file());
        assert!(sweep_dir.join("run_c000_s2.json").is_file());
        assert!(sweep_dir.join("run_c001_s1.json").is_file());
        assert!(sweep_dir.join("run_c001_s2.json").is_file());
        assert!(sweep_dir.join("sweep_summary.json").is_file());
        assert!(sweep_dir.join("sweep_table.csv").is_file());

        let summary_val: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("sweep_summary.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(summary_val["total_runs"], 4);
        assert_eq!(summary_val["conditions"].as_array().unwrap().len(), 2);
        let cond0_obs = summary_val["conditions"][0]["observables"]
            .as_object()
            .unwrap();
        for expected_obs in [
            "statistics.diffusion.d",
            "statistics.diffusion.alpha",
            "density_profile.segregation",
            "velocity_histogram.mean_speed",
            "velocity_histogram.rms_speed",
            "order_history.latest.value",
            "order_parameters.psi6_local_mean",
            "order_parameters.mean_neighbors",
        ] {
            assert!(
                cond0_obs.contains_key(expected_obs),
                "sweep_summary.json missing observable `{expected_obs}`"
            );
        }

        let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
        let csv_lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(csv_lines.len(), 3); // header + 2 conditions
        let header_cols: Vec<&str> = csv_lines[0].split(',').collect();
        let row0_cols: Vec<&str> = csv_lines[1].split(',').collect();
        for expected_col in [
            "statistics.diffusion.d_mean",
            "statistics.diffusion.alpha_mean",
            "density_profile.segregation_mean",
            "velocity_histogram.mean_speed_mean",
            "velocity_histogram.rms_speed_mean",
            "order_history.latest.value_mean",
        ] {
            let col_idx = header_cols
                .iter()
                .position(|&h| h == expected_col)
                .unwrap_or_else(|| panic!("sweep_table.csv missing column `{expected_col}`"));
            assert!(
                !row0_cols[col_idx].is_empty(),
                "sweep_table.csv column `{expected_col}` should be non-empty"
            );
        }

        // Copy condition 0 runs to base_dir and condition 1 runs to cand_dir, then run compare
        fs::create_dir_all(&base_dir).unwrap();
        fs::create_dir_all(&cand_dir).unwrap();
        fs::copy(
            sweep_dir.join("run_c000_s1.json"),
            base_dir.join("run_c000_s1.json"),
        )
        .unwrap();
        fs::copy(
            sweep_dir.join("run_c000_s2.json"),
            base_dir.join("run_c000_s2.json"),
        )
        .unwrap();
        fs::copy(
            sweep_dir.join("run_c001_s1.json"),
            cand_dir.join("run_c001_s1.json"),
        )
        .unwrap();
        fs::copy(
            sweep_dir.join("run_c001_s2.json"),
            cand_dir.join("run_c001_s2.json"),
        )
        .unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![base_dir],
            against: vec![cand_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(diff_json.clone()),
            out_csv: Some(diff_csv.clone()),
        })
        .expect("cmd_compare");

        let cmp_val: Value =
            serde_json::from_str(&fs::read_to_string(&diff_json).unwrap()).unwrap();
        assert_eq!(cmp_val["baseline_count"], 2);
        assert_eq!(cmp_val["candidate_count"], 2);
        let obs = cmp_val["observables"].as_array().unwrap();
        let obs_names: BTreeSet<&str> = obs
            .iter()
            .filter_map(|o| o["observable"].as_str())
            .collect();
        for required in [
            "thermodynamics.temperature",
            "statistics.diffusion.d",
            "density_profile.segregation",
            "velocity_histogram.mean_speed",
            "velocity_histogram.rms_speed",
            "order_history.latest.value",
            "order_parameters.psi4_global",
            "order_parameters.psi6_global",
            "order_parameters.q4_global",
            "order_parameters.q6_global",
            "order_parameters.psi4_local_mean",
            "order_parameters.psi6_local_mean",
            "order_parameters.q4_local_mean",
            "order_parameters.q6_local_mean",
            "order_parameters.cutoff_used",
            "order_parameters.qualified_fraction",
            "order_parameters.mean_neighbors",
            "materials.pair_count",
        ] {
            assert!(
                obs_names.contains(required),
                "compare missing observable `{required}`"
            );
        }
        for forbidden in [
            "density_profile.axis",
            "density_profile.bins",
            "density_profile.species_count",
            "velocity_histogram.bins",
            "order_history.latest.time",
            "statistics.msd_fit_skip",
            "statistics.equilibration_discard",
            "materials.species_a",
            "materials.species_b",
            "materials.axis_min",
            "materials.axis_length",
            "materials.species_a_id",
            "materials.species_b_id",
            "materials.cutoff",
            "materials.bins",
        ] {
            assert!(
                !obs_names.contains(forbidden),
                "compare should exclude non-observable metadata `{forbidden}`"
            );
        }
        assert!(diff_csv.is_file());

        // Multi-condition sweep directory without condition flags must fail fast with condition list.
        let unpooled_err = cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .unwrap_err();
        let unpooled_msg = unpooled_err.to_string();
        assert!(
            unpooled_msg.contains("0")
                && unpooled_msg.contains("1")
                && unpooled_msg.contains("--baseline-condition")
                && unpooled_msg.contains("--against-condition")
                && unpooled_msg.contains("--pool-conditions"),
            "unexpected multi-condition rejection message: {unpooled_msg}"
        );

        // Selecting condition 0 vs condition 1 directly on sweep_dir must match manually separated dirs.
        let cond_diff_json = tmp_root.join("cond_diff.json");
        let cond_diff_csv = tmp_root.join("cond_diff.csv");
        cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: Some(0),
            against_condition: Some(1),
            pool_conditions: false,
            out_json: Some(cond_diff_json.clone()),
            out_csv: Some(cond_diff_csv.clone()),
        })
        .expect("cmd_compare with --baseline-condition 0 --against-condition 1");
        let cond_cmp_val: Value =
            serde_json::from_str(&fs::read_to_string(&cond_diff_json).unwrap()).unwrap();
        assert_eq!(cond_cmp_val["baseline_count"], 2);
        assert_eq!(cond_cmp_val["candidate_count"], 2);
        assert_eq!(cond_cmp_val["observables"], cmp_val["observables"]);
        for row in cond_cmp_val["observables"].as_array().unwrap() {
            assert_eq!(row["sem_source"], "ensemble");
        }
        assert!(cond_diff_csv.is_file());
        let cond_csv_text = fs::read_to_string(&cond_diff_csv).unwrap();
        assert!(
            cond_csv_text
                .lines()
                .next()
                .unwrap()
                .ends_with(",sem_source,baseline_sem_source,candidate_sem_source"),
            "CSV header should include sem_source"
        );
        assert!(cond_csv_text.contains("density_profile.segregation,"));
        assert!(cond_csv_text.contains("velocity_histogram.mean_speed,"));
        assert!(cond_csv_text.contains("velocity_histogram.rms_speed,"));
        assert!(cond_csv_text.contains("order_history.latest.value,"));

        // Invalid condition index must fail with available condition indices.
        let bad_cond_err = cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: Some(9),
            against_condition: Some(1),
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .unwrap_err();
        let bad_cond_msg = bad_cond_err.to_string();
        assert!(
            bad_cond_msg.contains("9") && bad_cond_msg.contains("0") && bad_cond_msg.contains("1"),
            "unexpected invalid condition error: {bad_cond_msg}"
        );

        // Explicit --pool-conditions allows pooling all runs in a multi-condition sweep directory.
        let pooled_json = tmp_root.join("pooled_diff.json");
        cmd_compare(CompareArgs {
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: true,
            out_json: Some(pooled_json.clone()),
            out_csv: None,
        })
        .expect("cmd_compare with --pool-conditions");
        let pooled_val: Value =
            serde_json::from_str(&fs::read_to_string(&pooled_json).unwrap()).unwrap();
        assert_eq!(pooled_val["baseline_count"], 4);
        assert_eq!(pooled_val["candidate_count"], 4);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_oled_populates_materials_columns_and_per_run_csv() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_oled_materials_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=64".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 20,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: true,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("oled sweep");

        assert!(sweep_dir.join("run_c000_s1_materials.csv").is_file());
        assert!(sweep_dir.join("run_c000_s2_materials.csv").is_file());

        let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
        let header = csv_text.lines().next().unwrap();
        assert!(
            header.contains("materials.pair_count_mean"),
            "expected materials.pair_count_mean in sweep_table.csv header: {header}"
        );
        assert!(
            header.contains("materials.coordination_a_mean"),
            "expected materials.coordination_a_mean in sweep_table.csv header: {header}"
        );
        assert!(
            header.contains("materials.overlap_mean"),
            "expected materials.overlap_mean in sweep_table.csv header: {header}"
        );

        let summary_val: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("sweep_summary.json")).unwrap(),
        )
        .unwrap();
        let obs = &summary_val["conditions"][0]["observables"];
        assert!(obs["materials.pair_count"]["mean"].is_number());
        assert!(obs["materials.coordination_a"]["mean"].is_number());
        assert!(obs["materials.overlap"]["mean"].is_number());

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_out_materials_computes_on_demand_above_heavy_particle_guard() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_large_materials_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=20001".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 0,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: true,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("large-system sweep with --out-materials should succeed");

        let mat_csv = sweep_dir.join("run_c000_s1_materials.csv");
        assert!(
            mat_csv.is_file(),
            "expected on-demand materials CSV at {}",
            mat_csv.display()
        );
        let csv_text = fs::read_to_string(&mat_csv).expect("read materials CSV");
        assert!(
            csv_text.lines().count() > 1,
            "expected non-empty materials CSV, got: {csv_text}"
        );

        let run_summary: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("run_c000_s1.json")).expect("read run summary"),
        )
        .expect("parse run summary");
        assert!(
            run_summary["materials"].is_null(),
            "summary.json materials should remain omitted above DEFAULT_MAX_HEAVY_PARTICLES"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_out_materials_propagates_morphology_error_with_context() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_materials_err_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        let err = cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=15000".to_string()],
            seeds: Some(vec![7]),
            seed_count: None,
            seed_start: 1,
            steps: 0,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: true,
            materials: crate::cli::MaterialsCliArgs {
                materials_cutoff: Some(100.0),
                ..Default::default()
            },
            analysis: AnalysisWindowArgs::default(),
        })
        .expect_err("sweep should fail when materials_morphology exceeds MAX_CANDIDATES");

        let full_msg = format!("{err:#}");
        assert!(
            full_msg.contains("condition 0"),
            "expected condition index in error: {full_msg}"
        );
        assert!(
            full_msg.contains("seed 7"),
            "expected seed in error: {full_msg}"
        );
        assert!(
            full_msg.contains("run_c000_s7_materials.csv"),
            "expected target CSV path in error: {full_msg}"
        );
        assert!(
            full_msg.contains("25 million"),
            "expected materials_morphology cause in error: {full_msg}"
        );
        assert!(!sweep_dir.join("run_c000_s7_materials.csv").exists());

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn run_and_sweep_produce_identical_v2_summaries_on_oled_host_guest() {
        use crate::cli::RunArgs;
        use crate::headless::cmd_run;
        use hive_analytics::ANALYTICS_SCHEMA_VERSION;

        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_run_vs_sweep_parity_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let run_dir = tmp_root.join("run_bundle");
        let sweep_dir = tmp_root.join("sweep_out");
        let cmp_json = tmp_root.join("cmp.json");

        let analysis = AnalysisWindowArgs {
            thermo_every: Some(2),
            order_every: None,
            equilibration_discard: 0.25,
            msd_fit_skip: 0.35,
        };

        cmd_run(RunArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
            steps: 40,
            backend: BackendChoice::Cpu,
            seed: 42,
            out_xyz: None,
            out_csv: None,
            out_json: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_dir: Some(run_dir.clone()),
            include_curves: false,
            render_png: None,
            width: 320,
            height: 240,
            xyz_every: None,
            set: vec!["simulation.count=48".to_string()],
            analysis: analysis.clone(),
            materials: Default::default(),
        })
        .expect("cmd_run");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("18_oled_host_guest".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=48".to_string()],
            seeds: Some(vec![42]),
            seed_count: None,
            seed_start: 1,
            steps: 40,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis,
        })
        .expect("cmd_sweep");

        let mut run_val: Value =
            serde_json::from_str(&fs::read_to_string(run_dir.join("summary.json")).unwrap())
                .unwrap();
        let mut sweep_val: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s42.json")).unwrap())
                .unwrap();

        assert_eq!(run_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
        assert_eq!(sweep_val["schema_version"], ANALYTICS_SCHEMA_VERSION);
        assert_eq!(
            sweep_val["provenance"]["analytics_params"]["stats_discard"],
            0.25
        );
        assert_eq!(
            sweep_val["provenance"]["analytics_params"]["msd_fit_skip"],
            0.35
        );
        assert_eq!(
            run_val["statistics"]["diffusion"],
            sweep_val["statistics"]["diffusion"]
        );
        assert_eq!(
            run_val["density_profile"]["segregation"],
            sweep_val["density_profile"]["segregation"]
        );
        assert_eq!(
            run_val["statistics"]["thermo"]["temperature"]["sem"],
            sweep_val["statistics"]["thermo"]["temperature"]["sem"]
        );
        assert_eq!(run_val["order_parameters"], sweep_val["order_parameters"]);
        assert_eq!(sweep_val["order_parameters"].as_object().unwrap().len(), 11);

        assert_eq!(run_val["order_history"]["samples_recorded"], 21);
        assert_eq!(sweep_val["order_history"]["samples_recorded"], 1);
        assert_eq!(
            run_val["order_history"]["latest"],
            sweep_val["order_history"]["latest"]
        );
        assert_eq!(
            run_val["order_history"]["metric"],
            sweep_val["order_history"]["metric"]
        );

        // Aside from wall_seconds timing and order_history.samples_recorded (run --out-dir
        // exports order_history.csv while summary-only sweep records only the final sample),
        // the entire v2.0.0 summary JSON matches identically.
        run_val["wall_seconds"] = Value::Null;
        sweep_val["wall_seconds"] = Value::Null;
        assert!(run_val["order_history"]["stats"].is_object());
        assert!(sweep_val["order_history"]["stats"].is_null());
        run_val["order_history"]["stats"] = Value::Null;
        run_val["order_history"]["samples_recorded"] = Value::Null;
        sweep_val["order_history"]["samples_recorded"] = Value::Null;
        assert_eq!(run_val, sweep_val);

        fs::write(run_dir.join("metadata.json"), "{}").unwrap();
        // Comparing a `run --out-dir` bundle directory (which contains manifest.json) against
        // a `sweep` directory (which contains sweep_summary.json) must count 1 run each.
        cmd_compare(CompareArgs {
            baseline: vec![run_dir],
            against: vec![sweep_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(cmp_json.clone()),
            out_csv: None,
        })
        .expect("cmd_compare bundle vs sweep");
        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&cmp_json).unwrap()).unwrap();
        assert_eq!(cmp_val["baseline_count"], 1);
        assert_eq!(cmp_val["baseline_files"].as_array().unwrap().len(), 1);
        assert_eq!(cmp_val["candidate_count"], 1);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_maintains_backward_compatibility_with_legacy_summary_json() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_legacy_compare_compat_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let legacy_path = tmp_root.join("legacy.json");
        let v2_path = tmp_root.join("v2.json");
        let out_json = tmp_root.join("diff.json");

        let legacy = json!({
            "name": "legacy_run",
            "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
            "order_parameters": { "psi6_global": 0.25 },
            "statistics": { "number_density": 0.4, "equilibration_discard": 0.2, "msd_fit_skip": 0.3 },
            "clusters": { "num_clusters": 2 }
        });
        let v2 = json!({
            "schema_version": "2.0.0",
            "name": "v2_run",
            "thermodynamics": { "temperature": 1.5, "pressure": 0.7 },
            "order_parameters": { "psi6_global": 0.35, "psi6_local_mean": 0.4 },
            "density_profile": { "axis": 0, "bins": 40, "segregation": 0.2, "species_count": 2 },
            "velocity_histogram": { "mean_speed": 1.2, "rms_speed": 1.4, "bins": 32 },
            "order_history": { "metric": "psi6", "samples_recorded": 5, "latest": { "time": 1.0, "value": 0.35 } },
            "statistics": { "number_density": 0.4, "equilibration_discard": 0.2, "msd_fit_skip": 0.3 },
            "clusters": { "num_clusters": 3 }
        });

        fs::write(&legacy_path, serde_json::to_string_pretty(&legacy).unwrap()).unwrap();
        fs::write(&v2_path, serde_json::to_string_pretty(&v2).unwrap()).unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![legacy_path],
            against: vec![v2_path],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(out_json.clone()),
            out_csv: None,
        })
        .expect("compare legacy vs v2");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let obs_names: BTreeSet<&str> = cmp_val["observables"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|o| o["observable"].as_str())
            .collect();
        assert!(obs_names.contains("thermodynamics.temperature"));
        assert!(obs_names.contains("order_parameters.psi6_global"));
        assert!(obs_names.contains("clusters.num_clusters"));
        assert!(!obs_names.contains("statistics.msd_fit_skip"));

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn sweep_rejects_invalid_set_and_param_overrides_without_panicking() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_invalid_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);

        // 1. --set simulation.count above MAX_PARTICLE_COUNT
        let count_dir = tmp_root.join("invalid_count");
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,

            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=1000001".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: count_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        let err_chain = format!("{err:#}");
        assert!(
            err_chain.contains("condition 0") && err_chain.contains("simulation.count=1000001"),
            "unexpected error for invalid count: {err_chain}"
        );
        assert!(
            !count_dir.exists(),
            "output directory should not be created when upfront validation fails"
        );

        // 2. --set simulation.dT=-1
        let dt_dir = tmp_root.join("invalid_dt");
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,

            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.dT=-1".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: dt_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        let err_chain = format!("{err:#}");
        assert!(
            err_chain.contains("condition 0") && err_chain.contains("simulation.dT=-1"),
            "unexpected error for invalid dT: {err_chain}"
        );
        assert!(
            !dt_dir.exists(),
            "output directory should not be created when upfront validation fails"
        );

        // 3. --param simulation.dT=0.01,-1 (valid first value, invalid second value)
        let param_dir = tmp_root.join("invalid_param_dt");
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,

            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec!["simulation.dT=0.01,-1".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: param_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        let err_chain = format!("{err:#}");
        assert!(
            err_chain.contains("condition 1") && err_chain.contains("simulation.dT=-1"),
            "unexpected error for invalid param sweep: {err_chain}"
        );
        assert!(
            !param_dir.exists(),
            "output directory should not be created or partially populated when a later condition fails"
        );

        // 4. Defense in depth: execute_sweep_job directly rejects invalid config without panicking
        let base_cfg = parse_yaml_config(find_preset("01_morse_liquids").unwrap().yaml).unwrap();
        let mut bad_overrides = BTreeMap::new();
        bad_overrides.insert("simulation.count".to_string(), 1_000_001.0);
        let job = SweepJob {
            materials_csv_path: None,

            condition_index: 0,
            seed: 1,
            applied_overrides: bad_overrides,
            out_path: tmp_root.join("direct_job.json"),
        };
        let job_err = execute_sweep_job(
            &SweepExecContext {
                base_cfg: &base_cfg,
                preset_id: Some("01_morse_liquids"),
                config_path: None,
                backend: BackendChoice::Cpu,
                steps: 1,
                materials_opts: None,
                analysis: &AnalysisWindowArgs::default(),
            },
            &job,
            None,
        )
        .err()
        .expect("execute_sweep_job should reject invalid config");
        let job_err_chain = format!("{job_err:#}");
        assert!(
            job_err_chain.contains("condition 0")
                && job_err_chain.contains("simulation.count=1000001"),
            "unexpected execute_sweep_job error: {job_err_chain}"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn oversized_axis_and_seed_counts_are_rejected_before_allocation() {
        let cfg = parse_yaml_config(find_preset("01_morse_liquids").unwrap().yaml).unwrap();

        let over_axis = MAX_SWEEP_AXIS_VALUES + 1;
        let linspace_err =
            parse_linspace_axis(&format!("simulation.targetVelocity=1:2:{over_axis}"), &cfg)
                .unwrap_err();
        assert!(linspace_err.to_string().contains(&over_axis.to_string()));
        assert!(linspace_err
            .to_string()
            .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

        let max_usize_err = parse_linspace_axis(
            &format!("simulation.targetVelocity=1:2:{}", usize::MAX),
            &cfg,
        )
        .unwrap_err();
        assert!(max_usize_err
            .to_string()
            .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

        let oversized_param_vals = std::iter::repeat_n("1.0", over_axis)
            .collect::<Vec<_>>()
            .join(",");
        let param_err = parse_param_axis(
            &format!("simulation.targetVelocity={oversized_param_vals}"),
            &cfg,
        )
        .unwrap_err();
        assert!(param_err.to_string().contains(&over_axis.to_string()));
        assert!(param_err
            .to_string()
            .contains(&MAX_SWEEP_AXIS_VALUES.to_string()));

        let over_seeds = MAX_SWEEP_SEEDS + 1;
        let seed_count_err = resolve_seeds(None, Some(over_seeds), 1).unwrap_err();
        assert!(seed_count_err.to_string().contains(&over_seeds.to_string()));
        assert!(seed_count_err
            .to_string()
            .contains(&MAX_SWEEP_SEEDS.to_string()));

        let seed_max_err = resolve_seeds(None, Some(usize::MAX), 1).unwrap_err();
        assert!(seed_max_err
            .to_string()
            .contains(&MAX_SWEEP_SEEDS.to_string()));

        let oversized_seed_list: Vec<u64> = (0..over_seeds as u64).collect();
        let seeds_list_err = resolve_seeds(Some(&oversized_seed_list), None, 1).unwrap_err();
        assert!(seeds_list_err.to_string().contains(&over_seeds.to_string()));
        assert!(seeds_list_err
            .to_string()
            .contains(&MAX_SWEEP_SEEDS.to_string()));
    }

    #[test]
    fn cartesian_grid_and_total_jobs_enforce_checked_limits() {
        let a1 = SweepAxis {
            path: "simulation.targetVelocity".to_string(),
            values: vec![1.0; 1_000],
        };
        let a2 = SweepAxis {
            path: "simulation.dT".to_string(),
            values: vec![0.001; 1_000],
        };
        let a3 = SweepAxis {
            path: "simulation.size.x".to_string(),
            values: vec![10.0; 1_000],
        };
        let grid_err = expand_cartesian_grid(&[a1, a2, a3]).unwrap_err();
        assert!(grid_err.to_string().contains(&MAX_SWEEP_JOBS.to_string()));

        let overflow_err = checked_total_jobs(usize::MAX, 2).unwrap_err();
        assert!(overflow_err.to_string().contains("overflows usize"));

        let over_jobs_err = checked_total_jobs(1_000, 101).unwrap_err();
        assert!(over_jobs_err.to_string().contains("101000"));
        assert!(over_jobs_err
            .to_string()
            .contains(&MAX_SWEEP_JOBS.to_string()));
    }

    #[test]
    fn cmd_sweep_rejects_oversized_jobs_without_creating_out_dir() {
        let out_dir = std::env::temp_dir().join(format!(
            "hive_app_oversized_sweep_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&out_dir);

        // 1_000 conditions x 101 seeds = 101_000 > MAX_SWEEP_JOBS (100_000)
        let err = cmd_sweep(SweepArgs {
            materials: Default::default(),
            out_materials: false,

            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec!["simulation.targetVelocity=1:2:1000".to_string()],
            set: vec![],
            seeds: None,
            seed_count: Some(101),
            seed_start: 1,
            steps: 1,
            backend: BackendChoice::Cpu,
            out_dir: out_dir.clone(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();

        assert!(err.to_string().contains(&MAX_SWEEP_JOBS.to_string()));
        assert!(
            !out_dir.exists(),
            "rejected sweep must not create output directory"
        );
    }

    #[test]
    fn sweep_overrides_persist_over_annealing_schedule() {
        let tmp_root =
            std::env::temp_dir().join(format!("hive_app_sweep_anneal_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();
        let cfg_path = tmp_root.join("anneal.yml");
        let sweep_dir = tmp_root.join("sweep");
        let yaml = r#"
simulation:
  count: 48
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: { width: 32, height: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, distribution: 1 }
annealing:
  - name: quench
    durationSteps: 200
    startTargetV2: 0.1
    endTargetV2: 0.05
    strength: 10.0
    enabled: true
"#;
        fs::write(&cfg_path, yaml).unwrap();

        cmd_sweep(SweepArgs {
            config: Some(cfg_path),
            preset: None,
            params: vec!["simulation.target_velocity=0.2,6.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=24".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            analysis: AnalysisWindowArgs::default(),
            steps: 80,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
        })
        .expect("cmd_sweep with annealing overrides");

        let cold: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
                .unwrap();
        let hot: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c001_s1.json")).unwrap())
                .unwrap();
        assert_eq!(cold["particle_count"], 24);
        assert_eq!(hot["particle_count"], 24);
        let t_cold = cold["thermodynamics"]["temperature"].as_f64().unwrap();
        let t_hot = hot["thermodynamics"]["temperature"].as_f64().unwrap();
        assert!(
            t_hot > t_cold + 1.5,
            "expected sweep target_velocity override to persist over annealing: t_cold={t_cold}, t_hot={t_hot}"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn execute_sweep_job_skips_dbscan_above_20k_particles() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_20k_guard_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let yaml = r#"
simulation:
  count: 20001
  minGridSize: 10.0
  dT: 0.001
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: { width: 200, height: 200 }
particles:
  A: { color: "38bdf8", radius: 0.5, distribution: 1 }
"#;
        let cfg = parse_yaml_config(yaml).expect("valid 20001-particle config");
        let out_path = tmp_root.join("run_c000_s1.json");
        let job = SweepJob {
            condition_index: 0,
            seed: 1,
            applied_overrides: BTreeMap::new(),
            out_path: out_path.clone(),
            materials_csv_path: None,
        };

        let outcome = execute_sweep_job(
            &SweepExecContext {
                base_cfg: &cfg,
                preset_id: None,
                config_path: None,
                backend: BackendChoice::Cpu,
                steps: 0,
                materials_opts: None,
                analysis: &AnalysisWindowArgs::default(),
            },
            &job,
            None,
        )
        .expect("execute_sweep_job should succeed above 20,000 particles");

        let summary: Value =
            serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).expect("valid JSON");
        assert_eq!(summary["particle_count"], 20_001);
        assert!(
            summary["clusters"].is_null(),
            "clusters must be omitted/null above 20,000 particles, got: {}",
            summary["clusters"]
        );
        let omitted = summary["caveats"]["omitted_observables"]
            .as_array()
            .expect("omitted_observables array");
        assert!(
            omitted.iter().any(|v| v.as_str() == Some("clusters")),
            "expected 'clusters' in caveats.omitted_observables, got: {omitted:?}"
        );
        assert!(
            !outcome
                .observables
                .keys()
                .any(|k| k.starts_with("clusters.")),
            "no clusters.* observables should be extracted when DBSCAN is skipped"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_single_run_uses_blocked_sem_fallback_and_validates_sems() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_compare_blocked_sem_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let run_a_path = tmp_root.join("run_a.json");
        let run_b_path = tmp_root.join("run_b.json");
        let out_json = tmp_root.join("single_diff.json");
        let out_csv = tmp_root.join("single_diff.csv");

        let run_a = json!({
            "schema_version": "2.0.0",
            "name": "run_a",
            "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
            "density_profile": { "axis": 0, "bins": 32, "segregation": 0.15, "species_count": 2 },
            "velocity_histogram": { "mean_speed": 1.1, "rms_speed": 1.3, "bins": 24 },
            "order_history": { "metric": "psi6", "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.42 } },
            "statistics": {
                "number_density": 0.5,
                "thermo": {
                    "temperature": { "n": 20, "mean": 1.0, "std": 0.2, "sem": 0.03 },
                    "pressure": { "n": 20, "mean": 0.5, "std": 0.1, "sem": -0.05 }
                }
            }
        });
        let run_b = json!({
            "schema_version": "2.0.0",
            "name": "run_b",
            "thermodynamics": { "temperature": 1.6, "pressure": 0.9 },
            "density_profile": { "axis": 0, "bins": 32, "segregation": 0.35, "species_count": 2 },
            "velocity_histogram": { "mean_speed": 1.5, "rms_speed": 1.8, "bins": 24 },
            "order_history": { "metric": "psi6", "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.61 } },
            "statistics": {
                "number_density": 0.5,
                "thermo": {
                    "temperature": { "n": 20, "mean": 1.6, "std": 0.25, "sem": 0.04 },
                    "pressure": { "n": 20, "mean": 0.9, "std": 0.12, "sem": -0.02 }
                }
            }
        });

        fs::write(&run_a_path, serde_json::to_string_pretty(&run_a).unwrap()).unwrap();
        fs::write(&run_b_path, serde_json::to_string_pretty(&run_b).unwrap()).unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![run_a_path.clone()],
            against: vec![run_b_path.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(out_json.clone()),
            out_csv: Some(out_csv.clone()),
        })
        .expect("compare two single v2.0.0 runs");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let obs = cmp_val["observables"].as_array().unwrap();

        let temp_row = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.temperature.mean")
            .expect("temperature mean row");
        assert_eq!(temp_row["sem_source"], "blocked_single_run");
        assert!((temp_row["baseline"]["sem"].as_f64().unwrap() - 0.03).abs() < 1e-12);
        assert!((temp_row["candidate"]["sem"].as_f64().unwrap() - 0.04).abs() < 1e-12);
        // combined_sem = sqrt(0.03^2 + 0.04^2) = 0.05; delta = 0.6; z_score = 12.0
        assert!((temp_row["combined_sem"].as_f64().unwrap() - 0.05).abs() < 1e-12);
        assert!((temp_row["z_score"].as_f64().unwrap() - 12.0).abs() < 1e-9);

        // Negative blocked SEMs must not be substituted.
        let pressure_row = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.pressure.mean")
            .expect("pressure mean row");
        assert_eq!(pressure_row["sem_source"], "unavailable");
        assert!(pressure_row["combined_sem"].is_null());
        assert!(pressure_row["z_score"].is_null());

        // Single-run observables without a blocked SEM have unavailable uncertainty.
        for key in [
            "density_profile.segregation",
            "velocity_histogram.mean_speed",
            "velocity_histogram.rms_speed",
            "order_history.latest.value",
        ] {
            let row = obs
                .iter()
                .find(|o| o["observable"] == key)
                .unwrap_or_else(|| panic!("missing observable `{key}`"));
            assert_eq!(row["sem_source"], "unavailable");
        }

        // CSV output must carry sem_source and computed z_score for temperature mean.
        let csv_text = fs::read_to_string(&out_csv).unwrap();
        let temp_csv_line = csv_text
            .lines()
            .find(|l| l.starts_with("statistics.thermo.temperature.mean,"))
            .expect("temperature mean CSV line");
        assert!(
            temp_csv_line.ends_with(
                ",0.05000000,12.000000,blocked_single_run,blocked_single_run,blocked_single_run"
            ),
            "unexpected temperature mean CSV row: {temp_csv_line}"
        );

        // The sides can use different uncertainty estimators. Missing uncertainty on
        // one side must never turn the other side's SEM into a comparison z-score.
        let compare = |against: Vec<PathBuf>| {
            cmd_compare(CompareArgs {
                baseline: vec![run_a_path.clone()],
                against,
                baseline_condition: None,
                against_condition: None,
                pool_conditions: false,
                out_json: Some(out_json.clone()),
                out_csv: None,
            })
            .unwrap();
            let report: Value = serde_json::from_slice(&fs::read(&out_json).unwrap()).unwrap();
            report["observables"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["observable"] == "statistics.thermo.temperature.mean")
                .unwrap()
                .clone()
        };
        let change_sem = |sem: Value| {
            let mut run = run_b.clone();
            run["statistics"]["thermo"]["temperature"]["sem"] = sem;
            fs::write(&run_b_path, serde_json::to_vec(&run).unwrap()).unwrap();
        };
        change_sem(Value::Null);
        let missing = compare(vec![run_b_path.clone()]);
        assert_eq!(missing["baseline_sem_source"], "blocked_single_run");
        assert_eq!(missing["candidate_sem_source"], "unavailable");
        assert_eq!(missing["sem_source"], "mixed");
        assert!(missing["candidate"]["sem"].is_null());
        assert!(missing["combined_sem"].is_null());
        assert!(missing["z_score"].is_null());
        change_sem(json!(0.0));
        let zero = compare(vec![run_b_path.clone()]);
        assert_eq!(zero["candidate"]["sem"], 0.0);
        assert_eq!(zero["combined_sem"], 0.03);
        assert_eq!(zero["candidate_sem_source"], "blocked_single_run");
        let other = tmp_root.join("replicate.json");
        let mut replicate = run_b.clone();
        replicate["statistics"]["thermo"]["temperature"]["mean"] = json!(2.0);
        fs::write(&other, serde_json::to_vec(&replicate).unwrap()).unwrap();
        let mixed = compare(vec![run_b_path.clone(), other]);
        assert_eq!(mixed["candidate_sem_source"], "ensemble");
        assert_eq!(mixed["baseline_sem_source"], "blocked_single_run");
        assert_eq!(mixed["sem_source"], "mixed");
        assert!((mixed["candidate"]["sem"].as_f64().unwrap() - 0.2).abs() < 1e-10);

        // Requesting a condition index on an explicit file must error clearly.
        let file_cond_err = cmd_compare(CompareArgs {
            baseline: vec![run_a_path],
            against: vec![run_b_path],
            baseline_condition: Some(0),
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .unwrap_err();
        assert!(file_cond_err
            .to_string()
            .contains("requires a sweep directory"));

        let _ = fs::remove_dir_all(&tmp_root);
    }
    #[test]
    fn sweep_manifest_is_authoritative_and_confined_to_its_directory() {
        let root =
            std::env::temp_dir().join(format!("hive_compare_manifest_{}", std::process::id()));
        let dir = root.join("sweep");
        fs::create_dir_all(&dir).unwrap();
        let manifest = dir.join("sweep_summary.json");
        let run = br#"{"thermodynamics":{"temperature":1.2}}"#;
        fs::write(dir.join("valid.json"), run).unwrap();
        fs::write(dir.join("stale.json"), run).unwrap();
        fs::write(dir.join("metadata.json"), b"{}").unwrap();
        fs::write(root.join("external.json"), run).unwrap();
        let load = |conditions: Value, selected: Option<usize>| {
            fs::write(
                &manifest,
                serde_json::to_vec(&json!({"conditions":conditions})).unwrap(),
            )
            .unwrap();
            let files =
                resolve_summary_json_files(std::slice::from_ref(&dir), "baseline", selected, true)?;
            load_ensemble_observables(files, "baseline")
        };
        let valid = json!({"condition_index":2,"run_files":["valid.json"]});
        assert_eq!(
            load(json!([valid]), None).unwrap().files,
            vec![dir.join("valid.json")]
        );
        let second = json!({"condition_index":4,"run_files":["stale.json"]});
        assert_eq!(
            load(json!([valid, second]), Some(4)).unwrap().files,
            vec![dir.join("stale.json")]
        );
        assert_eq!(load(json!([valid, second]), None).unwrap().files.len(), 2);
        for malformed in [
            Value::Null,
            json!([]),
            json!([valid, valid]),
            json!([{"condition_index":2}]),
            json!([{"condition_index":2,"run_files":[]}]),
            json!([{"condition_index":2,"run_files":["missing.json"]}]),
            json!([{"condition_index":2,"run_files":["metadata.json"]}]),
            json!([{"condition_index":2,"run_files":["valid.json","./valid.json"]}]),
            json!([{"condition_index":2,"run_files":["../external.json"]}]),
            json!([{"condition_index":2,"run_files":[root.join("external.json")]}]),
        ] {
            assert!(load(malformed, None).is_err());
        }
        #[cfg(unix)]
        {
            let link = dir.join("external-link.json");
            std::os::unix::fs::symlink(root.join("external.json"), &link).unwrap();
            assert!(load(
                json!([{"condition_index":2,"run_files":["external-link.json"]}]),
                None
            )
            .is_err());
        }
        fs::remove_dir_all(root).unwrap();
    }

    fn headless_gpu_available() -> bool {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        hive_gpu::engine::request_headless_adapter(&instance).is_ok()
    }

    fn observable_parity_tol(key: &str, expected: f64) -> f64 {
        // Spatial-grid scatter uses atomicAdd across workgroups, so f32 force/energy
        // summation order can vary by a few ULPs between GPU runs. Slope observables
        // (*.drift) divide energy deltas by short simulation times, amplifying that
        // ULP noise by ~1/T.
        if key.ends_with(".drift") {
            1e-3 + 1e-3 * expected.abs()
        } else {
            1e-4 + 1e-4 * expected.abs()
        }
    }

    #[test]
    fn cmd_sweep_gpu_reused_matches_fresh_runs_across_conditions_and_seeds() {
        if !headless_gpu_available() {
            eprintln!("Skipping GPU sweep parity test: no headless GPU adapter available");
            return;
        }
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_gpu_sweep_parity_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");
        let fresh_dir = tmp_root.join("fresh");
        fs::create_dir_all(&fresh_dir).unwrap();

        let cfg_path = tmp_root.join("morse.yml");
        let yaml = r#"
name: "GPU Sweep Parity Test"
simulation:
  count: 32
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 2.0
  targetVelocityStrength: 4.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  initTemperature: 1.5
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 5.0, a: 1.2, re: 2.5 }
"#;
        fs::write(&cfg_path, yaml).unwrap();
        let base_cfg = parse_yaml_config(yaml).expect("valid yaml");

        let seeds = vec![10u64, 20, 30];
        let steps = 8u64;
        cmd_sweep(SweepArgs {
            config: Some(cfg_path.clone()),
            preset: None,
            params: vec!["simulation.count=32,72".to_string()],
            linspace: vec![],
            set: vec!["simulation.target_velocity=3.0".to_string()],
            seeds: Some(seeds.clone()),
            seed_count: None,
            seed_start: 1,
            analysis: AnalysisWindowArgs::default(),
            steps,
            backend: BackendChoice::Gpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
        })
        .expect("GPU cmd_sweep should succeed");

        let materials_opts = resolve_materials_options(&base_cfg, &Default::default()).unwrap();
        let exec_ctx = SweepExecContext {
            base_cfg: &base_cfg,
            preset_id: None,
            config_path: cfg_path.to_str(),
            backend: BackendChoice::Gpu,
            steps,
            materials_opts,
            analysis: &AnalysisWindowArgs::default(),
        };

        for (cond_idx, count) in [32.0f32, 72.0].iter().enumerate() {
            let mut applied = BTreeMap::new();
            applied.insert("simulation.count".to_string(), *count);
            applied.insert("simulation.target_velocity".to_string(), 3.0);

            for &seed in &seeds {
                let fresh_out = fresh_dir.join(format!("fresh_c{cond_idx:03}_s{seed}.json"));
                let job = SweepJob {
                    condition_index: cond_idx,
                    seed,
                    applied_overrides: applied.clone(),
                    out_path: fresh_out.clone(),
                    materials_csv_path: None,
                };
                // Passing None forces a fresh GpuSimulation::new_headless run via SimBackend::try_new.
                let fresh_outcome =
                    execute_sweep_job(&exec_ctx, &job, None).expect("fresh GPU sweep job");

                let reused_json: Value = serde_json::from_str(
                    &fs::read_to_string(sweep_dir.join(format!("run_c{cond_idx:03}_s{seed}.json")))
                        .unwrap(),
                )
                .unwrap();
                let fresh_json: Value =
                    serde_json::from_str(&fs::read_to_string(&fresh_out).unwrap()).unwrap();

                assert_eq!(reused_json["particle_count"], fresh_json["particle_count"]);
                let reused_obs = extract_numeric_observables(&reused_json);
                assert_eq!(
                    reused_obs.keys().collect::<Vec<_>>(),
                    fresh_outcome.observables.keys().collect::<Vec<_>>(),
                    "observable keys mismatch for cond={cond_idx} seed={seed}"
                );
                for (k, &expected) in &fresh_outcome.observables {
                    let actual = reused_obs[k];
                    let tol = observable_parity_tol(k, expected);
                    assert!(
                        (actual - expected).abs() <= tol,
                        "observable `{k}` mismatch for cond={cond_idx} seed={seed}: reused={actual} vs fresh={expected}"
                    );
                }
            }
        }

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn execute_sweep_job_gpu_reuse_does_not_leak_overrides_between_conditions() {
        if !headless_gpu_available() {
            eprintln!("Skipping GPU override-leak test: no headless GPU adapter available");
            return;
        }
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_gpu_sweep_override_leak_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let yaml = r#"
name: "GPU Override Leak Regression"
simulation:
  count: 40
  minGridSize: 8.0
  dT: 0.002
  maxVelocity: 25.0
  maxForce: 5000.0
  targetVelocity: 1.0
  targetVelocityStrength: 5.0
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: berendsen
  initTemperature: 1.0
  size: { width: 32, height: 32, depth: 32 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 1 }
interactions:
  morse:
    A-A: { De: 3.0, a: 1.2, re: 2.5 }
"#;
        let base_cfg = parse_yaml_config(yaml).expect("valid yaml");
        let exec_ctx = SweepExecContext {
            base_cfg: &base_cfg,
            preset_id: None,
            config_path: None,
            backend: BackendChoice::Gpu,
            steps: 10,
            materials_opts: None,
            analysis: &AnalysisWindowArgs::default(),
        };

        let mut gpu =
            GpuSimulation::new_headless_with_capacity(&base_cfg, 1, 40).expect("GPU headless init");

        // Condition 0 applies strong overrides.
        let mut cond0_overrides = BTreeMap::new();
        cond0_overrides.insert("simulation.target_velocity".to_string(), 7.0);
        cond0_overrides.insert("interactions.morse.A-A.De".to_string(), 20.0);
        let job0 = SweepJob {
            condition_index: 0,
            seed: 5,
            applied_overrides: cond0_overrides,
            out_path: tmp_root.join("reused_c000_s5.json"),
            materials_csv_path: None,
        };
        execute_sweep_job(&exec_ctx, &job0, Some(&mut gpu)).expect("reused cond0");

        // Condition 1 has no overrides; must match a fresh run with no overrides.
        let job1_reused = SweepJob {
            condition_index: 1,
            seed: 9,
            applied_overrides: BTreeMap::new(),
            out_path: tmp_root.join("reused_c001_s9.json"),
            materials_csv_path: None,
        };
        let reused_outcome =
            execute_sweep_job(&exec_ctx, &job1_reused, Some(&mut gpu)).expect("reused cond1");

        let job1_fresh = SweepJob {
            condition_index: 1,
            seed: 9,
            applied_overrides: BTreeMap::new(),
            out_path: tmp_root.join("fresh_c001_s9.json"),
            materials_csv_path: None,
        };
        let fresh_outcome = execute_sweep_job(&exec_ctx, &job1_fresh, None).expect("fresh cond1");

        assert_eq!(
            reused_outcome.observables.keys().collect::<Vec<_>>(),
            fresh_outcome.observables.keys().collect::<Vec<_>>()
        );
        for (k, &expected) in &fresh_outcome.observables {
            let actual = reused_outcome.observables[k];
            let tol = observable_parity_tol(k, expected);
            assert!(
                (actual - expected).abs() <= tol,
                "observable `{k}` mismatch after cond0 overrides: reused={actual} vs fresh={expected}"
            );
        }

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn run_out_json_and_sweep_order_history_stats_parity() {
        use crate::cli::RunArgs;
        use crate::headless::cmd_run;

        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_order_stats_parity_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();
        let run_json = tmp_root.join("run_summary.json");
        let sweep_dir = tmp_root.join("sweep_out");

        let analysis = AnalysisWindowArgs {
            thermo_every: Some(2),
            order_every: Some(4),
            equilibration_discard: 0.25,
            msd_fit_skip: 0.35,
        };

        cmd_run(RunArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            steps: 64,
            backend: BackendChoice::Cpu,
            seed: 42,
            out_xyz: None,
            out_csv: None,
            out_json: Some(run_json.clone()),
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
            out_dir: None,
            include_curves: false,
            render_png: None,
            width: 320,
            height: 240,
            xyz_every: None,
            set: vec!["simulation.count=48".to_string()],
            analysis: analysis.clone(),
            materials: Default::default(),
        })
        .expect("cmd_run --out-json");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=48".to_string()],
            seeds: Some(vec![42]),
            seed_count: None,
            seed_start: 1,
            steps: 64,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis,
        })
        .expect("cmd_sweep");

        let mut run_val: Value =
            serde_json::from_str(&fs::read_to_string(&run_json).unwrap()).unwrap();
        let mut sweep_run_val: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s42.json")).unwrap())
                .unwrap();

        // 64 steps with --order-every 4 -> 17 samples (0, 4, ..., 64).
        assert_eq!(run_val["order_history"]["samples_recorded"], 17);
        assert!(run_val["order_history"]["stats"].is_object());
        run_val["wall_seconds"] = Value::Null;
        sweep_run_val["wall_seconds"] = Value::Null;
        assert_eq!(run_val, sweep_run_val);

        // Verify order_history.stats.* observables propagate into sweep_summary.json and sweep_table.csv.
        let sweep_summary: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("sweep_summary.json")).unwrap(),
        )
        .unwrap();
        let obs = &sweep_summary["conditions"][0]["observables"];
        for key in [
            "order_history.stats.mean",
            "order_history.stats.std",
            "order_history.stats.sem",
            "order_history.stats.inefficiency",
            "order_history.stats.drift",
        ] {
            assert!(
                obs[key]["mean"].as_f64().is_some_and(|v| v.is_finite()),
                "expected finite sweep observable {key}"
            );
        }
        let table_csv = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
        assert!(table_csv.contains("order_history.stats.mean_mean"));
        assert!(table_csv.contains("order_history.stats.sem_mean"));

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn execute_sweep_job_records_single_final_order_sample_without_curves() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_order_gate_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let analysis = AnalysisWindowArgs {
            thermo_every: Some(1),
            ..AnalysisWindowArgs::default()
        };

        for (label, is_3d, order_key) in [("2d", false, "psi6_global"), ("3d", true, "q6_global")] {
            let size_yaml = if is_3d {
                "{ width: 20, height: 20, depth: 20 }"
            } else {
                "{ width: 20, height: 20 }"
            };
            let yaml = format!(
                r#"
simulation:
  count: 32
  minGridSize: 5.0
  dT: 0.005
  maxVelocity: 25.0
  maxForce: 5000.0
  threeDimensions: {is_3d}
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  targetVelocity: 0.5
  targetVelocityStrength: 0.0
  initTemperature: 0.5
  size: {size_yaml}
particles:
  A: {{ color: "38bdf8", radius: 0.5, distribution: 1 }}
"#
            );
            let cfg = parse_yaml_config(&yaml).expect("valid test config");
            let out_path = tmp_root.join(format!("run_{label}.json"));
            let job = SweepJob {
                condition_index: 0,
                seed: 7,
                applied_overrides: BTreeMap::new(),
                out_path: out_path.clone(),
                materials_csv_path: None,
            };

            let outcome = execute_sweep_job(
                &SweepExecContext {
                    base_cfg: &cfg,
                    preset_id: None,
                    config_path: None,
                    backend: BackendChoice::Cpu,
                    steps: 20,
                    materials_opts: None,
                    analysis: &analysis,
                },
                &job,
                None,
            )
            .expect("execute_sweep_job should succeed");

            let summary: Value =
                serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).expect("valid JSON");
            assert_eq!(
                summary["order_history"]["samples_recorded"], 1,
                "{label}: sweep job with include_curves=false must record only 1 final order sample"
            );
            assert!(
                summary["curves"].is_null(),
                "{label}: sweep job should not embed curves"
            );

            let latest_val = summary["order_history"]["latest"]["value"]
                .as_f64()
                .expect("order_history.latest.value");
            let order_param_val = summary["order_parameters"][order_key]
                .as_f64()
                .expect("order_parameters primary scalar");
            assert!(latest_val.is_finite());
            assert!(
                (latest_val - order_param_val).abs() <= 1e-6,
                "{label}: order_history.latest.value ({latest_val}) should match order_parameters.{order_key} ({order_param_val})"
            );
            let obs_latest = outcome
                .observables
                .get("order_history.latest.value")
                .copied()
                .expect("extract_numeric_observables must include order_history.latest.value");
            assert!((obs_latest - latest_val).abs() <= 1e-12);
        }

        fs::remove_dir_all(&tmp_root).unwrap();
    }

    #[test]
    fn compare_enforces_bounded_json_reads_and_regular_files() {
        let root =
            std::env::temp_dir().join(format!("hive_compare_bounded_json_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let valid_path = root.join("valid.json");
        fs::write(&valid_path, r#"{"thermodynamics":{"temperature":1.5}}"#).unwrap();

        // 1. Valid summary JSON file succeeds.
        let text = read_json_file_bounded(&valid_path, "baseline").expect("valid summary JSON");
        assert!(text.contains("temperature"));
        let resolved =
            resolve_summary_json_files(std::slice::from_ref(&valid_path), "baseline", None, false)
                .expect("resolve valid file");
        let loaded = load_ensemble_observables(resolved, "baseline").expect("load valid file");
        assert_eq!(loaded.files, vec![valid_path.clone()]);

        // 2. Oversized summary JSON file (> MAX_SUMMARY_JSON_BYTES) is rejected cleanly.
        let oversized_path = root.join("oversized.json");
        let oversized_bytes = vec![b' '; MAX_SUMMARY_JSON_BYTES + 1];
        fs::write(&oversized_path, &oversized_bytes).unwrap();

        let read_err = read_json_file_bounded(&oversized_path, "baseline")
            .expect_err("oversized JSON should be rejected");
        assert!(
            read_err
                .to_string()
                .contains("exceeds maximum allowed size"),
            "unexpected oversized read error: {read_err:#}"
        );

        let compare_err = cmd_compare(CompareArgs {
            baseline: vec![oversized_path.clone()],
            against: vec![valid_path.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
        })
        .expect_err("cmd_compare should reject oversized summary JSON");
        assert!(
            compare_err
                .to_string()
                .contains("exceeds maximum allowed size"),
            "unexpected oversized compare error: {compare_err:#}"
        );

        // 3. Oversized sweep_summary.json manifest is also rejected cleanly.
        let sweep_dir = root.join("oversized_sweep");
        fs::create_dir_all(&sweep_dir).unwrap();
        fs::write(sweep_dir.join("sweep_summary.json"), &oversized_bytes).unwrap();
        let manifest_err =
            resolve_summary_json_files(std::slice::from_ref(&sweep_dir), "baseline", None, false)
                .expect_err("oversized sweep manifest should be rejected");
        assert!(
            manifest_err
                .to_string()
                .contains("exceeds maximum allowed size"),
            "unexpected oversized manifest error: {manifest_err:#}"
        );

        // 4. Non-regular path (e.g., directory passed to read_json_file_bounded) is rejected cleanly.
        let dir_err = read_json_file_bounded(&sweep_dir, "baseline")
            .expect_err("directory should be rejected by read_json_file_bounded");
        assert!(
            dir_err.to_string().contains("not a regular file"),
            "unexpected directory error: {dir_err:#}"
        );

        #[cfg(unix)]
        {
            // Symlink pointing to a valid regular JSON file remains supported.
            let valid_link = root.join("valid_link.json");
            std::os::unix::fs::symlink(&valid_path, &valid_link).unwrap();
            let link_resolved = resolve_summary_json_files(
                std::slice::from_ref(&valid_link),
                "baseline",
                None,
                false,
            )
            .expect("symlink to valid regular file should resolve");
            assert_eq!(
                load_ensemble_observables(link_resolved, "baseline")
                    .expect("symlink to valid regular file should load")
                    .files,
                vec![valid_link]
            );

            // Non-regular device file (/dev/zero) is rejected cleanly without reading unbounded data.
            let dev_zero = PathBuf::from("/dev/zero");
            if dev_zero.exists() {
                let resolve_err = resolve_summary_json_files(
                    std::slice::from_ref(&dev_zero),
                    "baseline",
                    None,
                    false,
                )
                .expect_err("/dev/zero must be rejected by resolve_summary_json_files");
                assert!(
                    resolve_err.to_string().contains("not a regular file"),
                    "unexpected /dev/zero resolve error: {resolve_err:#}"
                );

                let direct_err = read_json_file_bounded(&dev_zero, "baseline")
                    .expect_err("/dev/zero must be rejected by read_json_file_bounded");
                assert!(
                    direct_err.to_string().contains("not a regular file"),
                    "unexpected /dev/zero read error: {direct_err:#}"
                );

                let cmd_err = cmd_compare(CompareArgs {
                    baseline: vec![dev_zero],
                    against: vec![valid_path.clone()],
                    baseline_condition: None,
                    against_condition: None,
                    pool_conditions: false,
                    out_json: None,
                    out_csv: None,
                })
                .expect_err("cmd_compare must reject /dev/zero");
                assert!(
                    cmd_err.to_string().contains("not a regular file"),
                    "unexpected /dev/zero cmd_compare error: {cmd_err:#}"
                );
            }
        }

        let _ = fs::remove_dir_all(&root);
    }
}
