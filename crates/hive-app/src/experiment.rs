use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hive_analytics::{
    benjamini_hochberg_fdr, ensemble_stats, student_t_two_sided_p_value, welch_satterthwaite_df,
    AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables,
    EnsembleStats, ExportCaveats, MaterialsOptions, RunProvenance, ANALYTICS_SCHEMA_VERSION,
};
use hive_core::{canonicalize_param_path, ensure_valid_config, RuntimeOverrides, SimulationConfig};
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::cli::{AnalysisWindowArgs, BackendChoice, CompareArgs, SweepArgs};
use crate::config_io::load_config_source;
use crate::export_helpers::{
    resolve_materials_options, save_materials_csv, save_summary_json, APP_VERSION,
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
    provenance: RunProvenance,
    caveats: ExportCaveats,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
struct DriftCounts {
    temperature: usize,
    kinetic: usize,
    potential: usize,
    total: usize,
    pressure: usize,
}

impl DriftCounts {
    fn series_with_drift(&self) -> usize {
        usize::from(self.temperature > 0)
            + usize::from(self.kinetic > 0)
            + usize::from(self.potential > 0)
            + usize::from(self.total > 0)
            + usize::from(self.pressure > 0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct CaveatsSummary {
    total_runs: usize,
    canonical_fluctuations: bool,
    non_canonical_runs: usize,
    non_canonical_reason: Option<String>,
    non_canonical_reasons: Vec<String>,
    any_drift_significant: bool,
    runs_with_drift: usize,
    drift_significant_counts: DriftCounts,
    drift_significant_series_count: usize,
    omitted_observables: Vec<String>,
    omitted_reasons: Vec<String>,
    missing_caveats_runs: usize,
}

fn summarize_caveats<'a>(
    caveats: impl IntoIterator<Item = Option<&'a ExportCaveats>>,
) -> CaveatsSummary {
    let mut total_runs = 0usize;
    let mut non_canonical_runs = 0usize;
    let mut runs_with_drift = 0usize;
    let mut missing_caveats_runs = 0usize;
    let mut drift_counts = DriftCounts::default();
    let mut non_canonical_reasons_set = BTreeSet::new();
    let mut omitted_observables_set = BTreeSet::new();
    let mut omitted_reasons_set = BTreeSet::new();

    for opt_c in caveats {
        total_runs += 1;
        let Some(c) = opt_c else {
            missing_caveats_runs += 1;
            continue;
        };
        if !c.canonical_fluctuations {
            non_canonical_runs += 1;
            if let Some(ref reason) = c.non_canonical_reason {
                non_canonical_reasons_set.insert(reason.clone());
            }
        }
        if let Some(d) = c.drift_significant {
            if d.temperature {
                drift_counts.temperature += 1;
            }
            if d.kinetic {
                drift_counts.kinetic += 1;
            }
            if d.potential {
                drift_counts.potential += 1;
            }
            if d.total {
                drift_counts.total += 1;
            }
            if d.pressure {
                drift_counts.pressure += 1;
            }
            if d.temperature || d.kinetic || d.potential || d.total || d.pressure {
                runs_with_drift += 1;
            }
        }
        for obs in &c.omitted_observables {
            omitted_observables_set.insert(obs.clone());
        }
        if let Some(ref reason) = c.omitted_reason {
            omitted_reasons_set.insert(reason.clone());
        }
    }

    let non_canonical_reasons: Vec<String> = non_canonical_reasons_set.into_iter().collect();
    let non_canonical_reason = if non_canonical_reasons.is_empty() {
        None
    } else {
        Some(non_canonical_reasons.join("; "))
    };
    let drift_significant_series_count = drift_counts.series_with_drift();
    CaveatsSummary {
        total_runs,
        canonical_fluctuations: total_runs > 0
            && non_canonical_runs == 0
            && missing_caveats_runs == 0,
        non_canonical_runs,
        non_canonical_reason,
        non_canonical_reasons,
        any_drift_significant: runs_with_drift > 0,
        runs_with_drift,
        drift_significant_counts: drift_counts,
        drift_significant_series_count,
        omitted_observables: omitted_observables_set.into_iter().collect(),
        omitted_reasons: omitted_reasons_set.into_iter().collect(),
        missing_caveats_runs,
    }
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

fn execute_sweep_job(ctx: &SweepExecContext<'_>, job: &SweepJob) -> Result<SweepRunOutcome> {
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

    let mut sim = SimBackend::try_new(&cfg, ctx.backend, job.seed, &overrides)?;
    let backend_label = sim.backend_label();
    let run = drive_headless_simulation(
        &mut sim,
        &cfg,
        &HeadlessDriverOptions {
            steps: ctx.steps,
            thermo_every: ctx.analysis.thermo_every,
            need_thermo: true,
            record_order_history: true,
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
    if let (Some(mat_path), Some(ref mat)) = (&job.materials_csv_path, &bundle.materials) {
        save_materials_csv(mat_path, mat)?;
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
        provenance: bundle.provenance,
        caveats: bundle.caveats,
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

fn format_optional_fixed(value: Option<f64>, decimals: usize) -> String {
    value.map(|v| format!("{v:.decimals$}")).unwrap_or_default()
}

fn write_sweep_table_csv(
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
        write!(w, ",{}", axis.path)?;
    }
    write!(w, ",n_seeds")?;
    for key in &obs_keys {
        write!(w, ",{key}_mean,{key}_std,{key}_sem")?;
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
        condition_overrides.push(applied);
    }

    fs::create_dir_all(&args.out_dir)
        .with_context(|| format!("failed to create output dir {}", args.out_dir.display()))?;

    let mut jobs = Vec::with_capacity(total_jobs);
    for (cond_idx, applied) in condition_overrides.into_iter().enumerate() {
        for &seed in &seeds {
            let out_path = args
                .out_dir
                .join(format!("run_c{cond_idx:03}_s{seed}.json"));
            let materials_csv_path = args.out_materials.then(|| {
                args.out_dir
                    .join(format!("run_c{cond_idx:03}_s{seed}_materials.csv"))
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
            .map(|job| execute_sweep_job(&exec_ctx, job))
            .collect::<Result<Vec<_>>>()?,
        BackendChoice::Gpu => jobs
            .iter()
            .map(|job| execute_sweep_job(&exec_ctx, job))
            .collect::<Result<Vec<_>>>()?,
    };

    let total_wall_secs = t_all.elapsed().as_secs_f64();

    // Group outcomes by condition_index and compute ensemble statistics and caveat summaries.
    let mut condition_stats: Vec<BTreeMap<String, EnsembleStats>> =
        Vec::with_capacity(conditions.len());
    let mut condition_caveats: Vec<CaveatsSummary> = Vec::with_capacity(conditions.len());
    let mut condition_files: Vec<Vec<String>> = vec![Vec::new(); conditions.len()];
    let mut seed_counts: Vec<usize> = vec![0; conditions.len()];

    for cond_idx in 0..conditions.len() {
        let mut per_obs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut cond_run_caveats = Vec::new();
        for o in outcomes.iter().filter(|o| o.condition_index == cond_idx) {
            condition_files[cond_idx].push(o.file_name.clone());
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
    let provenance_summary = json!({
        "schema_version": first_prov.map(|p| p.schema_version.as_str()).unwrap_or(ANALYTICS_SCHEMA_VERSION),
        "app_version": first_prov.map(|p| p.app_version.as_str()).unwrap_or(APP_VERSION),
        "preset_id": preset_id,
        "config_path": config_path,
        "dt": base_cfg.simulation.dt,
        "dt_varies": unique_dts.len() > 1,
        "backend": first_prov.map(|p| p.backend.as_str()).unwrap_or(backend_str),
        "annealing": !base_cfg.annealing.is_empty(),
        "canonical_fluctuations": overall_caveats.canonical_fluctuations,
        "non_canonical_runs": overall_caveats.non_canonical_runs,
        "non_canonical_reason": overall_caveats.non_canonical_reason,
        "runs_with_drift": overall_caveats.runs_with_drift,
        "omitted_observables": overall_caveats.omitted_observables,
    });
    let analytics_params_json = first_prov
        .map(|p| serde_json::to_value(&p.analytics_params))
        .transpose()?
        .unwrap_or(Value::Null);

    let conditions_json: Vec<Value> = conditions
        .iter()
        .enumerate()
        .map(|(idx, params)| {
            json!({
                "condition_index": idx,
                "params": params,
                "n_seeds": seed_counts[idx],
                "run_files": condition_files[idx],
                "caveats": condition_caveats[idx],
                "observables": condition_stats[idx],
            })
        })
        .collect();

    let runs_json: Vec<Value> = outcomes
        .iter()
        .map(|o| {
            json!({
                "condition_index": o.condition_index,
                "seed": o.seed,
                "file": o.file_name,
                "wall_seconds": o.wall_secs,
            })
        })
        .collect();

    let axes_json: Vec<Value> = axes
        .iter()
        .map(|a| json!({ "path": a.path, "values": a.values }))
        .collect();

    let sweep_summary = json!({
        "name": base_cfg.name,
        "preset": preset_id,
        "config": config_path,
        "backend": backend_str,
        "steps": args.steps,
        "seeds": seeds,
        "fixed_overrides": fixed_overrides.params,
        "axes": axes_json,
        "total_runs": outcomes.len(),
        "wall_seconds": total_wall_secs,
        "provenance_summary": provenance_summary,
        "analytics_params": analytics_params_json,
        "conditions": conditions_json,
        "runs": runs_json,
    });

    let summary_path = args.out_dir.join("sweep_summary.json");
    save_summary_json(&summary_path, &sweep_summary)?;

    let table_path = args.out_dir.join("sweep_table.csv");
    write_sweep_table_csv(
        &table_path,
        &axes,
        &conditions,
        &condition_stats,
        &condition_caveats,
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

#[derive(serde::Deserialize)]
struct SweepManifest {
    conditions: Vec<ManifestCondition>,
}

#[derive(serde::Deserialize)]
struct ManifestCondition {
    condition_index: usize,
    #[serde(default)]
    params: BTreeMap<String, Value>,
    run_files: Vec<PathBuf>,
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
    let manifest_path = dir.join("sweep_summary.json");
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

#[derive(Debug, Clone, PartialEq)]
struct MaterialsMetadata {
    species_a: Option<String>,
    species_b: Option<String>,
    cutoff: Option<f64>,
    axis: Option<usize>,
    bins: Option<usize>,
}

impl MaterialsMetadata {
    fn species_pair(&self) -> Option<String> {
        match (&self.species_a, &self.species_b) {
            (Some(a), Some(b)) => Some(format!("{a}-{b}")),
            (Some(a), None) => Some(format!("{a}-?")),
            (None, Some(b)) => Some(format!("?-{b}")),
            (None, None) => None,
        }
    }
}

fn extract_species_label(
    mat: &serde_json::Map<String, Value>,
    name_key: &str,
    id_key: &str,
) -> Option<String> {
    if let Some(s) = mat.get(name_key).and_then(Value::as_str) {
        return Some(s.to_string());
    }
    match mat.get(id_key) {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

fn extract_materials_metadata(summary: &Value) -> Option<MaterialsMetadata> {
    let mat = summary.get("materials")?.as_object()?;
    let species_a = extract_species_label(mat, "species_a_name", "species_a");
    let species_b = extract_species_label(mat, "species_b_name", "species_b");
    let cutoff = mat
        .get("cutoff")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite());
    let axis = mat.get("axis").and_then(Value::as_u64).map(|v| v as usize);
    let bins = mat.get("bins").and_then(Value::as_u64).map(|v| v as usize);
    Some(MaterialsMetadata {
        species_a,
        species_b,
        cutoff,
        axis,
        bins,
    })
}

#[derive(Debug, Clone)]
struct RunMetadata {
    schema_version: Option<String>,
    provenance: Option<RunProvenance>,
    caveats: Option<ExportCaveats>,
    materials: Option<MaterialsMetadata>,
    stats_discard: Option<f64>,
    msd_fit_skip: Option<f64>,
}

impl RunMetadata {
    fn from_summary(val: &Value) -> Self {
        let provenance = val
            .get("provenance")
            .and_then(|v| serde_json::from_value::<RunProvenance>(v.clone()).ok());
        let caveats = val
            .get("caveats")
            .and_then(|v| serde_json::from_value::<ExportCaveats>(v.clone()).ok());
        let schema_version = val
            .get("schema_version")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| provenance.as_ref().map(|p| p.schema_version.clone()));
        let materials = extract_materials_metadata(val);
        let stats_discard = provenance
            .as_ref()
            .map(|p| p.analytics_params.stats_discard)
            .or_else(|| {
                val.get("statistics")
                    .and_then(|s| s.get("equilibration_discard"))
                    .and_then(Value::as_f64)
            })
            .filter(|v| v.is_finite());
        let msd_fit_skip = provenance
            .as_ref()
            .map(|p| p.analytics_params.msd_fit_skip)
            .or_else(|| {
                val.get("statistics")
                    .and_then(|s| s.get("msd_fit_skip"))
                    .and_then(Value::as_f64)
            })
            .filter(|v| v.is_finite());
        Self {
            schema_version,
            provenance,
            caveats,
            materials,
            stats_discard,
            msd_fit_skip,
        }
    }

    fn preset_id(&self) -> Option<&str> {
        self.provenance.as_ref()?.preset_id.as_deref()
    }

    fn dt(&self) -> Option<f64> {
        self.provenance
            .as_ref()
            .map(|p| p.dt as f64)
            .filter(|v| v.is_finite())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
struct CompatibilityWarning {
    code: String,
    scope: String,
    field: String,
    message: String,
}

fn floats_differ(a: f64, b: f64) -> bool {
    (a - b).abs() > 1e-6 * (1.0 + a.abs().max(b.abs()))
}

fn unique_floats(values: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for v in values {
        if !out.iter().any(|&existing| !floats_differ(existing, v)) {
            out.push(v);
        }
    }
    out
}

fn format_float_list(vals: &[f64]) -> String {
    vals.iter()
        .map(|v| {
            format!("{v:.6}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn check_within_ensemble_heterogeneity(
    runs: &[RunMetadata],
    label: &str,
    warnings: &mut Vec<CompatibilityWarning>,
) {
    let missing_prov = runs.iter().filter(|r| r.provenance.is_none()).count();
    if missing_prov > 0 {
        warnings.push(CompatibilityWarning {
            code: "unverified_provenance".to_string(),
            scope: label.to_string(),
            field: "provenance".to_string(),
            message: format!(
                "{label}: {missing_prov}/{} run(s) omit `provenance` metadata (legacy pre-v2.0.0 summary); compatibility cannot be fully verified",
                runs.len()
            ),
        });
    }

    if runs.len() < 2 {
        return;
    }

    let push_het = |warnings: &mut Vec<CompatibilityWarning>, field: &str, detail: String| {
        warnings.push(CompatibilityWarning {
            code: "within_ensemble_heterogeneity".to_string(),
            scope: label.to_string(),
            field: field.to_string(),
            message: format!("{label} runs disagree on `{field}`: {detail}"),
        });
    };

    let schemas: BTreeSet<String> = runs
        .iter()
        .map(|r| {
            r.schema_version
                .clone()
                .unwrap_or_else(|| "<legacy>".to_string())
        })
        .collect();
    if schemas.len() > 1 {
        push_het(
            warnings,
            "schema_version",
            schemas.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let presets: BTreeSet<String> = runs
        .iter()
        .filter(|r| r.provenance.is_some())
        .map(|r| r.preset_id().unwrap_or("<custom>").to_string())
        .collect();
    if presets.len() > 1 {
        push_het(
            warnings,
            "preset_id",
            presets.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let dts = unique_floats(runs.iter().filter_map(RunMetadata::dt));
    if dts.len() > 1 {
        push_het(warnings, "dt", format_float_list(&dts));
    }

    let discards = unique_floats(runs.iter().filter_map(|r| r.stats_discard));
    if discards.len() > 1 {
        push_het(warnings, "stats_discard", format_float_list(&discards));
    }

    let msd_skips = unique_floats(runs.iter().filter_map(|r| r.msd_fit_skip));
    if msd_skips.len() > 1 {
        push_het(warnings, "msd_fit_skip", format_float_list(&msd_skips));
    }

    let mat_present = runs.iter().filter(|r| r.materials.is_some()).count();
    if mat_present > 0 && mat_present < runs.len() {
        push_het(
            warnings,
            "materials",
            format!("present in {mat_present}/{} runs", runs.len()),
        );
    }

    let species_pairs: BTreeSet<String> = runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    if species_pairs.len() > 1 {
        push_het(
            warnings,
            "materials.species",
            species_pairs.into_iter().collect::<Vec<_>>().join(", "),
        );
    }

    let cutoffs = unique_floats(
        runs.iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    if cutoffs.len() > 1 {
        push_het(warnings, "materials.cutoff", format_float_list(&cutoffs));
    }

    let axes: BTreeSet<usize> = runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    if axes.len() > 1 {
        push_het(
            warnings,
            "materials.axis",
            axes.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        );
    }

    let bins: BTreeSet<usize> = runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    if bins.len() > 1 {
        push_het(
            warnings,
            "materials.bins",
            bins.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", "),
        );
    }
}

fn check_compatibility(
    base_runs: &[RunMetadata],
    cand_runs: &[RunMetadata],
) -> Vec<CompatibilityWarning> {
    let mut warnings = Vec::new();
    check_within_ensemble_heterogeneity(base_runs, "baseline", &mut warnings);
    check_within_ensemble_heterogeneity(cand_runs, "candidate", &mut warnings);

    let push_cross =
        |warnings: &mut Vec<CompatibilityWarning>, code: &str, field: &str, message: String| {
            warnings.push(CompatibilityWarning {
                code: code.to_string(),
                scope: "cross_ensemble".to_string(),
                field: field.to_string(),
                message,
            });
        };

    // schema_version
    let base_schemas: BTreeSet<String> = base_runs
        .iter()
        .map(|r| {
            r.schema_version
                .clone()
                .unwrap_or_else(|| "<legacy>".to_string())
        })
        .collect();
    let cand_schemas: BTreeSet<String> = cand_runs
        .iter()
        .map(|r| {
            r.schema_version
                .clone()
                .unwrap_or_else(|| "<legacy>".to_string())
        })
        .collect();
    if base_schemas != cand_schemas {
        push_cross(
            &mut warnings,
            "schema_version_mismatch",
            "schema_version",
            format!(
                "schema_version mismatch: baseline [{}] vs candidate [{}]",
                base_schemas.into_iter().collect::<Vec<_>>().join(", "),
                cand_schemas.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    // preset_id (when both sides have provenance)
    let base_presets: BTreeSet<String> = base_runs
        .iter()
        .filter(|r| r.provenance.is_some())
        .map(|r| r.preset_id().unwrap_or("<custom>").to_string())
        .collect();
    let cand_presets: BTreeSet<String> = cand_runs
        .iter()
        .filter(|r| r.provenance.is_some())
        .map(|r| r.preset_id().unwrap_or("<custom>").to_string())
        .collect();
    if !base_presets.is_empty() && !cand_presets.is_empty() && base_presets != cand_presets {
        push_cross(
            &mut warnings,
            "preset_id_mismatch",
            "preset_id",
            format!(
                "preset_id mismatch: baseline [{}] vs candidate [{}]",
                base_presets.into_iter().collect::<Vec<_>>().join(", "),
                cand_presets.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    // dt
    let base_dts = unique_floats(base_runs.iter().filter_map(RunMetadata::dt));
    let cand_dts = unique_floats(cand_runs.iter().filter_map(RunMetadata::dt));
    if !base_dts.is_empty()
        && !cand_dts.is_empty()
        && (base_dts.len() != cand_dts.len()
            || base_dts
                .iter()
                .any(|&a| !cand_dts.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "dt_mismatch",
            "dt",
            format!(
                "timestep dt mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_dts),
                format_float_list(&cand_dts)
            ),
        );
    }

    // stats_discard
    let base_disc = unique_floats(base_runs.iter().filter_map(|r| r.stats_discard));
    let cand_disc = unique_floats(cand_runs.iter().filter_map(|r| r.stats_discard));
    if !base_disc.is_empty()
        && !cand_disc.is_empty()
        && (base_disc.len() != cand_disc.len()
            || base_disc
                .iter()
                .any(|&a| !cand_disc.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "stats_discard_mismatch",
            "stats_discard",
            format!(
                "stats_discard mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_disc),
                format_float_list(&cand_disc)
            ),
        );
    }

    // msd_fit_skip
    let base_skip = unique_floats(base_runs.iter().filter_map(|r| r.msd_fit_skip));
    let cand_skip = unique_floats(cand_runs.iter().filter_map(|r| r.msd_fit_skip));
    if !base_skip.is_empty()
        && !cand_skip.is_empty()
        && (base_skip.len() != cand_skip.len()
            || base_skip
                .iter()
                .any(|&a| !cand_skip.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "msd_fit_skip_mismatch",
            "msd_fit_skip",
            format!(
                "msd_fit_skip mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_skip),
                format_float_list(&cand_skip)
            ),
        );
    }

    // materials metadata
    let base_species: BTreeSet<String> = base_runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    let cand_species: BTreeSet<String> = cand_runs
        .iter()
        .filter_map(|r| {
            r.materials
                .as_ref()
                .and_then(MaterialsMetadata::species_pair)
        })
        .collect();
    if (!base_species.is_empty() || !cand_species.is_empty()) && base_species != cand_species {
        push_cross(
            &mut warnings,
            "materials_species_mismatch",
            "materials.species",
            format!(
                "materials species pair mismatch: baseline [{}] vs candidate [{}]",
                base_species.into_iter().collect::<Vec<_>>().join(", "),
                cand_species.into_iter().collect::<Vec<_>>().join(", ")
            ),
        );
    }

    let base_cutoffs = unique_floats(
        base_runs
            .iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    let cand_cutoffs = unique_floats(
        cand_runs
            .iter()
            .filter_map(|r| r.materials.as_ref().and_then(|m| m.cutoff)),
    );
    if !base_cutoffs.is_empty()
        && !cand_cutoffs.is_empty()
        && (base_cutoffs.len() != cand_cutoffs.len()
            || base_cutoffs
                .iter()
                .any(|&a| !cand_cutoffs.iter().any(|&b| !floats_differ(a, b))))
    {
        push_cross(
            &mut warnings,
            "materials_cutoff_mismatch",
            "materials.cutoff",
            format!(
                "materials.cutoff mismatch: baseline [{}] vs candidate [{}]",
                format_float_list(&base_cutoffs),
                format_float_list(&cand_cutoffs)
            ),
        );
    }

    let base_axes: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    let cand_axes: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.axis))
        .collect();
    if !base_axes.is_empty() && !cand_axes.is_empty() && base_axes != cand_axes {
        push_cross(
            &mut warnings,
            "materials_axis_mismatch",
            "materials.axis",
            format!(
                "materials.axis mismatch: baseline [{}] vs candidate [{}]",
                base_axes
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                cand_axes
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    let base_bins: BTreeSet<usize> = base_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    let cand_bins: BTreeSet<usize> = cand_runs
        .iter()
        .filter_map(|r| r.materials.as_ref().and_then(|m| m.bins))
        .collect();
    if !base_bins.is_empty() && !cand_bins.is_empty() && base_bins != cand_bins {
        push_cross(
            &mut warnings,
            "materials_bins_mismatch",
            "materials.bins",
            format!(
                "materials.bins mismatch: baseline [{}] vs candidate [{}]",
                base_bins
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                cand_bins
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }

    warnings
}

struct EnsembleInput {
    files: Vec<PathBuf>,
    observables: BTreeMap<String, Vec<f64>>,
    blocked_sems: BTreeMap<String, Vec<f64>>,
    metadata: Vec<RunMetadata>,
}

fn load_ensemble_observables(files: Vec<CompareInputFile>, label: &str) -> Result<EnsembleInput> {
    let mut acc: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut blocked_sems: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut valid_files = Vec::new();
    let mut metadata = Vec::new();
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
        metadata.push(RunMetadata::from_summary(&val));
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
        metadata,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum ObservableTier {
    EquilibratedMean,
    InstantaneousFinalFrame,
    Diagnostic,
}

impl ObservableTier {
    fn as_str(self) -> &'static str {
        match self {
            Self::EquilibratedMean => "equilibrated_mean",
            Self::InstantaneousFinalFrame => "instantaneous_final_frame",
            Self::Diagnostic => "diagnostic",
        }
    }
}

fn classify_observable_tier(key: &str) -> ObservableTier {
    if key.starts_with("statistics.thermo.") {
        if key.ends_with(".mean") || key == "statistics.thermo.cv_per_particle" {
            ObservableTier::EquilibratedMean
        } else {
            ObservableTier::Diagnostic
        }
    } else if key.starts_with("statistics.diffusion.") {
        if matches!(
            key,
            "statistics.diffusion.d" | "statistics.diffusion.alpha" | "statistics.diffusion.slope"
        ) {
            ObservableTier::EquilibratedMean
        } else {
            ObservableTier::Diagnostic
        }
    } else if key == "statistics.number_density"
        || matches!(
            key,
            "order_parameters.cutoff_used" | "order_parameters.qualified_fraction"
        )
    {
        ObservableTier::Diagnostic
    } else if key.starts_with("thermodynamics.")
        || key.starts_with("order_parameters.")
        || key.starts_with("density_profile.")
        || key.starts_with("velocity_histogram.")
        || key.starts_with("clusters.")
        || key.starts_with("materials.")
        || key.starts_with("order_history.")
        || key.starts_with("statistics.rdf_shells.")
        || key.starts_with("statistics.structure_factor_peak.")
    {
        ObservableTier::InstantaneousFinalFrame
    } else {
        ObservableTier::Diagnostic
    }
}

#[derive(Debug, Clone, serde::Serialize)]
struct ComparisonStats {
    n: usize,
    mean: f64,
    std: Option<f64>,
    sem: Option<f64>,
    min: f64,
    max: f64,
}

impl ComparisonStats {
    fn from_runs(stats: EnsembleStats, blocked: Option<&[f64]>) -> (Self, SemSource) {
        let (sem, source) = if stats.n > 1 {
            (stats.sem, SemSource::Ensemble)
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
    welch_df: Option<f64>,
    p_value: Option<f64>,
    fdr_q_value: Option<f64>,
    observable_tier: ObservableTier,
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
        "observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier"
    )?;
    for r in rows {
        let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
        let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
        writeln!(
            w,
            "{},{},{:.8},{},{},{},{:.8},{},{},{:.8},{},{},{},{},{},{},{},{},{},{}",
            r.observable,
            r.baseline.n,
            r.baseline.mean,
            format_optional(r.baseline.std, 8),
            format_optional(r.baseline.sem, 8),
            r.candidate.n,
            r.candidate.mean,
            format_optional(r.candidate.std, 8),
            format_optional(r.candidate.sem, 8),
            r.delta,
            rel,
            format_optional(r.combined_sem, 8),
            z,
            r.sem_source(),
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str(),
            format_optional(r.welch_df, 6),
            format_optional(r.p_value, 6),
            format_optional(r.fdr_q_value, 6),
            r.observable_tier.as_str()
        )?;
    }
    w.flush()?;
    Ok(())
}

fn format_caveat_warnings(label: &str, caveats: &CaveatsSummary) -> Vec<String> {
    let mut out = Vec::new();
    if caveats.non_canonical_runs > 0 {
        let reason = caveats
            .non_canonical_reason
            .as_deref()
            .unwrap_or("non-canonical thermostat/integrator");
        out.push(format!(
            "{label}: {}/{} run(s) have non-canonical energy fluctuations ({reason})",
            caveats.non_canonical_runs, caveats.total_runs
        ));
    }
    if caveats.any_drift_significant {
        out.push(format!(
            "{label}: significant thermodynamic drift in {}/{} run(s) ({}/5 series flagged: T={}, K={}, U={}, E={}, P={})",
            caveats.runs_with_drift,
            caveats.total_runs,
            caveats.drift_significant_series_count,
            caveats.drift_significant_counts.temperature,
            caveats.drift_significant_counts.kinetic,
            caveats.drift_significant_counts.potential,
            caveats.drift_significant_counts.total,
            caveats.drift_significant_counts.pressure
        ));
    }
    out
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
        metadata: base_meta,
    } = load_ensemble_observables(base_files, "baseline")?;
    let EnsembleInput {
        files: cand_files,
        observables: cand_obs,
        blocked_sems: cand_blocked_sems,
        metadata: cand_meta,
    } = load_ensemble_observables(cand_files, "candidate")?;

    let compatibility_warnings = check_compatibility(&base_meta, &cand_meta);
    let baseline_caveats = summarize_caveats(base_meta.iter().map(|m| m.caveats.as_ref()));
    let candidate_caveats = summarize_caveats(cand_meta.iter().map(|m| m.caveats.as_ref()));

    let mut caveat_warning_lines = format_caveat_warnings("baseline", &baseline_caveats);
    caveat_warning_lines.extend(format_caveat_warnings("candidate", &candidate_caveats));

    for w in &compatibility_warnings {
        eprintln!("Warning [{}]: {}", w.code, w.message);
    }
    for msg in &caveat_warning_lines {
        eprintln!("Warning [caveat]: {msg}");
    }

    if args.strict && (!compatibility_warnings.is_empty() || !caveat_warning_lines.is_empty()) {
        let mut reasons: Vec<String> = compatibility_warnings
            .iter()
            .map(|w| format!("[{}] {}", w.code, w.message))
            .collect();
        reasons.extend(
            caveat_warning_lines
                .into_iter()
                .map(|m| format!("[caveat] {m}")),
        );
        bail!(
            "Strict comparison failed due to {} compatibility/caveat issue(s):\n  - {}",
            reasons.len(),
            reasons.join("\n  - ")
        );
    }

    let mut rows = Vec::new();
    for (key, b_vals) in &base_obs {
        let Some(c_vals) = cand_obs.get(key) else {
            continue;
        };
        let (Some(b_st), Some(c_st)) = (ensemble_stats(b_vals), ensemble_stats(c_vals)) else {
            continue;
        };
        if ![b_st.mean, c_st.mean]
            .into_iter()
            .chain(b_st.std)
            .chain(b_st.sem)
            .chain(c_st.std)
            .chain(c_st.sem)
            .all(f64::is_finite)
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
        let (welch_df, p_value) = if baseline_sem_source == SemSource::Ensemble
            && candidate_sem_source == SemSource::Ensemble
        {
            let df = b_st
                .std
                .zip(c_st.std)
                .and_then(|(sb, sc)| welch_satterthwaite_df(sb, b_st.n, sc, c_st.n));
            let p = z_score
                .zip(df)
                .and_then(|(t, nu)| student_t_two_sided_p_value(t, nu));
            (df, p)
        } else {
            (None, None)
        };
        if !delta.is_finite()
            || [rel_delta, combined_sem, z_score, welch_df, p_value]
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
            welch_df,
            p_value,
            fdr_q_value: None,
            observable_tier: classify_observable_tier(key),
            baseline_sem_source,
            candidate_sem_source,
        });
    }

    if rows.is_empty() {
        bail!("No shared numeric observables found between baseline and candidate summaries.");
    }

    let p_values: Vec<Option<f64>> = rows.iter().map(|r| r.p_value).collect();
    let q_values = benjamini_hochberg_fdr(&p_values);
    for (row, q) in rows.iter_mut().zip(q_values) {
        row.fdr_q_value = q;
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
                    "observable_tier": r.observable_tier,
                    "baseline": r.baseline,
                    "candidate": r.candidate,
                    "delta": r.delta,
                    "rel_delta": r.rel_delta,
                    "combined_sem": r.combined_sem,
                    "z_score": r.z_score,
                    "welch_df": r.welch_df,
                    "p_value": r.p_value,
                    "fdr_q_value": r.fdr_q_value,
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
            "compatibility_warnings": compatibility_warnings,
            "baseline_caveats": baseline_caveats,
            "candidate_caveats": candidate_caveats,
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
            strict: false,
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
            strict: false,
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
            strict: false,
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
                .ends_with(",sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier"),
            "CSV header should include sem_source, Welch/FDR stats, and observable_tier"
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
            strict: false,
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
            strict: false,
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

        // Aside from wall_seconds timing, the entire v2.0.0 summary JSON matches identically.
        run_val["wall_seconds"] = Value::Null;
        sweep_val["wall_seconds"] = Value::Null;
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
            strict: false,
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
            strict: false,
        })
        .expect("compare legacy vs v2");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let warn_codes: BTreeSet<&str> = cmp_val["compatibility_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|w| w["code"].as_str())
            .collect();
        assert!(warn_codes.contains("unverified_provenance"));
        assert!(warn_codes.contains("schema_version_mismatch"));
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
            strict: false,
        })
        .expect("compare two single v2.0.0 runs");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let obs = cmp_val["observables"].as_array().unwrap();

        let temp_row = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.temperature.mean")
            .expect("temperature mean row");
        assert_eq!(temp_row["sem_source"], "blocked_single_run");
        assert_eq!(temp_row["observable_tier"], "equilibrated_mean");
        assert!(temp_row["baseline"]["std"].is_null());
        assert!(temp_row["candidate"]["std"].is_null());
        assert!((temp_row["baseline"]["sem"].as_f64().unwrap() - 0.03).abs() < 1e-12);
        assert!((temp_row["candidate"]["sem"].as_f64().unwrap() - 0.04).abs() < 1e-12);
        // combined_sem = sqrt(0.03^2 + 0.04^2) = 0.05; delta = 0.6; z_score = 12.0
        assert!((temp_row["combined_sem"].as_f64().unwrap() - 0.05).abs() < 1e-12);
        assert!((temp_row["z_score"].as_f64().unwrap() - 12.0).abs() < 1e-9);
        assert!(temp_row["welch_df"].is_null());
        assert!(temp_row["p_value"].is_null());
        assert!(temp_row["fdr_q_value"].is_null());

        // Negative blocked SEMs must not be substituted.
        let pressure_row = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.pressure.mean")
            .expect("pressure mean row");
        assert_eq!(pressure_row["sem_source"], "unavailable");
        assert!(pressure_row["combined_sem"].is_null());
        assert!(pressure_row["z_score"].is_null());
        assert!(pressure_row["welch_df"].is_null());
        assert!(pressure_row["p_value"].is_null());
        assert!(pressure_row["fdr_q_value"].is_null());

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

        // CSV output must carry sem_source and computed z_score for temperature mean, with empty Welch/FDR fields.
        let csv_text = fs::read_to_string(&out_csv).unwrap();
        let temp_csv_line = csv_text
            .lines()
            .find(|l| l.starts_with("statistics.thermo.temperature.mean,"))
            .expect("temperature mean CSV line");
        assert!(
            temp_csv_line.ends_with(
                ",0.05000000,12.000000,blocked_single_run,blocked_single_run,blocked_single_run,,,,equilibrated_mean"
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
                strict: false,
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
            strict: false,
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

    #[test]
    fn single_seed_sweep_propagates_caveats_and_writes_null_uncertainty() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_single_seed_caveats_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 100,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis: AnalysisWindowArgs {
                thermo_every: Some(2),
                equilibration_discard: 0.2,
                msd_fit_skip: 0.3,
            },
        })
        .expect("1-seed sweep on 01_morse_liquids");

        let summary: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join("sweep_summary.json")).unwrap(),
        )
        .unwrap();

        assert_eq!(
            summary["provenance_summary"]["preset_id"],
            "01_morse_liquids"
        );
        assert_eq!(
            summary["provenance_summary"]["canonical_fluctuations"],
            false
        );
        assert_eq!(summary["provenance_summary"]["non_canonical_runs"], 1);
        assert!(summary["provenance_summary"]["non_canonical_reason"]
            .as_str()
            .unwrap()
            .contains("Berendsen"));
        assert_eq!(summary["analytics_params"]["stats_discard"], 0.2);
        assert_eq!(summary["analytics_params"]["msd_fit_skip"], 0.3);

        let cond0 = &summary["conditions"][0];
        let cond_cav = &cond0["caveats"];
        assert_eq!(cond_cav["canonical_fluctuations"], false);
        assert_eq!(cond_cav["non_canonical_runs"], 1);
        assert!(cond_cav["non_canonical_reason"]
            .as_str()
            .unwrap()
            .contains("Berendsen"));
        assert!(cond_cav["drift_significant_counts"].is_object());
        assert!(cond_cav["omitted_observables"].is_array());

        let obs = cond0["observables"].as_object().unwrap();
        assert!(!obs.is_empty());
        for (key, st) in obs {
            assert_eq!(st["n"], 1, "observable `{key}` should have n=1");
            assert!(
                st["std"].is_null(),
                "single-seed observable `{key}` must serialize std: null, got {}",
                st["std"]
            );
            assert!(
                st["sem"].is_null(),
                "single-seed observable `{key}` must serialize sem: null, got {}",
                st["sem"]
            );
        }

        let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
        let mut lines = csv_text.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        let row: Vec<&str> = lines.next().unwrap().split(',').collect();
        assert_eq!(header.len(), row.len());
        assert_eq!(header[header.len() - 2], "canonical_fluctuations");
        assert_eq!(header[header.len() - 1], "any_drift_significant");
        assert_eq!(row[row.len() - 2], "false");
        for (col_name, cell) in header.iter().zip(row.iter()) {
            if col_name.ends_with("_std") || col_name.ends_with("_sem") {
                assert!(
                    cell.is_empty(),
                    "single-seed CSV cell `{col_name}` must be blank, got `{cell}`"
                );
            }
        }

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_detects_mismatched_electrolyte_settings_welch_stats_and_strict_mode() {
        use crate::cli::MaterialsCliArgs;

        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_electrolyte_mismatch_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let base_dir = tmp_root.join("base");
        let cand_dir = tmp_root.join("cand");
        let out_json = tmp_root.join("compare.json");
        let out_csv = tmp_root.join("compare.csv");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("15_electrolyte_dilute".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=48".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 40,
            backend: BackendChoice::Cpu,
            out_dir: base_dir.clone(),
            out_materials: false,
            materials: MaterialsCliArgs {
                materials_species_a: Some("Cation".to_string()),
                materials_species_b: Some("Anion".to_string()),
                materials_cutoff: Some(4.0),
                materials_axis: None,
                materials_slabs: None,
            },
            analysis: AnalysisWindowArgs {
                thermo_every: Some(2),
                equilibration_discard: 0.2,
                msd_fit_skip: 0.3,
            },
        })
        .expect("baseline electrolyte sweep");

        cmd_sweep(SweepArgs {
            config: None,
            preset: Some("15_electrolyte_dilute".to_string()),
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=48".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 40,
            backend: BackendChoice::Cpu,
            out_dir: cand_dir.clone(),
            out_materials: false,
            materials: MaterialsCliArgs {
                materials_species_a: Some("Cation".to_string()),
                materials_species_b: Some("Solvent".to_string()),
                materials_cutoff: Some(6.0),
                materials_axis: None,
                materials_slabs: None,
            },
            analysis: AnalysisWindowArgs {
                thermo_every: Some(2),
                equilibration_discard: 0.5,
                msd_fit_skip: 0.3,
            },
        })
        .expect("candidate electrolyte sweep");

        // Default mode succeeds and records structured warnings, caveats, Welch stats, and tiers.
        cmd_compare(CompareArgs {
            baseline: vec![base_dir.clone()],
            against: vec![cand_dir.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(out_json.clone()),
            out_csv: Some(out_csv.clone()),
            strict: false,
        })
        .expect("default compare should succeed with warnings");

        let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let warn_codes: BTreeSet<&str> = cmp_val["compatibility_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|w| w["code"].as_str())
            .collect();
        assert!(
            warn_codes.contains("materials_species_mismatch"),
            "missing materials_species_mismatch in {warn_codes:?}"
        );
        assert!(
            warn_codes.contains("materials_cutoff_mismatch"),
            "missing materials_cutoff_mismatch in {warn_codes:?}"
        );
        assert!(
            warn_codes.contains("stats_discard_mismatch"),
            "missing stats_discard_mismatch in {warn_codes:?}"
        );
        assert!(cmp_val["baseline_caveats"].is_object());
        assert!(cmp_val["candidate_caveats"].is_object());

        let obs = cmp_val["observables"].as_array().unwrap();
        let raw_temp = obs
            .iter()
            .find(|o| o["observable"] == "thermodynamics.temperature")
            .expect("thermodynamics.temperature");
        assert_eq!(raw_temp["observable_tier"], "instantaneous_final_frame");

        let mean_temp = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.temperature.mean")
            .expect("statistics.thermo.temperature.mean");
        assert_eq!(mean_temp["observable_tier"], "equilibrated_mean");
        assert!(mean_temp["welch_df"].as_f64().is_some_and(f64::is_finite));
        assert!(mean_temp["p_value"]
            .as_f64()
            .is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p)));
        assert!(mean_temp["fdr_q_value"]
            .as_f64()
            .is_some_and(|q| q.is_finite() && (0.0..=1.0).contains(&q)));

        let std_temp = obs
            .iter()
            .find(|o| o["observable"] == "statistics.thermo.temperature.std")
            .expect("statistics.thermo.temperature.std");
        assert_eq!(std_temp["observable_tier"], "diagnostic");

        // --strict must fail fast and report the mismatches.
        let strict_err = cmd_compare(CompareArgs {
            baseline: vec![base_dir],
            against: vec![cand_dir],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
            strict: true,
        })
        .unwrap_err();
        let msg = strict_err.to_string();
        assert!(
            msg.contains("materials_species_mismatch")
                && msg.contains("materials_cutoff_mismatch")
                && msg.contains("stats_discard_mismatch"),
            "unexpected strict error message: {msg}"
        );

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_detects_within_ensemble_heterogeneity() {
        let tmp_root =
            std::env::temp_dir().join(format!("hive_app_within_het_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_root);
        fs::create_dir_all(&tmp_root).unwrap();

        let make_run = |temp: f64, discard: f64, cutoff: f64| {
            json!({
                "schema_version": "2.0.0",
                "thermodynamics": { "temperature": temp },
                "statistics": { "equilibration_discard": discard, "msd_fit_skip": 0.3 },
                "materials": {
                    "species_a_name": "A",
                    "species_b_name": "B",
                    "cutoff": cutoff,
                    "axis": 0,
                    "bins": 16,
                    "pair_count": 10
                }
            })
        };
        let b1 = tmp_root.join("b1.json");
        let b2 = tmp_root.join("b2.json");
        let c1 = tmp_root.join("c1.json");
        let out_json = tmp_root.join("het.json");

        fs::write(&b1, serde_json::to_vec(&make_run(1.0, 0.2, 4.0)).unwrap()).unwrap();
        fs::write(&b2, serde_json::to_vec(&make_run(1.1, 0.5, 6.0)).unwrap()).unwrap();
        fs::write(&c1, serde_json::to_vec(&make_run(1.2, 0.2, 4.0)).unwrap()).unwrap();

        cmd_compare(CompareArgs {
            baseline: vec![b1.clone(), b2.clone()],
            against: vec![c1.clone()],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(out_json.clone()),
            out_csv: None,
            strict: false,
        })
        .expect("default compare with heterogeneity");

        let report: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        let het_fields: BTreeSet<&str> = report["compatibility_warnings"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|w| w["code"] == "within_ensemble_heterogeneity" && w["scope"] == "baseline")
            .filter_map(|w| w["field"].as_str())
            .collect();
        assert!(het_fields.contains("stats_discard"), "got {het_fields:?}");
        assert!(
            het_fields.contains("materials.cutoff"),
            "got {het_fields:?}"
        );

        assert!(cmd_compare(CompareArgs {
            baseline: vec![b1, b2],
            against: vec![c1],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: None,
            out_csv: None,
            strict: true,
        })
        .is_err());

        let _ = fs::remove_dir_all(&tmp_root);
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
            strict: false,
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
                    strict: false,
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
