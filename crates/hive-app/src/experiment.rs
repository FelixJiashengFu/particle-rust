use hive_analytics::sweep::{
    sweep_run_filename, sweep_run_materials_filename, SweepCondition as ManifestCondition,
    SweepManifest, SWEEP_SUMMARY_FILENAME,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hive_analytics::{
    benjamini_hochberg_fdr, ensemble_stats, format_csv_field, student_t_two_sided_p_value,
    to_finite_json_value, welch_satterthwaite_df, write_finite_json_pretty, AnalyticsExportConfig,
    AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables, EnsembleStats, ExportCaveats,
    MaterialsOptions, RunProvenance, ANALYTICS_SCHEMA_VERSION,
};
use hive_core::{canonicalize_param_path, ensure_valid_config, RuntimeOverrides, SimulationConfig};
use hive_gpu::GpuSimulation;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::cli::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, CompareArgs, CompareSortBy, SweepArgs,
};
use crate::export_helpers::{
    resolve_analytics_params, resolve_and_save_materials_csv, resolve_materials_options,
    save_thermo_csv, APP_VERSION,
};
use crate::headless::{drive_headless_simulation, HeadlessDriverOptions, SimBackend};
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, sha256_file, validate_output_dir, write_manifest_json,
    ConditionRef, DiagnosticsStatus, ParameterAxisRef, StudyArtifacts, StudyKind, StudyManifestV2,
    STUDY_SCHEMA_V2,
};

/// Maximum number of discrete values allowed on a single sweep axis (`--param` or `--linspace`).
pub const MAX_SWEEP_AXIS_VALUES: usize = 10_000;

/// Maximum number of seeds allowed in a single sweep (`--seeds` or `--seed-count`).
pub const MAX_SWEEP_SEEDS: usize = 10_000;

/// Maximum total number of sweep jobs (Cartesian grid conditions × seeds) allowed in one sweep.
pub const MAX_SWEEP_JOBS: usize = 100_000;

/// Maximum byte size allowed for a single JSON summary or sweep manifest file in `compare`.
pub const MAX_SUMMARY_JSON_BYTES: usize = 16 * 1024 * 1024;

/// One validated parameter sweep axis with its canonical path and ordered values.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SweepAxis {
    pub path: String,
    pub values: Vec<f32>,
}

/// Validates that `val` is finite.
pub fn ensure_finite_f32(val: f32, context_desc: &str) -> Result<f32> {
    if !val.is_finite() {
        bail!("Non-finite numeric value `{val}` in `{context_desc}`.");
    }
    Ok(val)
}

/// Validates that all values in `values` are finite, and optionally distinct.
pub fn validate_finite_values(
    values: &[f32],
    require_distinct: bool,
    context_desc: &str,
) -> Result<()> {
    for (i, &val) in values.iter().enumerate() {
        ensure_finite_f32(val, context_desc)?;
        if require_distinct && values[..i].contains(&val) {
            bail!("Duplicate value `{val}` in `{context_desc}`.");
        }
    }
    Ok(())
}

/// Validates that `seeds` is non-empty, within `max_seeds`, and contains no duplicates.
pub fn validate_unique_seeds(seeds: &[u64], max_seeds: usize, label: &str) -> Result<()> {
    if seeds.is_empty() {
        bail!("`{label}` must contain at least one seed.");
    }
    if seeds.len() > max_seeds {
        bail!(
            "`{label}` count ({}) exceeds maximum allowed seeds ({max_seeds}).",
            seeds.len()
        );
    }
    let unique: BTreeSet<_> = seeds.iter().copied().collect();
    if unique.len() != seeds.len() {
        bail!("`{label}` must not contain duplicate seeds.");
    }
    Ok(())
}

/// Applies a finite parameter mutation to `cfg`, verifying it succeeds and optionally
/// round-trips exactly via `get_param_by_path`.
pub fn apply_param_mutation(
    cfg: &mut SimulationConfig,
    path: &str,
    value: f32,
    require_exact: bool,
    context_desc: &str,
) -> Result<()> {
    ensure_finite_f32(value, context_desc)?;
    if !cfg.set_param_by_path(path, value) {
        bail!(
            "Unknown or unsupported parameter path `{path}` in `{context_desc}`. \
             Expected `simulation.<field>`, `simulation.size.<x|y|z>`, \
             `particles.<species>.<field>`, or `interactions.<force>.<scope>.<param>`."
        );
    }
    if require_exact && cfg.get_param_by_path(path) != Some(value) {
        bail!("Parameter cannot be applied exactly: {path}");
    }
    Ok(())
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
    apply_param_mutation(&mut probe, &canon, sample_value, false, flag_desc)?;
    Ok(canon)
}

fn parse_finite_f32(raw: &str, context_desc: &str) -> Result<f32> {
    let val: f32 = raw
        .trim()
        .parse()
        .with_context(|| format!("Invalid numeric value `{raw}` in `{context_desc}`"))?;
    ensure_finite_f32(val, context_desc)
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
        validate_unique_seeds(list, MAX_SWEEP_SEEDS, "--seeds")?;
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
    bundle_dir: Option<PathBuf>,
    thermo_csv_path: PathBuf,
    materials_csv_path: Option<PathBuf>,
}

struct SweepRunOutcome {
    condition_index: usize,
    seed: u64,
    file_name: String,
    bundle_dir: Option<String>,
    thermo_file_name: String,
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
    include_curves: bool,
    materials_opts: Option<MaterialsOptions>,
    analytics: &'a AnalyticsCliArgs,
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
    export_cfg.params =
        resolve_analytics_params(&cfg, ctx.analysis, ctx.analytics, ctx.materials_opts)?;
    export_cfg.include_curves = ctx.include_curves;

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

    validate_output_dir(&args.out_dir, true)?;
    let parent = args
        .out_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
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
                jobs.iter()
                    .map(|job| execute_sweep_job(&exec_ctx, job, Some(&mut gpu_sim)))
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
    let provenance_summary = json!({
        "schema_version": first_prov.map(|p| p.schema_version.as_str()).unwrap_or(ANALYTICS_SCHEMA_VERSION),
        "app_version": first_prov.map(|p| p.app_version.as_str()).unwrap_or(APP_VERSION),
        "preset_id": preset_id,
        "config_path": config_path,
        "dt": to_finite_json_value(&base_cfg.simulation.dt)?,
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
        "Particle HIVE parameter sweep with per-run summaries, thermodynamic series, and ensemble statistics.",
    )?;
    publish_staged_dir(stage_dir, &args.out_dir, true)?;

    println!(
        "Sweep complete: {} runs in {:.2}s -> {}, {}",
        outcomes.len(),
        total_wall_secs,
        args.out_dir.join(SWEEP_SUMMARY_FILENAME).display(),
        args.out_dir.join("sweep_table.csv").display()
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
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let file = options
        .open(path)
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

#[derive(Debug, Clone, serde::Serialize)]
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
            format_csv_field(&r.observable),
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

fn format_condition_params(params: &BTreeMap<String, Value>) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect::<Vec<_>>()
        .join(", ")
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

#[derive(Debug, serde::Serialize)]
struct ComparisonDiagnostics {
    compatibility_warnings: Vec<CompatibilityWarning>,
    baseline_caveats: CaveatsSummary,
    candidate_caveats: CaveatsSummary,
}

fn comparison_diagnostics(
    base_meta: &[RunMetadata],
    cand_meta: &[RunMetadata],
    strict: bool,
) -> Result<ComparisonDiagnostics> {
    let compatibility_warnings = check_compatibility(base_meta, cand_meta);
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

    if strict && (!compatibility_warnings.is_empty() || !caveat_warning_lines.is_empty()) {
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

    Ok(ComparisonDiagnostics {
        compatibility_warnings,
        baseline_caveats,
        candidate_caveats,
    })
}

fn glob_match_chars(text: &[char], pat: &[char]) -> bool {
    let (mut ti, mut pi) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti: usize = 0;

    while ti < text.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == text[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

fn matches_filter_pattern(observable: &str, pattern: &str) -> bool {
    let obs_lower = observable.to_ascii_lowercase();
    let pat_lower = pattern.to_ascii_lowercase();
    if pat_lower.contains('*') || pat_lower.contains('?') {
        let text_chars: Vec<char> = obs_lower.chars().collect();
        let pat_chars: Vec<char> = pat_lower.chars().collect();
        glob_match_chars(&text_chars, &pat_chars)
    } else {
        obs_lower.contains(&pat_lower)
    }
}

fn sort_key_for_row(row: &ObservableComparison, sort_by: CompareSortBy) -> Option<f64> {
    match sort_by {
        CompareSortBy::Name => None,
        CompareSortBy::AbsZ => row.z_score.map(f64::abs),
        CompareSortBy::AbsDelta => Some(row.delta.abs()),
        CompareSortBy::AbsRelDelta => row.rel_delta.map(f64::abs),
    }
}

fn filter_sort_truncate_rows(
    mut rows: Vec<ObservableComparison>,
    filters: &[String],
    sort_by: CompareSortBy,
    top: Option<usize>,
) -> Result<(Vec<ObservableComparison>, usize, usize)> {
    let total_shared = rows.len();
    let available_sections: BTreeSet<String> = rows
        .iter()
        .map(|r| {
            r.observable
                .split('.')
                .next()
                .unwrap_or(&r.observable)
                .to_string()
        })
        .collect();

    if !filters.is_empty() {
        rows.retain(|r| {
            filters
                .iter()
                .any(|pat| matches_filter_pattern(&r.observable, pat))
        });
        if rows.is_empty() {
            let patterns_desc = filters.join(", ");
            let sections_desc = available_sections
                .into_iter()
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "No shared observables matched `--filter` [{patterns_desc}]. \
                 Available top-level observable sections: [{sections_desc}]."
            );
        }
    }

    let matched_count = rows.len();

    match sort_by {
        CompareSortBy::Name => rows.sort_by(|a, b| a.observable.cmp(&b.observable)),
        CompareSortBy::AbsZ | CompareSortBy::AbsDelta | CompareSortBy::AbsRelDelta => {
            rows.sort_by(|a, b| {
                match (sort_key_for_row(a, sort_by), sort_key_for_row(b, sort_by)) {
                    (Some(va), Some(vb)) => vb
                        .total_cmp(&va)
                        .then_with(|| a.observable.cmp(&b.observable)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => a.observable.cmp(&b.observable),
                }
            });
        }
    }

    if let Some(limit) = top {
        if limit == 0 {
            bail!("`--top` must be >= 1.");
        }
        rows.truncate(limit);
    }

    Ok((rows, matched_count, total_shared))
}

fn compute_pairwise_comparison(
    base: &EnsembleInput,
    cand: &EnsembleInput,
) -> Result<Vec<ObservableComparison>> {
    let mut rows = Vec::new();
    for (key, b_vals) in &base.observables {
        let Some(c_vals) = cand.observables.get(key) else {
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
            ComparisonStats::from_runs(b_st, base.blocked_sems.get(key).map(Vec::as_slice));
        let (c_st, candidate_sem_source) =
            ComparisonStats::from_runs(c_st, cand.blocked_sems.get(key).map(Vec::as_slice));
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

    Ok(rows)
}

fn comparison_rows_to_json(rows: &[ObservableComparison]) -> Result<Vec<Value>> {
    rows.iter()
        .map(|row| {
            let mut value = to_finite_json_value(row)?;
            value["sem_source"] = Value::from(row.sem_source());
            Ok(value)
        })
        .collect()
}

fn print_compare_table(
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    show_footer: bool,
) {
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
    for r in rows {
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
                r.candidate_sem_source.as_str(),
            )
        );
    }
    if show_footer {
        if matched_count < total_shared {
            println!(
                "Showing {} of {} matched observables ({} total shared).",
                rows.len(),
                matched_count,
                total_shared
            );
        } else {
            println!(
                "Showing {} of {} matched observables.",
                rows.len(),
                matched_count
            );
        }
    }
}

fn format_compare_markdown_table(rows: &[ObservableComparison]) -> String {
    let mut md = String::from(
        "| observable | baseline (mean ± SEM) | candidate (mean ± SEM) | delta | rel % | comb SEM | z-score | SEM source |\n\
         |:---|---:|---:|---:|---:|---:|---:|:---|\n",
    );
    for r in rows {
        let base_str = format!(
            "{:.4} ± {}",
            r.baseline.mean,
            r.baseline
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into())
        );
        let cand_str = format!(
            "{:.4} ± {}",
            r.candidate.mean,
            r.candidate
                .sem
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "—".into())
        );
        let rel_str = match r.rel_delta {
            Some(v) => format!("{:+.2}%", v * 100.0),
            None => "—".to_string(),
        };
        let comb_str = r
            .combined_sem
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "—".into());
        let z_str = match r.z_score {
            Some(v) => format!("{v:+.2}"),
            None => "—".to_string(),
        };
        md.push_str(&format!(
            "| `{}` | {} | {} | {:+.4} | {} | {} | {} | {}/{} |\n",
            r.observable,
            base_str,
            cand_str,
            r.delta,
            rel_str,
            comb_str,
            z_str,
            r.baseline_sem_source.as_str(),
            r.candidate_sem_source.as_str()
        ));
    }
    md
}

struct CompareViewOpts<'a> {
    filters: &'a [String],
    sort_by: CompareSortBy,
    top: Option<usize>,
}

fn format_compare_metadata_lines(view: &CompareViewOpts<'_>) -> String {
    let filter_desc = if view.filters.is_empty() {
        "none".to_string()
    } else {
        view.filters.join(", ")
    };
    let top_desc = view
        .top
        .map(|n| n.to_string())
        .unwrap_or_else(|| "all".to_string());
    format!(
        "- **Filter**: `{filter_desc}`\n- **Sort**: `{}`\n- **Top**: `{top_desc}`\n",
        view.sort_by.as_str()
    )
}

fn write_compare_markdown(
    path: &Path,
    baseline_count: usize,
    candidate_count: usize,
    rows: &[ObservableComparison],
    matched_count: usize,
    total_shared: usize,
    view: &CompareViewOpts<'_>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut md = String::new();
    md.push_str("# Observable Comparison\n\n");
    md.push_str(&format!(
        "- **Runs**: baseline `n={baseline_count}` vs candidate `n={candidate_count}`\n"
    ));
    md.push_str(&format_compare_metadata_lines(view));
    md.push('\n');
    md.push_str(&format_compare_markdown_table(rows));
    md.push_str(&format!(
        "\nShowing {} of {} matched observables ({} shared).\n",
        rows.len(),
        matched_count,
        total_shared
    ));
    fs::write(path, md).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

struct ConditionComparison {
    diagnostics: ComparisonDiagnostics,
    condition_index: usize,
    params: BTreeMap<String, Value>,
    candidate_files: Vec<PathBuf>,
    rows: Vec<ObservableComparison>,
    matched_count: usize,
    total_shared: usize,
}

fn write_multi_condition_compare_csv(
    path: &Path,
    comparisons: &[ConditionComparison],
) -> Result<()> {
    ensure_parent_dir(path)?;
    let file =
        File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "condition_index,condition_params,observable,baseline_n,baseline_mean,baseline_std,baseline_sem,candidate_n,candidate_mean,candidate_std,candidate_sem,delta,rel_delta,combined_sem,z_score,sem_source,baseline_sem_source,candidate_sem_source,welch_df,p_value,fdr_q_value,observable_tier"
    )?;
    for comp in comparisons {
        let params_cell = format_csv_field(&format_condition_params(&comp.params));
        for r in &comp.rows {
            let rel = r.rel_delta.map(|v| format!("{v:.8}")).unwrap_or_default();
            let z = r.z_score.map(|v| format!("{v:.6}")).unwrap_or_default();
            writeln!(
                w,
                "{},{},{},{},{:.8},{},{},{},{:.8},{},{},{:.8},{},{},{},{},{},{},{},{},{},{}",
                comp.condition_index,
                params_cell,
                format_csv_field(&r.observable),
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
                format_optional(r.welch_df, 8),
                format_optional(r.p_value, 8),
                format_optional(r.fdr_q_value, 8),
                r.observable_tier.as_str()
            )?;
        }
    }
    w.flush()?;
    Ok(())
}

fn write_multi_condition_compare_markdown(
    path: &Path,
    sweep_dir: &Path,
    baseline_condition: usize,
    baseline_params: &BTreeMap<String, Value>,
    baseline_count: usize,
    comparisons: &[ConditionComparison],
    view: &CompareViewOpts<'_>,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut md = String::new();
    let base_params_str = format_condition_params(baseline_params);
    md.push_str("# Multi-Condition Sweep Comparison\n\n");
    md.push_str(&format!(
        "- **Sweep directory**: `{}`\n",
        sweep_dir.display()
    ));
    if base_params_str.is_empty() {
        md.push_str(&format!(
            "- **Baseline condition**: `{baseline_condition}` (`n={baseline_count}`)\n"
        ));
    } else {
        md.push_str(&format!(
            "- **Baseline condition**: `{baseline_condition}` ({base_params_str}, `n={baseline_count}`)\n"
        ));
    }
    md.push_str(&format!(
        "- **Compared conditions**: `{}`\n",
        comparisons.len()
    ));
    md.push_str(&format_compare_metadata_lines(view));

    for comp in comparisons {
        let params_str = format_condition_params(&comp.params);
        if params_str.is_empty() {
            md.push_str(&format!(
                "\n## Condition {} (n={} vs baseline n={})\n\n",
                comp.condition_index,
                comp.candidate_files.len(),
                baseline_count
            ));
        } else {
            md.push_str(&format!(
                "\n## Condition {} ({params_str}; n={} vs baseline n={})\n\n",
                comp.condition_index,
                comp.candidate_files.len(),
                baseline_count
            ));
        }
        md.push_str(&format_compare_markdown_table(&comp.rows));
        md.push_str(&format!(
            "\nShowing {} of {} matched observables ({} shared).\n",
            comp.rows.len(),
            comp.matched_count,
            comp.total_shared
        ));
    }
    fs::write(path, md).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

fn cmd_compare_all_conditions(args: CompareArgs) -> Result<()> {
    if !args.against.is_empty() {
        bail!("`--all-conditions` compares conditions within a single sweep directory; do not pass `--against`.");
    }
    if args.against_condition.is_some() {
        bail!("`--against-condition` cannot be combined with `--all-conditions`.");
    }
    if args.pool_conditions {
        bail!("`--pool-conditions` cannot be combined with `--all-conditions`.");
    }
    if args.baseline.len() != 1 {
        bail!(
            "`--all-conditions` expects a single sweep directory path, got {}.",
            args.baseline.len()
        );
    }
    let sweep_dir = &args.baseline[0];
    if !sweep_dir.is_dir() {
        bail!(
            "`--all-conditions` requires a sweep directory containing `sweep_summary.json`, but `{}` is not a directory.",
            sweep_dir.display()
        );
    }
    let manifest_path = sweep_dir.join(SWEEP_SUMMARY_FILENAME);
    if !manifest_path.try_exists()? {
        bail!(
            "`--all-conditions` requires a sweep directory containing `sweep_summary.json`, but `{}` does not contain one.",
            sweep_dir.display()
        );
    }
    let manifest_text = read_json_file_bounded(&manifest_path, "sweep manifest")?;
    let manifest: SweepManifest = serde_json::from_str(&manifest_text)
        .with_context(|| format!("Invalid sweep manifest `{}`", manifest_path.display()))?;
    let mut ids = BTreeSet::new();
    for cond in &manifest.conditions {
        if !ids.insert(cond.condition_index) {
            bail!(
                "Duplicate condition {} in `{}`.",
                cond.condition_index,
                manifest_path.display()
            );
        }
    }
    if ids.len() < 2 {
        bail!(
            "`--all-conditions` requires at least 2 conditions in `{}`, found {}.",
            manifest_path.display(),
            ids.len()
        );
    }

    let baseline_cond_idx = args.baseline_condition.unwrap_or(0);
    let Some(base_manifest_cond) = manifest
        .conditions
        .iter()
        .find(|c| c.condition_index == baseline_cond_idx)
    else {
        let available = manifest
            .conditions
            .iter()
            .map(|c| c.condition_index.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        bail!(
            "baseline condition {baseline_cond_idx} not found in `{}`. Available conditions: [{available}].",
            manifest_path.display()
        );
    };

    let base_files =
        resolve_directory_summary_files(sweep_dir, "baseline", Some(baseline_cond_idx), false)?;
    let base_ensemble = load_ensemble_observables(base_files, "baseline")?;

    let mut other_conditions: Vec<&ManifestCondition> = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index != baseline_cond_idx)
        .collect();
    other_conditions.sort_by_key(|c| c.condition_index);

    let mut comparisons = Vec::with_capacity(other_conditions.len());
    for cond in other_conditions {
        let cand_files = resolve_directory_summary_files(
            sweep_dir,
            "candidate",
            Some(cond.condition_index),
            false,
        )?;
        let cand_ensemble = load_ensemble_observables(cand_files, "candidate")?;
        let diagnostics = comparison_diagnostics(
            &base_ensemble.metadata,
            &cand_ensemble.metadata,
            args.strict,
        )?;
        let raw_rows = compute_pairwise_comparison(&base_ensemble, &cand_ensemble)?;
        let (rows, matched_count, total_shared) =
            filter_sort_truncate_rows(raw_rows, &args.filter, args.sort_by, args.top)?;
        comparisons.push(ConditionComparison {
            diagnostics,
            condition_index: cond.condition_index,
            params: cond.params.clone(),
            candidate_files: cand_ensemble.files,
            rows,
            matched_count,
            total_shared,
        });
    }

    let base_params_str = format_condition_params(&base_manifest_cond.params);
    let show_footer = args.top.is_some();
    for (idx, comp) in comparisons.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let cand_params_str = format_condition_params(&comp.params);
        let base_label = if base_params_str.is_empty() {
            format!("condition {baseline_cond_idx}")
        } else {
            format!("condition {baseline_cond_idx} ({base_params_str})")
        };
        let cand_label = if cand_params_str.is_empty() {
            format!("condition {}", comp.condition_index)
        } else {
            format!("condition {} ({cand_params_str})", comp.condition_index)
        };
        println!(
            "Comparing baseline {base_label} (n={}) vs {cand_label} (n={}) across {} matched observables (sort={}):",
            base_ensemble.files.len(),
            comp.candidate_files.len(),
            comp.matched_count,
            args.sort_by.as_str()
        );
        print_compare_table(
            &comp.rows,
            comp.matched_count,
            comp.total_shared,
            show_footer,
        );
    }

    if let Some(json_path) = &args.out_json {
        let comparisons_json: Vec<Value> = comparisons
            .iter()
            .map(|c| {
                Ok(json!({
                    "condition_index": c.condition_index,
                    "compatibility_warnings": c.diagnostics.compatibility_warnings,
                    "baseline_caveats": c.diagnostics.baseline_caveats,
                    "candidate_caveats": c.diagnostics.candidate_caveats,
                    "params": c.params,
                    "candidate_files": c.candidate_files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                    "candidate_count": c.candidate_files.len(),
                    "total_shared": c.total_shared,
                    "matched_count": c.matched_count,
                    "observables": comparison_rows_to_json(&c.rows)?,
                }))
            })
            .collect::<Result<_>>()?;
        let mut report = serde_json::Map::new();
        report.insert(
            "sweep_dir".to_string(),
            json!(sweep_dir.display().to_string()),
        );
        report.insert("baseline_condition".to_string(), json!(baseline_cond_idx));
        report.insert(
            "baseline_params".to_string(),
            json!(base_manifest_cond.params),
        );
        report.insert(
            "baseline_files".to_string(),
            json!(base_ensemble
                .files
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()),
        );
        report.insert(
            "baseline_count".to_string(),
            json!(base_ensemble.files.len()),
        );
        report.insert("filter".to_string(), json!(args.filter));
        report.insert("sort_by".to_string(), json!(args.sort_by.as_str()));
        if let Some(top) = args.top {
            report.insert("top".to_string(), json!(top));
        }
        report.insert("comparisons".to_string(), Value::Array(comparisons_json));
        write_finite_json_pretty(json_path, &Value::Object(report))?;
        println!("Wrote Comparison JSON: {}", json_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        write_multi_condition_compare_csv(csv_path, &comparisons)?;
        println!("Wrote Comparison CSV: {}", csv_path.display());
    }

    if let Some(md_path) = &args.out_md {
        let view = CompareViewOpts {
            filters: &args.filter,
            sort_by: args.sort_by,
            top: args.top,
        };
        write_multi_condition_compare_markdown(
            md_path,
            sweep_dir,
            baseline_cond_idx,
            &base_manifest_cond.params,
            base_ensemble.files.len(),
            &comparisons,
            &view,
        )?;
        println!("Wrote Comparison Markdown: {}", md_path.display());
    }

    Ok(())
}

/// Executes the `compare` subcommand.
pub fn cmd_compare(args: CompareArgs) -> Result<()> {
    if args.all_conditions {
        return cmd_compare_all_conditions(args);
    }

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

    let base_ensemble = load_ensemble_observables(base_files, "baseline")?;
    let cand_ensemble = load_ensemble_observables(cand_files, "candidate")?;

    let diagnostics = comparison_diagnostics(
        &base_ensemble.metadata,
        &cand_ensemble.metadata,
        args.strict,
    )?;
    let raw_rows = compute_pairwise_comparison(&base_ensemble, &cand_ensemble)?;
    let (rows, matched_count, total_shared) =
        filter_sort_truncate_rows(raw_rows, &args.filter, args.sort_by, args.top)?;

    println!(
        "Comparing baseline (n={}) vs candidate (n={}) across {} shared observables:",
        base_ensemble.files.len(),
        cand_ensemble.files.len(),
        matched_count
    );
    print_compare_table(&rows, matched_count, total_shared, args.top.is_some());

    if let Some(json_path) = &args.out_json {
        let obs_json = comparison_rows_to_json(&rows)?;
        let report = json!({
            "baseline_files": base_ensemble.files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "candidate_files": cand_ensemble.files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "baseline_count": base_ensemble.files.len(),
            "candidate_count": cand_ensemble.files.len(),
            "compatibility_warnings": diagnostics.compatibility_warnings,
            "baseline_caveats": diagnostics.baseline_caveats,
            "candidate_caveats": diagnostics.candidate_caveats,
            "observables": obs_json,
        });
        write_finite_json_pretty(json_path, &report)?;
        println!("Wrote Comparison JSON: {}", json_path.display());
    }

    if let Some(csv_path) = &args.out_csv {
        write_compare_csv(csv_path, &rows)?;
        println!("Wrote Comparison CSV: {}", csv_path.display());
    }

    if let Some(md_path) = &args.out_md {
        let view = CompareViewOpts {
            filters: &args.filter,
            sort_by: args.sort_by,
            top: args.top,
        };
        write_compare_markdown(
            md_path,
            base_ensemble.files.len(),
            cand_ensemble.files.len(),
            &rows,
            matched_count,
            total_shared,
            &view,
        )?;
        println!("Wrote Comparison Markdown: {}", md_path.display());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn comparison_json_keeps_missing_uncertainties_and_rejects_nonfinite_means() {
        let single = ComparisonStats {
            n: 1,
            mean: 1.0,
            std: None,
            sem: None,
            min: 1.0,
            max: 1.0,
        };
        let mut row = ObservableComparison {
            observable: "thermodynamics.temperature".into(),
            baseline: single.clone(),
            candidate: single,
            delta: 0.0,
            rel_delta: Some(0.0),
            combined_sem: None,
            z_score: None,
            welch_df: None,
            p_value: None,
            fdr_q_value: None,
            observable_tier: ObservableTier::InstantaneousFinalFrame,
            baseline_sem_source: SemSource::Unavailable,
            candidate_sem_source: SemSource::Unavailable,
        };
        let rows = comparison_rows_to_json(std::slice::from_ref(&row)).unwrap();
        assert_eq!(rows[0]["baseline"].get("sem"), Some(&Value::Null));
        assert_eq!(rows[0]["sem_source"], "unavailable");
        row.baseline.mean = f64::NAN;
        let err = comparison_rows_to_json(&[row])
            .expect_err("a non-finite mean must not silently become null");
        assert!(err.to_string().contains("baseline.mean"), "{err}");
    }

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
    fn set_overrides_deduplicate_simulation_and_size_aliases_with_yaml_params() {
        let yaml = r#"
simulation:
  count: 16
  dt: !param;min=0.0005;max=0.01 0.002
  size:
    width: !param;min=20;max=100 50
    height: 50
particles:
  A:
    mass: 1.0
    radius: 1.0
    distribution: 1.0
"#;
        let cfg = parse_yaml_config(yaml).expect("parse yaml");
        let overrides = parse_and_validate_set_overrides(
            &[
                "simulation.dt=0.001".to_string(),
                "simulation.dT=0.005".to_string(),
                "simulation.size.x=80".to_string(),
                "simulation.size.width=90".to_string(),
                "particles.A.Mass=2.5".to_string(),
                "particles.A.mass=3.0".to_string(),
            ],
            &cfg,
        )
        .expect("canonical alias overrides");

        assert_eq!(overrides.params.len(), 3, "params: {:?}", overrides.params);
        assert_eq!(overrides.params.get("simulation.dT"), Some(&0.005));
        assert_eq!(overrides.params.get("simulation.size.width"), Some(&90.0));
        assert_eq!(overrides.params.get("particles.A.mass"), Some(&3.0));

        // Keys match the canonicalized YAML !param paths.
        for spec in &cfg.live_params {
            assert!(
                overrides.params.contains_key(&spec.path),
                "expected override key `{}` in {:?}",
                spec.path,
                overrides.params
            );
        }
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
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            include_curves: false,
            out_bundles: false,
            materials: Default::default(),
            analytics: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep");

        assert!(sweep_dir.join("run_c000_s1.json").is_file());
        assert!(sweep_dir.join("run_c000_s2.json").is_file());
        assert!(sweep_dir.join("run_c001_s1.json").is_file());
        assert!(sweep_dir.join("run_c001_s2.json").is_file());
        assert!(sweep_dir.join(SWEEP_SUMMARY_FILENAME).is_file());
        assert!(sweep_dir.join("sweep_table.csv").is_file());

        let summary_val: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap(),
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(diff_json.clone()),
            out_csv: Some(diff_csv.clone()),
            out_md: None,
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: None,
            out_csv: None,
            out_md: None,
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(cond_diff_json.clone()),
            out_csv: Some(cond_diff_csv.clone()),
            out_md: None,
            strict: false,
        })
        .expect("cmd_compare with --baseline-condition 0 --against-condition 1");
        let cond_cmp_val: Value =
            serde_json::from_str(&fs::read_to_string(&cond_diff_json).unwrap()).unwrap();
        assert_eq!(cond_cmp_val["baseline_count"], 2);
        assert_eq!(cond_cmp_val["candidate_count"], 2);
        assert_eq!(cond_cmp_val["observables"], cmp_val["observables"]);
        for row in cond_cmp_val["observables"].as_array().unwrap() {
            let b_n = row["baseline"]["n"].as_u64().unwrap_or(0);
            let c_n = row["candidate"]["n"].as_u64().unwrap_or(0);
            if b_n >= 2 && c_n >= 2 {
                assert_eq!(row["sem_source"], "ensemble");
            }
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: None,
            out_csv: None,
            out_md: None,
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(pooled_json.clone()),
            out_csv: None,
            out_md: None,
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
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("18_oled_host_guest".to_string()),
            },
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
            include_curves: false,
            out_bundles: false,
            materials: Default::default(),
            analytics: Default::default(),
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
            &fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap(),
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
            analytics: Default::default(),
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            analytics: Default::default(),
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("18_oled_host_guest".to_string()),
            },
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
            xyz_include_analytics: false,
            set: vec!["simulation.count=48".to_string()],
            analysis: analysis.clone(),
            materials: Default::default(),
            analytics: Default::default(),
        })
        .expect("cmd_run");

        cmd_sweep(SweepArgs {
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("18_oled_host_guest".to_string()),
            },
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
            include_curves: false,
            out_bundles: false,
            materials: Default::default(),
            analytics: Default::default(),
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(cmp_json.clone()),
            out_csv: None,
            out_md: None,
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(out_json.clone()),
            out_csv: None,
            out_md: None,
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
            analytics: Default::default(),
            out_materials: false,
            include_curves: false,
            out_bundles: false,

            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            analytics: Default::default(),
            out_materials: false,
            include_curves: false,
            out_bundles: false,

            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            analytics: Default::default(),
            out_materials: false,
            include_curves: false,
            out_bundles: false,

            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            bundle_dir: None,

            thermo_csv_path: tmp_root.join("direct_job_thermo.csv"),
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
                include_curves: false,
                materials_opts: None,
                analytics: &AnalyticsCliArgs::default(),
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
            analytics: Default::default(),
            out_materials: false,
            include_curves: false,
            out_bundles: false,

            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            source: crate::cli::ConfigSourceArgs {
                config: Some(cfg_path),
                preset: None,
            },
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
            include_curves: false,
            out_bundles: false,
            materials: Default::default(),
            analytics: Default::default(),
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
            bundle_dir: None,
            thermo_csv_path: tmp_root.join("run_c000_s1_thermo.csv"),
            materials_csv_path: None,
        };

        let outcome = execute_sweep_job(
            &SweepExecContext {
                base_cfg: &cfg,
                preset_id: None,
                config_path: None,
                backend: BackendChoice::Cpu,
                steps: 0,
                include_curves: false,
                materials_opts: None,
                analytics: &AnalyticsCliArgs::default(),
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: Some(out_json.clone()),
            out_csv: Some(out_csv.clone()),
            out_md: None,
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
                all_conditions: false,
                filter: vec![],
                sort_by: CompareSortBy::Name,
                top: None,
                out_json: Some(out_json.clone()),
                out_csv: None,
                out_md: None,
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: None,
            out_csv: None,
            out_md: None,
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
        let manifest = dir.join(SWEEP_SUMMARY_FILENAME);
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
            source: crate::cli::ConfigSourceArgs {
                config: Some(cfg_path.clone()),
                preset: None,
            },
            out_bundles: false,
            include_curves: false,
            analytics: Default::default(),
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
            analytics: &Default::default(),
            include_curves: false,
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
                    bundle_dir: None,
                    thermo_csv_path: fresh_out.clone().with_extension("csv"),
                };
                // Passing None forces a fresh GpuSimulation::new_headless run via SimBackend::try_new.
                let fresh_outcome =
                    execute_sweep_job(&exec_ctx, &job, None).expect("fresh GPU sweep job");

                let reused_json: Value = serde_json::from_str(
                    &fs::read_to_string(sweep_dir.join(sweep_run_filename(cond_idx, seed)))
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
            analytics: &Default::default(),
            include_curves: false,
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
            bundle_dir: None,
            thermo_csv_path: tmp_root.join("reused_c000_s5.json").with_extension("csv"),
        };
        execute_sweep_job(&exec_ctx, &job0, Some(&mut gpu)).expect("reused cond0");

        // Condition 1 has no overrides; must match a fresh run with no overrides.
        let job1_reused = SweepJob {
            condition_index: 1,
            seed: 9,
            applied_overrides: BTreeMap::new(),
            out_path: tmp_root.join("reused_c001_s9.json"),
            materials_csv_path: None,
            bundle_dir: None,
            thermo_csv_path: tmp_root.join("reused_c001_s9.json").with_extension("csv"),
        };
        let reused_outcome =
            execute_sweep_job(&exec_ctx, &job1_reused, Some(&mut gpu)).expect("reused cond1");

        let job1_fresh = SweepJob {
            condition_index: 1,
            seed: 9,
            applied_overrides: BTreeMap::new(),
            out_path: tmp_root.join("fresh_c001_s9.json"),
            materials_csv_path: None,
            bundle_dir: None,
            thermo_csv_path: tmp_root.join("fresh_c001_s9.json").with_extension("csv"),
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
            xyz_include_analytics: Default::default(),
            analytics: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            analytics: Default::default(),
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
            &fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap(),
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
    fn write_compare_csv_encodes_untrusted_observable_keys_and_preserves_negative_numbers() {
        let dir = std::env::temp_dir().join(format!(
            "hive_compare_csv_injection_{}_{}",
            std::process::id(),
            line!()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("diff.csv");

        let make_row = |observable: &str, delta: f64| ObservableComparison {
            fdr_q_value: Default::default(),
            observable_tier: classify_observable_tier(observable),
            welch_df: None,
            p_value: Default::default(),
            observable: observable.to_string(),
            baseline: ComparisonStats {
                n: 2,
                mean: 1.0,
                std: Some(0.1),
                sem: Some(0.05),
                min: 0.9,
                max: 1.1,
            },
            candidate: ComparisonStats {
                n: 2,
                mean: 1.0 + delta,
                std: Some(0.1),
                sem: Some(0.05),
                min: 0.9 + delta,
                max: 1.1 + delta,
            },
            delta,
            rel_delta: Some(delta),
            combined_sem: Some(0.07),
            z_score: Some(delta / 0.07),
            baseline_sem_source: SemSource::Ensemble,
            candidate_sem_source: SemSource::Ensemble,
        };

        let rows = vec![
            make_row("thermodynamics.temperature", -1.25),
            make_row("thermodynamics.x,col2\n=2+2", -0.5),
            make_row("=1+1", 0.25),
            make_row("+1+1", 0.0),
            make_row("-1+1", 0.0),
            make_row("@SUM(A1)", 0.0),
            make_row("\t=cmd", 0.0),
            make_row("\r=evil,\"q\"", 0.0),
        ];

        write_compare_csv(&path, &rows).unwrap();
        let text = fs::read_to_string(&path).unwrap();

        // Normal alphanumeric observable and negative numeric values remain unquoted/unprefixed.
        assert!(text.contains("\nthermodynamics.temperature,2,1.00000000,0.10000000,0.05000000,2,-0.25000000,0.10000000,0.05000000,-1.25000000,-1.25000000,"));
        // Comma + newline payload is RFC 4180 quoted and does not split into a new row starting with "=2+2,".
        assert!(text.contains("\n\"thermodynamics.x,col2\n=2+2\",2,"));
        assert!(!text.lines().any(|line| line.starts_with("=2+2,")));
        // Formula prefixes are neutralized with leading single quote.
        assert!(text.contains("\n'=1+1,2,"));
        assert!(text.contains("\n'+1+1,2,"));
        assert!(text.contains("\n'-1+1,2,"));
        assert!(text.contains("\n'@SUM(A1),2,"));
        assert!(text.contains("\n'\t=cmd,2,"));
        assert!(text.contains("\n\"'\r=evil,\"\"q\"\"\",2,"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_sweep_table_csv_encodes_axis_and_observable_headers() {
        let dir = std::env::temp_dir().join(format!(
            "hive_sweep_csv_injection_{}_{}",
            std::process::id(),
            line!()
        ));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sweep_table.csv");

        let axes = vec![
            SweepAxis {
                path: "particles.a,+1+1.radius".into(),
                values: vec![-1.5],
            },
            SweepAxis {
                path: "=evil\"axis\nline2".into(),
                values: vec![2.0],
            },
        ];
        let mut params = BTreeMap::new();
        params.insert("particles.a,+1+1.radius".into(), -1.5);
        params.insert("=evil\"axis\nline2".into(), 2.0);

        let mut stats = BTreeMap::new();
        stats.insert(
            "thermodynamics.temperature".into(),
            EnsembleStats {
                n: 1,
                mean: 1.0,
                std: None,
                sem: None,
                min: 1.0,
                max: 1.0,
            },
        );
        stats.insert(
            "=obs,1".into(),
            EnsembleStats {
                n: 1,
                mean: -2.5,
                std: None,
                sem: None,
                min: -2.5,
                max: -2.5,
            },
        );

        write_sweep_table_csv(
            &path,
            &axes,
            &[params],
            &[stats],
            &[summarize_caveats([None])],
            &[1],
        )
        .unwrap();
        let text = fs::read_to_string(&path).unwrap();

        // Untrusted axis paths and observable headers are quoted and formula-neutralized.
        assert!(!text.contains(",particles.a,+1+1.radius,"));
        assert!(text.contains(",\"particles.a,+1+1.radius\","));
        assert!(text.contains(",\"'=evil\"\"axis\nline2\","));
        assert!(text.contains(",\"'=obs,1_mean\",\"'=obs,1_std\",\"'=obs,1_sem\""));
        assert!(text.contains(",thermodynamics.temperature_mean,thermodynamics.temperature_std,thermodynamics.temperature_sem"));
        // Negative numeric cells remain unprefixed.
        assert!(text.contains("\n0,-1.5,2,1,-2.50000000,,,1.00000000,"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn sweep_include_curves_and_out_bundles_work_and_compare_reads_sweep_dir() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_curves_bundles_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");

        // 3 conditions x 2 seeds with both --include-curves and --out-bundles
        cmd_sweep(SweepArgs {
            analytics: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
            params: vec!["simulation.targetVelocity=0.5,2.0,4.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1, 2]),
            seed_count: None,
            seed_start: 1,
            steps: 20,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            include_curves: true,
            out_bundles: true,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep with --include-curves and --out-bundles");

        // Verify per-run JSON embeds "curves" and passes finite validation
        let run0_val: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
                .unwrap();
        assert!(
            run0_val.get("curves").is_some_and(Value::is_object),
            "run_c000_s1.json should contain embedded `curves` object"
        );
        assert!(run0_val["curves"].get("rdf").is_some());
        assert!(run0_val["curves"].get("structure_factor").is_some());
        assert!(run0_val["curves"].get("msd").is_some());
        assert!(run0_val["curves"].get("velocity_histogram").is_some());
        assert!(run0_val["curves"].get("density_profile").is_some());

        // Verify per-run bundle directory contains all expected files
        let bundle_dir = sweep_dir.join("run_c000_s1");
        assert!(bundle_dir.is_dir(), "expected bundle directory run_c000_s1");
        for expected_file in [
            "manifest.json",
            "summary.json",
            "rdf.csv",
            "structure_factor.csv",
            "msd.csv",
            "velocity_histogram.csv",
            "density_profile.csv",
            "order_history.csv",
            "thermodynamics.csv",
        ] {
            assert!(
                bundle_dir.join(expected_file).is_file(),
                "bundle dir missing `{expected_file}`"
            );
        }

        // Verify sweep_summary.json records relative bundle_dir on every run
        let sweep_summary: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap(),
        )
        .unwrap();
        let runs = sweep_summary["runs"].as_array().unwrap();
        assert_eq!(runs.len(), 6);
        for run in runs {
            let bdir = run["bundle_dir"].as_str().expect("bundle_dir string");
            assert!(
                !bdir.contains('/') && !bdir.contains('\\'),
                "bundle_dir should be relative to sweep dir, got `{bdir}`"
            );
            assert!(sweep_dir.join(bdir).is_dir());
        }

        // Verify filtered, sorted, truncated pairwise compare + Markdown export
        let pair_json = tmp_root.join("pair.json");
        let pair_csv = tmp_root.join("pair.csv");
        let pair_md = tmp_root.join("pair.md");
        cmd_compare(CompareArgs {
            strict: Default::default(),
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: Some(0),
            against_condition: Some(2),
            pool_conditions: false,
            all_conditions: false,
            filter: vec!["order_parameters".to_string(), "*rdf*".to_string()],
            sort_by: CompareSortBy::AbsZ,
            top: Some(5),
            out_json: Some(pair_json.clone()),
            out_csv: Some(pair_csv.clone()),
            out_md: Some(pair_md.clone()),
        })
        .expect("filtered sorted pairwise compare");

        let pair_val: Value =
            serde_json::from_str(&fs::read_to_string(&pair_json).unwrap()).unwrap();
        let pair_obs = pair_val["observables"].as_array().unwrap();
        assert!(!pair_obs.is_empty() && pair_obs.len() <= 5);
        for row in pair_obs {
            let name = row["observable"].as_str().unwrap().to_ascii_lowercase();
            assert!(
                name.contains("order_parameters") || name.contains("rdf"),
                "unexpected filtered observable `{name}`"
            );
        }
        // Check descending |z_score| ordering (with nulls last)
        let mut prev_abs_z: Option<f64> = Some(f64::INFINITY);
        for row in pair_obs {
            match row["z_score"].as_f64() {
                Some(z) => {
                    let prev = prev_abs_z.expect("non-null z_score after null");
                    assert!(z.abs() <= prev + 1e-12);
                    prev_abs_z = Some(z.abs());
                }
                None => {
                    prev_abs_z = None;
                }
            }
        }

        let pair_md_text = fs::read_to_string(&pair_md).unwrap();
        assert!(pair_md_text.contains("| observable | baseline (mean ± SEM) |"));
        assert!(pair_md_text.contains("**Sort**: `abs-z`"));
        assert!(pair_md_text.contains("**Top**: `5`"));
        assert!(pair_md_text.contains("Showing "));

        // Verify empty filter returns actionable error listing top-level sections
        let empty_filter_err = cmd_compare(CompareArgs {
            strict: Default::default(),
            baseline: vec![sweep_dir.clone()],
            against: vec![sweep_dir.clone()],
            baseline_condition: Some(0),
            against_condition: Some(1),
            pool_conditions: false,
            all_conditions: false,
            filter: vec!["nonexistent_observable_xyz".to_string()],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: None,
            out_csv: None,
            out_md: None,
        })
        .unwrap_err();
        let err_msg = empty_filter_err.to_string();
        assert!(
            err_msg.contains("Available top-level observable sections")
                && err_msg.contains("thermodynamics")
                && err_msg.contains("order_parameters"),
            "unexpected empty-filter error: {err_msg}"
        );

        // Verify --all-conditions produces pairwise comparisons for every non-baseline condition
        let all_json = tmp_root.join("all.json");
        let all_csv = tmp_root.join("all.csv");
        let all_md = tmp_root.join("all.md");
        cmd_compare(CompareArgs {
            strict: Default::default(),
            baseline: vec![sweep_dir.clone()],
            against: vec![],
            baseline_condition: None, // defaults to 0
            against_condition: None,
            pool_conditions: false,
            all_conditions: true,
            filter: vec![],
            sort_by: CompareSortBy::AbsDelta,
            top: Some(8),
            out_json: Some(all_json.clone()),
            out_csv: Some(all_csv.clone()),
            out_md: Some(all_md.clone()),
        })
        .expect("compare --all-conditions");

        let all_val: Value = serde_json::from_str(&fs::read_to_string(&all_json).unwrap()).unwrap();
        assert_eq!(all_val["baseline_condition"], 0);
        assert_eq!(all_val["sort_by"], "abs-delta");
        assert_eq!(all_val["top"], 8);
        let comps = all_val["comparisons"].as_array().unwrap();
        assert_eq!(comps.len(), 2);
        assert_eq!(comps[0]["condition_index"], 1);
        assert_eq!(comps[1]["condition_index"], 2);
        for comp in comps {
            let obs = comp["observables"].as_array().unwrap();
            assert_eq!(obs.len(), 8);
            let mut prev_abs_d = f64::INFINITY;
            for row in obs {
                let d = row["delta"].as_f64().unwrap().abs();
                assert!(d <= prev_abs_d + 1e-12);
                prev_abs_d = d;
            }
        }

        let all_csv_text = fs::read_to_string(&all_csv).unwrap();
        let all_csv_lines: Vec<&str> = all_csv_text.lines().collect();
        assert!(all_csv_lines[0].starts_with("condition_index,condition_params,observable,"));
        assert_eq!(all_csv_lines.len(), 1 + 2 * 8);

        let all_md_text = fs::read_to_string(&all_md).unwrap();
        assert!(all_md_text.contains("# Multi-Condition Sweep Comparison"));
        assert!(all_md_text.contains("## Condition 1 "));
        assert!(all_md_text.contains("## Condition 2 "));

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[test]
    fn compare_filter_glob_and_sort_tie_breaking_and_single_seed_all_conditions() {
        assert!(matches_filter_pattern(
            "order_parameters.psi6_global",
            "ORDER_PARAMETERS"
        ));
        assert!(matches_filter_pattern(
            "statistics.rdf_shells.first_peak_r",
            "*rdf_shells*"
        ));
        assert!(matches_filter_pattern(
            "order_parameters.q4_global",
            "order_parameters.q?_global"
        ));
        assert!(!matches_filter_pattern(
            "order_parameters.q4_global",
            "order_parameters.q6_*"
        ));

        // Verify single-seed --all-conditions JSON passes validate_json_value (null SEMs allowed)
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_all_cond_single_seed_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);
        let sweep_dir = tmp_root.join("sweep");
        let out_json = tmp_root.join("all_single.json");

        cmd_sweep(SweepArgs {
            analytics: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
            params: vec!["simulation.targetVelocity=1.0,3.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 10,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            include_curves: false,
            out_bundles: false,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("single-seed sweep");

        // Default sweep without --include-curves or --out-bundles preserves original schema
        let run0: Value =
            serde_json::from_str(&fs::read_to_string(sweep_dir.join("run_c000_s1.json")).unwrap())
                .unwrap();
        assert!(run0.get("curves").is_none());
        assert!(!sweep_dir.join("run_c000_s1").exists());
        let sweep_sum: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap(),
        )
        .unwrap();
        assert!(sweep_sum["runs"][0].get("bundle_dir").is_none());

        cmd_compare(CompareArgs {
            strict: Default::default(),
            baseline: vec![sweep_dir],
            against: vec![],
            baseline_condition: Some(1),
            against_condition: None,
            pool_conditions: false,
            all_conditions: true,
            filter: vec![],
            sort_by: CompareSortBy::AbsRelDelta,
            top: None,
            out_json: Some(out_json.clone()),
            out_csv: None,
            out_md: None,
        })
        .expect("single-seed --all-conditions --baseline-condition 1");

        let val: Value = serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        assert_eq!(val["baseline_condition"], 1);
        assert_eq!(val["comparisons"].as_array().unwrap().len(), 1);
        assert_eq!(val["comparisons"][0]["condition_index"], 0);
        assert!(val.get("top").is_none());
        let _ = fs::remove_dir_all(&tmp_root);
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
            analytics: Default::default(),
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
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
                order_every: Default::default(),
                thermo_every: Some(2),
                equilibration_discard: 0.2,
                msd_fit_skip: 0.3,
            },
        })
        .expect("1-seed sweep on 01_morse_liquids");

        let summary: Value = serde_json::from_str(
            &fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap(),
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
            analytics: Default::default(),
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("15_electrolyte_dilute".to_string()),
            },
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
                order_every: Default::default(),
                thermo_every: Some(2),
                equilibration_discard: 0.2,
                msd_fit_skip: 0.3,
            },
        })
        .expect("baseline electrolyte sweep");

        cmd_sweep(SweepArgs {
            analytics: Default::default(),
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("15_electrolyte_dilute".to_string()),
            },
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
                order_every: Default::default(),
                thermo_every: Some(2),
                equilibration_discard: 0.5,
                msd_fit_skip: 0.3,
            },
        })
        .expect("candidate electrolyte sweep");

        // Default mode succeeds and records structured warnings, caveats, Welch stats, and tiers.
        cmd_compare(CompareArgs {
            all_conditions: false,
            sort_by: Default::default(),
            top: None,
            filter: Default::default(),
            out_md: Default::default(),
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
            all_conditions: false,
            sort_by: Default::default(),
            top: None,
            filter: Default::default(),
            out_md: Default::default(),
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
            all_conditions: false,
            sort_by: Default::default(),
            top: None,
            filter: Default::default(),
            out_md: Default::default(),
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
            all_conditions: false,
            sort_by: Default::default(),
            top: None,
            filter: Default::default(),
            out_md: Default::default(),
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
    fn cmd_sweep_propagates_analytics_flags_and_rejects_invalid_flags_upfront() {
        let tmp_root = std::env::temp_dir().join(format!(
            "hive_app_sweep_analytics_flags_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_root);

        // Invalid --density-axis z on a 2D preset must fail fast before creating --out-dir.
        let bad_dir = tmp_root.join("bad_sweep");
        let err = cmd_sweep(SweepArgs {
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![1]),
            seed_count: None,
            seed_start: 1,
            steps: 5,
            backend: BackendChoice::Cpu,
            out_dir: bad_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analytics: AnalyticsCliArgs {
                density_axis: Some("z".to_string()),
                ..Default::default()
            },
            analysis: AnalysisWindowArgs::default(),
        })
        .expect_err("expected 2D sweep with --density-axis z to fail");
        assert!(
            err.to_string().contains("--density-axis"),
            "unexpected error: {err}"
        );
        assert!(
            !bad_dir.exists(),
            "out_dir should not be created when analytics flags are invalid"
        );

        let ok_dir = tmp_root.join("ok_sweep");
        cmd_sweep(SweepArgs {
            include_curves: Default::default(),
            out_bundles: Default::default(),
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("07_ionic_nacl_crystal".to_string()),
            },
            params: vec![],
            linspace: vec![],
            set: vec!["simulation.count=64".to_string()],
            seeds: Some(vec![7]),
            seed_count: None,
            seed_start: 1,
            steps: 5,
            backend: BackendChoice::Cpu,
            out_dir: ok_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analytics: AnalyticsCliArgs {
                rdf_r_max: Some(9.5),
                rdf_bins: Some(32),
                sq_q_points: Some(48),
                density_axis: Some("z".to_string()),
                density_bins: Some(16),
                velocity_bins: Some(20),
                dbscan_radius: Some(3.75),
                dbscan_min_points: Some(4),
                dbscan_species: Some(vec!["0".to_string()]),
                max_heavy_particles: Some(2048),
            },
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep with custom analytics flags");

        let run_val: Value =
            serde_json::from_str(&fs::read_to_string(ok_dir.join("run_c000_s7.json")).unwrap())
                .expect("parse run summary");
        let ap = &run_val["provenance"]["analytics_params"];
        assert_eq!(ap["rdf_r_max"], 9.5);
        assert_eq!(ap["rdf_bins"], 32);
        assert_eq!(ap["sq_q_points"], 48);
        assert_eq!(ap["density_axis"], 2);
        assert_eq!(ap["density_bins"], 16);
        assert_eq!(ap["velocity_bins"], 20);
        assert_eq!(ap["dbscan_radius"], 3.75);
        assert_eq!(ap["dbscan_min_points"], 4);
        assert_eq!(ap["dbscan_species_filter"], json!([0]));
        assert_eq!(ap["max_heavy_particles"], 2048);

        let _ = fs::remove_dir_all(&tmp_root);
    }
    #[test]
    fn cmd_sweep_emits_hive_study_v2_manifest_ro_crate_and_checksums() {
        let tmp = tempfile::tempdir().unwrap();
        let sweep_dir = tmp.path().join("sweep_v2");

        cmd_sweep(SweepArgs {
            analytics: Default::default(),
            out_bundles: false,
            include_curves: false,
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
            params: vec!["simulation.targetVelocity=1.0,4.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![17, 42]),
            seed_count: None,
            seed_start: 1,
            steps: 16,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep");

        let manifest: StudyManifestV2 =
            serde_json::from_slice(&fs::read(sweep_dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest.schema, STUDY_SCHEMA_V2);
        assert_eq!(manifest.study_kind, StudyKind::Sweep);
        assert_eq!(manifest.backend, "cpu");
        assert_eq!(manifest.seeds, vec![17, 42]);
        assert_eq!(manifest.steps, 16);
        assert_eq!(manifest.conditions.len(), 2);
        assert_eq!(manifest.diagnostics.status, "unavailable");
        assert!(sweep_dir.join("run_c000_s17_thermo.csv").is_file());
        assert!(sweep_dir.join("run_c001_s42_thermo.csv").is_file());
        assert!(sweep_dir.join("ro-crate-metadata.json").is_file());

        let sums = fs::read_to_string(sweep_dir.join("SHA256SUMS.txt")).unwrap();
        let mut count = 0usize;
        for line in sums.lines() {
            let (digest, name) = line.split_once("  ").expect("checksum line");
            assert_eq!(digest, sha256_file(&sweep_dir.join(name)).unwrap());
            count += 1;
        }
        assert!(count >= 12);

        // Non-empty existing output directory must be rejected.
        let err = cmd_sweep(SweepArgs {
            analytics: Default::default(),
            out_bundles: false,
            include_curves: false,
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("01_morse_liquids".to_string()),
            },
            params: vec!["simulation.targetVelocity=1.0".to_string()],
            linspace: vec![],
            set: vec!["simulation.count=32".to_string()],
            seeds: Some(vec![17]),
            seed_count: None,
            seed_start: 1,
            steps: 10,
            backend: BackendChoice::Cpu,
            out_dir: sweep_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analysis: AnalysisWindowArgs::default(),
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("not empty"),
            "unexpected error: {err}"
        );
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
                bundle_dir: None,
                thermo_csv_path: out_path.clone().with_extension("csv"),
            };

            let outcome = execute_sweep_job(
                &SweepExecContext {
                    analytics: &Default::default(),
                    include_curves: false,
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
            all_conditions: false,
            filter: vec![],
            sort_by: CompareSortBy::Name,
            top: None,
            out_json: None,
            out_csv: None,
            out_md: None,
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
        fs::write(sweep_dir.join(SWEEP_SUMMARY_FILENAME), &oversized_bytes).unwrap();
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
                    all_conditions: false,
                    filter: vec![],
                    sort_by: CompareSortBy::Name,
                    top: None,
                    out_json: None,
                    out_csv: None,
                    out_md: None,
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

    #[test]
    fn cmd_sweep_applies_structural_overrides() {
        let root = std::env::temp_dir().join(format!(
            "hive_app_sweep_structural_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let out_dir = root.join("sweep");

        cmd_sweep(SweepArgs {
            include_curves: false,
            out_bundles: false,
            source: crate::cli::ConfigSourceArgs {
                config: None,
                preset: Some("19_oled_bilayer_interface".to_string()),
            },
            params: Vec::new(),
            linspace: Vec::new(),
            set: vec!["simulation.count=48".to_string()],
            seeds: Some(vec![7]),
            seed_count: None,
            seed_start: 1,
            steps: 10,
            backend: BackendChoice::Cpu,
            out_dir: out_dir.clone(),
            out_materials: false,
            materials: Default::default(),
            analytics: crate::cli::AnalyticsCliArgs {
                density_axis: Some("z".to_string()),
                density_bins: Some(16),
                dbscan_radius: Some(2.4),
                dbscan_min_points: Some(2),
                dbscan_species: Some(vec!["ETL".to_string()]),
                ..Default::default()
            },
            analysis: AnalysisWindowArgs::default(),
        })
        .expect("cmd_sweep with structural overrides should succeed");

        let run_json: Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("run_c000_s7.json")).expect("read sweep run json"),
        )
        .expect("parse sweep run json");
        assert_eq!(
            run_json["provenance"]["analytics_params"]["density_axis"],
            2
        );
        assert_eq!(
            run_json["provenance"]["analytics_params"]["density_bins"],
            16
        );
        assert!(
            (run_json["provenance"]["analytics_params"]["dbscan_radius"]
                .as_f64()
                .unwrap()
                - 2.4)
                .abs()
                < 1e-5
        );
        assert_eq!(
            run_json["provenance"]["analytics_params"]["dbscan_min_points"],
            2
        );
        assert_eq!(
            run_json["provenance"]["analytics_params"]["dbscan_species_filter"],
            json!([1])
        );
        assert_eq!(run_json["density_profile"]["axis"], 2);

        fs::remove_dir_all(root).unwrap();
    }
}
