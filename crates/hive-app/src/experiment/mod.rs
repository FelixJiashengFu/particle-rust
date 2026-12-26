use hive_analytics::sweep::{
    list_some, sweep_run_filename, sweep_run_materials_filename, sweep_run_xyz_filename,
    SweepAxis as ManifestSweepAxis, SweepCondition as ManifestCondition, SweepManifest,
    SweepParams, SweepRun, MAX_JSON_BYTES, MAX_STUDY_JSON_BYTES, SWEEP_SUMMARY_FILENAME,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::{
    ensemble_stats, format_csv_field, format_reliability_warnings, summarize_caveats,
    to_finite_json_value, write_finite_json_pretty, AnalyticsExportBundle, AnalyticsExportConfig,
    AnalyticsExportInput, AnalyticsExportPipeline, CachedObservables, CaveatsSummary,
    ClusterOptions, ExportCaveats, MaterialsOptions, RunProvenance, ANALYTICS_SCHEMA_VERSION,
};
use hive_core::{ensure_valid_config, RuntimeOverrides, SimulationConfig};
use hive_gpu::GpuSimulation;
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::cli::{
    AnalysisWindowArgs, AnalyticsCliArgs, BackendChoice, CompareArgs, CompareSortBy, SweepArgs,
};
use crate::export_helpers::{
    resolve_analytics_params, resolve_and_save_materials_csv, resolve_materials_options,
    save_thermo_csv, save_xyz, APP_VERSION,
};
use crate::headless::{
    drive_headless_simulation, HeadlessDriverOptions, HeadlessDriverOutput, SimBackend,
};
use crate::study_bundle::{
    build_native_diagnostics, publish_staged_dir, seal_bundle, sha256_file, validate_output_dir,
    write_diagnostics_json, write_manifest_json, ConditionDiagnosticInput, ConditionRef,
    DiagnosticSeriesInput, DiagnosticsStatus, ParameterAxisRef, StudyArtifacts, StudyKind,
    StudyManifestV2, DIAGNOSTICS_FILENAME, STUDY_SCHEMA_V2,
};

use crate::config_io::{
    config_warnings, parse_and_validate_set_overrides, parse_finite_f32, print_warnings,
    validate_and_canonicalize_path, validate_unique_seeds,
};
use hive_analytics::{
    compare_ensembles, extract_blocked_thermo_sems, extract_numeric_observables,
    ObservableComparison,
};
#[cfg(test)]
use hive_analytics::{
    comparison::{classify_observable_tier, ObservableTier},
    ComparisonStats, SemSource,
};
mod caveats;
mod compare;
mod compare_report;
pub(crate) mod comparison_files;
mod grid;
mod manifest;
mod report;
mod sweep;
mod sweep_io;
pub(crate) mod trajectory_compat;
use caveats::*;
pub use compare::cmd_compare;
use compare_report::*;
use grid::*;
use manifest::*;
pub(crate) use report::{write_sweep_report_html, SWEEP_REPORT_FILENAME};
pub(crate) use sweep::{changed_files, renew_journal, JOURNAL_FILENAME as SWEEP_JOURNAL_FILENAME};
pub use sweep::{cmd_sweep, PrecisionTarget, Shard};
pub(crate) use sweep_io::write_sweep_table_csv_from_manifest;

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    Ok(())
}

/// Reads the JSON summary of one run while enforcing `MAX_JSON_BYTES`, rejecting non-regular
/// files and oversized inputs without exhausting memory.
fn read_json_file_bounded(path: &Path, label: &str) -> Result<String> {
    read_json_file_bounded_inner(path, label, true, MAX_JSON_BYTES)
}

/// Like [`read_json_file_bounded`] for a file inside a study directory: symlinks are not followed.
fn read_json_file_bounded_no_follow(path: &Path, label: &str) -> Result<String> {
    read_json_file_bounded_inner(path, label, false, MAX_JSON_BYTES)
}

/// Reads `sweep_summary.json`, which may take up to `MAX_STUDY_JSON_BYTES`.
fn read_study_json_bounded_no_follow(path: &Path, label: &str) -> Result<String> {
    read_json_file_bounded_inner(path, label, false, MAX_STUDY_JSON_BYTES)
}

fn read_json_file_bounded_inner(
    path: &Path,
    label: &str,
    follow_symlinks: bool,
    max_bytes: usize,
) -> Result<String> {
    let meta = if follow_symlinks {
        fs::metadata(path)
    } else {
        fs::symlink_metadata(path)
    }
    .with_context(|| format!("failed to inspect {label} JSON `{}`", path.display()))?;
    if !follow_symlinks && meta.file_type().is_symlink() {
        bail!(
            "{label} JSON `{}` must be a regular file, not a symlink.",
            path.display()
        );
    }
    if !meta.file_type().is_file() {
        bail!("{label} JSON `{}` is not a regular file.", path.display());
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut flags = libc::O_NONBLOCK;
        if !follow_symlinks {
            flags |= libc::O_NOFOLLOW;
        }
        options.custom_flags(flags);
    }
    let file = options
        .open(path)
        .with_context(|| format!("failed to open {label} JSON `{}`", path.display()))?;
    let meta = file
        .metadata()
        .with_context(|| format!("failed to inspect {label} JSON `{}`", path.display()))?;
    if !meta.is_file() {
        bail!("{label} JSON `{}` is not a regular file.", path.display());
    }
    let too_large = || {
        format!(
            "{label} JSON `{}` exceeds maximum allowed size of {max_bytes} bytes.",
            path.display()
        )
    };
    ensure!(meta.len() <= max_bytes as u64, too_large());
    let mut buf = Vec::with_capacity(meta.len() as usize);
    file.take(max_bytes as u64 + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {label} JSON `{}`", path.display()))?;
    ensure!(buf.len() <= max_bytes, too_large());
    String::from_utf8(buf)
        .with_context(|| format!("{label} JSON `{}` is not valid UTF-8", path.display()))
}

#[cfg(test)]
mod tests;
