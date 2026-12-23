use hive_analytics::sweep::{
    sweep_run_filename, sweep_run_materials_filename, sweep_run_xyz_filename,
    SweepAxis as ManifestSweepAxis, SweepCondition as ManifestCondition, SweepManifest,
    SweepParams, SweepRun, SWEEP_SUMMARY_FILENAME,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hive_analytics::{
    ensemble_stats, format_csv_field, summarize_caveats, to_finite_json_value,
    write_finite_json_pretty, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    CachedObservables, CaveatsSummary, ClusterOptions, EnsembleStats, ExportCaveats,
    MaterialsOptions, RunProvenance, ANALYTICS_SCHEMA_VERSION,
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
use crate::headless::{drive_headless_simulation, HeadlessDriverOptions, SimBackend};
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
pub use sweep::cmd_sweep;
use sweep_io::write_sweep_table_csv;
pub(crate) use sweep_io::write_sweep_table_csv_from_manifest;
/// Maximum byte size allowed for a single JSON summary or sweep manifest file in `compare`.
pub const MAX_SUMMARY_JSON_BYTES: usize = 16 * 1024 * 1024;

fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    Ok(())
}

/// Reads a JSON summary or sweep manifest file from disk while enforcing `MAX_SUMMARY_JSON_BYTES`,
/// rejecting non-regular files and oversized inputs without exhausting memory.
fn read_json_file_bounded(path: &Path, label: &str) -> Result<String> {
    read_json_file_bounded_inner(path, label, true)
}

/// Reads a directory-scoped JSON file without following symlinks, enforcing `MAX_SUMMARY_JSON_BYTES`
/// and rejecting non-regular files.
fn read_json_file_bounded_no_follow(path: &Path, label: &str) -> Result<String> {
    read_json_file_bounded_inner(path, label, false)
}

fn read_json_file_bounded_inner(path: &Path, label: &str, follow_symlinks: bool) -> Result<String> {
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

#[cfg(test)]
mod tests;
