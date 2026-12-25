//! Shared `hive-study/2` manifest contract, pure-Rust SHA-256 checksums,
//! minimal RO-Crate 1.2 JSON-LD metadata, and atomic bundle publishing.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

mod sha256;
pub use sha256::{sha256_file, sha256_hex};

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::sweep::{ExecutionRecord, FailedRun};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

mod diagnostics;

#[cfg(test)]
use diagnostics::DIAGNOSTICS_ENGINE_NATIVE;
pub use diagnostics::{
    build_native_diagnostics, build_native_diagnostics_with_warnings, unconverged_observables,
    write_diagnostics_json, ConditionDiagnosticInput, ConditionDiagnosticsV2,
    DiagnosticSeriesInput, DiagnosticsDocumentV2, ObservableDiagnosticsV2, ReplicaDiagnosticsV2,
    RunDiagnosticsV2, DIAGNOSTICS_FILENAME, DIAGNOSTICS_SCHEMA_V2,
};

pub const STUDY_SCHEMA_V2: &str = "hive-study/2";
pub const RO_CRATE_CONTEXT: &str = "https://w3id.org/ro/crate/1.2/context";
pub const RO_CRATE_CONFORMS_TO: &str = "https://w3id.org/ro/crate/1.2";
pub const DEFAULT_DATA_LICENSE: &str = "No data reuse license specified. Ask the data owner.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyKind {
    Research,
    Sweep,
    Lab,
    Zao,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterAxisRef {
    pub path: String,
    pub values: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConditionRef {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    /// Length of its runs, if it differs from `steps` of the study.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub run_files: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thermo_files: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xyz_files: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_file: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StudyArtifacts {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep_summary: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweep_table: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub study_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub samples_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thermo_trace_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sites_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modes_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report_html: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub molecule_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energies_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ensemble_sdf: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_csv: Option<String>,
    pub diagnostics: Option<String>,
    pub ro_crate: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsStatus {
    pub status: String,
    pub file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub column: Option<String>,
}

impl DiagnosticsStatus {
    pub fn unavailable() -> Self {
        Self {
            status: "unavailable".to_string(),
            file: None,
            column: None,
        }
    }

    pub fn available(column: impl Into<String>) -> Self {
        Self {
            status: "available".to_string(),
            file: Some(DIAGNOSTICS_FILENAME.to_string()),
            column: Some(column.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudyManifestV2 {
    pub schema: String,
    pub study_kind: StudyKind,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    pub backend: String,
    pub seeds: Vec<u64>,
    pub steps: u64,
    pub units: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub length_unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub energy_unit: Option<String>,
    pub binary_version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_sha256: Option<String>,
    pub parameter_axes: Vec<ParameterAxisRef>,
    pub conditions: Vec<ConditionRef>,
    pub artifacts: StudyArtifacts,
    pub diagnostics: DiagnosticsStatus,
    pub openmm_passed: Option<bool>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_runs: Vec<FailedRun>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<ExecutionRecord>,
}

/// Writes `manifest.json` pretty-printed with a trailing newline.
pub fn write_manifest_json(dir: &Path, manifest: &StudyManifestV2) -> Result<()> {
    let path = dir.join("manifest.json");
    let mut bytes =
        serde_json::to_vec_pretty(manifest).context("serialize hive-study/2 manifest")?;
    bytes.push(b'\n');
    fs::write(&path, bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

/// Validates that `out_dir` is safe to publish into before launching a study.
///
/// When `allow_empty_existing` is true, an existing non-symlink empty directory is accepted
/// (preserving compatibility with callers that pre-create a temporary directory).
pub fn validate_output_dir(out_dir: &Path, allow_empty_existing: bool) -> Result<()> {
    match fs::symlink_metadata(out_dir) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("inspect output path {}", out_dir.display())),
        Ok(meta) => {
            ensure!(
                !meta.file_type().is_symlink(),
                "Output path must not be a symbolic link: {}",
                out_dir.display()
            );
            ensure!(
                allow_empty_existing && meta.is_dir(),
                "Output already exists: {}",
                out_dir.display()
            );
            ensure!(
                fs::read_dir(out_dir)?.next().is_none(),
                "Output directory already exists and is not empty: {}",
                out_dir.display()
            );
            Ok(())
        }
    }
}

/// Atomically publishes a staged directory to `out_dir`.
pub fn publish_staged_dir(
    stage_dir: &Path,
    out_dir: &Path,
    allow_empty_existing: bool,
) -> Result<()> {
    validate_output_dir(out_dir, allow_empty_existing)?;
    match fs::rename(stage_dir, out_dir) {
        Ok(()) => Ok(()),
        Err(rename_err) if allow_empty_existing => {
            // On Windows, renaming a directory over an existing empty directory fails.
            let meta = fs::symlink_metadata(out_dir)?;
            if !meta.file_type().is_symlink()
                && meta.is_dir()
                && fs::read_dir(out_dir)?.next().is_none()
            {
                fs::remove_dir(out_dir).with_context(|| {
                    format!("replace empty output directory {}", out_dir.display())
                })?;
                fs::rename(stage_dir, out_dir)
                    .with_context(|| format!("finalize study folder {}", out_dir.display()))?;
                Ok(())
            } else {
                Err(rename_err)
                    .with_context(|| format!("finalize study folder {}", out_dir.display()))
            }
        }
        Err(err) => {
            Err(err).with_context(|| format!("finalize study folder {}", out_dir.display()))
        }
    }
}

fn is_safe_flat_filename(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

#[cfg(unix)]
fn is_hard_linked(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.nlink() != 1
}

#[cfg(not(unix))]
fn is_hard_linked(_meta: &fs::Metadata) -> bool {
    false
}

/// Files that macOS puts next to the real ones: `._name` on drives such as exFAT, and `.DS_Store`.
/// They come and go with the drive, so they are not part of a study.
pub(crate) fn is_macos_extra(name: &str) -> bool {
    name.starts_with("._") || name == ".DS_Store"
}

pub(crate) fn collect_files(dir: &Path, root: bool) -> Result<Vec<(String, u64)>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let meta = fs::symlink_metadata(entry.path())?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| anyhow::anyhow!("non-UTF-8 filename in study bundle"))?;
        if is_macos_extra(&name) {
            continue;
        }
        // The optional --out-bundles output contains one flat directory per run.
        if root && meta.is_dir() && is_safe_flat_filename(&name) && name.starts_with("run_c") {
            for (child, len) in collect_files(&entry.path(), false)? {
                files.push((format!("{name}/{child}"), len));
            }
            continue;
        }
        if meta.file_type().is_symlink()
            || !meta.is_file()
            || !is_safe_flat_filename(&name)
            || is_hard_linked(&meta)
        {
            bail!("expected a flat bundle with regular ASCII files (found `{name}`)");
        }
        if !root || name != "SHA256SUMS.txt" {
            files.push((name, meta.len()));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

/// Writes minimal RO-Crate 1.2 `ro-crate-metadata.json` and `SHA256SUMS.txt` into `dir`.
pub fn seal_bundle(dir: &Path, name: &str, description: &str) -> Result<()> {
    let payload_files: Vec<(String, u64)> = collect_files(dir, true)?
        .into_iter()
        .filter(|(fname, _)| fname != "ro-crate-metadata.json")
        .collect();

    let has_part: Vec<Value> = payload_files
        .iter()
        .map(|(fname, _)| json!({ "@id": fname }))
        .collect();

    let mut graph = Vec::with_capacity(payload_files.len() + 2);
    graph.push(json!({
        "@id": "ro-crate-metadata.json",
        "@type": "CreativeWork",
        "about": { "@id": "./" },
        "conformsTo": { "@id": RO_CRATE_CONFORMS_TO }
    }));
    graph.push(json!({
        "@id": "./",
        "@type": "Dataset",
        "name": name,
        "description": description,
        "license": DEFAULT_DATA_LICENSE,
        "hasPart": has_part
    }));
    for (fname, size) in &payload_files {
        graph.push(json!({
            "@id": fname,
            "@type": "File",
            "contentSize": size.to_string()
        }));
    }

    let crate_doc = json!({
        "@context": RO_CRATE_CONTEXT,
        "@graph": graph
    });
    let mut crate_bytes =
        serde_json::to_vec_pretty(&crate_doc).context("serialize ro-crate-metadata.json")?;
    crate_bytes.push(b'\n');
    let crate_path = dir.join("ro-crate-metadata.json");
    fs::write(&crate_path, crate_bytes)
        .with_context(|| format!("write {}", crate_path.display()))?;

    let all_files = collect_files(dir, true)?;
    let sums_path = dir.join("SHA256SUMS.txt");
    let sums_file =
        File::create(&sums_path).with_context(|| format!("create {}", sums_path.display()))?;
    let mut writer = BufWriter::new(sums_file);
    for (fname, _) in &all_files {
        let digest = sha256_file(&dir.join(fname))?;
        writeln!(writer, "{digest}  {fname}")?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests;
