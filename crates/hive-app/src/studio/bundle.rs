//! Studio loader for `hive-study/2` study bundle directories.
//!
//! Validates `manifest.json` with strict byte limits and path-traversal checks,
//! resolves simulation configs from `ConditionRef.config_file`, `preset`, and `params`,
//! hydrates `ThermoHistory` with saved virial pressure from `thermo_files`, parses
//! `diagnostics.json`, and dispatches `StudyKind::Lab` / `StudyKind::Zao` bundles
//! to their respective offline loaders.

mod thermo_csv;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::ConfigMismatchPolicy;
use hive_core::{
    canonicalize_param_path, find_preset, parse_yaml_config, SimulationConfig, MAX_YAML_BYTES,
};

use crate::config_io::apply_param_mutation;
use crate::studio::replay::{self, PreparedTrajectory};
use crate::study_bundle::{
    ConditionRef, DiagnosticsDocumentV2, ReplicaDiagnosticsV2, RunDiagnosticsV2, StudyKind,
    StudyManifestV2, DIAGNOSTICS_FILENAME, DIAGNOSTICS_SCHEMA_V2, STUDY_SCHEMA_V2,
};

use self::thermo_csv::parse_thermo_csv_bounded;

/// Maximum allowed byte size of `manifest.json` (2 MiB).
pub const MAX_MANIFEST_JSON_BYTES: u64 = 2 * 1024 * 1024;
/// Maximum allowed byte size of `diagnostics.json` (4 MiB).
pub const MAX_DIAGNOSTICS_JSON_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum allowed byte size of a bundle-referenced YAML config.
pub const MAX_BUNDLE_YAML_BYTES: u64 = MAX_YAML_BYTES as u64;

/// Identifies a specific condition and run (seed) inside a multi-run study bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleRunSelection {
    pub condition_index: usize,
    pub run_index: usize,
}

/// Metadata for a single runnable trajectory inside a condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleRunOption {
    pub run_index: usize,
    pub seed: u64,
    pub xyz_file: String,
    pub thermo_file: Option<String>,
}

/// Metadata for a condition that has at least one trajectory in the bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleConditionOption {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    pub runs: Vec<BundleRunOption>,
}

/// Provenance, run-switcher catalog, and diagnostics attached to a loaded Studio bundle run.
#[derive(Debug, Clone)]
pub struct BundleRunContext {
    pub bundle_dir: PathBuf,
    pub study_name: String,
    pub study_kind: StudyKind,
    pub backend: String,
    pub condition_index: usize,
    pub run_index: usize,
    pub seed: u64,
    pub params: BTreeMap<String, f64>,
    pub conditions: Vec<BundleConditionOption>,
    pub diagnostics_column: Option<String>,
    pub run_diagnostics: Option<RunDiagnosticsV2>,
    pub replica_diagnostics: Option<ReplicaDiagnosticsV2>,
    pub used_saved_thermo: bool,
}

impl BundleRunContext {
    /// Total number of selectable trajectory runs across all conditions.
    #[cfg(test)]
    pub fn total_runs(&self) -> usize {
        self.conditions.iter().map(|c| c.runs.len()).sum()
    }

    /// Runs belonging to the currently selected condition.
    pub fn active_condition_runs(&self) -> &[BundleRunOption] {
        self.conditions
            .iter()
            .find(|c| c.condition_index == self.condition_index)
            .map(|c| c.runs.as_slice())
            .unwrap_or(&[])
    }
}

/// Result of preparing a `hive-study/2` bundle off the UI thread.
pub enum BundleLoadResult {
    /// Studio-compatible Research or Sweep bundle run ready to commit to the GPU.
    Trajectory(Box<PreparedTrajectory>),
    /// Materials Lab study bundle (`StudyKind::Lab`) to dispatch to Lab's offline loader.
    OpenLab(PathBuf),
    /// ZAO Workbench study bundle (`StudyKind::Zao`) to dispatch to ZAO's offline loader.
    OpenZao(PathBuf),
}

/// Returns `true` when `path` is a directory containing a `manifest.json` file.
pub fn is_study_bundle_dir(path: &Path) -> bool {
    path.is_dir() && path.join("manifest.json").is_file()
}

/// Safely resolves a relative manifest path inside `bundle_root`, rejecting absolute paths,
/// parent traversal (`..`), and any symlink or target escaping `bundle_root`.
pub fn resolve_bundle_relative_path(bundle_root: &Path, rel: &str) -> Result<PathBuf> {
    ensure!(!rel.is_empty(), "Bundle manifest contains an empty path");
    ensure!(
        !rel.contains('\0'),
        "Bundle manifest path contains NUL byte"
    );
    let rel_path = Path::new(rel);
    ensure!(
        !rel_path.is_absolute(),
        "Bundle manifest path `{rel}` must be relative"
    );

    let canon_root = fs::canonicalize(bundle_root).with_context(|| {
        format!(
            "Cannot resolve bundle directory `{}`",
            bundle_root.display()
        )
    })?;
    let mut current = canon_root.clone();
    let mut component_count = 0usize;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => {
                component_count += 1;
                current.push(part);
                let meta = fs::symlink_metadata(&current).with_context(|| {
                    format!(
                        "Bundle file `{rel}` not found in `{}`",
                        bundle_root.display()
                    )
                })?;
                ensure!(
                    !meta.file_type().is_symlink(),
                    "Bundle path `{rel}` must not traverse a symbolic link"
                );
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                bail!("Bundle manifest path `{rel}` contains forbidden path traversal");
            }
        }
    }
    ensure!(
        component_count > 0,
        "Bundle manifest path `{rel}` does not name a file"
    );
    let canon_target = fs::canonicalize(&current)
        .with_context(|| format!("Cannot resolve bundle file `{rel}`"))?;
    ensure!(
        canon_target.starts_with(&canon_root),
        "Bundle path `{rel}` resolves outside the bundle directory"
    );
    let meta = fs::symlink_metadata(&canon_target)
        .with_context(|| format!("Cannot inspect bundle file `{rel}`"))?;
    ensure!(
        !meta.file_type().is_symlink() && meta.is_file(),
        "Bundle path `{rel}` must be a regular file"
    );
    Ok(canon_target)
}

fn read_text_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<String> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("Cannot inspect {label} `{}`", path.display()))?;
    ensure!(
        !meta.file_type().is_symlink() && meta.is_file(),
        "{label} `{}` must be a regular file",
        path.display()
    );
    ensure!(
        meta.len() <= max_bytes,
        "{label} `{}` exceeds size limit ({max_bytes} bytes)",
        path.display()
    );
    let file =
        File::open(path).with_context(|| format!("Cannot open {label} `{}`", path.display()))?;
    let mut buf = Vec::new();
    let limit = max_bytes.saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .with_context(|| format!("Cannot read {label} `{}`", path.display()))?;
    ensure!(
        buf.len() as u64 <= max_bytes,
        "{label} `{}` exceeds size limit ({max_bytes} bytes)",
        path.display()
    );
    String::from_utf8(buf)
        .with_context(|| format!("{label} `{}` is not valid UTF-8", path.display()))
}

/// Parses and validates `manifest.json` from `bundle_root` as a `hive-study/2` document.
pub fn read_manifest_v2(bundle_root: &Path) -> Result<StudyManifestV2> {
    ensure!(
        bundle_root.is_dir(),
        "`{}` is not a directory",
        bundle_root.display()
    );
    let manifest_path = resolve_bundle_relative_path(bundle_root, "manifest.json")?;
    let text = read_text_bounded(&manifest_path, MAX_MANIFEST_JSON_BYTES, "manifest.json")?;
    let manifest: StudyManifestV2 = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in `{}`", manifest_path.display()))?;
    ensure!(
        manifest.schema == STUDY_SCHEMA_V2,
        "Unsupported bundle schema `{}` (expected `{STUDY_SCHEMA_V2}`)",
        manifest.schema
    );
    Ok(manifest)
}

fn collect_runnable_conditions(manifest: &StudyManifestV2) -> Vec<BundleConditionOption> {
    let mut out = Vec::new();
    for cond in &manifest.conditions {
        let Some(xyz_files) = cond.xyz_files.as_deref() else {
            continue;
        };
        if xyz_files.is_empty() {
            continue;
        }
        let thermo_files = cond.thermo_files.as_deref().unwrap_or(&[]);
        let runs: Vec<BundleRunOption> = xyz_files
            .iter()
            .enumerate()
            .map(|(run_index, xyz_file)| {
                let seed = manifest
                    .seeds
                    .get(run_index)
                    .copied()
                    .unwrap_or(run_index as u64);
                BundleRunOption {
                    run_index,
                    seed,
                    xyz_file: xyz_file.clone(),
                    thermo_file: thermo_files.get(run_index).cloned(),
                }
            })
            .collect();
        out.push(BundleConditionOption {
            condition_index: cond.condition_index,
            params: cond.params.clone(),
            runs,
        });
    }
    out
}

fn resolve_condition_config(
    bundle_root: &Path,
    manifest: &StudyManifestV2,
    cond: &ConditionRef,
    explicit_config: Option<&SimulationConfig>,
) -> Result<Option<SimulationConfig>> {
    let mut base_cfg = if let Some(cfg_rel) = cond.config_file.as_deref() {
        let cfg_path = resolve_bundle_relative_path(bundle_root, cfg_rel)?;
        let yaml_text = read_text_bounded(&cfg_path, MAX_BUNDLE_YAML_BYTES, "bundle config YAML")?;
        let cfg = parse_yaml_config(&yaml_text)
            .with_context(|| format!("Failed to parse bundle config `{cfg_rel}`"))?;
        Some(cfg)
    } else if let Some(preset_id) = manifest.preset.as_deref() {
        if let Some(preset) = find_preset(preset_id) {
            let cfg = parse_yaml_config(preset.yaml)
                .with_context(|| format!("Failed to parse built-in preset `{preset_id}`"))?;
            Some(cfg)
        } else {
            explicit_config.cloned()
        }
    } else {
        explicit_config.cloned()
    };

    if let Some(cfg) = base_cfg.as_mut() {
        for (raw_path, &val) in &cond.params {
            let canon =
                canonicalize_param_path(raw_path, cfg).unwrap_or_else(|| raw_path.to_string());
            apply_param_mutation(cfg, &canon, val as f32, false, "bundle condition param")?;
        }
    }
    Ok(base_cfg)
}

fn read_diagnostics_for_run(
    bundle_root: &Path,
    manifest: &StudyManifestV2,
    condition_index: usize,
    run_index: usize,
    seed: u64,
    thermo_file: Option<&str>,
) -> Result<(
    Option<String>,
    Option<RunDiagnosticsV2>,
    Option<ReplicaDiagnosticsV2>,
)> {
    if manifest.diagnostics.status != "available" {
        return Ok((None, None, None));
    }
    let diag_rel = manifest
        .diagnostics
        .file
        .as_deref()
        .or(manifest.artifacts.diagnostics.as_deref())
        .unwrap_or(DIAGNOSTICS_FILENAME);
    let diag_path = resolve_bundle_relative_path(bundle_root, diag_rel)?;
    let text = read_text_bounded(&diag_path, MAX_DIAGNOSTICS_JSON_BYTES, "diagnostics.json")?;
    let doc: DiagnosticsDocumentV2 = serde_json::from_str(&text)
        .with_context(|| format!("Invalid JSON in `{}`", diag_path.display()))?;
    ensure!(
        doc.schema == DIAGNOSTICS_SCHEMA_V2,
        "Unsupported diagnostics schema `{}` (expected `{DIAGNOSTICS_SCHEMA_V2}`)",
        doc.schema
    );
    let cond_diag = doc
        .conditions
        .iter()
        .find(|c| c.condition_index == condition_index);
    let Some(cond_diag) = cond_diag else {
        return Ok((Some(doc.column), None, None));
    };
    let run_diag = cond_diag
        .runs
        .iter()
        .find(|r| r.seed == seed)
        .or_else(|| thermo_file.and_then(|tf| cond_diag.runs.iter().find(|r| r.file == tf)))
        .or_else(|| cond_diag.runs.get(run_index))
        .cloned();
    Ok((Some(doc.column), run_diag, cond_diag.replicas.clone()))
}

fn hydrate_saved_thermo(
    bundle_root: &Path,
    thermo_rel: Option<&str>,
    thermo_capacity: usize,
    prepared: &mut PreparedTrajectory,
) -> Result<bool, String> {
    let Some(rel) = thermo_rel else {
        return Ok(false);
    };
    let thermo_path =
        resolve_bundle_relative_path(bundle_root, rel).map_err(|e| format!("{e:#}"))?;
    let saved_thermo =
        parse_thermo_csv_bounded(&thermo_path, thermo_capacity).map_err(|e| format!("{e:#}"))?;
    let traj_last_step = prepared.hydrated.frames.last().map(|f| f.step).unwrap_or(0);
    let thermo_last_step = saved_thermo.latest().map(|p| p.step).unwrap_or(0);
    if let Some(first) = saved_thermo.points().first() {
        prepared.hydrated.first_temperature = first.temperature;
    }
    prepared.hydrated.thermo_history = saved_thermo;
    if thermo_last_step >= traj_last_step {
        prepared.hydrated.kinetic_only_pressure_through_step = None;
    }
    Ok(true)
}

/// Loads and validates a `hive-study/2` bundle directory off the UI thread, hydrating
/// trajectory frames, automatic config resolution, saved virial thermo CSVs, and
/// `diagnostics.json` verdicts.
pub fn prepare_bundle_run(
    bundle_root: &Path,
    selection: Option<BundleRunSelection>,
    max_bytes: usize,
    thermo_capacity: usize,
    explicit_config: Option<&SimulationConfig>,
    mismatch_policy: ConfigMismatchPolicy,
) -> Result<BundleLoadResult, String> {
    let manifest = read_manifest_v2(bundle_root).map_err(|e| format!("{e:#}"))?;
    match manifest.study_kind {
        StudyKind::Lab => return Ok(BundleLoadResult::OpenLab(bundle_root.to_path_buf())),
        StudyKind::Zao => return Ok(BundleLoadResult::OpenZao(bundle_root.to_path_buf())),
        StudyKind::Research | StudyKind::Sweep => {}
    }

    let runnable = collect_runnable_conditions(&manifest);
    if runnable.is_empty() {
        return Err(
            "Bundle contains no Extended XYZ trajectory files (`xyz_files`). Re-run `particle-hive-rs sweep --out-xyz` to include trajectories."
                .to_string(),
        );
    }

    let (cond_opt, run_opt) = match selection {
        Some(sel) => {
            let cond = runnable
                .iter()
                .find(|c| c.condition_index == sel.condition_index)
                .ok_or_else(|| {
                    format!(
                        "Condition {} has no trajectory in bundle",
                        sel.condition_index
                    )
                })?;
            let run = cond
                .runs
                .iter()
                .find(|r| r.run_index == sel.run_index)
                .ok_or_else(|| {
                    format!(
                        "Run {} not found in condition {}",
                        sel.run_index, sel.condition_index
                    )
                })?;
            (cond, run)
        }
        None => (&runnable[0], &runnable[0].runs[0]),
    };

    let cond_ref = manifest
        .conditions
        .iter()
        .find(|c| c.condition_index == cond_opt.condition_index)
        .ok_or_else(|| {
            format!(
                "Condition {} missing from manifest",
                cond_opt.condition_index
            )
        })?;

    let xyz_path = resolve_bundle_relative_path(bundle_root, &run_opt.xyz_file)
        .map_err(|e| format!("{e:#}"))?;
    let resolved_config =
        resolve_condition_config(bundle_root, &manifest, cond_ref, explicit_config)
            .map_err(|e| format!("{e:#}"))?;

    let mut prepared = replay::prepare_trajectory_from_path(
        &xyz_path,
        max_bytes,
        thermo_capacity,
        resolved_config.as_ref(),
        mismatch_policy,
    )?;

    let used_saved_thermo = hydrate_saved_thermo(
        bundle_root,
        run_opt.thermo_file.as_deref(),
        thermo_capacity,
        &mut prepared,
    )?;

    let (diagnostics_column, run_diagnostics, replica_diagnostics) = read_diagnostics_for_run(
        bundle_root,
        &manifest,
        cond_opt.condition_index,
        run_opt.run_index,
        run_opt.seed,
        run_opt.thermo_file.as_deref(),
    )
    .map_err(|e| format!("{e:#}"))?;

    prepared.bundle = Some(Box::new(BundleRunContext {
        bundle_dir: bundle_root.to_path_buf(),
        study_name: manifest.name,
        study_kind: manifest.study_kind,
        backend: manifest.backend,
        condition_index: cond_opt.condition_index,
        run_index: run_opt.run_index,
        seed: run_opt.seed,
        params: cond_opt.params.clone(),
        conditions: runnable,
        diagnostics_column,
        run_diagnostics,
        replica_diagnostics,
        used_saved_thermo,
    }));

    Ok(BundleLoadResult::Trajectory(Box::new(prepared)))
}

#[cfg(test)]
mod tests;
