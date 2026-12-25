//! Studio loader for `hive-study/2` study bundle directories.
//!
//! Validates `manifest.json` with strict byte limits and path-traversal checks,
//! resolves simulation configs from `ConditionRef.config_file` or `preset`, the sweep's fixed
//! overrides and the condition's `params`,
//! hydrates `ThermoHistory` with saved virial pressure from `thermo_files`, parses
//! `diagnostics.json`, and dispatches `StudyKind::Lab` / `StudyKind::Zao` bundles
//! to their respective offline loaders.

mod io;
mod sweep_data;
mod thermo_csv;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use hive_analytics::sweep::{SweepManifest, SweepParams, MAX_STUDY_JSON_BYTES};
use hive_analytics::{ConfigMismatchPolicy, ThermoHistory};
use hive_core::{
    canonicalize_param_path, find_preset, parse_yaml_config, SimulationConfig, MAX_YAML_BYTES,
};

use crate::config_io::apply_param_mutation;
use crate::studio::replay::{self, PreparedTrajectory};
use crate::study_bundle::{
    ConditionDiagnosticsV2, ConditionRef, ParameterAxisRef, StudyKind, StudyManifestV2,
    STUDY_SCHEMA_V2,
};
#[cfg(test)]
use crate::study_bundle::{ReplicaDiagnosticsV2, RunDiagnosticsV2};

use self::io::read_text_bounded;
pub use self::io::resolve_bundle_relative_path;

use self::sweep_data::{
    build_sweep_summary_rows, extract_active_diagnostics, read_all_diagnostics,
    read_sweep_summary_bounded,
};
pub use self::sweep_data::{
    ObservableDiagnosticSummary, SweepConditionMetric, SweepConditionSummaryRow,
};
use self::thermo_csv::parse_thermo_csv_bounded;

/// Maximum allowed byte size of a bundle-referenced YAML config.
pub const MAX_BUNDLE_YAML_BYTES: u64 = MAX_YAML_BYTES as u64;

/// Identifies a specific condition and run (seed) inside a multi-run study bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleRunSelection {
    pub condition_index: usize,
    pub run_index: usize,
}

/// Metadata for a single runnable trajectory or analytics-only run inside a condition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleRunOption {
    pub run_index: usize,
    pub seed: u64,
    pub xyz_file: Option<String>,
    pub thermo_file: Option<String>,
    pub run_file: Option<String>,
}

/// Metadata for a condition that has at least one trajectory, thermo CSV, or run summary.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleConditionOption {
    pub condition_index: usize,
    pub params: BTreeMap<String, f64>,
    pub runs: Vec<BundleRunOption>,
}

/// Provenance, run-switcher catalog, sweep overview, and diagnostics attached to a loaded Studio bundle run.
#[derive(Debug, Clone)]
pub struct BundleRunContext {
    pub bundle_dir: PathBuf,
    pub study_name: String,
    pub study_kind: StudyKind,
    pub backend: String,
    pub is_analytics_only: bool,
    pub condition_index: usize,
    pub run_index: usize,
    pub seed: u64,
    pub params: BTreeMap<String, f64>,
    pub parameter_axes: Vec<ParameterAxisRef>,
    pub conditions: Vec<BundleConditionOption>,
    pub diagnostics_column: Option<String>,
    #[cfg(test)]
    pub run_diagnostics: Option<RunDiagnosticsV2>,
    #[cfg(test)]
    pub replica_diagnostics: Option<ReplicaDiagnosticsV2>,
    pub sweep_summary: Option<SweepManifest>,
    pub condition_diagnostics: BTreeMap<usize, ConditionDiagnosticsV2>,
    pub active_observables: Vec<ObservableDiagnosticSummary>,
    pub sweep_observable_names: Vec<String>,
    pub sweep_rows: Vec<SweepConditionSummaryRow>,
    pub used_saved_thermo: bool,
}

/// Hydrated analytics-only bundle payload ready to attach to `AnalyticsCache` without GPU upload.
pub struct PreparedAnalyticsBundle {
    pub bundle_dir: PathBuf,
    pub config: Option<SimulationConfig>,
    pub thermo_history: ThermoHistory,
    pub bundle: Box<BundleRunContext>,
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
    /// Trajectory-free Research or Sweep bundle ready to populate `AnalyticsCache`.
    AnalyticsOnly(Box<PreparedAnalyticsBundle>),
    /// Materials Lab study bundle (`StudyKind::Lab`) to dispatch to Lab's offline loader.
    OpenLab(PathBuf),
    /// ZAO Workbench study bundle (`StudyKind::Zao`) to dispatch to ZAO's offline loader.
    OpenZao(PathBuf),
}

/// Returns `true` when `path` is a directory containing a `manifest.json` file.
pub fn is_study_bundle_dir(path: &Path) -> bool {
    path.is_dir() && path.join("manifest.json").is_file()
}

/// Parses and validates `manifest.json` from `bundle_root` as a `hive-study/2` document.
pub fn read_manifest_v2(bundle_root: &Path) -> Result<StudyManifestV2> {
    ensure!(
        bundle_root.is_dir(),
        "`{}` is not a directory",
        bundle_root.display()
    );
    let manifest_path = resolve_bundle_relative_path(bundle_root, "manifest.json")?;
    let text = read_text_bounded(&manifest_path, MAX_STUDY_JSON_BYTES as u64, "manifest.json")?;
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
        let xyz_files = cond.xyz_files.as_deref().unwrap_or(&[]);
        let thermo_files = cond.thermo_files.as_deref().unwrap_or(&[]);
        let run_files = cond.run_files.as_deref().unwrap_or(&[]);
        let n_runs = xyz_files.len().max(thermo_files.len()).max(run_files.len());
        if n_runs == 0 {
            continue;
        }
        let mut runs = Vec::with_capacity(n_runs);
        for run_index in 0..n_runs {
            let xyz_file = xyz_files.get(run_index).filter(|s| !s.is_empty()).cloned();
            let thermo_file = thermo_files
                .get(run_index)
                .filter(|s| !s.is_empty())
                .cloned();
            let run_file = run_files.get(run_index).filter(|s| !s.is_empty()).cloned();
            if xyz_file.is_none() && thermo_file.is_none() && run_file.is_none() {
                continue;
            }
            let seed = manifest
                .seeds
                .get(run_index)
                .copied()
                .unwrap_or(run_index as u64);
            runs.push(BundleRunOption {
                run_index,
                seed,
                xyz_file,
                thermo_file,
                run_file,
            });
        }
        if !runs.is_empty() {
            out.push(BundleConditionOption {
                condition_index: cond.condition_index,
                params: cond.params.clone(),
                runs,
            });
        }
    }
    out
}

/// Rebuilds the configuration of a condition as the sweep did: the source configuration, then the
/// values fixed for the whole sweep, then the values of the condition.
fn resolve_condition_config(
    bundle_root: &Path,
    manifest: &StudyManifestV2,
    fixed_overrides: Option<&SweepParams>,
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
        let canonical =
            |path: &str| canonicalize_param_path(path, cfg).unwrap_or_else(|| path.to_string());
        let mut params = BTreeMap::new();
        for (path, value) in fixed_overrides.into_iter().flatten() {
            let value = value
                .as_f64()
                .with_context(|| format!("Fixed parameter `{path}` is not a number"))?;
            params.insert(canonical(path), value);
        }
        for (path, &value) in &cond.params {
            params.insert(canonical(path), value);
        }
        for (path, value) in params {
            apply_param_mutation(cfg, &path, value as f32, false, "bundle condition param")?;
        }
    }
    Ok(base_cfg)
}

fn build_bundle_context(
    bundle_root: &Path,
    manifest: StudyManifestV2,
    sweep_summary: Option<SweepManifest>,
    runnable: Vec<BundleConditionOption>,
    cond_opt: &BundleConditionOption,
    run_opt: &BundleRunOption,
    used_saved_thermo: bool,
) -> Result<Box<BundleRunContext>, String> {
    let diag_doc = read_all_diagnostics(bundle_root, &manifest).map_err(|e| format!("{e:#}"))?;
    let (diagnostics_column, _run_diagnostics, _replica_diagnostics, active_observables) =
        extract_active_diagnostics(
            diag_doc.as_ref(),
            cond_opt.condition_index,
            run_opt.run_index,
            run_opt.seed,
            run_opt.thermo_file.as_deref(),
        );
    let (sweep_observable_names, sweep_rows) =
        build_sweep_summary_rows(&runnable, sweep_summary.as_ref(), diag_doc.as_ref());
    let condition_diagnostics = diag_doc
        .map(|d| {
            d.conditions
                .into_iter()
                .map(|c| (c.condition_index, c))
                .collect()
        })
        .unwrap_or_default();

    Ok(Box::new(BundleRunContext {
        bundle_dir: bundle_root.to_path_buf(),
        study_name: manifest.name,
        study_kind: manifest.study_kind,
        backend: manifest.backend,
        is_analytics_only: run_opt.xyz_file.is_none(),
        condition_index: cond_opt.condition_index,
        run_index: run_opt.run_index,
        seed: run_opt.seed,
        params: cond_opt.params.clone(),
        parameter_axes: manifest.parameter_axes,
        conditions: runnable,
        diagnostics_column,
        #[cfg(test)]
        run_diagnostics: _run_diagnostics,
        #[cfg(test)]
        replica_diagnostics: _replica_diagnostics,
        sweep_summary,
        condition_diagnostics,
        active_observables,
        sweep_observable_names,
        sweep_rows,
        used_saved_thermo,
    }))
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

fn select_condition_and_run(
    runnable: &[BundleConditionOption],
    selection: Option<BundleRunSelection>,
) -> Result<(BundleConditionOption, BundleRunOption), String> {
    match selection {
        Some(sel) => {
            let cond = runnable
                .iter()
                .find(|c| c.condition_index == sel.condition_index)
                .ok_or_else(|| {
                    format!(
                        "Condition {} has no runnable data in bundle",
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
            Ok((cond.clone(), run.clone()))
        }
        None => Ok((runnable[0].clone(), runnable[0].runs[0].clone())),
    }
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
            "Bundle contains no trajectory (`xyz_files`), thermodynamic (`thermo_files`), or run summary (`run_files`) files to open in Studio."
                .to_string(),
        );
    }

    let sweep_summary =
        read_sweep_summary_bounded(bundle_root, &manifest).map_err(|e| format!("{e:#}"))?;
    let (cond_opt, run_opt) = select_condition_and_run(&runnable, selection)?;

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

    let resolved_config = resolve_condition_config(
        bundle_root,
        &manifest,
        sweep_summary.as_ref().map(|s| &s.fixed_overrides),
        cond_ref,
        explicit_config,
    )
    .map_err(|e| format!("{e:#}"))?;

    if let Some(xyz_rel) = run_opt.xyz_file.as_deref() {
        let xyz_path =
            resolve_bundle_relative_path(bundle_root, xyz_rel).map_err(|e| format!("{e:#}"))?;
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
        prepared.bundle = Some(build_bundle_context(
            bundle_root,
            manifest,
            sweep_summary,
            runnable,
            &cond_opt,
            &run_opt,
            used_saved_thermo,
        )?);
        return Ok(BundleLoadResult::Trajectory(Box::new(prepared)));
    }

    let (thermo_history, used_saved_thermo) = if let Some(rel) = run_opt.thermo_file.as_deref() {
        let thermo_path =
            resolve_bundle_relative_path(bundle_root, rel).map_err(|e| format!("{e:#}"))?;
        let saved = parse_thermo_csv_bounded(&thermo_path, thermo_capacity)
            .map_err(|e| format!("{e:#}"))?;
        (saved, true)
    } else if let Some(rel) = run_opt.run_file.as_deref() {
        resolve_bundle_relative_path(bundle_root, rel).map_err(|e| format!("{e:#}"))?;
        (ThermoHistory::new(thermo_capacity.max(1)), false)
    } else {
        return Err(format!(
            "Run {} in condition {} has no trajectory, thermo CSV, or run summary file",
            run_opt.run_index, cond_opt.condition_index
        ));
    };

    let bundle = build_bundle_context(
        bundle_root,
        manifest,
        sweep_summary,
        runnable,
        &cond_opt,
        &run_opt,
        used_saved_thermo,
    )?;

    Ok(BundleLoadResult::AnalyticsOnly(Box::new(
        PreparedAnalyticsBundle {
            bundle_dir: bundle_root.to_path_buf(),
            config: resolved_config,
            thermo_history,
            bundle,
        },
    )))
}

#[cfg(test)]
mod tests;
