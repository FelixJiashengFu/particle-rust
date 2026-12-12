use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::cli::BackendChoice;

use super::grid::SweepAxis;
use super::read_json_file_bounded;
use super::sweep::{ConditionAggregates, SweepExecContext, SweepRunOutcome};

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
pub(super) struct CompareInputFile {
    pub(super) path: PathBuf,
    pub(super) required: bool,
}

fn collect_unmanifested_json_files(dir: &Path) -> Result<Vec<CompareInputFile>> {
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
    Ok(files)
}

fn load_and_validate_manifest(
    manifest_path: &Path,
    label: &str,
) -> Result<(SweepManifest, BTreeSet<usize>)> {
    let manifest_text = read_json_file_bounded(manifest_path, &format!("{label} sweep manifest"))?;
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
    if ids.is_empty() {
        bail!(
            "{label} sweep manifest `{}` contains no conditions.",
            manifest_path.display()
        );
    }
    Ok((manifest, ids))
}

fn format_available_conditions(manifest: &SweepManifest) -> String {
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
}

fn validate_condition_selection(
    manifest: &SweepManifest,
    ids: &BTreeSet<usize>,
    dir: &Path,
    manifest_path: &Path,
    label: &str,
    condition: Option<usize>,
    pool: bool,
) -> Result<()> {
    if let Some(id) = condition {
        if !ids.contains(&id) {
            bail!(
                "{label} condition {id} not found in `{}`. Available conditions: [{}].",
                manifest_path.display(),
                format_available_conditions(manifest)
            );
        }
    } else if ids.len() > 1 && !pool {
        bail!(
            "{label} directory `{}` contains a multi-condition sweep. Available conditions: [{}]. \
             Specify `--baseline-condition <INDEX>` / `--against-condition <INDEX>` or pass `--pool-conditions`.",
            dir.display(),
            format_available_conditions(manifest)
        );
    }
    Ok(())
}

fn resolve_confined_run_file(
    dir: &Path,
    canonical_dir: &Path,
    condition_index: usize,
    name: &Path,
    label: &str,
) -> Result<CompareInputFile> {
    if name
        .components()
        .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        bail!(
            "{label} condition {condition_index} references a path outside its sweep directory: `{}`.",
            name.display()
        );
    }
    let path = dir.join(name);
    let canonical = path.canonicalize().with_context(|| {
        format!(
            "{label} condition {condition_index} references missing run file `{}`.",
            path.display()
        )
    })?;
    if !canonical.starts_with(canonical_dir) || !canonical.is_file() {
        bail!(
            "{label} condition {condition_index} must reference a run file inside its sweep directory: `{}`.",
            path.display()
        );
    }
    Ok(CompareInputFile {
        path,
        required: true,
    })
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
            bail!(
                "{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, \
                 but `{}` does not contain one.",
                dir.display()
            );
        }
        return collect_unmanifested_json_files(dir);
    }

    let (manifest, ids) = load_and_validate_manifest(&manifest_path, label)?;
    validate_condition_selection(&manifest, &ids, dir, &manifest_path, label, condition, pool)?;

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
            files.push(resolve_confined_run_file(
                dir,
                &canonical_dir,
                cond.condition_index,
                name,
                label,
            )?);
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

pub(super) fn resolve_summary_json_files(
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
                bail!(
                    "{label} condition {idx} requires a sweep directory containing `sweep_summary.json`, \
                     but `{}` is a file.",
                    path.display()
                );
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

pub(super) fn build_sweep_summary_json(
    ctx: &SweepExecContext<'_>,
    seeds: &[u64],
    fixed_overrides: &BTreeMap<String, f32>,
    axes: &[SweepAxis],
    conditions: &[BTreeMap<String, f32>],
    aggregates: &ConditionAggregates,
    outcomes: &[SweepRunOutcome],
) -> Value {
    let conditions_json: Vec<Value> = conditions
        .iter()
        .enumerate()
        .map(|(idx, params)| {
            json!({
                "condition_index": idx,
                "params": params,
                "n_seeds": aggregates.seed_counts[idx],
                "run_files": aggregates.files[idx],
                "observables": aggregates.stats[idx],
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
    json!({
        "name": ctx.base_cfg.name,
        "preset": ctx.preset_id,
        "config": ctx.config_path,
        "backend": match ctx.backend { BackendChoice::Cpu => "cpu", BackendChoice::Gpu => "gpu" },
        "steps": ctx.steps,
        "seeds": seeds,
        "fixed_overrides": fixed_overrides,
        "axes": axes_json,
        "total_runs": outcomes.len(),
        "wall_seconds": aggregates.total_wall_secs,
        "conditions": conditions_json,
        "runs": runs_json,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::experiment::compare::load_ensemble_observables;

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
}
