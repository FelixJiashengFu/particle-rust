//! Atomic `--sweep-dir` enrichment for `trajectory` post-analyses.
//!
//! Reads `sweep_summary.json`, validates every referenced run JSON and `.xyz.gz` trajectory
//! stays inside the sweep directory without symlinks, computes per-run scalars in parallel,
//! merges them into `trajectory.<analysis>` and `provenance.trajectory_analyses.<analysis>`,
//! refreshes `sweep_summary.json`, `sweep_table.csv`, and `index.html`, seals
//! `ro-crate-metadata.json` and `SHA256SUMS.txt` in a same-filesystem staging directory, and
//! atomically replaces the updated files.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::sweep::{
    read_json_file, read_study_json_file, write_study_json_file, SweepManifest, MAX_JSON_BYTES,
    SWEEP_SUMMARY_FILENAME,
};
use hive_analytics::{ensemble_stats, extract_numeric_observables, to_finite_json_value};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::experiment::{
    changed_files, renew_journal, write_sweep_report_html, write_sweep_table_csv_from_manifest,
    SWEEP_JOURNAL_FILENAME, SWEEP_REPORT_FILENAME,
};
use crate::study_bundle::{
    collect_files, sha256_file, DEFAULT_DATA_LICENSE, RO_CRATE_CONFORMS_TO, RO_CRATE_CONTEXT,
};

const DEFAULT_SWEEP_DESCRIPTION: &str =
    "Particle/Dance parameter sweep with per-run summaries, thermodynamic series, and ensemble statistics.";

/// Metadata identifying the trajectory post-analysis being merged into a sweep bundle.
pub(super) struct SweepEnrichSpec {
    pub(super) analysis_key: &'static str,
    pub(super) params: Value,
}

struct ValidatedSweepRun {
    condition_index: usize,
    seed: u64,
    json_name: String,
    json_path: PathBuf,
    xyz_name: String,
    xyz_path: PathBuf,
}

fn validate_local_bundle_file(
    sweep_dir: &Path,
    canonical_dir: &Path,
    rel_name: &str,
    label: &str,
) -> Result<PathBuf> {
    let rel = Path::new(rel_name);
    if rel_name.is_empty()
        || rel
            .components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        bail!("{label} references a path outside its sweep directory: `{rel_name}`.");
    }
    let path = sweep_dir.join(rel);
    let meta = fs::symlink_metadata(&path)
        .with_context(|| format!("{label} references missing file `{}`", path.display()))?;
    ensure!(
        !meta.file_type().is_symlink(),
        "{label} must not be a symbolic link: `{}`.",
        path.display()
    );
    ensure!(
        meta.is_file(),
        "{label} must reference a regular file inside its sweep directory: `{}`.",
        path.display()
    );
    let canonical = path
        .canonicalize()
        .with_context(|| format!("failed to canonicalize {label} `{}`", path.display()))?;
    ensure!(
        canonical.starts_with(canonical_dir),
        "{label} escapes its sweep directory: `{}`.",
        path.display()
    );
    Ok(path)
}

fn load_and_validate_runs(
    sweep_dir: &Path,
) -> Result<(PathBuf, SweepManifest, Vec<ValidatedSweepRun>)> {
    let abs_dir = std::path::absolute(sweep_dir)
        .with_context(|| format!("failed to resolve sweep dir {}", sweep_dir.display()))?;
    let dir_meta = fs::symlink_metadata(&abs_dir)
        .with_context(|| format!("failed to inspect sweep dir {}", abs_dir.display()))?;
    ensure!(
        !dir_meta.file_type().is_symlink() && dir_meta.is_dir(),
        "`--sweep-dir` must be a non-symlink directory: `{}`.",
        sweep_dir.display()
    );
    let canonical_dir = abs_dir
        .canonicalize()
        .with_context(|| format!("failed to canonicalize sweep dir {}", abs_dir.display()))?;
    let manifest_path = abs_dir.join(SWEEP_SUMMARY_FILENAME);
    let manifest: SweepManifest = read_study_json_file(&manifest_path).with_context(|| {
        format!(
            "failed to read sweep manifest `{}`",
            manifest_path.display()
        )
    })?;
    ensure!(
        !manifest.runs.is_empty(),
        "sweep manifest `{}` contains no runs",
        manifest_path.display()
    );

    let mut validated = Vec::with_capacity(manifest.runs.len());
    for run in &manifest.runs {
        let json_label = format!("run_c{:03}_s{} summary", run.condition_index, run.seed);
        let json_path =
            validate_local_bundle_file(&abs_dir, &canonical_dir, &run.file, &json_label)?;
        let xyz_name = run.xyz_file.as_deref().with_context(|| {
            format!(
                "sweep run `{}` (condition {}, seed {}) has no recorded trajectory (`xyz_file`); re-run `sweep --out-xyz` first",
                run.file, run.condition_index, run.seed
            )
        })?;
        let xyz_label = format!("run_c{:03}_s{} trajectory", run.condition_index, run.seed);
        let xyz_path = validate_local_bundle_file(&abs_dir, &canonical_dir, xyz_name, &xyz_label)?;
        validated.push(ValidatedSweepRun {
            condition_index: run.condition_index,
            seed: run.seed,
            json_name: run.file.clone(),
            json_path,
            xyz_name: xyz_name.to_string(),
            xyz_path,
        });
    }
    Ok((abs_dir, manifest, validated))
}

fn read_existing_crate_meta(sweep_dir: &Path, fallback_name: &str) -> (String, String) {
    let crate_path = sweep_dir.join("ro-crate-metadata.json");
    let Ok(doc) = read_study_json_file::<Value>(&crate_path) else {
        return (
            fallback_name.to_string(),
            DEFAULT_SWEEP_DESCRIPTION.to_string(),
        );
    };
    let Some(graph) = doc.get("@graph").and_then(Value::as_array) else {
        return (
            fallback_name.to_string(),
            DEFAULT_SWEEP_DESCRIPTION.to_string(),
        );
    };
    for node in graph {
        if node.get("@id").and_then(Value::as_str) == Some("./") {
            let name = node
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(fallback_name)
                .to_string();
            let desc = node
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or(DEFAULT_SWEEP_DESCRIPTION)
                .to_string();
            return (name, desc);
        }
    }
    (
        fallback_name.to_string(),
        DEFAULT_SWEEP_DESCRIPTION.to_string(),
    )
}

fn write_run_json(path: &Path, value: &Value) -> Result<()> {
    let finite = to_finite_json_value(value)?;
    let mut bytes = serde_json::to_vec_pretty(&finite)?;
    bytes.push(b'\n');
    ensure!(
        bytes.len() <= MAX_JSON_BYTES,
        "enriched JSON `{}` ({} bytes) exceeds maximum allowed size of {MAX_JSON_BYTES} bytes",
        path.display(),
        bytes.len()
    );
    fs::write(path, bytes).with_context(|| format!("write {}", path.display()))?;
    Ok(())
}

fn merge_run_enrichment(
    run_val: &mut Value,
    spec: &SweepEnrichSpec,
    scalars: &BTreeMap<String, Option<f64>>,
) -> Result<()> {
    let root = run_val
        .as_object_mut()
        .context("run summary JSON root must be an object")?;

    let mut scalar_obj = Map::new();
    for (k, v) in scalars {
        scalar_obj.insert(k.clone(), to_finite_json_value(v)?);
    }
    let traj_entry = root
        .entry("trajectory".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let traj_map = traj_entry
        .as_object_mut()
        .context("run summary `trajectory` field must be an object")?;
    traj_map.insert(spec.analysis_key.to_string(), Value::Object(scalar_obj));

    let prov_entry = root
        .entry("provenance".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let prov_map = prov_entry
        .as_object_mut()
        .context("run summary `provenance` field must be an object")?;
    let analyses_entry = prov_map
        .entry("trajectory_analyses".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    let analyses_map = analyses_entry
        .as_object_mut()
        .context("run summary `provenance.trajectory_analyses` must be an object")?;
    analyses_map.insert(
        spec.analysis_key.to_string(),
        to_finite_json_value(&spec.params)?,
    );
    Ok(())
}

fn seal_staged_enrichment(
    sweep_dir: &Path,
    stage_dir: &Path,
    staged_names: &[String],
    dataset_name: &str,
    dataset_desc: &str,
) -> Result<()> {
    let mut merged: BTreeMap<String, (PathBuf, u64)> = BTreeMap::new();
    for (fname, size) in collect_files(sweep_dir, true)? {
        merged.insert(fname.clone(), (sweep_dir.join(&fname), size));
    }
    for fname in staged_names {
        let staged_path = stage_dir.join(fname);
        let len = fs::metadata(&staged_path)
            .with_context(|| format!("inspect staged file {}", staged_path.display()))?
            .len();
        merged.insert(fname.clone(), (staged_path, len));
    }

    let payload_files: Vec<(&String, u64)> = merged
        .iter()
        .filter(|(fname, _)| {
            fname.as_str() != "ro-crate-metadata.json" && fname.as_str() != "SHA256SUMS.txt"
        })
        .map(|(fname, (_, size))| (fname, *size))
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
        "name": dataset_name,
        "description": dataset_desc,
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

    let crate_doc = json!({ "@context": RO_CRATE_CONTEXT, "@graph": graph });
    let mut crate_bytes =
        serde_json::to_vec_pretty(&crate_doc).context("serialize ro-crate-metadata.json")?;
    crate_bytes.push(b'\n');
    let staged_crate = stage_dir.join("ro-crate-metadata.json");
    let crate_len = crate_bytes.len() as u64;
    fs::write(&staged_crate, crate_bytes)
        .with_context(|| format!("write {}", staged_crate.display()))?;
    merged.insert(
        "ro-crate-metadata.json".to_string(),
        (staged_crate, crate_len),
    );

    let staged_sums = stage_dir.join("SHA256SUMS.txt");
    let sums_file =
        File::create(&staged_sums).with_context(|| format!("create {}", staged_sums.display()))?;
    let mut writer = BufWriter::new(sums_file);
    for (fname, (src_path, _)) in &merged {
        if fname == "SHA256SUMS.txt" {
            continue;
        }
        let digest = sha256_file(src_path)?;
        writeln!(writer, "{digest}  {fname}")?;
    }
    writer.flush()?;
    Ok(())
}

/// Refuses runs that were changed after the sweep, because the new checksums would vouch for them.
/// A summary that already has the analysis was left by an interrupted attempt.
fn ensure_unchanged(dir: &Path, runs: &[ValidatedSweepRun], analysis: &str) -> Result<()> {
    let names = |run: &ValidatedSweepRun| [run.json_name.clone(), run.xyz_name.clone()];
    let names: Vec<String> = runs.iter().flat_map(names).collect();
    for name in changed_files(dir, &names)? {
        let path = dir.join(&name);
        let repeated = name.ends_with(".json")
            && read_json_file::<Value>(&path)?["trajectory"]
                .get(analysis)
                .is_some();
        ensure!(
            repeated,
            "`{}` was changed after its sweep, so it cannot be analyzed",
            path.display()
        );
    }
    Ok(())
}

/// Runs a trajectory post-analysis across every run in `sweep_dir` in parallel and atomically
/// updates per-run JSONs, `sweep_summary.json`, `sweep_table.csv`, `index.html`,
/// `ro-crate-metadata.json`, and `SHA256SUMS.txt`.
pub(super) fn enrich_sweep_dir<F>(
    sweep_dir: &Path,
    spec: SweepEnrichSpec,
    compute_run: F,
) -> Result<()>
where
    F: Fn(&Path) -> Result<BTreeMap<String, Option<f64>>> + Sync,
{
    let (abs_dir, mut manifest, validated) = load_and_validate_runs(sweep_dir)?;

    ensure_unchanged(&abs_dir, &validated, spec.analysis_key)?;

    // Compute all per-run scalar observables in parallel before touching disk.
    let computed: Vec<BTreeMap<String, Option<f64>>> = validated
        .par_iter()
        .map(|run| {
            compute_run(&run.xyz_path).with_context(|| {
                format!(
                    "trajectory {} failed for condition {} seed {} (`{}`)",
                    spec.analysis_key,
                    run.condition_index,
                    run.seed,
                    run.xyz_path.display()
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let parent = abs_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .with_context(|| format!("sweep directory `{}` has no parent", abs_dir.display()))?;
    let staging = tempfile::tempdir_in(parent)
        .with_context(|| format!("failed to create staging dir in {}", parent.display()))?;
    let stage_dir = staging.path();

    let mut staged_names: Vec<String> = Vec::with_capacity(validated.len() + 5);
    let mut cond_obs: BTreeMap<usize, BTreeMap<String, Vec<f64>>> = BTreeMap::new();

    for (run, scalars) in validated.iter().zip(&computed) {
        let mut run_val: Value = read_json_file(&run.json_path)
            .with_context(|| format!("failed to read `{}`", run.json_path.display()))?;
        merge_run_enrichment(&mut run_val, &spec, scalars)?;
        write_run_json(&stage_dir.join(&run.json_name), &run_val)?;
        staged_names.push(run.json_name.clone());

        let obs = extract_numeric_observables(&run_val);
        let entry = cond_obs.entry(run.condition_index).or_default();
        for (k, v) in obs {
            entry.entry(k).or_default().push(v);
        }
    }

    if renew_journal(&abs_dir, stage_dir, &staged_names)? {
        staged_names.push(SWEEP_JOURNAL_FILENAME.to_string());
    }

    for cond in &mut manifest.conditions {
        let mut agg = BTreeMap::new();
        if let Some(per_obs) = cond_obs.get(&cond.condition_index) {
            for (k, vals) in per_obs {
                if let Some(st) = ensemble_stats(vals) {
                    agg.insert(k.clone(), st);
                }
            }
        }
        cond.observables = agg;
    }

    write_study_json_file(&stage_dir.join(SWEEP_SUMMARY_FILENAME), &manifest)?;
    staged_names.push(SWEEP_SUMMARY_FILENAME.to_string());

    write_sweep_table_csv_from_manifest(&stage_dir.join("sweep_table.csv"), &manifest)?;
    staged_names.push("sweep_table.csv".to_string());

    write_sweep_report_html(&stage_dir.join(SWEEP_REPORT_FILENAME), &manifest)?;
    staged_names.push(SWEEP_REPORT_FILENAME.to_string());

    let (dataset_name, dataset_desc) = read_existing_crate_meta(&abs_dir, &manifest.name);
    seal_staged_enrichment(
        &abs_dir,
        stage_dir,
        &staged_names,
        &dataset_name,
        &dataset_desc,
    )?;
    staged_names.push("ro-crate-metadata.json".to_string());
    staged_names.push("SHA256SUMS.txt".to_string());

    for name in &staged_names {
        let src = stage_dir.join(name);
        let dst = abs_dir.join(name);
        fs::rename(&src, &dst)
            .with_context(|| format!("atomically replace `{}`", dst.display()))?;
    }

    println!(
        "Enriched sweep `{}` with trajectory.{} across {} run(s).",
        sweep_dir.display(),
        spec.analysis_key,
        validated.len()
    );
    Ok(())
}
