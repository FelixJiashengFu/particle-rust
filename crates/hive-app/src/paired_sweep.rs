use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::pipeline::ExportCaveats;
use serde::Serialize;
use serde_json::{json, Value};

#[cfg(test)]
use hive_analytics::sweep::MAX_JSON_BYTES;
#[cfg(test)]
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PAdjustMethod {
    /// Holm-Bonferroni step-down family-wise error rate adjustment
    Holm,
    /// Benjamini-Hochberg step-up false discovery rate adjustment
    Bh,
}

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    /// Sweep output directory containing sweep_summary.json
    folder: PathBuf,
    #[arg(long)]
    baseline: usize,
    /// Candidate condition index to compare against baseline (repeatable)
    #[arg(long = "candidate", conflicts_with = "all_conditions")]
    candidate: Vec<usize>,
    /// Compare every non-baseline condition in sweep_summary.json against baseline
    #[arg(long, conflicts_with = "candidate")]
    all_conditions: bool,
    /// Dot-separated scalar path in each run's JSON summary (repeatable)
    #[arg(long = "metric", required = true)]
    metric: Vec<String>,
    /// Write JSON report to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// Exit non-zero after writing the report if any compared run has caveats
    #[arg(long)]
    fail_on_caveats: bool,
    /// Multiple-testing adjustment method for batch comparisons
    #[arg(long, value_enum, default_value_t = PAdjustMethod::Holm)]
    p_adjust: PAdjustMethod,
}

#[cfg(test)]
use hive_analytics::sign_test;
use hive_analytics::sweep::{
    paired_summary as compute_summary, read_json_file, sweep_run_filename,
    PairedObservation as Pair, PairedSummary as PairSummaryStats, SweepManifest as Manifest,
    SweepParams as Params, SWEEP_SUMMARY_FILENAME,
};
use hive_analytics::{benjamini_hochberg_fdr, holm_bonferroni, summarize_caveats, CaveatsSummary};

struct RunCaveatRecord {
    condition_index: usize,
    seed: u64,
    file: String,
    caveats: Option<ExportCaveats>,
    analytics_params: Option<Value>,
}

struct ConditionData<'a> {
    params: &'a Params,
    values: BTreeMap<String, BTreeMap<u64, f64>>,
    runs: Vec<RunCaveatRecord>,
}

#[derive(Debug, Clone, Serialize)]
struct FlaggedRun {
    condition_index: usize,
    seed: u64,
    file: String,
    reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct PairedCaveatsReport {
    #[serde(flatten)]
    summary: CaveatsSummary,
    has_caveats: bool,
    non_canonical_seeds: Vec<u64>,
    drift_significant_seeds: Vec<u64>,
    drift_significant_by_observable: BTreeMap<String, Vec<u64>>,
    omitted_observables_count: usize,
    omitted_observables_seeds: Vec<u64>,
    missing_caveats_seeds: Vec<u64>,
    analytics_params_mismatch: bool,
    analytics_params_mismatch_count: usize,
    analytics_params_mismatch_seeds: Vec<u64>,
    flagged_runs: Vec<FlaggedRun>,
}

fn summary_json(
    stats: &PairSummaryStats,
    adjusted: Option<(Option<f64>, Option<f64>, Option<f64>)>,
) -> Value {
    let mut obj = json!(stats);
    if let Some((selected, holm, bh)) = adjusted {
        obj["sign_test_p_adjusted"] = json!(selected);
        obj["sign_test_p_holm"] = json!(holm);
        obj["sign_test_p_bh"] = json!(bh);
    }
    obj
}

fn read_condition<'a>(
    args: &Args,
    manifest: &'a Manifest,
    index: usize,
    metrics: &[String],
) -> Result<ConditionData<'a>> {
    let mut matches = manifest
        .conditions
        .iter()
        .filter(|c| c.condition_index == index);
    let condition = matches.next().with_context(|| {
        let available: Vec<String> = manifest
            .conditions
            .iter()
            .map(|c| c.condition_index.to_string())
            .collect();
        if available.is_empty() {
            format!("missing sweep condition {index} (sweep manifest contains no conditions)")
        } else {
            format!(
                "missing sweep condition {index} (available condition indices: {})",
                available.join(", ")
            )
        }
    })?;
    ensure!(matches.next().is_none(), "duplicate condition {index}");
    let mut expected = manifest.fixed_overrides.clone();
    expected.extend(condition.params.clone());
    let expected = serde_json::to_value(expected)?;

    let mut values: BTreeMap<String, BTreeMap<u64, f64>> = metrics
        .iter()
        .map(|m| (m.clone(), BTreeMap::new()))
        .collect();
    let mut seen_seeds = BTreeSet::new();
    let mut runs = Vec::new();

    for run in manifest.runs.iter().filter(|r| r.condition_index == index) {
        let name = sweep_run_filename(index, run.seed);
        let path = args.folder.join(&name);
        ensure!(run.file == name, "expected local run {name}");
        let data: Value = read_json_file(&path).with_context(|| format!("invalid run {name}"))?;
        let origin = &data["provenance"];
        ensure!(
            origin["seed"].as_u64() == Some(run.seed)
                && data["step"].as_u64() == Some(manifest.steps)
                && origin["overrides"]["params"] == expected,
            "run metadata mismatch in {name}"
        );
        ensure!(seen_seeds.insert(run.seed), "duplicate seed in {name}");

        let caveats = match data.get("caveats") {
            Some(v) if !v.is_null() => Some(
                serde_json::from_value::<ExportCaveats>(v.clone())
                    .with_context(|| format!("invalid caveats in {name}"))?,
            ),
            _ => None,
        };
        let analytics_params = origin
            .get("analytics_params")
            .filter(|v| !v.is_null())
            .cloned();

        for metric in metrics {
            let value = metric
                .split('.')
                .try_fold(&data, |v, key| v.get(key))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .with_context(|| format!("expected finite numeric {metric} in {name}"))?;
            values
                .get_mut(metric)
                .expect("metric initialized")
                .insert(run.seed, value);
        }

        runs.push(RunCaveatRecord {
            condition_index: index,
            seed: run.seed,
            file: name,
            caveats,
            analytics_params,
        });
    }

    ensure!(
        seen_seeds.len() == manifest.seeds.len()
            && manifest.seeds.iter().all(|s| seen_seeds.contains(s)),
        "incomplete or unexpected seed set for condition {index}"
    );
    runs.sort_by_key(|r| r.seed);

    Ok(ConditionData {
        params: &condition.params,
        values,
        runs,
    })
}

fn aggregate_caveats(runs: &[&RunCaveatRecord]) -> PairedCaveatsReport {
    let summary = summarize_caveats(runs.iter().map(|r| r.caveats.as_ref()));

    let mut non_canonical_seeds = BTreeSet::new();
    let mut drift_significant_seeds = BTreeSet::new();
    let mut drift_by_obs: BTreeMap<String, BTreeSet<u64>> =
        ["temperature", "kinetic", "potential", "total", "pressure"]
            .into_iter()
            .map(|k| (k.to_string(), BTreeSet::new()))
            .collect();

    let mut omitted_observables_count = 0usize;
    let mut omitted_observables_seeds = BTreeSet::new();
    let mut missing_caveats_seeds = BTreeSet::new();

    let reference_analytics_params = runs.first().map(|r| &r.analytics_params);
    let mut analytics_params_mismatch_count = 0usize;
    let mut analytics_params_mismatch_seeds = BTreeSet::new();

    let mut flagged_runs = Vec::new();

    for run in runs {
        let mut reasons = Vec::new();
        match &run.caveats {
            Some(c) => {
                if !c.canonical_fluctuations {
                    non_canonical_seeds.insert(run.seed);
                    if let Some(ref reason) = c.non_canonical_reason {
                        reasons.push(format!("non_canonical_fluctuations: {reason}"));
                    } else {
                        reasons.push("non_canonical_fluctuations".to_string());
                    }
                }
                if let Some(drift) = c.drift_significant {
                    let mut flagged_obs = Vec::new();
                    for (name, flag) in [
                        ("temperature", drift.temperature),
                        ("kinetic", drift.kinetic),
                        ("potential", drift.potential),
                        ("total", drift.total),
                        ("pressure", drift.pressure),
                    ] {
                        if flag {
                            drift_by_obs
                                .get_mut(name)
                                .expect("observable key exists")
                                .insert(run.seed);
                            flagged_obs.push(name);
                        }
                    }
                    if !flagged_obs.is_empty() {
                        drift_significant_seeds.insert(run.seed);
                        reasons.push(format!("drift_significant: {}", flagged_obs.join(", ")));
                    }
                }
                if !c.omitted_observables.is_empty() {
                    omitted_observables_count += 1;
                    omitted_observables_seeds.insert(run.seed);
                    reasons.push(format!(
                        "omitted_observables: {}",
                        c.omitted_observables.join(", ")
                    ));
                }
            }
            None => {
                missing_caveats_seeds.insert(run.seed);
                reasons.push("missing_caveats".to_string());
            }
        }
        if let Some(reference) = reference_analytics_params {
            if &run.analytics_params != reference {
                analytics_params_mismatch_count += 1;
                analytics_params_mismatch_seeds.insert(run.seed);
                reasons.push("analytics_params_mismatch".to_string());
            }
        }
        if !reasons.is_empty() {
            flagged_runs.push(FlaggedRun {
                condition_index: run.condition_index,
                seed: run.seed,
                file: run.file.clone(),
                reasons,
            });
        }
    }

    let analytics_params_mismatch = analytics_params_mismatch_count > 0;
    let has_caveats = !flagged_runs.is_empty();

    PairedCaveatsReport {
        summary,
        has_caveats,
        non_canonical_seeds: non_canonical_seeds.into_iter().collect(),
        drift_significant_seeds: drift_significant_seeds.into_iter().collect(),
        drift_significant_by_observable: drift_by_obs
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        omitted_observables_count,
        omitted_observables_seeds: omitted_observables_seeds.into_iter().collect(),
        missing_caveats_seeds: missing_caveats_seeds.into_iter().collect(),
        analytics_params_mismatch,
        analytics_params_mismatch_count,
        analytics_params_mismatch_seeds: analytics_params_mismatch_seeds.into_iter().collect(),
        flagged_runs,
    }
}

fn resolve_candidates(args: &Args, manifest: &Manifest) -> Result<Vec<usize>> {
    if args.all_conditions {
        let mut candidates: Vec<usize> = manifest
            .conditions
            .iter()
            .map(|c| c.condition_index)
            .filter(|&idx| idx != args.baseline)
            .collect();
        candidates.sort_unstable();
        candidates.dedup();
        ensure!(
            !candidates.is_empty(),
            "no candidate conditions found other than baseline {}",
            args.baseline
        );
        return Ok(candidates);
    }
    ensure!(
        !args.candidate.is_empty(),
        "specify at least one --candidate or pass --all-conditions"
    );
    let mut seen = BTreeSet::new();
    for &c in &args.candidate {
        ensure!(c != args.baseline, "select two different conditions");
        ensure!(seen.insert(c), "duplicate candidate condition {c}");
    }
    Ok(args.candidate.clone())
}

#[expect(
    clippy::too_many_lines,
    reason = "legacy function predating workspace too_many_lines gate"
)]
fn compare(args: &Args) -> Result<(Value, PairedCaveatsReport)> {
    let mut seen_metrics = BTreeSet::new();
    for m in &args.metric {
        ensure!(seen_metrics.insert(m.as_str()), "duplicate metric {m}");
    }

    let manifest: Manifest = read_json_file(&args.folder.join(SWEEP_SUMMARY_FILENAME))?;
    let seeds: BTreeSet<_> = manifest.seeds.iter().copied().collect();
    ensure!(
        seeds.len() >= 2 && seeds.len() == manifest.seeds.len(),
        "need at least two distinct seeds and no duplicates"
    );

    let candidates = resolve_candidates(args, &manifest)?;
    let baseline = read_condition(args, &manifest, args.baseline, &args.metric)?;
    let mut candidate_data = Vec::with_capacity(candidates.len());
    for &idx in &candidates {
        candidate_data.push((idx, read_condition(args, &manifest, idx, &args.metric)?));
    }

    let is_batch = args.all_conditions || candidates.len() > 1 || args.metric.len() > 1;
    if !is_batch {
        let (cand_idx, cand) = &candidate_data[0];
        let metric = &args.metric[0];
        let a = &baseline.values[metric];
        let b = &cand.values[metric];
        let pairs: Vec<_> = seeds
            .iter()
            .copied()
            .map(|seed| Pair {
                seed,
                baseline: a[&seed],
                candidate: b[&seed],
                delta: b[&seed] - a[&seed],
            })
            .collect();
        let stats = compute_summary(&pairs)?;
        let mut combined_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
        combined_runs.extend(cand.runs.iter());
        let caveats = aggregate_caveats(&combined_runs);
        let report = json!({
            "metric": metric,
            "steps": manifest.steps,
            "baseline_condition": args.baseline,
            "candidate_condition": cand_idx,
            "baseline_params": baseline.params,
            "candidate_params": cand.params,
            "summary": summary_json(&stats, None),
            "pairs": pairs,
            "caveats": caveats,
        });
        return Ok((report, caveats));
    }

    struct PendingComparison<'a> {
        metric: &'a str,
        candidate_condition: usize,
        candidate_params: &'a Params,
        stats: PairSummaryStats,
        pairs: Vec<Pair>,
        caveats: PairedCaveatsReport,
    }

    let mut pending = Vec::with_capacity(candidates.len() * args.metric.len());
    for (cand_idx, cand) in &candidate_data {
        let mut pair_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
        pair_runs.extend(cand.runs.iter());
        let pair_caveats = aggregate_caveats(&pair_runs);
        for metric in &args.metric {
            let a = &baseline.values[metric];
            let b = &cand.values[metric];
            let pairs: Vec<_> = seeds
                .iter()
                .copied()
                .map(|seed| Pair {
                    seed,
                    baseline: a[&seed],
                    candidate: b[&seed],
                    delta: b[&seed] - a[&seed],
                })
                .collect();
            let stats = compute_summary(&pairs)?;
            pending.push(PendingComparison {
                metric,
                candidate_condition: *cand_idx,
                candidate_params: cand.params,
                stats,
                pairs,
                caveats: pair_caveats.clone(),
            });
        }
    }

    let raw_ps: Vec<Option<f64>> = pending
        .iter()
        .map(|c| {
            if c.stats.p_underflow {
                Some(0.0)
            } else {
                c.stats.sign_test_p
            }
        })
        .collect();
    let holm_ps = holm_bonferroni(&raw_ps);
    let bh_ps = benjamini_hochberg_fdr(&raw_ps);

    let comparisons: Vec<Value> = pending
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let selected = match args.p_adjust {
                PAdjustMethod::Holm => holm_ps[i],
                PAdjustMethod::Bh => bh_ps[i],
            };
            json!({
                "metric": c.metric,
                "steps": manifest.steps,
                "baseline_condition": args.baseline,
                "candidate_condition": c.candidate_condition,
                "baseline_params": baseline.params,
                "candidate_params": c.candidate_params,
                "summary": summary_json(&c.stats, Some((selected, holm_ps[i], bh_ps[i]))),
                "pairs": c.pairs,
                "caveats": c.caveats,
            })
        })
        .collect();

    let mut all_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
    for (_, cand) in &candidate_data {
        all_runs.extend(cand.runs.iter());
    }
    let overall_caveats = aggregate_caveats(&all_runs);

    let report = json!({
        "steps": manifest.steps,
        "baseline_condition": args.baseline,
        "baseline_params": baseline.params,
        "metrics": args.metric,
        "candidate_conditions": candidates,
        "comparison_count": comparisons.len(),
        "p_adjust_method": args.p_adjust,
        "caveats": overall_caveats,
        "comparisons": comparisons,
    });
    Ok((report, overall_caveats))
}

pub fn run(args: Args) -> Result<()> {
    let (report, caveats) = compare(&args)?;
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(ref path) = args.out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut writer = BufWriter::new(File::create(path)?);
        writeln!(writer, "{rendered}")?;
        writer.flush()?;
    } else {
        println!("{rendered}");
    }
    if args.fail_on_caveats && caveats.has_caveats {
        bail!(
            "caveats detected in {} flagged run(s); inspect the caveats field in the report",
            caveats.flagged_runs.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_analytics::pipeline::DriftSignificance;
    use tempfile::TempDir;

    fn write_valid_sweep(dir: &Path) {
        let seeds = [1u64, 2u64];
        let mut conditions = Vec::new();
        let mut runs = Vec::new();
        for (idx, vals) in [(0usize, [10.0, 20.0]), (1usize, [11.0, 23.0])] {
            conditions.push(json!({
                "condition_index": idx,
                "params": { "b": idx }
            }));
            for (seed, val) in seeds.into_iter().zip(vals) {
                let filename = format!("run_c{idx:03}_s{seed}.json");
                runs.push(json!({
                    "condition_index": idx,
                    "seed": seed,
                    "file": filename
                }));
                let run_data = json!({
                    "step": 10,
                    "provenance": {
                        "seed": seed,
                        "overrides": {
                            "params": { "a": 1, "b": idx }
                        }
                    },
                    "thermodynamics": {
                        "temperature": val
                    }
                });
                fs::write(dir.join(&filename), serde_json::to_vec(&run_data).unwrap()).unwrap();
            }
        }
        let manifest = json!({
            "steps": 10,
            "seeds": seeds,
            "fixed_overrides": { "a": 1 },
            "conditions": conditions,
            "runs": runs
        });
        fs::write(
            dir.join("sweep_summary.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    }

    fn make_args(folder: &Path) -> Args {
        Args {
            folder: folder.to_path_buf(),
            baseline: 0,
            candidate: vec![1],
            all_conditions: false,
            metric: vec!["thermodynamics.temperature".to_string()],
            out: None,
            fail_on_caveats: false,
            p_adjust: PAdjustMethod::Holm,
        }
    }

    fn write_fixture_sweep(
        dir: &std::path::Path,
        caveat_overrides: &BTreeMap<(usize, u64), Value>,
        analytics_overrides: &BTreeMap<(usize, u64), Value>,
    ) {
        let seeds = [17u64, 42, 73];
        let conditions = [
            (0usize, json!({"b": 0}), [10.0, 20.0, 30.0], [1.0, 2.0, 3.0]),
            (1usize, json!({"b": 1}), [11.0, 22.0, 33.0], [1.5, 2.5, 3.5]),
            (2usize, json!({"b": 2}), [15.0, 25.0, 35.0], [1.0, 2.0, 3.0]),
        ];
        let mut cond_entries = Vec::new();
        let mut run_entries = Vec::new();
        let default_caveats = json!({
            "canonical_fluctuations": true,
            "non_canonical_reason": null,
            "drift_significant": {
                "temperature": false,
                "kinetic": false,
                "potential": false,
                "total": false,
                "pressure": false
            },
            "omitted_reason": null,
            "omitted_observables": []
        });
        let default_analytics = json!({
            "stats_discard": 0.2,
            "msd_fit_skip": 0.1
        });
        for (idx, params, m1, m2) in conditions {
            cond_entries.push(json!({
                "condition_index": idx,
                "params": params,
            }));
            for ((seed, v1), v2) in seeds.into_iter().zip(m1).zip(m2) {
                let file = format!("run_c{idx:03}_s{seed}.json");
                run_entries.push(json!({
                    "condition_index": idx,
                    "seed": seed,
                    "file": file,
                }));
                let mut merged_params = serde_json::Map::new();
                merged_params.insert("a".into(), json!(1));
                for (k, v) in params.as_object().unwrap() {
                    merged_params.insert(k.clone(), v.clone());
                }
                let caveats = caveat_overrides
                    .get(&(idx, seed))
                    .cloned()
                    .unwrap_or_else(|| default_caveats.clone());
                let analytics = analytics_overrides
                    .get(&(idx, seed))
                    .cloned()
                    .unwrap_or_else(|| default_analytics.clone());
                let run_json = json!({
                    "step": 30,
                    "provenance": {
                        "seed": seed,
                        "overrides": { "params": merged_params },
                        "analytics_params": analytics
                    },
                    "caveats": caveats,
                    "metrics": {
                        "m1": v1,
                        "m2": v2
                    }
                });
                fs::write(dir.join(&file), serde_json::to_string(&run_json).unwrap()).unwrap();
            }
        }
        let manifest = json!({
            "steps": 30,
            "seeds": seeds,
            "fixed_overrides": { "a": 1 },
            "conditions": cond_entries,
            "runs": run_entries,
        });
        fs::write(
            dir.join("sweep_summary.json"),
            serde_json::to_string(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn two_sided_binomial_tails() {
        assert_eq!(sign_test(0, 0), None);
        assert!((sign_test(4, 1).unwrap() - 0.375).abs() < 1e-15);
        assert_eq!(sign_test(0, 3), Some(0.25));
        assert_eq!(sign_test(5000, 5000), Some(1.0));
        assert_eq!(sign_test(0, 1100), Some(0.0));
        assert!((sign_test(600, 400).unwrap() - 2.728464156065976e-10).abs() < 1e-22);
    }

    #[test]
    fn valid_sweep_directory_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        write_valid_sweep(dir.path());
        let (report, _) = compare(&make_args(dir.path())).expect("valid sweep should succeed");
        assert_eq!(report["summary"]["n"], 2);
        assert_eq!(report["summary"]["mean_delta"], 2.0);
    }

    #[test]
    fn rejects_non_regular_manifest_directory() {
        let dir = tempfile::tempdir().unwrap();
        write_valid_sweep(dir.path());
        let manifest_path = dir.path().join("sweep_summary.json");
        fs::remove_file(&manifest_path).unwrap();
        fs::create_dir(&manifest_path).unwrap();
        let err = compare(&make_args(dir.path())).expect_err("directory manifest must fail");
        assert!(format!("{err:#}").contains("regular file"));
    }

    #[test]
    fn rejects_oversized_manifest_and_run_json() {
        let dir = tempfile::tempdir().unwrap();
        write_valid_sweep(dir.path());

        let pad = "A".repeat(MAX_JSON_BYTES + 1);
        let oversized_run = json!({
            "step": 10,
            "provenance": {
                "seed": 1,
                "overrides": { "params": { "a": 1, "b": 0 } }
            },
            "thermodynamics": { "temperature": 10.0 },
            "padding": pad
        });
        fs::write(
            dir.path().join("run_c000_s1.json"),
            serde_json::to_vec(&oversized_run).unwrap(),
        )
        .unwrap();
        let run_err = compare(&make_args(dir.path())).expect_err("oversized run must fail");
        assert!(format!("{run_err:#}").contains("exceeds maximum allowed size"));

        let dir2 = tempfile::tempdir().unwrap();
        write_valid_sweep(dir2.path());
        let mut oversized_manifest = fs::read(dir2.path().join("sweep_summary.json")).unwrap();
        oversized_manifest.resize(MAX_JSON_BYTES + 1, b' ');
        fs::write(dir2.path().join("sweep_summary.json"), oversized_manifest).unwrap();
        let manifest_err =
            compare(&make_args(dir2.path())).expect_err("oversized manifest must fail");
        assert!(format!("{manifest_err:#}").contains("exceeds maximum allowed size"));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinked_manifest_and_run_files() {
        use std::os::unix::fs::symlink;

        let ext = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        write_valid_sweep(dir.path());

        // Symlinked sweep_summary.json must be rejected.
        let ext_manifest = ext.path().join("ext_summary.json");
        fs::rename(dir.path().join("sweep_summary.json"), &ext_manifest).unwrap();
        symlink(&ext_manifest, dir.path().join("sweep_summary.json")).unwrap();
        assert!(compare(&make_args(dir.path())).is_err());

        // Restore regular manifest and symlink a run file instead.
        fs::remove_file(dir.path().join("sweep_summary.json")).unwrap();
        fs::rename(&ext_manifest, dir.path().join("sweep_summary.json")).unwrap();
        let ext_run = ext.path().join("ext_run.json");
        fs::rename(dir.path().join("run_c000_s1.json"), &ext_run).unwrap();
        symlink(&ext_run, dir.path().join("run_c000_s1.json")).unwrap();
        assert!(compare(&make_args(dir.path())).is_err());
    }

    #[test]
    fn holm_and_bh_adjustments() {
        let ps = [Some(0.01), Some(0.04), None, Some(0.03), Some(0.20)];
        let holm = holm_bonferroni(&ps);
        assert!((holm[0].unwrap() - 0.04).abs() < 1e-12);
        assert!((holm[3].unwrap() - 0.09).abs() < 1e-12);
        assert!((holm[1].unwrap() - 0.09).abs() < 1e-12);
        assert_eq!(holm[2], None);
        assert!((holm[4].unwrap() - 0.20).abs() < 1e-12);

        let bh = benjamini_hochberg_fdr(&ps);
        assert!((bh[0].unwrap() - 0.04).abs() < 1e-12);
        assert!((bh[3].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
        assert!((bh[1].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
        assert_eq!(bh[2], None);
        assert!((bh[4].unwrap() - 0.20).abs() < 1e-12);

        // Non-finite and out-of-range p-values must return None without inflating family size m.
        let with_invalid = [
            Some(0.01),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(-0.05),
            Some(1.05),
            Some(0.04),
            None,
            Some(0.03),
            Some(0.20),
        ];
        let bh_guarded = benjamini_hochberg_fdr(&with_invalid);
        assert!((bh_guarded[0].unwrap() - 0.04).abs() < 1e-12);
        assert_eq!(bh_guarded[1], None);
        assert_eq!(bh_guarded[2], None);
        assert_eq!(bh_guarded[3], None);
        assert_eq!(bh_guarded[4], None);
        assert_eq!(bh_guarded[5], None);
        assert!((bh_guarded[6].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
        assert_eq!(bh_guarded[7], None);
        assert!((bh_guarded[8].unwrap() - (0.04 * 4.0 / 3.0)).abs() < 1e-12);
        assert!((bh_guarded[9].unwrap() - 0.20).abs() < 1e-12);
    }

    #[test]
    fn caveats_aggregation_and_fail_on_caveats() {
        let dir = TempDir::new().unwrap();
        let mut caveat_overrides = BTreeMap::new();
        caveat_overrides.insert(
            (1, 42),
            serde_json::to_value(ExportCaveats {
                canonical_fluctuations: false,
                non_canonical_reason: Some("Berendsen thermostat".into()),
                drift_significant: Some(DriftSignificance {
                    temperature: true,
                    kinetic: false,
                    potential: true,
                    total: false,
                    pressure: false,
                }),
                omitted_reason: Some("short window".into()),
                omitted_observables: vec!["heat_capacity".into()],
            })
            .unwrap(),
        );
        let mut analytics_overrides = BTreeMap::new();
        analytics_overrides.insert(
            (0, 73),
            json!({ "stats_discard": 0.5, "msd_fit_skip": 0.1 }),
        );
        write_fixture_sweep(dir.path(), &caveat_overrides, &analytics_overrides);

        let out_file = dir.path().join("report.json");
        let args = Args {
            folder: dir.path().to_path_buf(),
            baseline: 0,
            candidate: vec![1],
            all_conditions: false,
            metric: vec!["metrics.m1".into()],
            out: Some(out_file.clone()),
            fail_on_caveats: true,
            p_adjust: PAdjustMethod::Holm,
        };
        let err = run(args).unwrap_err();
        assert!(err.to_string().contains("caveats detected"));

        // Report was still written before exiting non-zero.
        let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
        let caveats = &report["caveats"];
        assert_eq!(caveats["has_caveats"], json!(true));
        assert_eq!(caveats["total_runs"], json!(6));
        assert_eq!(caveats["canonical_fluctuations"], json!(false));
        assert_eq!(caveats["non_canonical_runs"], json!(1));
        assert_eq!(caveats["non_canonical_seeds"], json!([42]));
        assert_eq!(
            caveats["non_canonical_reasons"],
            json!(["Berendsen thermostat"])
        );
        assert_eq!(caveats["any_drift_significant"], json!(true));
        assert_eq!(caveats["runs_with_drift"], json!(1));
        assert_eq!(caveats["drift_significant_series_count"], json!(2));
        assert_eq!(caveats["drift_significant_counts"]["temperature"], json!(1));
        assert_eq!(caveats["drift_significant_counts"]["potential"], json!(1));
        assert_eq!(caveats["drift_significant_seeds"], json!([42]));
        assert_eq!(
            caveats["drift_significant_by_observable"]["temperature"],
            json!([42])
        );
        assert_eq!(
            caveats["drift_significant_by_observable"]["potential"],
            json!([42])
        );
        assert_eq!(caveats["omitted_observables_count"], json!(1));
        assert_eq!(caveats["omitted_observables_seeds"], json!([42]));
        assert_eq!(caveats["omitted_observables"], json!(["heat_capacity"]));
        assert_eq!(caveats["missing_caveats_runs"], json!(0));
        assert_eq!(caveats["missing_caveats_seeds"], json!([]));
        assert_eq!(caveats["analytics_params_mismatch"], json!(true));
        assert_eq!(caveats["analytics_params_mismatch_seeds"], json!([73]));
        assert_eq!(caveats["flagged_runs"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn missing_caveats_flagged_and_caught_by_fail_on_caveats() {
        let dir = TempDir::new().unwrap();
        let mut caveat_overrides = BTreeMap::new();
        caveat_overrides.insert((1, 42), Value::Null);
        write_fixture_sweep(dir.path(), &caveat_overrides, &BTreeMap::new());

        let out_file = dir.path().join("missing_caveats_report.json");
        let args = Args {
            folder: dir.path().to_path_buf(),
            baseline: 0,
            candidate: vec![1],
            all_conditions: false,
            metric: vec!["metrics.m1".into()],
            out: Some(out_file.clone()),
            fail_on_caveats: true,
            p_adjust: PAdjustMethod::Holm,
        };
        let err = run(args).unwrap_err();
        assert!(err.to_string().contains("caveats detected"));

        let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
        let caveats = &report["caveats"];
        assert_eq!(caveats["has_caveats"], json!(true));
        assert_eq!(caveats["canonical_fluctuations"], json!(false));
        assert_eq!(caveats["missing_caveats_runs"], json!(1));
        assert_eq!(caveats["missing_caveats_seeds"], json!([42]));
        let flagged = caveats["flagged_runs"].as_array().unwrap();
        assert_eq!(flagged.len(), 1);
        assert_eq!(flagged[0]["condition_index"], json!(1));
        assert_eq!(flagged[0]["seed"], json!(42));
        assert_eq!(flagged[0]["reasons"], json!(["missing_caveats"]));
    }

    #[test]
    fn clean_sweep_passes_fail_on_caveats_and_supports_batch_all_conditions() {
        let dir = TempDir::new().unwrap();
        write_fixture_sweep(dir.path(), &BTreeMap::new(), &BTreeMap::new());
        let out_file = dir.path().join("batch.json");
        let args = Args {
            folder: dir.path().to_path_buf(),
            baseline: 0,
            candidate: vec![],
            all_conditions: true,
            metric: vec!["metrics.m1".into(), "metrics.m2".into()],
            out: Some(out_file.clone()),
            fail_on_caveats: true,
            p_adjust: PAdjustMethod::Bh,
        };
        run(args).unwrap();

        let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
        assert_eq!(report["comparison_count"], json!(4));
        assert_eq!(report["p_adjust_method"], json!("bh"));
        assert_eq!(report["caveats"]["has_caveats"], json!(false));
        let comps = report["comparisons"].as_array().unwrap();
        assert_eq!(comps.len(), 4);
        // Condition 2 metric m2 has all ties (0 deltas), so sign_test_p and adjusted are null.
        let tie_comp = comps
            .iter()
            .find(|c| c["candidate_condition"] == 2 && c["metric"] == "metrics.m2")
            .unwrap();
        assert!(tie_comp["summary"]["sign_test_p"].is_null());
        assert!(tie_comp["summary"]["sign_test_p_adjusted"].is_null());
        // The other 3 comparisons each have 3 positive deltas (raw p = 0.25), BH adjusted = 0.25.
        let non_tie = comps
            .iter()
            .find(|c| c["candidate_condition"] == 1 && c["metric"] == "metrics.m1")
            .unwrap();
        assert!((non_tie["summary"]["sign_test_p"].as_f64().unwrap() - 0.25).abs() < 1e-12);
        assert!(
            (non_tie["summary"]["sign_test_p_adjusted"].as_f64().unwrap() - 0.25).abs() < 1e-12
        );
        assert!((non_tie["summary"]["sign_test_p_holm"].as_f64().unwrap() - 0.75).abs() < 1e-12);
    }
}
