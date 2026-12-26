use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use crate::experiment::comparison_files::Reports;

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::pipeline::ExportCaveats;
use hive_analytics::sweep::{
    paired_summary as compute_summary, read_json_file, read_study_json_file, sweep_run_filename,
    PairedObservation as Pair, PairedSummary as PairSummaryStats, SweepManifest as Manifest,
    SweepParams as Params, SWEEP_SUMMARY_FILENAME,
};
use hive_analytics::{
    aggregate_paired_caveats, benjamini_hochberg_fdr, classify_observable_tier,
    extract_numeric_observables, format_paired_sweep_csv, format_paired_sweep_markdown,
    format_reliability_warnings, holm_bonferroni, PairedCaveatsReport, PairedComparisonEntry,
    PairedComparisonSummary, PairedSweepV2Report, PowerDiagnostics, RunCaveatRecord,
    PAIRED_SWEEP_SCHEMA_VERSION,
};
use serde::Serialize;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PAdjustMethod {
    /// Holm-Bonferroni step-down family-wise error rate adjustment
    Holm,
    /// Benjamini-Hochberg step-up false discovery rate adjustment
    Bh,
}

impl PAdjustMethod {
    fn as_str(self) -> &'static str {
        match self {
            Self::Holm => "holm",
            Self::Bh => "bh",
        }
    }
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
    #[arg(
        long = "metric",
        required_unless_present = "all_metrics",
        conflicts_with = "all_metrics"
    )]
    metric: Vec<String>,
    /// Automatically discover and compare all common finite numeric observables across compared runs
    #[arg(long, conflicts_with = "metric")]
    all_metrics: bool,
    /// Write JSON report to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// Write CSV comparison table to a file
    #[arg(long, value_name = "PATH")]
    out_csv: Option<PathBuf>,
    /// Write GitHub-flavored Markdown comparison table to a file
    #[arg(long, value_name = "PATH")]
    out_md: Option<PathBuf>,
    /// Exit non-zero after writing all requested reports if any compared run has caveats
    #[arg(long)]
    fail_on_caveats: bool,
    /// Multiple-testing adjustment method for comparisons
    #[arg(long, value_enum, default_value_t = PAdjustMethod::Holm)]
    p_adjust: PAdjustMethod,
}

struct ConditionData<'a> {
    params: &'a Params,
    steps: u64,
    unconverged: BTreeSet<String>,
    /// Per-seed extracted observable map (`seed -> (metric -> value)`).
    per_seed_values: BTreeMap<u64, BTreeMap<String, f64>>,
    runs: Vec<RunCaveatRecord>,
}

fn read_condition<'a>(
    args: &Args,
    manifest: &'a Manifest,
    index: usize,
    explicit_metrics: Option<&[String]>,
) -> Result<ConditionData<'a>> {
    let condition = manifest.condition(index)?;
    let mut expected = manifest.fixed_overrides.clone();
    expected.extend(condition.params.clone());
    let expected = serde_json::to_value(expected)?;

    let mut per_seed_values: BTreeMap<u64, BTreeMap<String, f64>> = BTreeMap::new();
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
                && data["step"].as_u64() == Some(manifest.run_steps(condition))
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
        let analytics_params =
            crate::experiment::trajectory_compat::combined_analysis_params(origin);

        let seed_metrics = if let Some(metrics) = explicit_metrics {
            let mut extracted = BTreeMap::new();
            for metric in metrics {
                let value = metric
                    .split('.')
                    .try_fold(&data, |v, key| v.get(key))
                    .and_then(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .with_context(|| format!("expected finite numeric {metric} in {name}"))?;
                extracted.insert(metric.clone(), value);
            }
            extracted
        } else {
            extract_numeric_observables(&data)
        };
        per_seed_values.insert(run.seed, seed_metrics);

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
        steps: manifest.run_steps(condition),
        unconverged: manifest.unconverged_observables(|id| id == index),
        per_seed_values,
        runs,
    })
}

fn resolve_candidates(args: &Args, manifest: &Manifest) -> Result<Vec<usize>> {
    if args.all_conditions {
        if let Some(note) = manifest.left_out_note() {
            eprintln!("Warning: {note}");
        }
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

fn discover_common_metrics(
    baseline: &ConditionData<'_>,
    candidates: &[(usize, ConditionData<'_>)],
) -> Result<(Vec<String>, Vec<String>)> {
    let mut union: BTreeSet<String> = BTreeSet::new();
    let mut common: Option<BTreeSet<String>> = None;

    let all_maps = baseline.per_seed_values.values().chain(
        candidates
            .iter()
            .flat_map(|(_, c)| c.per_seed_values.values()),
    );

    for obs_map in all_maps {
        let keys: BTreeSet<String> = obs_map.keys().cloned().collect();
        union.extend(keys.iter().cloned());
        common = Some(match common {
            None => keys,
            Some(prev) => prev.intersection(&keys).cloned().collect(),
        });
    }

    let common = common.unwrap_or_default();
    let skipped: Vec<String> = union.difference(&common).cloned().collect();
    let metrics: Vec<String> = common.into_iter().collect();
    ensure!(
        !metrics.is_empty(),
        "no common finite numeric observables found across compared runs"
    );
    Ok((metrics, skipped))
}

struct PendingComparison<'a> {
    metric: String,
    candidate_condition: usize,
    candidate_params: &'a Params,
    steps: u64,
    stats: PairSummaryStats,
    pairs: Vec<Pair>,
    caveats: PairedCaveatsReport,
}

fn build_comparisons(
    args: &Args,
    seeds: &BTreeSet<u64>,
    baseline: &ConditionData<'_>,
    candidate_data: &[(usize, ConditionData<'_>)],
    metrics: &[String],
) -> Result<(Vec<PairedComparisonEntry>, PowerDiagnostics)> {
    let mut pending = Vec::with_capacity(candidate_data.len() * metrics.len());
    for (cand_idx, cand) in candidate_data {
        let mut pair_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
        pair_runs.extend(cand.runs.iter());
        let unconverged = &baseline.unconverged | &cand.unconverged;
        let pair_caveats = aggregate_paired_caveats(&pair_runs, unconverged);
        for metric in metrics {
            let pairs: Vec<_> = seeds
                .iter()
                .copied()
                .map(|seed| {
                    let b_val = baseline.per_seed_values[&seed][metric];
                    let c_val = cand.per_seed_values[&seed][metric];
                    Pair {
                        seed,
                        baseline: b_val,
                        candidate: c_val,
                        delta: c_val - b_val,
                    }
                })
                .collect();
            let stats = compute_summary(&pairs)?;
            pending.push(PendingComparison {
                metric: metric.clone(),
                candidate_condition: *cand_idx,
                candidate_params: cand.params,
                steps: cand.steps,
                stats,
                pairs,
                caveats: pair_caveats.clone(),
            });
        }
    }

    let raw_sign_ps: Vec<Option<f64>> = pending
        .iter()
        .map(|c| {
            if c.stats.p_underflow {
                Some(0.0)
            } else {
                c.stats.sign_test_p
            }
        })
        .collect();
    let sign_holm = holm_bonferroni(&raw_sign_ps);
    let sign_bh = benjamini_hochberg_fdr(&raw_sign_ps);

    let raw_t_ps: Vec<Option<f64>> = pending.iter().map(|c| c.stats.t_test_p).collect();
    let t_holm = holm_bonferroni(&raw_t_ps);
    let t_bh = benjamini_hochberg_fdr(&raw_t_ps);

    let comparisons_tested = raw_sign_ps
        .iter()
        .zip(&raw_t_ps)
        .filter(|(sp, tp)| sp.is_some() || tp.is_some())
        .count();
    let power = PowerDiagnostics::from_counts(seeds.len(), comparisons_tested);

    let comparisons = pending
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let (sign_selected, t_selected) = match args.p_adjust {
                PAdjustMethod::Holm => (sign_holm[i], t_holm[i]),
                PAdjustMethod::Bh => (sign_bh[i], t_bh[i]),
            };
            let observable_tier = classify_observable_tier(&c.metric);
            PairedComparisonEntry {
                metric: c.metric,
                observable_tier,
                steps: c.steps,
                baseline_steps: Some(baseline.steps).filter(|&steps| steps != c.steps),
                baseline_condition: args.baseline,
                candidate_condition: c.candidate_condition,
                baseline_params: baseline.params.clone(),
                candidate_params: c.candidate_params.clone(),
                summary: PairedComparisonSummary {
                    stats: c.stats,
                    sign_test_p_adjusted: sign_selected,
                    sign_test_p_holm: sign_holm[i],
                    sign_test_p_bh: sign_bh[i],
                    t_test_p_adjusted: t_selected,
                    t_test_p_holm: t_holm[i],
                    t_test_p_bh: t_bh[i],
                },
                pairs: c.pairs,
                caveats: c.caveats,
            }
        })
        .collect();

    Ok((comparisons, power))
}

fn compare(args: &Args) -> Result<PairedSweepV2Report> {
    if !args.all_metrics {
        ensure!(
            !args.metric.is_empty(),
            "specify at least one --metric or pass --all-metrics"
        );
        let mut seen_metrics = BTreeSet::new();
        for m in &args.metric {
            ensure!(seen_metrics.insert(m.as_str()), "duplicate metric {m}");
        }
    }

    let manifest: Manifest = read_study_json_file(&args.folder.join(SWEEP_SUMMARY_FILENAME))?;
    let seeds: BTreeSet<_> = manifest.seeds.iter().copied().collect();
    ensure!(
        seeds.len() >= 2 && seeds.len() == manifest.seeds.len(),
        "need at least two distinct seeds and no duplicates"
    );

    let candidates = resolve_candidates(args, &manifest)?;
    let explicit_metrics = (!args.all_metrics).then_some(args.metric.as_slice());
    let baseline = read_condition(args, &manifest, args.baseline, explicit_metrics)?;
    let mut candidate_data = Vec::with_capacity(candidates.len());
    for &idx in &candidates {
        candidate_data.push((idx, read_condition(args, &manifest, idx, explicit_metrics)?));
    }

    let (metrics, skipped_metrics) = if args.all_metrics {
        discover_common_metrics(&baseline, &candidate_data)?
    } else {
        (args.metric.clone(), Vec::new())
    };

    let (comparisons, power) =
        build_comparisons(args, &seeds, &baseline, &candidate_data, &metrics)?;

    let mut all_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
    let mut unconverged = baseline.unconverged.clone();
    for (_, cand) in &candidate_data {
        all_runs.extend(cand.runs.iter());
        unconverged.extend(cand.unconverged.iter().cloned());
    }
    let overall_caveats = aggregate_paired_caveats(&all_runs, unconverged);

    Ok(PairedSweepV2Report {
        schema_version: PAIRED_SWEEP_SCHEMA_VERSION,
        steps: baseline.steps,
        baseline_condition: args.baseline,
        baseline_params: baseline.params.clone(),
        metrics,
        candidate_conditions: candidates,
        comparison_count: comparisons.len(),
        p_adjust_method: args.p_adjust.as_str().to_owned(),
        power,
        caveats: overall_caveats,
        skipped_metrics,
        failed_runs: if args.all_conditions {
            manifest.failed_runs
        } else {
            Vec::new()
        },
        comparisons,
    })
}

pub fn run(args: Args) -> Result<()> {
    let report = compare(&args)?;
    // Every metric and candidate has the same verified set of paired seeds.
    let conditions =
        std::iter::once(&report.baseline_condition).chain(&report.candidate_conditions);
    let folder = &args.folder;
    let first = report
        .comparisons
        .first()
        .context("no comparisons to export")?;
    let runs = conditions.flat_map(|&index| {
        first
            .pairs
            .iter()
            .map(move |pair| folder.join(sweep_run_filename(index, pair.seed)))
    });
    let targets = [&args.out, &args.out_csv, &args.out_md].map(Option::as_deref);
    let files = Reports::stage(targets, std::iter::once(folder), runs)?;
    let rendered = serde_json::to_string_pretty(&report)?;
    if let Some(path) = &files.json {
        fs::write(path, format!("{rendered}\n"))?;
    }
    if let Some(path) = &files.csv {
        fs::write(path, format_paired_sweep_csv(&report))?;
    }
    if let Some(path) = &files.md {
        fs::write(path, format_paired_sweep_markdown(&report))?;
    }
    files.publish(false)?;
    if args.out.is_none() {
        println!("{rendered}");
    }
    if args.fail_on_caveats && report.caveats.has_caveats {
        for warning in format_reliability_warnings("compared runs", &report.caveats.summary) {
            eprintln!("Warning: {warning}");
        }
        bail!(
            "caveats detected: {} flagged run(s), {} unconverged observable(s); inspect the caveats field in the report",
            report.caveats.flagged_runs.len(),
            report.caveats.summary.unconverged_observables.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
