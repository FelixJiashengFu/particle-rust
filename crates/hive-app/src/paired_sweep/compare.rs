use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Context, Result};
use hive_analytics::pipeline::ExportCaveats;
use hive_analytics::sweep::{
    paired_summary as compute_summary, read_json_file, sweep_run_filename,
    PairedObservation as Pair, PairedSummary as PairSummaryStats, SweepManifest as Manifest,
    SweepParams as Params,
};
use hive_analytics::{benjamini_hochberg_fdr, holm_bonferroni, summarize_caveats, CaveatsSummary};
use serde::Serialize;
use serde_json::{json, Value};

use crate::experiment::caveats::{inspect_run_caveats, DRIFT_OBSERVABLE_NAMES};
use crate::experiment::manifest::{find_manifest_condition, load_sweep_manifest_strict};

use super::{Args, PAdjustMethod};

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
pub(super) struct FlaggedRun {
    condition_index: usize,
    seed: u64,
    file: String,
    reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct PairedCaveatsReport {
    #[serde(flatten)]
    summary: CaveatsSummary,
    pub(super) has_caveats: bool,
    non_canonical_seeds: Vec<u64>,
    drift_significant_seeds: Vec<u64>,
    drift_significant_by_observable: BTreeMap<String, Vec<u64>>,
    omitted_observables_count: usize,
    omitted_observables_seeds: Vec<u64>,
    missing_caveats_seeds: Vec<u64>,
    analytics_params_mismatch: bool,
    analytics_params_mismatch_count: usize,
    analytics_params_mismatch_seeds: Vec<u64>,
    pub(super) flagged_runs: Vec<FlaggedRun>,
}

struct PendingComparison<'a> {
    metric: &'a str,
    candidate_condition: usize,
    candidate_params: &'a Params,
    stats: PairSummaryStats,
    pairs: Vec<Pair>,
    caveats: PairedCaveatsReport,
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
    let condition = find_manifest_condition(manifest, index)?;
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
    let mut drift_by_obs: BTreeMap<String, BTreeSet<u64>> = DRIFT_OBSERVABLE_NAMES
        .into_iter()
        .map(|k| (k.to_string(), BTreeSet::new()))
        .collect();

    let mut omitted_observables_count = 0usize;
    let mut omitted_observables_seeds = BTreeSet::new();
    let mut missing_caveats_seeds = BTreeSet::new();

    let reference_analytics_params = runs.first().map(|r| r.analytics_params.as_ref());
    let mut analytics_params_mismatch_count = 0usize;
    let mut analytics_params_mismatch_seeds = BTreeSet::new();
    let mut flagged_runs = Vec::new();

    for run in runs {
        let inspected = inspect_run_caveats(
            run.caveats.as_ref(),
            run.analytics_params.as_ref(),
            reference_analytics_params,
        );
        if inspected.non_canonical {
            non_canonical_seeds.insert(run.seed);
        }
        if !inspected.drift_observables.is_empty() {
            drift_significant_seeds.insert(run.seed);
            for obs in inspected.drift_observables {
                drift_by_obs
                    .get_mut(obs)
                    .expect("observable key exists")
                    .insert(run.seed);
            }
        }
        if inspected.has_omitted_observables {
            omitted_observables_count += 1;
            omitted_observables_seeds.insert(run.seed);
        }
        if inspected.missing_caveats {
            missing_caveats_seeds.insert(run.seed);
        }
        if inspected.analytics_params_mismatch {
            analytics_params_mismatch_count += 1;
            analytics_params_mismatch_seeds.insert(run.seed);
        }
        if !inspected.reasons.is_empty() {
            flagged_runs.push(FlaggedRun {
                condition_index: run.condition_index,
                seed: run.seed,
                file: run.file.clone(),
                reasons: inspected.reasons,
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

fn build_pairs(
    seeds: &BTreeSet<u64>,
    baseline_vals: &BTreeMap<u64, f64>,
    candidate_vals: &BTreeMap<u64, f64>,
) -> Vec<Pair> {
    seeds
        .iter()
        .copied()
        .map(|seed| Pair {
            seed,
            baseline: baseline_vals[&seed],
            candidate: candidate_vals[&seed],
            delta: candidate_vals[&seed] - baseline_vals[&seed],
        })
        .collect()
}

fn compare_single(
    args: &Args,
    steps: u64,
    seeds: &BTreeSet<u64>,
    baseline: &ConditionData<'_>,
    cand_idx: usize,
    cand: &ConditionData<'_>,
) -> Result<(Value, PairedCaveatsReport)> {
    let metric = &args.metric[0];
    let pairs = build_pairs(seeds, &baseline.values[metric], &cand.values[metric]);
    let stats = compute_summary(&pairs)?;
    let mut combined_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
    combined_runs.extend(cand.runs.iter());
    let caveats = aggregate_caveats(&combined_runs);
    let report = json!({
        "metric": metric,
        "steps": steps,
        "baseline_condition": args.baseline,
        "candidate_condition": cand_idx,
        "baseline_params": baseline.params,
        "candidate_params": cand.params,
        "summary": summary_json(&stats, None),
        "pairs": pairs,
        "caveats": caveats,
    });
    Ok((report, caveats))
}

fn compare_batch(
    args: &Args,
    steps: u64,
    seeds: &BTreeSet<u64>,
    candidates: &[usize],
    baseline: &ConditionData<'_>,
    candidate_data: &[(usize, ConditionData<'_>)],
) -> Result<(Value, PairedCaveatsReport)> {
    let mut pending = Vec::with_capacity(candidates.len() * args.metric.len());
    for (cand_idx, cand) in candidate_data {
        let mut pair_runs: Vec<&RunCaveatRecord> = baseline.runs.iter().collect();
        pair_runs.extend(cand.runs.iter());
        let pair_caveats = aggregate_caveats(&pair_runs);
        for metric in &args.metric {
            let pairs = build_pairs(seeds, &baseline.values[metric], &cand.values[metric]);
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
                "steps": steps,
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
    for (_, cand) in candidate_data {
        all_runs.extend(cand.runs.iter());
    }
    let overall_caveats = aggregate_caveats(&all_runs);

    let report = json!({
        "steps": steps,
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

pub(super) fn compare(args: &Args) -> Result<(Value, PairedCaveatsReport)> {
    let mut seen_metrics = BTreeSet::new();
    for m in &args.metric {
        ensure!(seen_metrics.insert(m.as_str()), "duplicate metric {m}");
    }

    let manifest = load_sweep_manifest_strict(&args.folder)?;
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
        return compare_single(args, manifest.steps, &seeds, &baseline, *cand_idx, cand);
    }

    compare_batch(
        args,
        manifest.steps,
        &seeds,
        &candidates,
        &baseline,
        &candidate_data,
    )
}
