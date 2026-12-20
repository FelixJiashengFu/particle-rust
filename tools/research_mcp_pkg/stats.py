"""Paired statistics, multiple-testing adjustments, and caveat aggregation helpers."""

from __future__ import annotations

import math
import statistics
from typing import Any

from research_mcp_pkg.io import DRIFT_FIELDS, MAX_CONDITIONS, METRIC_RE, _require


def _sign_test(positive: int, negative: int) -> float | None:
    """Two-sided binomial test of equal sign probabilities, excluding ties."""
    n = positive + negative
    if not n:
        return None
    term = tail = 1
    for i in range(1, min(positive, negative) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def _holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Step-down Holm-Bonferroni adjustment matching hive_analytics::holm_bonferroni."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p) and 0.0 <= p <= 1.0]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out


def _benjamini_hochberg_fdr(p_values: list[float | None]) -> list[float | None]:
    """Step-up Benjamini-Hochberg FDR adjustment matching hive_analytics::benjamini_hochberg_fdr."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p) and 0.0 <= p <= 1.0]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda item: (item[1], item[0]))
    running_min = 1.0
    for pos in range(m - 1, -1, -1):
        idx, p = valid[pos]
        rank = pos + 1
        q = min(1.0, p * m / rank)
        running_min = min(running_min, q)
        out[idx] = running_min
    return out


def _summarize_caveats(caveats_list: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Aggregate per-run ExportCaveats matching hive_analytics::summarize_caveats."""
    total_runs = len(caveats_list)
    non_canonical_runs = 0
    runs_with_drift = 0
    missing_caveats_runs = 0
    drift_counts = {k: 0 for k in DRIFT_FIELDS}
    nc_reasons: set[str] = set()
    omitted_obs: set[str] = set()
    omitted_reasons: set[str] = set()

    for cav in caveats_list:
        if cav is None:
            missing_caveats_runs += 1
            continue
        if not cav["canonical_fluctuations"]:
            non_canonical_runs += 1
            if cav["non_canonical_reason"] is not None:
                nc_reasons.add(cav["non_canonical_reason"])
        drift = cav["drift_significant"]
        if drift is not None:
            any_d = False
            for k in DRIFT_FIELDS:
                if drift[k]:
                    drift_counts[k] += 1
                    any_d = True
            if any_d:
                runs_with_drift += 1
        omitted_obs.update(cav["omitted_observables"])
        if cav["omitted_reason"] is not None:
            omitted_reasons.add(cav["omitted_reason"])

    sorted_nc = sorted(nc_reasons)
    return dict(
        total_runs=total_runs,
        canonical_fluctuations=total_runs > 0 and non_canonical_runs == 0 and missing_caveats_runs == 0,
        non_canonical_runs=non_canonical_runs,
        non_canonical_reason="; ".join(sorted_nc) if sorted_nc else None,
        non_canonical_reasons=sorted_nc,
        any_drift_significant=runs_with_drift > 0,
        runs_with_drift=runs_with_drift,
        drift_significant_counts=drift_counts,
        drift_significant_series_count=sum(1 for v in drift_counts.values() if v > 0),
        omitted_observables=sorted(omitted_obs),
        omitted_reasons=sorted(omitted_reasons),
        missing_caveats_runs=missing_caveats_runs,
    )


def _run_caveat_reasons(
    run: dict[str, Any],
    drift_by_obs: dict[str, set[int]],
    sets: dict[str, set[int]],
    counters: dict[str, int],
) -> list[str]:
    reasons: list[str] = []
    cav = run["caveats"]
    seed = run["seed"]
    if cav is None:
        sets["missing"].add(seed)
        reasons.append("missing_caveats")
        return reasons
    if not cav["canonical_fluctuations"]:
        sets["non_canonical"].add(seed)
        reason = cav["non_canonical_reason"]
        reasons.append(f"non_canonical_fluctuations: {reason}" if reason else "non_canonical_fluctuations")
    drift = cav["drift_significant"]
    if drift is not None:
        flagged = [k for k in DRIFT_FIELDS if drift[k]]
        for k in flagged:
            drift_by_obs[k].add(seed)
        if flagged:
            sets["drift"].add(seed)
            reasons.append(f"drift_significant: {', '.join(flagged)}")
    if cav["omitted_observables"]:
        counters["omitted"] += 1
        sets["omitted"].add(seed)
        reasons.append(f"omitted_observables: {', '.join(cav['omitted_observables'])}")
    return reasons


def _aggregate_sweep_caveats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mirror crates/hive-app/src/paired_sweep.rs::aggregate_caveats."""
    summary = _summarize_caveats([r["caveats"] for r in runs])
    sets: dict[str, set[int]] = {
        "non_canonical": set(),
        "drift": set(),
        "omitted": set(),
        "missing": set(),
        "mismatch": set(),
    }
    drift_by_obs: dict[str, set[int]] = {k: set() for k in DRIFT_FIELDS}
    counters = {"omitted": 0, "mismatch": 0}
    has_ref = bool(runs)
    ref_ap = runs[0]["analytics_params"] if has_ref else None
    flagged_runs = []

    for run in runs:
        reasons = _run_caveat_reasons(run, drift_by_obs, sets, counters)
        if has_ref and run["analytics_params"] != ref_ap:
            counters["mismatch"] += 1
            sets["mismatch"].add(run["seed"])
            reasons.append("analytics_params_mismatch")
        if reasons:
            flagged_runs.append(
                dict(
                    condition_index=run["condition_index"],
                    seed=run["seed"],
                    file=run["file"],
                    reasons=reasons,
                )
            )

    return dict(
        **summary,
        has_caveats=bool(flagged_runs),
        non_canonical_seeds=sorted(sets["non_canonical"]),
        drift_significant_seeds=sorted(sets["drift"]),
        drift_significant_by_observable={k: sorted(v) for k, v in drift_by_obs.items()},
        omitted_observables_count=counters["omitted"],
        omitted_observables_seeds=sorted(sets["omitted"]),
        missing_caveats_seeds=sorted(sets["missing"]),
        analytics_params_mismatch=counters["mismatch"] > 0,
        analytics_params_mismatch_count=counters["mismatch"],
        analytics_params_mismatch_seeds=sorted(sets["mismatch"]),
        flagged_runs=flagged_runs,
    )


def _paired_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [row["delta"] for row in pairs if row["delta"] is not None]
    if len(deltas) < 2:
        return dict(
            n=len(deltas),
            mean_delta=None,
            median_delta=None,
            sd_delta=None,
            sem_delta=None,
            positive=0,
            negative=0,
            ties=0,
            sign_test_p=None,
            p_underflow=False,
        )
    positive = sum(d > 0 for d in deltas)
    negative = sum(d < 0 for d in deltas)
    deviation = statistics.stdev(deltas)
    _require(math.isfinite(deviation))
    p = _sign_test(positive, negative)
    return dict(
        n=len(deltas),
        mean_delta=statistics.mean(deltas),
        median_delta=statistics.median(deltas),
        sd_delta=deviation,
        sem_delta=deviation / math.sqrt(len(deltas)),
        positive=positive,
        negative=negative,
        ties=len(deltas) - positive - negative,
        sign_test_p=None if p == 0 else p,
        p_underflow=p == 0,
    )


def _validate_paired_candidates(
    baseline: int,
    candidate: int | None,
    candidates: list[int] | None,
    all_conditions: bool,
) -> list[int] | None:
    if all_conditions:
        if candidate is not None or candidates is not None:
            raise ValueError("specify candidate/candidates or all_conditions, not both")
        return None
    if candidate is not None and candidates is not None:
        raise ValueError("specify candidate or candidates, not both")
    raw_cands = candidates if candidates is not None else ([candidate] if candidate is not None else None)
    if not isinstance(raw_cands, list) or not 1 <= len(raw_cands) <= MAX_CONDITIONS:
        raise ValueError("select two different nonnegative condition indices")
    if any(type(c) is not int or c < 0 or c == baseline for c in raw_cands) or len(set(raw_cands)) != len(
        raw_cands
    ):
        raise ValueError("select two different nonnegative condition indices")
    return list(raw_cands)


def _validate_paired_metrics(metric: str | None, metrics: list[str] | None) -> list[str]:
    if metric is not None and metrics is not None:
        raise ValueError("specify metric or metrics, not both")
    raw_metrics = metrics if metrics is not None else ([metric] if metric is not None else None)
    if not isinstance(raw_metrics, list) or not 1 <= len(raw_metrics) <= 64:
        raise ValueError("invalid metric name")
    if any(not isinstance(m, str) or not METRIC_RE.fullmatch(m) for m in raw_metrics) or len(
        set(raw_metrics)
    ) != len(raw_metrics):
        raise ValueError("invalid metric name")
    return list(raw_metrics)


def _validate_paired_inputs(
    baseline: int,
    candidate: int | None,
    metric: str | None,
    candidates: list[int] | None,
    all_conditions: bool,
    metrics: list[str] | None,
    p_adjust: str,
) -> tuple[list[int] | None, list[str]]:
    if type(baseline) is not int or baseline < 0:
        raise ValueError("baseline must be a nonnegative integer")
    if type(all_conditions) is not bool:
        raise ValueError("all_conditions must be a boolean")
    if p_adjust not in ("holm", "bh"):
        raise ValueError("p_adjust must be 'holm' or 'bh'")
    cand_list = _validate_paired_candidates(baseline, candidate, candidates, all_conditions)
    metric_list = _validate_paired_metrics(metric, metrics)
    return cand_list, metric_list


def _resolve_all_candidates(all_indices: list[int], baseline: int) -> list[int]:
    cands = sorted({idx for idx in all_indices if idx != baseline})
    _require(len(cands) >= 1)
    return cands


def _build_pairs(
    seeds: list[int], a_vals: dict[int, float | None], b_vals: dict[int, float | None]
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for s in seeds:
        a, b = a_vals[s], b_vals[s]
        if a is None or b is None:
            pairs.append(dict(seed=s, baseline=a, candidate=b, delta=None, collapsed=True))
        else:
            delta = b - a
            _require(math.isfinite(delta))
            pairs.append(dict(seed=s, baseline=a, candidate=b, delta=delta))
    return pairs


def _build_batch_report(
    study: str,
    kind: str,
    steps: int,
    baseline: int,
    base_params: dict[str, Any],
    cand_list: list[int],
    metric_list: list[str],
    pending: list[dict[str, Any]],
    overall_caveats: dict[str, Any],
    p_adjust: str,
) -> dict[str, Any]:
    raw_ps = [0.0 if item["summary"]["p_underflow"] else item["summary"]["sign_test_p"] for item in pending]
    holm_ps = _holm_bonferroni(raw_ps)
    bh_ps = _benjamini_hochberg_fdr(raw_ps)
    comparisons = []
    for i, item in enumerate(pending):
        selected = holm_ps[i] if p_adjust == "holm" else bh_ps[i]
        summary = dict(
            item["summary"],
            sign_test_p_adjusted=selected,
            sign_test_p_holm=holm_ps[i],
            sign_test_p_bh=bh_ps[i],
        )
        comparisons.append(
            dict(
                metric=item["metric"],
                steps=steps,
                baseline_condition=baseline,
                candidate_condition=item["candidate_condition"],
                baseline_params=base_params,
                candidate_params=item["candidate_params"],
                summary=summary,
                pairs=item["pairs"],
                caveats=item["caveats"],
            )
        )
    return dict(
        study=study,
        study_kind=kind,
        steps=steps,
        baseline_condition=baseline,
        baseline_params=base_params,
        metrics=metric_list,
        candidate_conditions=cand_list,
        comparison_count=len(comparisons),
        p_adjust_method=p_adjust,
        caveats=overall_caveats,
        comparisons=comparisons,
    )
