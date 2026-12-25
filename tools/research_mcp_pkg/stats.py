"""Paired statistics, multiple-testing adjustments, and caveat aggregation helpers."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

from research_mcp_pkg.io import DRIFT_FIELDS, DRIFT_FLAGS, MAX_CONDITIONS, METRIC_RE, _require

try:
    import research_stats as _stats
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import research_stats as _stats

_sign_test = _stats.sign_test
_holm_bonferroni = _stats.holm_bonferroni
_benjamini_hochberg_fdr = _stats.benjamini_hochberg_fdr
_paired_summary = _stats.paired_summary
_power_diagnostics = _stats.power_diagnostics
_project_power_diagnostics = _stats.project_power_diagnostics


def _reliability_summary(caveats: list[dict[str, Any] | None], unconverged: list[str]) -> dict[str, Any]:
    """Count unreliable runs. Like the native summary, leave out what did not occur."""
    known = [cav for cav in caveats if cav is not None]
    found = dict(
        unstable_runs=sum("instability" in cav for cav in known),
        temperature_off_target_runs=sum("temperature_off_target" in cav for cav in known),
        drift_untested_runs=sum(cav["drift_significant"] is None for cav in known),
        unconverged_observables=sorted(set(unconverged)),
    )
    return {name: value for name, value in found.items() if value}


def _summarize_caveats(
    caveats_list: list[dict[str, Any] | None], unconverged: list[str] | None = None
) -> dict[str, Any]:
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
            for k in DRIFT_FLAGS:
                if drift.get(k):
                    drift_counts[k] = drift_counts.get(k, 0) + 1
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
        **_reliability_summary(caveats_list, unconverged or []),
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
    if "instability" in cav:
        reasons.append("unstable")
    if "temperature_off_target" in cav:
        reasons.append("temperature_off_target")
    if not cav["canonical_fluctuations"]:
        sets["non_canonical"].add(seed)
        reason = cav["non_canonical_reason"]
        reasons.append(f"non_canonical_fluctuations: {reason}" if reason else "non_canonical_fluctuations")
    drift = cav["drift_significant"]
    if drift is not None:
        flagged = [k for k in DRIFT_FLAGS if drift.get(k)]
        for k in flagged:
            drift_by_obs.setdefault(k, set()).add(seed)
        if flagged:
            sets["drift"].add(seed)
            reasons.append(f"drift_significant: {', '.join(flagged)}")
    else:
        reasons.append("drift_not_tested")
    if cav["omitted_observables"]:
        counters["omitted"] += 1
        sets["omitted"].add(seed)
        reasons.append(f"omitted_observables: {', '.join(cav['omitted_observables'])}")
    return reasons


def _aggregate_sweep_caveats(
    runs: list[dict[str, Any]], unconverged: list[str] | None = None
) -> dict[str, Any]:
    """Mirror hive_analytics::aggregate_paired_caveats."""
    summary = _summarize_caveats([r["caveats"] for r in runs], unconverged)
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
        has_caveats=bool(flagged_runs or unconverged),
        non_canonical_seeds=sorted(sets["non_canonical"]),
        drift_significant_seeds=sorted(sets["drift"]),
        drift_significant_by_observable={k: sorted(v) for k, v in drift_by_obs.items()},
        omitted_observables_count=counters["omitted"],
        omitted_observables_seeds=sorted(sets["omitted"]),
        missing_caveats_count=summary["missing_caveats_runs"],
        missing_caveats_seeds=sorted(sets["missing"]),
        analytics_params_mismatch=counters["mismatch"] > 0,
        analytics_params_mismatch_count=counters["mismatch"],
        analytics_params_mismatch_seeds=sorted(sets["mismatch"]),
        flagged_runs=flagged_runs,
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


def _single_comparison_power(seed_count: int, summary: dict[str, Any]) -> dict[str, Any]:
    tested = int(
        summary["p_underflow"] or summary["sign_test_p"] is not None or summary["t_test_p"] is not None
    )
    return _power_diagnostics(seed_count, tested)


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
    seed_count: int,
) -> dict[str, Any]:
    raw_ps = [0.0 if item["summary"]["p_underflow"] else item["summary"]["sign_test_p"] for item in pending]
    holm_ps = _holm_bonferroni(raw_ps)
    bh_ps = _benjamini_hochberg_fdr(raw_ps)
    raw_t_ps = [item["summary"]["t_test_p"] for item in pending]
    t_holm_ps = _holm_bonferroni(raw_t_ps)
    t_bh_ps = _benjamini_hochberg_fdr(raw_t_ps)
    comparisons_tested = sum(1 for sp, tp in zip(raw_ps, raw_t_ps) if sp is not None or tp is not None)
    power = _power_diagnostics(seed_count, comparisons_tested)
    comparisons = []
    for i, item in enumerate(pending):
        selected = holm_ps[i] if p_adjust == "holm" else bh_ps[i]
        t_selected = t_holm_ps[i] if p_adjust == "holm" else t_bh_ps[i]
        summary = dict(
            item["summary"],
            sign_test_p_adjusted=selected,
            sign_test_p_holm=holm_ps[i],
            sign_test_p_bh=bh_ps[i],
            t_test_p_adjusted=t_selected,
            t_test_p_holm=t_holm_ps[i],
            t_test_p_bh=t_bh_ps[i],
        )
        comparisons.append(
            dict(
                metric=item["metric"],
                **item["lengths"],
                baseline_condition=baseline,
                candidate_condition=item["candidate_condition"],
                baseline_params=base_params,
                candidate_params=item["candidate_params"],
                summary=summary,
                power=_single_comparison_power(summary["n"], summary),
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
        power=power,
        caveats=overall_caveats,
        comparisons=comparisons,
    )
