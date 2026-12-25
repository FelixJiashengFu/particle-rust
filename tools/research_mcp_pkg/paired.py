"""Paired-seed comparison loaders and query handler for native sweep and lab bundles."""

from __future__ import annotations

import csv
from collections import defaultdict
from typing import Any

from research_mcp_lab import (
    aggregate_lab_caveats,
    collapse_seed_means,
    extract_lab_collapse_reasons,
    lab_pair_caveats,
    merge_lab_batch_caveats,
)
from research_mcp_pkg.curves import _parse_optional_float, _parse_optional_int
from research_mcp_pkg.io import (
    LAB_META_COLS,
    MAX_CSV,
    MAX_LISTED,
    MAX_RUN_JSON,
    MAX_STUDY_JSON,
    QueryValidationError,
    _bundle_context,
    _cut_list,
    _json,
    _numeric,
    _read,
    _reject_failed_condition,
    _require,
    _unavailable,
    _validate_params,
    _validate_seeds,
)
from research_mcp_pkg.projections import (
    _project_analytics_params,
    _project_run_caveats,
    project_unconverged,
)
from research_mcp_pkg.stats import (
    _aggregate_sweep_caveats,
    _build_batch_report,
    _build_pairs,
    _paired_summary,
    _resolve_all_candidates,
    _single_comparison_power,
    _validate_paired_inputs,
)
from research_mcp_pkg.studies import _parse_lab_summary_csv
from research_mcp_sweep import combined_analysis_params, project_trajectory_analyses

# Most candidate conditions in one reply.
MAX_CANDIDATES = 256


def _candidates(indices: list[int], baseline: int, chosen: list[int] | None) -> list[int]:
    resolved = _resolve_all_candidates(indices, baseline) if chosen is None else chosen
    if len(resolved) > MAX_CANDIDATES:
        raise QueryValidationError(
            f"{len(resolved)} candidate conditions, pass at most {MAX_CANDIDATES} per call in candidates. "
            "Adjusted p-values cover only the comparisons of one call"
        )
    return resolved


def _shorten_report(report: dict[str, Any]) -> dict[str, Any]:
    """Cut the lists that grow with the number of seeds. The statistics still cover every seed."""
    for record in (report, *report.get("comparisons", ())):
        for key in ("pairs", "failed_runs"):
            if key in record:
                _cut_list(record, key)
        if record.get("caveats"):
            record["caveats"] = caveats = dict(record["caveats"])
            for key in [key for key, value in caveats.items() if isinstance(value, list)]:
                # A comparison has two runs per seed.
                _cut_list(caveats, key, 2 * MAX_LISTED)
    return report


def _extract_metric(result: dict[str, Any], metric: str) -> float:
    value: Any = result
    for key in metric.split("."):
        _require(isinstance(value, dict) and key in value)
        value = value[key]
    _require(_numeric(value))
    return float(value)


def _sweep_condition_data(
    directory: int,
    summary: dict[str, Any],
    runs_by_condition: dict[int, list[dict[str, Any]]],
    index: int,
    metrics: list[str],
) -> dict[str, Any]:
    matches = [c for c in summary["conditions"] if c["condition_index"] == index]
    _require(len(matches) == 1)
    params = _validate_params(matches[0].get("params", {}))
    fixed = _validate_params(summary.get("fixed_overrides", {}))
    expected = {**fixed, **params}
    steps = matches[0].get("steps", summary["steps"])
    values: dict[str, dict[int, float]] = {m: {} for m in metrics}
    seen_seeds: set[int] = set()
    runs: list[dict[str, Any]] = []
    for run in runs_by_condition[index]:
        seed = run["seed"]
        filename = f"run_c{index:03}_s{seed}.json"
        _require(type(seed) is int and seed >= 0 and seed not in seen_seeds)
        _require(run.get("file") == filename)
        result = _json(directory, filename, MAX_RUN_JSON)
        source = result["provenance"]
        _require(
            source["seed"] == seed and result["step"] == steps and source["overrides"]["params"] == expected
        )
        seen_seeds.add(seed)
        for metric in metrics:
            values[metric][seed] = _extract_metric(result, metric)
        raw_cav = result.get("caveats")
        cav = _project_run_caveats(raw_cav) if raw_cav is not None else None
        raw_ap = source.get("analytics_params")
        ap = _project_analytics_params(raw_ap) if raw_ap is not None else None
        raw_ta = source.get("trajectory_analyses")
        ta = project_trajectory_analyses(raw_ta) if raw_ta is not None else None
        combined = combined_analysis_params(ap, ta)
        runs.append(
            dict(condition_index=index, seed=seed, file=filename, caveats=cav, analytics_params=combined)
        )
    _require(seen_seeds == set(summary["seeds"]))
    runs.sort(key=lambda r: r["seed"])
    unconverged = project_unconverged(matches[0].get("caveats"))
    return dict(params=params, steps=steps, values=values, runs=runs, unconverged=unconverged)


def _lab_conditions_data(
    directory: int,
    manifest_conds: list[dict[str, Any]],
    seeds: list[int],
    indices: list[int],
    metrics: list[str],
) -> tuple[
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[str, Any],
    dict[int, dict[str, str | None]],
]:
    by_idx = {c["condition_index"]: c for c in manifest_conds}
    for idx in indices:
        _require(idx in by_idx)
    needed = set(indices)
    per_cond: dict[int, dict[str, dict[int, list[float | None]]]] = {
        idx: {m: {s: [] for s in seeds} for m in metrics} for idx in needed
    }
    with _read(directory, "samples.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        _require(
            reader.fieldnames is not None
            and all(m in reader.fieldnames and m not in LAB_META_COLS for m in metrics)
        )
        for row in reader:
            cidx = _parse_optional_int(row["condition"])
            if cidx not in needed:
                continue
            seed = _parse_optional_int(row["seed"])
            _require(seed is not None and seed in seeds)
            assert cidx is not None and seed is not None
            for m in metrics:
                per_cond[cidx][m][seed].append(_parse_optional_float(row[m]))
    result: dict[int, dict[str, Any]] = {}
    for idx in needed:
        means = {m: collapse_seed_means(per_cond[idx][m]) for m in metrics}
        result[idx] = dict(params=by_idx[idx]["params"], values=means)
    study_json = _json(directory, "study.json", MAX_STUDY_JSON)
    collapse_reasons = extract_lab_collapse_reasons(study_json, sorted(needed))
    _, _, meta_by_cond = _parse_lab_summary_csv(directory, manifest_conds, len(seeds), collapse_reasons)
    return result, meta_by_cond, study_json, collapse_reasons


def _load_paired_bundle_data(
    directory: int,
    kind: str,
    seeds: list[int],
    manifest_conds: list[dict[str, Any]],
    baseline: int,
    cand_list: list[int] | None,
    metric_list: list[str],
) -> tuple[
    list[int],
    dict[str, Any],
    dict[int, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[str, Any],
    dict[int, dict[str, str | None]],
]:
    if kind == "sweep":
        summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
        _require(_validate_seeds(summary.get("seeds")) == seeds)
        resolved = _candidates([c["condition_index"] for c in summary["conditions"]], baseline, cand_list)
        runs_by_condition: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for run in summary["runs"]:
            runs_by_condition[run["condition_index"]].append(run)
        base_data, *others = (
            _sweep_condition_data(directory, summary, runs_by_condition, idx, metric_list)
            for idx in (baseline, *resolved)
        )
        cand_data = dict(zip(resolved, others, strict=True))

        def caveats_with(candidates: list[int]) -> dict[str, Any]:
            sides = [base_data, *(cand_data[idx] for idx in candidates)]
            runs = [run for side in sides for run in side["runs"]]
            return _aggregate_sweep_caveats(runs, [name for side in sides for name in side["unconverged"]])

        pair_cav = {idx: caveats_with([idx]) for idx in resolved}
        overall_cav = caveats_with(resolved)
        return resolved, base_data, cand_data, pair_cav, overall_cav, {}

    if kind == "lab":
        resolved = _candidates([c["condition_index"] for c in manifest_conds], baseline, cand_list)
        all_data, meta_by_cond, study_json, collapse_reasons = _lab_conditions_data(
            directory, manifest_conds, seeds, [baseline, *resolved], metric_list
        )
        base_data = all_data[baseline]
        cand_data = {idx: all_data[idx] for idx in resolved}
        pair_cav = {idx: aggregate_lab_caveats([baseline, idx], meta_by_cond, study_json) for idx in resolved}
        overall_cav = aggregate_lab_caveats([baseline, *resolved], meta_by_cond, study_json)
        return resolved, base_data, cand_data, pair_cav, overall_cav, collapse_reasons

    raise ValueError("paired_comparison requires a multi-condition sweep or lab study")


def run_lengths(baseline: dict[str, Any], candidate: dict[str, Any], study: int) -> dict[str, int]:
    """Steps of the candidate, and of the baseline if its runs have another length."""
    steps, base = candidate.get("steps", study), baseline.get("steps", study)
    return dict(steps=steps) if steps == base else dict(steps=steps, baseline_steps=base)


def paired_comparison_data(
    root: int,
    study: str,
    baseline: int,
    candidate: int | None = None,
    metric: str | None = None,
    *,
    candidates: list[int] | None = None,
    all_conditions: bool = False,
    metrics: list[str] | None = None,
    p_adjust: str = "holm",
) -> dict[str, Any]:
    cand_list, metric_list = _validate_paired_inputs(
        baseline, candidate, metric, candidates, all_conditions, metrics, p_adjust
    )
    with _bundle_context(root, study) as (directory, meta, manifest_conds):
        kind = meta["study_kind"]
        if kind not in ("sweep", "lab"):
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "paired_comparison requires a multi-condition sweep or lab study.",
                summary=None,
                pairs=[],
                comparisons=[],
            )
        for index in (baseline, *(cand_list or ())):
            _reject_failed_condition(meta, index)
        seeds = meta["seeds"]
        _require(len(seeds) >= 2)
        resolved, base_data, cand_data, pair_cav, overall_cav, collapse_reasons = _load_paired_bundle_data(
            directory, kind, seeds, manifest_conds, baseline, cand_list, metric_list
        )
        sorted_seeds = sorted(seeds)
        is_batch = all_conditions or len(resolved) > 1 or len(metric_list) > 1
        if not is_batch:
            cidx = resolved[0]
            m = metric_list[0]
            pairs = _build_pairs(sorted_seeds, base_data["values"][m], cand_data[cidx]["values"][m])
            cav = (
                lab_pair_caveats(pair_cav[cidx], pairs, baseline, cidx, m, collapse_reasons)
                if kind == "lab"
                else pair_cav[cidx]
            )
            summary = _paired_summary(pairs)
            report = dict(
                study=study,
                study_kind=kind,
                metric=m,
                **run_lengths(base_data, cand_data[cidx], meta["steps"]),
                baseline_condition=baseline,
                candidate_condition=cidx,
                baseline_params=base_data["params"],
                candidate_params=cand_data[cidx]["params"],
                summary=summary,
                power=_single_comparison_power(summary["n"], summary),
                pairs=pairs,
                caveats=cav,
            )
            return _shorten_report(report)
        pending = []
        for cidx in resolved:
            for m in metric_list:
                pairs = _build_pairs(sorted_seeds, base_data["values"][m], cand_data[cidx]["values"][m])
                cav = (
                    lab_pair_caveats(pair_cav[cidx], pairs, baseline, cidx, m, collapse_reasons)
                    if kind == "lab"
                    else pair_cav[cidx]
                )
                pending.append(
                    dict(
                        metric=m,
                        candidate_condition=cidx,
                        candidate_params=cand_data[cidx]["params"],
                        lengths=run_lengths(base_data, cand_data[cidx], meta["steps"]),
                        summary=_paired_summary(pairs),
                        pairs=pairs,
                        caveats=cav,
                    )
                )
        final_overall = merge_lab_batch_caveats(overall_cav, pending) if kind == "lab" else overall_cav
        report = _build_batch_report(
            study,
            kind,
            base_data.get("steps", meta["steps"]),
            baseline,
            base_data["params"],
            resolved,
            metric_list,
            pending,
            final_overall,
            p_adjust,
            len(sorted_seeds),
        )
        if all_conditions and "failed_runs" in meta:
            report["failed_runs"] = meta["failed_runs"]
        return _shorten_report(report)
