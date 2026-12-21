"""Paired-seed comparison loaders and query handler for native sweep and lab bundles."""

from __future__ import annotations

import csv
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
    MAX_STUDY_JSON,
    _bundle_context,
    _json,
    _numeric,
    _read,
    _require,
    _unavailable,
    _validate_params,
    _validate_seeds,
)
from research_mcp_pkg.projections import _project_analytics_params, _project_run_caveats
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


def _extract_metric(result: dict[str, Any], metric: str) -> float:
    value: Any = result
    for key in metric.split("."):
        _require(isinstance(value, dict) and key in value)
        value = value[key]
    _require(_numeric(value))
    return float(value)


def _sweep_condition_data(
    directory: int, summary: dict[str, Any], index: int, metrics: list[str]
) -> dict[str, Any]:
    matches = [c for c in summary["conditions"] if c["condition_index"] == index]
    _require(len(matches) == 1)
    params = _validate_params(matches[0].get("params", {}))
    fixed = _validate_params(summary.get("fixed_overrides", {}))
    expected = {**fixed, **params}
    values: dict[str, dict[int, float]] = {m: {} for m in metrics}
    seen_seeds: set[int] = set()
    runs: list[dict[str, Any]] = []
    for run in summary["runs"]:
        if run["condition_index"] != index:
            continue
        seed = run["seed"]
        filename = f"run_c{index:03}_s{seed}.json"
        _require(type(seed) is int and seed >= 0 and seed not in seen_seeds)
        _require(run.get("file") == filename)
        result = _json(directory, filename, MAX_STUDY_JSON)
        source = result["provenance"]
        _require(
            source["seed"] == seed
            and result["step"] == summary["steps"]
            and source["overrides"]["params"] == expected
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
    return dict(params=params, values=values, runs=runs)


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
    all_conditions: bool,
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
        resolved = (
            _resolve_all_candidates([c["condition_index"] for c in summary["conditions"]], baseline)
            if all_conditions
            else cand_list
        )
        assert resolved is not None
        base_data = _sweep_condition_data(directory, summary, baseline, metric_list)
        cand_data = {idx: _sweep_condition_data(directory, summary, idx, metric_list) for idx in resolved}
        pair_cav = {
            idx: _aggregate_sweep_caveats([*base_data["runs"], *cand_data[idx]["runs"]]) for idx in resolved
        }
        all_runs = list(base_data["runs"])
        for idx in resolved:
            all_runs.extend(cand_data[idx]["runs"])
        overall_cav = _aggregate_sweep_caveats(all_runs)
        return resolved, base_data, cand_data, pair_cav, overall_cav, {}

    if kind == "lab":
        resolved = (
            _resolve_all_candidates([c["condition_index"] for c in manifest_conds], baseline)
            if all_conditions
            else cand_list
        )
        assert resolved is not None
        all_data, meta_by_cond, study_json, collapse_reasons = _lab_conditions_data(
            directory, manifest_conds, seeds, [baseline, *resolved], metric_list
        )
        base_data = all_data[baseline]
        cand_data = {idx: all_data[idx] for idx in resolved}
        pair_cav = {idx: aggregate_lab_caveats([baseline, idx], meta_by_cond, study_json) for idx in resolved}
        overall_cav = aggregate_lab_caveats([baseline, *resolved], meta_by_cond, study_json)
        return resolved, base_data, cand_data, pair_cav, overall_cav, collapse_reasons

    raise ValueError("paired_comparison requires a multi-condition sweep or lab study")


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
        seeds = meta["seeds"]
        _require(len(seeds) >= 2)
        resolved, base_data, cand_data, pair_cav, overall_cav, collapse_reasons = _load_paired_bundle_data(
            directory, kind, seeds, manifest_conds, baseline, cand_list, all_conditions, metric_list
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
            return dict(
                study=study,
                study_kind=kind,
                metric=m,
                steps=meta["steps"],
                baseline_condition=baseline,
                candidate_condition=cidx,
                baseline_params=base_data["params"],
                candidate_params=cand_data[cidx]["params"],
                summary=summary,
                power=_single_comparison_power(summary["n"], summary),
                pairs=pairs,
                caveats=cav,
            )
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
                        summary=_paired_summary(pairs),
                        pairs=pairs,
                        caveats=cav,
                    )
                )
        final_overall = merge_lab_batch_caveats(overall_cav, pending) if kind == "lab" else overall_cav
        return _build_batch_report(
            study,
            kind,
            meta["steps"],
            baseline,
            base_data["params"],
            resolved,
            metric_list,
            pending,
            final_overall,
            p_adjust,
            len(sorted_seeds),
        )
