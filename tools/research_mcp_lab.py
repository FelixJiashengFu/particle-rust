"""Lab-specific readers and strict no-imputation helpers for research_mcp."""

from __future__ import annotations

import csv
import math
import re
import statistics
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, TextIO

import bundle_contract as _contract

MAX_CSV = _contract.MAX_CSV
MAX_STUDY_JSON = _contract.MAX_STUDY_JSON
LAB_META_COLS = frozenset({"condition", "value", "seed", "step", "time", "centers", "fitted"})
LAB_SUMMARY_REQUIRED = frozenset(
    {"condition", "value", "metric", "seeds", "mean", "sem", "paired_delta_vs_0", "paired_sem"}
)
METRIC_RE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
COLUMN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
LAB_WARNING_RE = re.compile(r"[a-z0-9_:-]{1,64}")

OpenFileFn = Callable[[int, str, int], AbstractContextManager[TextIO]]
LoadJsonFn = Callable[[int, str, int], dict[str, Any]]


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


def parse_optional_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 64)
    val = float(raw)
    _require(math.isfinite(val))
    return val


def parse_optional_prob(raw: Any) -> float | None:
    val = parse_optional_float(raw)
    if val is not None:
        _require(0.0 <= val <= 1.0)
    return val


def parse_optional_int(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 32 and raw.isascii() and raw.isdigit())
    return int(raw)


def parse_optional_bool(raw: Any) -> bool | None:
    if raw is None or raw == "":
        return None
    _require(raw in ("true", "false"))
    return bool(raw == "true")


def parse_optional_lab_warnings(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    _require(isinstance(raw, str) and len(raw) <= 1024)
    if raw == "":
        return []
    parts = raw.split(";")
    _require(len(parts) <= 32 and all(LAB_WARNING_RE.fullmatch(p) for p in parts))
    return parts


def validate_collapse_reason(raw: Any) -> str | None:
    if raw is None:
        return None
    _require(isinstance(raw, str) and 1 <= len(raw) <= 256 and raw.isprintable())
    return str(raw)


def extract_lab_collapse_reasons(
    study_json: dict[str, Any], cond_indices: list[int]
) -> dict[int, dict[str, str | None]]:
    out: dict[int, dict[str, str | None]] = {idx: {} for idx in cond_indices}
    raw_conds = study_json.get("conditions")
    if raw_conds is None:
        return out
    _require(isinstance(raw_conds, list))
    for idx in cond_indices:
        if idx >= len(raw_conds):
            continue
        cond = raw_conds[idx]
        _require(isinstance(cond, dict))
        metrics_raw = cond.get("metrics")
        if metrics_raw is None:
            continue
        _require(isinstance(metrics_raw, dict))
        for metric_name, entry in metrics_raw.items():
            _require(isinstance(metric_name, str) and bool(METRIC_RE.fullmatch(metric_name)))
            _require(isinstance(entry, dict))
            out[idx][metric_name] = validate_collapse_reason(entry.get("collapse_reason"))
    return out


def parse_lab_summary_row(row: dict[str, Any], collapse_reason: str | None = None) -> dict[str, Any]:
    return dict(
        mean=parse_optional_float(row["mean"]),
        sem=parse_optional_float(row["sem"]),
        paired_delta_vs_0=parse_optional_float(row["paired_delta_vs_0"]),
        paired_sem=parse_optional_float(row["paired_sem"]),
        baseline_condition=parse_optional_int(row.get("baseline_condition")),
        valid_seeds=parse_optional_int(row.get("valid_seeds")),
        total_seeds=parse_optional_int(row.get("total_seeds")),
        valid_frames=parse_optional_int(row.get("valid_frames")),
        total_frames=parse_optional_int(row.get("total_frames")),
        paired_ci95_low=parse_optional_float(row.get("paired_ci95_low")),
        paired_ci95_high=parse_optional_float(row.get("paired_ci95_high")),
        sign_test_p=parse_optional_prob(row.get("sign_test_p")),
        holm_p=parse_optional_prob(row.get("holm_p")),
        equilibrated=parse_optional_bool(row.get("equilibrated")),
        equilibration_warnings=parse_optional_lab_warnings(row.get("equilibration_warnings")),
        collapse_reason=collapse_reason,
    )


def parse_lab_summary_csv(
    directory: int,
    manifest_conds: list[dict[str, Any]],
    default_seeds: int,
    open_file: OpenFileFn,
    collapse_reasons: dict[int, dict[str, str | None]] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, int], dict[int, dict[str, Any]]]:
    obs_by_cond: dict[int, dict[str, Any]] = {c["condition_index"]: {} for c in manifest_conds}
    seeds_by_cond = {c["condition_index"]: default_seeds for c in manifest_conds}
    meta_by_cond: dict[int, dict[str, Any]] = {
        c["condition_index"]: dict(baseline_condition=None, equilibrated=None, equilibration_warnings=None)
        for c in manifest_conds
    }
    reasons_map = collapse_reasons or {}
    with open_file(directory, "summary.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        _require(reader.fieldnames is not None and LAB_SUMMARY_REQUIRED.issubset(reader.fieldnames))
        for row in reader:
            idx = parse_optional_int(row["condition"])
            _require(idx is not None and idx in obs_by_cond)
            assert idx is not None
            metric_name = row["metric"]
            _require(isinstance(metric_name, str) and bool(METRIC_RE.fullmatch(metric_name)))
            n_seeds = parse_optional_int(row["seeds"])
            _require(n_seeds is not None)
            assert n_seeds is not None
            seeds_by_cond[idx] = n_seeds
            reason = reasons_map.get(idx, {}).get(metric_name)
            parsed = parse_lab_summary_row(row, collapse_reason=reason)
            obs_by_cond[idx][metric_name] = parsed
            meta_by_cond[idx] = dict(
                baseline_condition=parsed["baseline_condition"],
                equilibrated=parsed["equilibrated"],
                equilibration_warnings=parsed["equilibration_warnings"],
            )
    return obs_by_cond, seeds_by_cond, meta_by_cond


def lab_drift_seeds_from_study(study_json: dict[str, Any], cond_indices: list[int]) -> list[int]:
    raw_conds = study_json.get("conditions")
    if not isinstance(raw_conds, list):
        return []
    drift_seeds: set[int] = set()
    for idx in cond_indices:
        if idx >= len(raw_conds) or not isinstance(raw_conds[idx], dict):
            continue
        eq = raw_conds[idx].get("equilibration")
        if not isinstance(eq, dict):
            continue
        for obs_key in ("temperature", "potential_per_site"):
            obs = eq.get(obs_key)
            if not isinstance(obs, dict) or not isinstance(obs.get("seeds"), list):
                continue
            for entry in obs["seeds"]:
                if isinstance(entry, dict) and entry.get("drift_significant") is True:
                    seed = entry.get("seed")
                    if type(seed) is int and seed >= 0:
                        drift_seeds.add(seed)
    return sorted(drift_seeds)


def aggregate_lab_caveats(
    cond_indices: list[int],
    meta_by_cond: dict[int, dict[str, Any]],
    study_json: dict[str, Any],
) -> dict[str, Any]:
    unequilibrated: list[int] = []
    warnings_set: set[str] = set()
    flagged: list[dict[str, Any]] = []
    eq_flags: list[bool] = []
    for idx in sorted(set(cond_indices)):
        cmeta = meta_by_cond.get(idx, {})
        eq = cmeta.get("equilibrated")
        warns = cmeta.get("equilibration_warnings")
        if eq is not None:
            eq_flags.append(eq)
            if not eq:
                unequilibrated.append(idx)
        if warns:
            warnings_set.update(warns)
        if eq is False or warns:
            flagged.append(dict(condition_index=idx, equilibrated=eq, warnings=list(warns or [])))
    drift_seeds = lab_drift_seeds_from_study(study_json, cond_indices)
    all_eq = all(eq_flags) if eq_flags else None
    return dict(
        has_caveats=bool(flagged or drift_seeds),
        all_equilibrated=all_eq,
        unequilibrated_conditions=unequilibrated,
        equilibration_warnings=sorted(warnings_set),
        drift_significant_seeds=drift_seeds,
        flagged_conditions=flagged,
    )


def lab_pair_caveats(
    base_cav: dict[str, Any],
    pairs: list[dict[str, Any]],
    baseline: int,
    cidx: int,
    metric: str,
    collapse_reasons: dict[int, dict[str, str | None]],
) -> dict[str, Any]:
    excluded = [row["seed"] for row in pairs if row["delta"] is None]
    b_reason = collapse_reasons.get(baseline, {}).get(metric)
    c_reason = collapse_reasons.get(cidx, {}).get(metric)
    if b_reason and c_reason and b_reason != c_reason:
        reason: str | None = f"condition {baseline}: {b_reason}; condition {cidx}: {c_reason}"
    else:
        reason = c_reason or b_reason
    return dict(
        base_cav,
        has_caveats=bool(base_cav["has_caveats"] or excluded or reason),
        excluded_seeds=excluded,
        collapse_reason=reason,
    )


def merge_lab_batch_caveats(overall_caveats: dict[str, Any], pending: list[dict[str, Any]]) -> dict[str, Any]:
    excluded: set[int] = set()
    reasons: set[str] = set()
    for item in pending:
        cav = item["caveats"]
        excluded.update(cav.get("excluded_seeds", ()))
        reason = cav.get("collapse_reason")
        if reason is not None:
            reasons.add(reason)
    return dict(
        overall_caveats,
        has_caveats=bool(overall_caveats["has_caveats"] or excluded or reasons),
        excluded_seeds=sorted(excluded),
        collapse_reasons=sorted(reasons),
    )


def _collapse_seed_means(
    per_seed: dict[int, list[float | None]],
) -> dict[int, float | None]:
    lengths = {len(vals) for vals in per_seed.values()}
    _require(len(lengths) == 1 and next(iter(lengths)) > 0)
    means: dict[int, float | None] = {}
    for seed, vals in per_seed.items():
        valid = [v for v in vals if v is not None]
        means[seed] = statistics.mean(valid) if len(valid) == len(vals) else None
    return means


def lab_conditions_data(
    directory: int,
    manifest_conds: list[dict[str, Any]],
    seeds: list[int],
    indices: list[int],
    metrics: list[str],
    open_file: OpenFileFn,
    load_json: LoadJsonFn,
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
    with open_file(directory, "samples.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        _require(
            reader.fieldnames is not None
            and all(m in reader.fieldnames and m not in LAB_META_COLS for m in metrics)
        )
        for row in reader:
            cidx = parse_optional_int(row["condition"])
            if cidx not in needed:
                continue
            seed = parse_optional_int(row["seed"])
            _require(seed is not None and seed in seeds)
            assert seed is not None
            for m in metrics:
                per_cond[cidx][m][seed].append(parse_optional_float(row[m]))
    result: dict[int, dict[str, Any]] = {}
    for idx in needed:
        means = {m: _collapse_seed_means(per_cond[idx][m]) for m in metrics}
        result[idx] = dict(params=by_idx[idx]["params"], values=means)
    study_json = load_json(directory, "study.json", MAX_STUDY_JSON)
    collapse_reasons = extract_lab_collapse_reasons(study_json, sorted(needed))
    _, _, meta_by_cond = parse_lab_summary_csv(
        directory, manifest_conds, len(seeds), open_file, collapse_reasons
    )
    return result, meta_by_cond, study_json, collapse_reasons


def read_lab_seed_means(
    directory: int, cond_idx: int, seed: int, open_file: OpenFileFn
) -> tuple[int, dict[str, float | None]]:
    per_metric: dict[str, list[float]] = {}
    sample_count = 0
    with open_file(directory, "samples.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames
        _require(fieldnames is not None and {"condition", "seed"}.issubset(fieldnames))
        assert fieldnames is not None
        metric_cols = [c for c in fieldnames if c not in LAB_META_COLS and COLUMN_RE.fullmatch(c)]
        for m in metric_cols:
            per_metric[m] = []
        for row in reader:
            if parse_optional_int(row["condition"]) != cond_idx or parse_optional_int(row["seed"]) != seed:
                continue
            sample_count += 1
            for m in metric_cols:
                val = parse_optional_float(row[m])
                if val is not None:
                    per_metric[m].append(val)
    means = {
        m: (statistics.mean(vals) if sample_count > 0 and len(vals) == sample_count else None)
        for m, vals in per_metric.items()
    }
    return sample_count, means
