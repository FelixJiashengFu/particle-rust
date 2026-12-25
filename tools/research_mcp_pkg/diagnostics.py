"""Sampling diagnostics and bond-order summary queries for v1 and v2 bundles."""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from typing import Any

from research_mcp_pkg.io import (
    COLUMN_RE,
    MAX_LISTED,
    MAX_STUDY_JSON,
    ORDER_OBSERVABLES,
    SCHEMA_V1,
    SCHEMA_V2,
    QueryValidationError,
    _bundle,
    _bundle_context,
    _cut_list,
    _diagnostic,
    _json,
    _numeric,
    _page,
    _require,
    _resolve_condition,
    _unavailable,
    _validate_params,
    _warnings_list,
)
from research_mcp_pkg.studies import _sanitize_observables
from research_mcp_sweep import sweep_order_summary

_RUN_DIAG_FIELDS = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
_REPLICA_DIAG_FIELDS = ("count", "common_start_step", "common_n", "rhat", "rhat_bulk", "rhat_folded")
_MAX_CONDITION_OBSERVABLES = 32


def _parse_observable_diag(obs: Any, seeds: list[int], expected_suffix: str) -> dict[str, Any]:
    _require(isinstance(obs, dict))
    _require(
        isinstance(obs.get("column"), str) and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", obs["column"])
    )
    _require(
        type(obs.get("detect")) is bool
        and isinstance(obs.get("runs"), list)
        and len(obs["runs"]) == len(seeds)
    )
    runs = []
    for seed, row in zip(seeds, obs["runs"], strict=True):
        _require(isinstance(row, dict) and row.get("file") == f"seed-{seed}{expected_suffix}")
        runs.append(dict(seed=seed, **_diagnostic(row, _RUN_DIAG_FIELDS)))
    checks = obs["replicas"]
    _require((checks is None) == (len(runs) == 1))
    if checks is not None:
        _require(isinstance(checks, dict))
        checks = _diagnostic(checks, _REPLICA_DIAG_FIELDS)
    ens_mean = obs.get("ensemble_mean")
    ens_sem = obs.get("ensemble_sem")
    within_sem = obs.get("within_chain_sem")
    _require(ens_mean is None or _numeric(ens_mean))
    _require(ens_sem is None or _numeric(ens_sem))
    _require(within_sem is None or _numeric(within_sem))
    return dict(
        column=obs["column"],
        detect=obs["detect"],
        runs=runs,
        replicas=checks,
        ensemble_mean=ens_mean,
        ensemble_sem=ens_sem,
        within_chain_sem=within_sem,
    )


def _parse_observable_entry(obs: Any, seeds: list[int]) -> tuple[str, dict[str, Any]]:
    _require(isinstance(obs, dict))
    source = obs.get("source", "thermo")
    _require(source in ("thermo", "order"))
    suffix = "-order.csv" if source == "order" else ".csv"
    return source, _parse_observable_diag(obs, seeds, suffix)


def _parse_observables_map(raw_obs: dict[str, Any], seeds: list[int]) -> dict[str, dict[str, Any]]:
    observables: dict[str, dict[str, Any]] = {}
    for name, obs in raw_obs.items():
        _require(isinstance(name, str) and COLUMN_RE.fullmatch(name))
        source, parsed = _parse_observable_entry(obs, seeds)
        observables[name] = dict(source=source, **parsed)
    return observables


def _sampling_diagnostics_v1(
    directory: int, study: str, meta: dict[str, Any], column: str | None
) -> dict[str, Any]:
    data = _json(directory, "diagnostics.json", MAX_STUDY_JSON)
    sk_start = data.get("sk_start_step")
    _require(sk_start is None or (type(sk_start) is int and 0 <= sk_start < 2**64))
    sk_mode = data.get("sk_window_mode")
    _require(sk_mode is None or sk_mode in ("auto", "manual"))
    bundle_warnings = _warnings_list(data["warnings"]) if "warnings" in data else []
    raw_obs = data.get("observables")
    _require(raw_obs is None or isinstance(raw_obs, dict))

    if column is not None:
        if raw_obs is not None and column in raw_obs:
            _, parsed = _parse_observable_entry(raw_obs[column], meta["seeds"])
        else:
            _require(column == data.get("column"))
            parsed = _parse_observable_diag(data, meta["seeds"], ".csv")
        return dict(
            study=study,
            **parsed,
            sk_start_step=sk_start,
            sk_window_mode=sk_mode,
            warnings=bundle_warnings,
        )

    primary = _parse_observable_diag(data, meta["seeds"], ".csv")
    observables = _parse_observables_map(raw_obs, meta["seeds"]) if raw_obs is not None else None
    return dict(
        study=study,
        **primary,
        sk_start_step=sk_start,
        sk_window_mode=sk_mode,
        warnings=bundle_warnings,
        observables=observables,
    )


def _condition_ensemble(source: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, float | int | None]:
    means = [float(r["mean"]) for r in runs if r["mean"] is not None]
    out: dict[str, float | int | None] = {}
    for key in ("ensemble_mean", "ensemble_sem", "within_chain_sem"):
        if key in source:
            raw_val = source[key]
            _require(raw_val is None or _numeric(raw_val))
            out[key] = raw_val
    if "ensemble_mean" not in out:
        val = statistics.fmean(means) if means else None
        out["ensemble_mean"] = val if val is not None and math.isfinite(val) else None
    if "ensemble_sem" not in out:
        val = statistics.stdev(means) / math.sqrt(len(means)) if len(means) >= 2 else None
        out["ensemble_sem"] = val if val is not None and math.isfinite(val) else None
    if "within_chain_sem" not in out:
        sems = [float(r["sem"]) for r in runs if r["sem"] is not None]
        val = math.hypot(*sems) / len(runs) if runs and len(sems) == len(runs) else None
        out["within_chain_sem"] = val if val is not None and math.isfinite(val) else None
    return out


def _parse_condition_observables(raw_obs: Any, seeds: list[int]) -> dict[str, dict[str, Any]]:
    _require(isinstance(raw_obs, dict) and len(raw_obs) <= _MAX_CONDITION_OBSERVABLES)
    parsed: dict[str, dict[str, Any]] = {}
    for name, entry in raw_obs.items():
        _require(isinstance(name, str) and COLUMN_RE.fullmatch(name))
        _require(isinstance(entry, dict))
        raw_runs = entry.get("runs")
        _require(isinstance(raw_runs, list) and len(raw_runs) == len(seeds))
        runs = []
        for seed, row in zip(seeds, raw_runs, strict=True):
            _require(isinstance(row, dict) and row.get("seed") == seed)
            runs.append(dict(seed=seed, **_diagnostic(row, _RUN_DIAG_FIELDS)))
        checks = entry.get("replicas")
        _require((checks is None) == (len(runs) == 1))
        if checks is not None:
            _require(isinstance(checks, dict))
            checks = _diagnostic(checks, _REPLICA_DIAG_FIELDS)
        parsed[name] = dict(runs=runs, replicas=checks, **_condition_ensemble(entry, runs))
    return parsed


def _project_condition_observable(
    conditions: list[dict[str, Any]], column: str
) -> list[dict[str, Any]] | None:
    if not conditions:
        return None
    if not all(isinstance(c.get("observables"), dict) and column in c["observables"] for c in conditions):
        return None
    return [
        dict(
            condition_index=c["condition_index"],
            params=c["params"],
            runs=c["observables"][column]["runs"],
            replicas=c["observables"][column]["replicas"],
            ensemble_mean=c["observables"][column]["ensemble_mean"],
            ensemble_sem=c["observables"][column]["ensemble_sem"],
            within_chain_sem=c["observables"][column]["within_chain_sem"],
        )
        for c in conditions
    ]


def _cut_runs(entry: dict[str, Any]) -> dict[str, Any]:
    """Shorten the runs of many seeds, but count the warnings of all of them."""
    runs = entry["runs"]
    if len(runs) > MAX_LISTED:
        entry = dict(entry, run_warnings=dict(Counter(w for run in runs for w in run["warnings"])))
        _cut_list(entry, "runs")
    return entry


def _cut_condition(condition: dict[str, Any]) -> dict[str, Any]:
    if "observables" in condition:
        observables = {name: _cut_runs(entry) for name, entry in condition["observables"].items()}
        condition = dict(condition, observables=observables)
    return _cut_runs(condition)


def _parse_v2_diag_conditions(raw_conds: list[Any], seeds: list[int]) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    for cond in raw_conds:
        _require(isinstance(cond, dict))
        idx = cond.get("condition_index")
        _require(type(idx) is int and idx >= 0)
        params = _validate_params(cond.get("params", {}))
        raw_runs = cond.get("runs")
        _require(isinstance(raw_runs, list) and len(raw_runs) == len(seeds))
        runs = []
        for seed, row in zip(seeds, raw_runs, strict=True):
            _require(isinstance(row, dict) and row.get("seed") == seed)
            runs.append(dict(seed=seed, **_diagnostic(row, _RUN_DIAG_FIELDS)))
        checks = cond.get("replicas")
        _require((checks is None) == (len(runs) == 1))
        if checks is not None:
            _require(isinstance(checks, dict))
            checks = _diagnostic(checks, _REPLICA_DIAG_FIELDS)
        ens = _condition_ensemble(cond, runs)
        cond_entry: dict[str, Any] = dict(
            condition_index=idx, params=params, runs=runs, replicas=checks, **ens
        )
        raw_cond_obs = cond.get("observables")
        if raw_cond_obs is not None:
            cond_entry["observables"] = _parse_condition_observables(raw_cond_obs, seeds)
        conditions.append(cond_entry)
    return conditions


def _parse_v2_diag_meta(data: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    extra_meta: dict[str, Any] = {}
    if "sk_start_step" in data:
        sk_start = data["sk_start_step"]
        _require(sk_start is None or (type(sk_start) is int and 0 <= sk_start < 2**64))
        extra_meta["sk_start_step"] = sk_start
    if "sk_window_mode" in data:
        sk_mode = data["sk_window_mode"]
        _require(sk_mode is None or sk_mode in ("auto", "manual"))
        extra_meta["sk_window_mode"] = sk_mode
    if "warnings" in data:
        extra_meta["warnings"] = _warnings_list(data["warnings"])
    engine = data.get("engine")
    if engine is not None:
        _require(engine in ("native", "pymbar"))
    return engine, extra_meta


def _sampling_diagnostics_v2(
    directory: int, study: str, meta: dict[str, Any], column: str | None, offset: int, limit: int
) -> dict[str, Any]:
    if not meta["diagnostics_available"]:
        return _unavailable(
            study,
            meta["study_kind"],
            "diagnostics_not_run",
            "Run `python tools/research.py diagnose <study_dir>` to attach PyMBAR and R-hat diagnostics.",
            conditions=[],
        )

    data = _json(directory, "diagnostics.json", MAX_STUDY_JSON)
    _require(data.get("schema") == "hive-diagnostics/2")
    _require(isinstance(data.get("column"), str) and COLUMN_RE.fullmatch(data["column"]))
    _require(type(data.get("detect")) is bool)
    raw_obs = data.get("observables")
    _require(raw_obs is None or isinstance(raw_obs, dict))

    raw_conds = data.get("conditions")
    total = meta["condition_count"]
    _require(isinstance(raw_conds, list) and len(raw_conds) == total)
    assert isinstance(raw_conds, list)
    if offset >= total:
        raise QueryValidationError(f"offset is past the last of {total} conditions")
    conditions = _parse_v2_diag_conditions(raw_conds[offset : offset + limit], meta["seeds"])
    engine, extra_meta = _parse_v2_diag_meta(data)
    extra_meta["total_conditions"] = total
    extra_meta["next_offset"] = offset + limit if offset + limit < total else None

    if column is not None:
        if raw_obs is not None and column in raw_obs:
            _require(total == 1)
            _, parsed = _parse_observable_entry(raw_obs[column], meta["seeds"])
            _require(parsed["column"] == column)
            return dict(
                study=study,
                study_kind=meta["study_kind"],
                status="available",
                engine=engine,
                **parsed,
                conditions=[
                    dict(
                        condition_index=conditions[0]["condition_index"],
                        params=conditions[0]["params"],
                        runs=parsed["runs"],
                        replicas=parsed["replicas"],
                        **_condition_ensemble(raw_obs[column], parsed["runs"]),
                    )
                ],
                **extra_meta,
            )
        projected = _project_condition_observable(conditions, column)
        if projected is not None:
            return dict(
                study=study,
                study_kind=meta["study_kind"],
                status="available",
                column=column,
                detect=data["detect"],
                engine=engine,
                conditions=[_cut_condition(c) for c in projected],
                **extra_meta,
            )
        _require(column == data.get("column"))
        return dict(
            study=study,
            study_kind=meta["study_kind"],
            status="available",
            column=data["column"],
            detect=data["detect"],
            engine=engine,
            conditions=[_cut_condition(c) for c in conditions],
            **extra_meta,
        )

    result: dict[str, Any] = dict(
        study=study,
        study_kind=meta["study_kind"],
        status="available",
        column=data["column"],
        detect=data["detect"],
        engine=engine,
        conditions=[_cut_condition(c) for c in conditions],
        **extra_meta,
    )
    if raw_obs is not None:
        result["observables"] = _parse_observables_map(raw_obs, meta["seeds"])
    return result


def sampling_diagnostics_data(
    root: int, study: str, column: str | None = None, offset: int = 0, limit: int = 50
) -> dict[str, Any]:
    _page(offset, limit)
    if column is not None and not COLUMN_RE.fullmatch(column):
        raise ValueError("invalid observable column name")
    with _bundle(root, study) as (directory, meta):
        if meta["schema"] == SCHEMA_V1:
            return _sampling_diagnostics_v1(directory, study, meta, column)
        return _sampling_diagnostics_v2(directory, study, meta, column, offset, limit)


def _parse_order_summary_v1(study: str, data: dict[str, Any], seeds: list[int]) -> dict[str, Any]:
    raw_obs = data.get("observables")
    if raw_obs is None:
        return dict(study=study, dimensions=None, observables=None)
    _require(isinstance(raw_obs, dict))
    order_obs = {}
    dimensions = None
    for col in ORDER_OBSERVABLES:
        if col not in raw_obs:
            continue
        obs = raw_obs[col]
        _require(isinstance(obs, dict))
        parsed = _parse_observable_diag(obs, seeds, "-order.csv")
        dim = obs.get("dimensions")
        _require(dim in (2, 3))
        if dimensions is None:
            dimensions = dim
        else:
            _require(dim == dimensions)
        qf_min = obs.get("qualified_fraction_min")
        qf_max = obs.get("qualified_fraction_max")
        _require(qf_min is None or (_numeric(qf_min) and 0 <= qf_min <= 1))
        _require(qf_max is None or (_numeric(qf_max) and 0 <= qf_max <= 1))
        if qf_min is not None and qf_max is not None:
            _require(qf_min <= qf_max)
        warnings = []
        for src in [*parsed["runs"], *([parsed["replicas"]] if parsed["replicas"] else [])]:
            for w in src["warnings"]:
                if w not in warnings:
                    warnings.append(w)
        rep = parsed["replicas"]
        order_obs[col] = dict(
            column=col,
            ensemble_mean=parsed["ensemble_mean"],
            ensemble_sem=parsed["ensemble_sem"],
            within_chain_sem=parsed["within_chain_sem"],
            rhat=rep["rhat"] if rep is not None else None,
            common_start_step=(rep["common_start_step"] if rep is not None else parsed["runs"][0]["t0_step"]),
            qualified_fraction=dict(min=qf_min, max=qf_max),
            warnings=warnings,
            runs=parsed["runs"],
            replicas=rep,
        )
    if not order_obs:
        return dict(study=study, dimensions=None, observables=None)
    return dict(study=study, dimensions=dimensions, observables=order_obs)


def order_summary_data(root: int, study: str, condition: int | None = None) -> dict[str, Any]:
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            if meta["schema"] == SCHEMA_V2 and not meta["diagnostics_available"]:
                return _unavailable(
                    study,
                    "research",
                    "diagnostics_not_run",
                    "Run `python tools/research.py diagnose <study_dir>` to attach bond-order diagnostics.",
                    dimensions=None,
                    observables=None,
                )
            data = _json(directory, "diagnostics.json", MAX_STUDY_JSON)
            return _parse_order_summary_v1(study, data, meta["seeds"])
        if kind == "sweep":
            cond = _resolve_condition(meta, conditions, condition)
            return sweep_order_summary(
                lambda name, lim: _json(directory, name, lim),
                _sanitize_observables,
                study,
                cond,
                meta["seeds"],
            )
        return _unavailable(
            study,
            kind,
            "order_artifacts_unavailable",
            f"{kind!r} bundles do not include bond-order diagnostics.",
            dimensions=None,
            observables=None,
        )
