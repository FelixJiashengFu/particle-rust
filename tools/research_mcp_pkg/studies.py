"""Study discovery, condition summaries, and per-seed summary queries across study kinds."""

from __future__ import annotations

import csv
import os
import re
import stat
import statistics
from typing import Any

from research_mcp_lab import (
    extract_lab_collapse_reasons,
    extract_lab_study_seed_info,
    parse_lab_summary_row,
)
from research_mcp_pkg.curves import _parse_optional_float, _parse_optional_int
from research_mcp_pkg.io import (
    COLUMN_RE,
    LAB_META_COLS,
    LAB_SUMMARY_REQUIRED,
    LAB_WARNING_RE,
    MAX_CONDITIONS,
    MAX_CSV,
    MAX_RUN_JSON,
    MAX_SEEDS,
    MAX_STUDY_JSON,
    METRIC_RE,
    SCHEMA_V1,
    STUDY_NAME_RE,
    UnavailableStudyError,
    _bundle,
    _bundle_context,
    _cut_list,
    _json,
    _numeric,
    _page,
    _read,
    _require,
    _resolve_condition,
    _short_axes,
    _unavailable,
    _validate_params,
)
from research_mcp_pkg.projections import (
    _linked_qm_results,
    _project_analytics_params,
    _project_caveats_summary,
    _project_openmm,
    _project_provenance_summary,
    _project_seed_summary,
)
from research_mcp_pkg.query import apply_condition_query, validate_condition_query
from research_mcp_pkg.stats import _power_diagnostics, _project_power_diagnostics


def list_studies_data(root: int, offset: int = 0, limit: int = 10) -> dict[str, Any]:
    _page(offset, limit)
    result: dict[str, Any] = dict(studies=[], skipped=[], next_offset=None)
    studies, skipped = result["studies"], result["skipped"]
    before_page = offset
    for name, reason in _study_candidates(root):
        try:
            if reason is not None:
                raise UnavailableStudyError(reason)
            with _bundle(root, name) as (_, meta):
                pass
        except UnavailableStudyError as exc:
            # A later page starts with its first study, so that no folder is reported twice.
            if offset == 0 or studies:
                skipped.append(dict(study=re.sub(r"[^\w .-]", "?", name)[:128], reason=exc.reason))
            continue
        if before_page:
            before_page -= 1
        elif len(studies) == limit:
            result["next_offset"] = offset + limit
            break
        else:
            studies.append(dict(study=name, **_short_meta(meta)))
    _cut_list(result, "skipped")
    return result


def _study_candidates(root: int) -> list[tuple[str, str | None]]:
    """List the folders and links that could be studies, each with the reason if it cannot be one."""
    candidates: list[tuple[str, str | None]] = []
    for name in sorted(os.listdir(root)):
        try:
            mode = os.stat(name, dir_fd=root, follow_symlinks=False).st_mode
        except FileNotFoundError:
            continue
        if name.startswith(".") or not (stat.S_ISDIR(mode) or stat.S_ISLNK(mode)):
            continue
        if stat.S_ISLNK(mode):
            candidates.append((name, "symbolic_link"))
        else:
            candidates.append((name, None if STUDY_NAME_RE.fullmatch(name) else "invalid_name"))
    return candidates


def _short_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Shorten the lists that grow with the size of a study."""
    short = dict(meta)
    _cut_list(short, "seeds")
    if "parameter_axes" in short:
        short["parameter_axes"] = _short_axes(short["parameter_axes"])
    if "failed_runs" in short:
        _cut_list(short, "failed_runs")
    return short


def _sanitize_observables(obs: Any) -> dict[str, dict[str, Any]]:
    _require(isinstance(obs, dict))
    clean: dict[str, dict[str, Any]] = {}
    for key, stats_obj in obs.items():
        _require(isinstance(key, str) and 1 <= len(key) <= 128)
        _require(isinstance(stats_obj, dict))
        entry: dict[str, Any] = {}
        for sk, sv in stats_obj.items():
            if sk in ("std", "sem"):
                _require(sv is None or _numeric(sv))
                entry[sk] = sv
            elif sk in ("mean", "min", "max", "n"):
                _require(_numeric(sv))
                entry[sk] = sv
        clean[key] = entry
    return clean


def _parse_sweep_conditions(
    directory: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
    raw_conds = summary.get("conditions")
    _require(isinstance(raw_conds, list) and 1 <= len(raw_conds) <= MAX_CONDITIONS)
    assert isinstance(raw_conds, list)
    provenance_summary = _project_provenance_summary(summary.get("provenance_summary"))
    analytics_params = _project_analytics_params(summary.get("analytics_params"))
    all_conds = []
    for cond in raw_conds:
        idx = cond["condition_index"]
        _require(type(idx) is int and idx >= 0)
        n_seeds = cond["n_seeds"]
        _require(type(n_seeds) is int and 1 <= n_seeds <= MAX_SEEDS)
        steps = cond.get("steps")
        _require(steps is None or (type(steps) is int and 0 < steps < 2**64))
        all_conds.append(
            dict(
                condition_index=idx,
                params=_validate_params(cond.get("params", {})),
                n_seeds=n_seeds,
                **({"steps": steps} if steps is not None else {}),
                caveats=_project_caveats_summary(cond.get("caveats")),
                observables=_sanitize_observables(cond.get("observables", {})),
            )
        )
    return all_conds, provenance_summary, analytics_params


def _parse_lab_summary_csv(
    directory: int,
    manifest_conds: list[dict[str, Any]],
    default_seeds: int,
    collapse_reasons: dict[int, dict[str, str | None]] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[int, int], dict[int, dict[str, Any]]]:
    obs_by_cond: dict[int, dict[str, Any]] = {c["condition_index"]: {} for c in manifest_conds}
    seeds_by_cond = {c["condition_index"]: default_seeds for c in manifest_conds}
    meta_by_cond: dict[int, dict[str, Any]] = {
        c["condition_index"]: dict(
            baseline_condition=None,
            equilibrated=None,
            equilibration_status=None,
            equilibration_warnings=None,
        )
        for c in manifest_conds
    }
    reasons_map = collapse_reasons or {}
    with _read(directory, "summary.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        _require(reader.fieldnames is not None and LAB_SUMMARY_REQUIRED.issubset(reader.fieldnames))
        for row in reader:
            idx = _parse_optional_int(row["condition"])
            _require(idx is not None and idx in obs_by_cond)
            assert idx is not None
            metric_name = row["metric"]
            _require(isinstance(metric_name, str) and METRIC_RE.fullmatch(metric_name))
            n_seeds = _parse_optional_int(row["seeds"])
            _require(n_seeds is not None)
            assert n_seeds is not None
            seeds_by_cond[idx] = n_seeds
            reason = reasons_map.get(idx, {}).get(metric_name)
            parsed = parse_lab_summary_row(row, collapse_reason=reason)
            obs_by_cond[idx][metric_name] = parsed
            meta_by_cond[idx] = dict(
                baseline_condition=parsed["baseline_condition"],
                equilibrated=parsed["equilibrated"],
                equilibration_status=parsed["equilibration_status"],
                equilibration_warnings=parsed["equilibration_warnings"],
            )
    return obs_by_cond, seeds_by_cond, meta_by_cond


def _lab_study_power(
    study_json: dict[str, Any], obs_by_cond: dict[int, dict[str, Any]], seed_count: int
) -> dict[str, Any]:
    if "power" in study_json:
        return _project_power_diagnostics(study_json["power"], LAB_WARNING_RE, MAX_SEEDS)
    tested = sum(1 for obs in obs_by_cond.values() for row in obs.values() if row["sign_test_p"] is not None)
    return _power_diagnostics(seed_count, tested)


def study_conditions_data(
    root: int,
    study: str,
    offset: int = 0,
    limit: int = 20,
    param_filters: dict[str, Any] | None = None,
    equilibration_status: str | list[str] | None = None,
    caveat_filter: dict[str, bool] | None = None,
    observables: list[str] | None = None,
    sort_by: str | None = None,
    sort_order: str = "asc",
) -> dict[str, Any]:
    _page(offset, limit)
    query = validate_condition_query(
        param_filters=param_filters,
        equilibration_status=equilibration_status,
        caveat_filter=caveat_filter,
        observables=observables,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    with _bundle_context(root, study) as (directory, meta, manifest_conds):
        kind = meta["study_kind"]
        axes = _short_axes(meta.get("parameter_axes", []))
        extra: dict[str, Any] = {}
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            all_conds = [dict(condition_index=0, params={}, n_seeds=len(meta["seeds"]), observables={})]
        elif kind == "zao":
            all_conds = []
        elif kind == "sweep":
            all_conds, prov_summary, analytics_params = _parse_sweep_conditions(directory)
            extra = dict(
                provenance_summary=prov_summary,
                analytics_params=analytics_params,
                power=_power_diagnostics(len(meta["seeds"]), 0),
            )
        elif kind == "lab":
            study_json = _json(directory, "study.json", MAX_STUDY_JSON)
            collapse_reasons = extract_lab_collapse_reasons(
                study_json, [c["condition_index"] for c in manifest_conds]
            )
            obs_by_cond, seeds_by_cond, meta_by_cond = _parse_lab_summary_csv(
                directory, manifest_conds, len(meta["seeds"]), collapse_reasons
            )
            extra = dict(power=_lab_study_power(study_json, obs_by_cond, len(meta["seeds"])))
            all_conds = [
                dict(
                    condition_index=c["condition_index"],
                    params=c["params"],
                    n_seeds=seeds_by_cond[c["condition_index"]],
                    **meta_by_cond[c["condition_index"]],
                    observables=obs_by_cond[c["condition_index"]],
                )
                for c in manifest_conds
            ]
        else:
            raise ValueError("unsupported study_kind")

        if "failed_runs" in meta:
            extra["failed_runs"] = meta["failed_runs"]
            _cut_list(extra, "failed_runs")
        page, matched, next_offset = apply_condition_query(all_conds, query, offset, limit)
        return dict(
            study=study,
            study_kind=kind,
            parameter_axes=axes,
            **extra,
            total_conditions=len(all_conds),
            matched_conditions=matched,
            offset=offset,
            conditions=page,
            next_offset=next_offset,
        )


def _read_lab_seed_means(directory: int, cond_idx: int, seed: int) -> tuple[int, dict[str, float | None]]:
    per_metric: dict[str, list[float]] = {}
    sample_count = 0
    with _read(directory, "samples.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames
        _require(fieldnames is not None and {"condition", "seed"}.issubset(fieldnames))
        assert fieldnames is not None
        metric_cols = [c for c in fieldnames if c not in LAB_META_COLS and COLUMN_RE.fullmatch(c)]
        for m in metric_cols:
            per_metric[m] = []
        for row in reader:
            if _parse_optional_int(row["condition"]) != cond_idx or _parse_optional_int(row["seed"]) != seed:
                continue
            sample_count += 1
            for m in metric_cols:
                val = _parse_optional_float(row[m])
                if val is not None:
                    per_metric[m].append(val)
    means = {
        m: (statistics.mean(vals) if sample_count > 0 and len(vals) == sample_count else None)
        for m, vals in per_metric.items()
    }
    return sample_count, means


def seed_summary_data(root: int, study: str, seed: int, condition: int | None = None) -> dict[str, Any]:
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if kind == "zao":
            return _unavailable(
                study, "zao", "not_applicable", "ZAO molecular bundles do not contain per-seed MD summaries."
            )
        _require(seed in meta["seeds"])
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            summary = _project_seed_summary(_json(directory, f"seed-{seed}.json"), seed)
            openmm_name = f"seed-{seed}-openmm.json"
            try:
                os.stat(openmm_name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                openmm = None
            else:
                openmm = _project_openmm(_json(directory, openmm_name))
            linked_qm = _linked_qm_results(directory, meta["seeds"], conditions, seed)
            return dict(study=study, seed=seed, **summary, openmm=openmm, qm_results=linked_qm)
        cond = _resolve_condition(meta, conditions, condition)
        cond_idx = cond["condition_index"]
        linked_qm = _linked_qm_results(directory, meta["seeds"], conditions, seed, cond_idx)
        base = dict(
            study=study,
            study_kind=kind,
            condition=cond_idx,
            params=cond["params"],
            seed=seed,
            qm_results=linked_qm,
        )
        if kind == "sweep":
            run_files = cond.get("run_files")
            _require(run_files is not None)
            assert run_files is not None
            rfile = run_files[meta["seeds"].index(seed)]
            summary = _project_seed_summary(_json(directory, rfile, MAX_RUN_JSON), seed)
            return {**base, **summary}
        if kind == "lab":
            study_json = _json(directory, "study.json", MAX_STUDY_JSON)
            eq_info, frames_info = extract_lab_study_seed_info(study_json, cond_idx, seed)
            samples_count, metric_means = _read_lab_seed_means(directory, cond_idx, seed)
            return dict(
                **base,
                samples_count=samples_count,
                equilibration=eq_info,
                frames=frames_info,
                metric_means=metric_means,
            )
        raise ValueError("unsupported study_kind")
