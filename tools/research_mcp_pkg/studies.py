"""Study discovery, condition summaries, and per-seed summary queries across study kinds."""

from __future__ import annotations

import csv
import os
import statistics
from typing import Any

from research_mcp_pkg.curves import (
    _parse_optional_bool,
    _parse_optional_float,
    _parse_optional_int,
    _parse_optional_lab_warnings,
    _parse_optional_prob,
)
from research_mcp_pkg.io import (
    COLUMN_RE,
    LAB_META_COLS,
    LAB_SUMMARY_REQUIRED,
    LAB_WARNING_RE,
    MAX_CONDITIONS,
    MAX_CSV,
    MAX_JSON,
    MAX_SEEDS,
    MAX_STUDY_JSON,
    METRIC_RE,
    SCHEMA_V1,
    _bundle,
    _bundle_context,
    _json,
    _nonneg_int,
    _numeric,
    _page,
    _read,
    _require,
    _resolve_condition,
    _short_str,
    _validate_params,
)
from research_mcp_pkg.projections import (
    _load_validated_qm_entries,
    _project_analytics_params,
    _project_caveats_summary,
    _project_openmm,
    _project_provenance_summary,
    _project_qm_record,
    _project_seed_summary,
)


def list_studies_data(root: int, offset: int = 0, limit: int = 10) -> dict[str, Any]:
    _page(offset, limit)
    studies: list[dict[str, Any]] = []
    skip = offset
    for name in sorted(os.listdir(root)):
        try:
            with _bundle(root, name) as (_, meta):
                if skip:
                    skip -= 1
                elif len(studies) == limit:
                    return dict(studies=studies, next_offset=offset + limit)
                else:
                    studies.append(dict(study=name, **meta))
        except ValueError:
            continue
    return dict(studies=studies, next_offset=None)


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
        all_conds.append(
            dict(
                condition_index=idx,
                params=_validate_params(cond.get("params", {})),
                n_seeds=n_seeds,
                caveats=_project_caveats_summary(cond.get("caveats")),
                observables=_sanitize_observables(cond.get("observables", {})),
            )
        )
    return all_conds, provenance_summary, analytics_params


def _parse_lab_summary_row(row: dict[str, str]) -> dict[str, Any]:
    return dict(
        mean=_parse_optional_float(row["mean"]),
        sem=_parse_optional_float(row["sem"]),
        paired_delta_vs_0=_parse_optional_float(row["paired_delta_vs_0"]),
        paired_sem=_parse_optional_float(row["paired_sem"]),
        baseline_condition=_parse_optional_int(row.get("baseline_condition")),
        valid_seeds=_parse_optional_int(row.get("valid_seeds")),
        total_seeds=_parse_optional_int(row.get("total_seeds")),
        valid_frames=_parse_optional_int(row.get("valid_frames")),
        total_frames=_parse_optional_int(row.get("total_frames")),
        paired_ci95_low=_parse_optional_float(row.get("paired_ci95_low")),
        paired_ci95_high=_parse_optional_float(row.get("paired_ci95_high")),
        sign_test_p=_parse_optional_prob(row.get("sign_test_p")),
        holm_p=_parse_optional_prob(row.get("holm_p")),
        equilibrated=_parse_optional_bool(row.get("equilibrated")),
        equilibration_warnings=_parse_optional_lab_warnings(row.get("equilibration_warnings")),
    )


def _parse_lab_summary_csv(
    directory: int, manifest_conds: list[dict[str, Any]], default_seeds: int
) -> tuple[dict[int, dict[str, Any]], dict[int, int], dict[int, dict[str, Any]]]:
    obs_by_cond: dict[int, dict[str, Any]] = {c["condition_index"]: {} for c in manifest_conds}
    seeds_by_cond = {c["condition_index"]: default_seeds for c in manifest_conds}
    meta_by_cond: dict[int, dict[str, Any]] = {
        c["condition_index"]: dict(baseline_condition=None, equilibrated=None, equilibration_warnings=None)
        for c in manifest_conds
    }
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
            parsed = _parse_lab_summary_row(row)
            obs_by_cond[idx][metric_name] = parsed
            meta_by_cond[idx] = dict(
                baseline_condition=parsed["baseline_condition"],
                equilibrated=parsed["equilibrated"],
                equilibration_warnings=parsed["equilibration_warnings"],
            )
    return obs_by_cond, seeds_by_cond, meta_by_cond


def study_conditions_data(root: int, study: str, offset: int = 0, limit: int = 20) -> dict[str, Any]:
    _page(offset, limit)
    with _bundle_context(root, study) as (directory, meta, manifest_conds):
        kind = meta["study_kind"]
        axes = meta.get("parameter_axes", [])
        extra: dict[str, Any] = {}
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            all_conds = [dict(condition_index=0, params={}, n_seeds=len(meta["seeds"]), observables={})]
        elif kind == "zao":
            all_conds = []
        elif kind == "sweep":
            all_conds, prov_summary, analytics_params = _parse_sweep_conditions(directory)
            extra = dict(provenance_summary=prov_summary, analytics_params=analytics_params)
        elif kind == "lab":
            obs_by_cond, seeds_by_cond, meta_by_cond = _parse_lab_summary_csv(
                directory, manifest_conds, len(meta["seeds"])
            )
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

        page = all_conds[offset : offset + limit]
        next_offset = offset + limit if offset + limit < len(all_conds) else None
        return dict(
            study=study,
            study_kind=kind,
            parameter_axes=axes,
            **extra,
            total_conditions=len(all_conds),
            offset=offset,
            conditions=page,
            next_offset=next_offset,
        )


def _project_lab_seed_equilibration(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    drift_err = raw.get("drift_err")
    _require(drift_err is None or _numeric(drift_err))
    _require(_numeric(raw["drift"]) and type(raw["drift_significant"]) is bool)
    _require(_numeric(raw["g"]) and _numeric(raw["n_eff"]))
    return dict(
        seed=_nonneg_int(raw["seed"]),
        n=_nonneg_int(raw["n"]),
        drift=raw["drift"],
        drift_err=drift_err,
        drift_significant=raw["drift_significant"],
        g=raw["g"],
        n_eff=raw["n_eff"],
    )


def _extract_lab_study_seed_info(
    study_json: dict[str, Any], cond_idx: int, seed: int
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    raw_conds = study_json.get("conditions")
    if not isinstance(raw_conds, list) or cond_idx >= len(raw_conds):
        return None, None
    cond = raw_conds[cond_idx]
    _require(isinstance(cond, dict))

    eq_out = None
    eq_raw = cond.get("equilibration")
    if isinstance(eq_raw, dict):
        _require(type(eq_raw["equilibrated"]) is bool)
        warns_raw = eq_raw.get("warnings", [])
        _require(
            isinstance(warns_raw, list)
            and len(warns_raw) <= 32
            and all(isinstance(w, str) and LAB_WARNING_RE.fullmatch(w) for w in warns_raw)
        )
        per_obs: dict[str, Any] = {}
        for obs_key in ("temperature", "potential_per_site"):
            obs = eq_raw.get(obs_key)
            if isinstance(obs, dict) and isinstance(obs.get("seeds"), list):
                match = next((e for e in obs["seeds"] if isinstance(e, dict) and e.get("seed") == seed), None)
                per_obs[obs_key] = _project_lab_seed_equilibration(match)
            else:
                per_obs[obs_key] = None
        eq_out = dict(
            samples_per_seed=_nonneg_int(eq_raw["samples_per_seed"]),
            equilibrated=eq_raw["equilibrated"],
            warnings=list(warns_raw),
            **per_obs,
        )

    frames_out = None
    trials = cond.get("trials")
    if isinstance(trials, list):
        trial = next((t for t in trials if isinstance(t, dict) and t.get("seed") == seed), None)
        if trial is not None:
            vf_raw = trial.get("valid_frames", {})
            _require(isinstance(vf_raw, dict))
            valid_frames = {
                _short_str(k, 128): _nonneg_int(v)
                for k, v in vf_raw.items()
                if isinstance(k, str) and METRIC_RE.fullmatch(k)
            }
            frames_out = dict(
                total_frames=_nonneg_int(trial["total_frames"]),
                valid_frames=valid_frames,
            )
    return eq_out, frames_out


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
    means = {m: (statistics.mean(vals) if vals else None) for m, vals in per_metric.items()}
    return sample_count, means


def seed_summary_data(root: int, study: str, seed: int, condition: int | None = None) -> dict[str, Any]:
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if kind == "zao":
            return dict(
                study=study,
                study_kind="zao",
                status="unavailable",
                reason="not_applicable",
                message="ZAO molecular bundles do not contain per-seed MD summaries.",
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
            linked_qm = [
                _project_qm_record(_json(directory, entry["file"], MAX_JSON), entry)
                for entry in _load_validated_qm_entries(directory, meta["seeds"])
                if entry["seed"] == seed
            ]
            return dict(study=study, seed=seed, **summary, openmm=openmm, qm_results=linked_qm)
        cond = _resolve_condition(conditions, condition)
        cond_idx = cond["condition_index"]
        if kind == "sweep":
            run_files = cond.get("run_files")
            _require(run_files is not None)
            assert run_files is not None
            rfile = run_files[meta["seeds"].index(seed)]
            summary = _project_seed_summary(_json(directory, rfile, MAX_JSON), seed)
            return dict(
                study=study,
                study_kind="sweep",
                condition=cond_idx,
                params=cond["params"],
                seed=seed,
                **summary,
            )
        if kind == "lab":
            study_json = _json(directory, "study.json", MAX_STUDY_JSON)
            eq_info, frames_info = _extract_lab_study_seed_info(study_json, cond_idx, seed)
            samples_count, metric_means = _read_lab_seed_means(directory, cond_idx, seed)
            return dict(
                study=study,
                study_kind="lab",
                condition=cond_idx,
                params=cond["params"],
                seed=seed,
                samples_count=samples_count,
                equilibration=eq_info,
                frames=frames_info,
                metric_means=metric_means,
            )
        raise ValueError("unsupported study_kind")
