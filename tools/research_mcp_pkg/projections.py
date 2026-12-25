"""Allowlisted projections for provenance, caveats, seed summaries, OpenMM, and QM results."""

from __future__ import annotations

import re
from typing import Any

from research_mcp_projections import (
    project_analytics_params as _project_analytics_params,
)
from research_mcp_projections import (
    project_materials_options as _project_materials_options,
)
from research_mcp_projections import (
    project_non_thermo_stats,
    project_seed_observables,
    project_trajectory_analyses,
)
from research_mcp_projections import (
    project_series_stats as _project_series_stats,
)

__all__ = [
    "_linked_qm_results",
    "_load_validated_qm_entries",
    "_project_analytics_params",
    "_project_caveats_summary",
    "_project_materials_options",
    "_project_openmm",
    "_project_provenance_summary",
    "_project_qm_record",
    "_project_run_caveats",
    "_project_seed_summary",
    "_project_series_stats",
    "project_unconverged",
    "qm_results_data",
]
from research_mcp_pkg.io import (
    DRIFT_FIELDS,
    DRIFT_FLAGS,
    MAX_JSON,
    MAX_STUDY_JSON,
    QM_KEY_RE,
    QM_SCHEMA,
    QM_TOOL_RE,
    SCHEMA_V1,
    SCHEMA_V2,
    SHA256_RE,
    _bundle_context,
    _check_regular_fd,
    _json,
    _nonneg_int,
    _numeric,
    _opt_str,
    _page,
    _reject_failed_condition,
    _require,
    _short_str,
    _validate_qm_results,
)

INSTABILITY_COUNTS = ("checked", "capped", "non_finite", "first_step")
# Written by the program only when they are not zero, so old and healthy runs lack them.
RELIABILITY_COUNTS = ("unstable_runs", "temperature_off_target_runs", "drift_untested_runs")


def _project_run_health(cav_raw: dict[str, Any]) -> dict[str, Any]:
    """Project the optional signs that a run does not describe the configured model."""
    health: dict[str, Any] = {}
    instability = cav_raw.get("instability")
    if instability is not None:
        _require(isinstance(instability, dict))
        health["instability"] = {k: _nonneg_int(instability[k]) for k in INSTABILITY_COUNTS}
    off_target = cav_raw.get("temperature_off_target", False)
    _require(type(off_target) is bool)
    if off_target:
        health["temperature_off_target"] = True
    return health


def _project_run_caveats(cav_raw: Any) -> dict[str, Any]:
    _require(isinstance(cav_raw, dict) and type(cav_raw["canonical_fluctuations"]) is bool)
    drift_raw = cav_raw.get("drift_significant")
    drift = None
    if drift_raw is not None:
        _require(isinstance(drift_raw, dict))
        drift = {k: drift_raw[k] for k in DRIFT_FLAGS if k in DRIFT_FIELDS or k in drift_raw}
        _require(all(type(v) is bool for v in drift.values()))
    omitted_raw = cav_raw.get("omitted_observables", [])
    _require(isinstance(omitted_raw, list) and len(omitted_raw) <= 32)
    omitted = [_short_str(x, 64) for x in omitted_raw]
    return dict(
        canonical_fluctuations=cav_raw["canonical_fluctuations"],
        non_canonical_reason=_opt_str(cav_raw.get("non_canonical_reason"), 256),
        drift_significant=drift,
        omitted_reason=_opt_str(cav_raw.get("omitted_reason"), 256),
        omitted_observables=omitted,
        **_project_run_health(cav_raw),
    )


def _project_provenance_summary(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    _require(_numeric(raw["dt"]) and type(raw["dt_varies"]) is bool)
    _require(raw["backend"] in ("cpu", "gpu", "auto"))
    _require(type(raw["annealing"]) is bool and type(raw["canonical_fluctuations"]) is bool)
    omitted_raw = raw.get("omitted_observables", [])
    _require(isinstance(omitted_raw, list) and len(omitted_raw) <= 32)
    return dict(
        schema_version=_short_str(raw["schema_version"], 64),
        app_version=_short_str(raw["app_version"], 64),
        preset_id=_opt_str(raw.get("preset_id"), 128),
        dt=raw["dt"],
        dt_varies=raw["dt_varies"],
        backend=raw["backend"],
        annealing=raw["annealing"],
        canonical_fluctuations=raw["canonical_fluctuations"],
        non_canonical_runs=_nonneg_int(raw["non_canonical_runs"]),
        non_canonical_reason=_opt_str(raw.get("non_canonical_reason"), 512),
        runs_with_drift=_nonneg_int(raw["runs_with_drift"]),
        omitted_observables=[_short_str(x, 64) for x in omitted_raw],
    )


def project_unconverged(caveats: Any) -> list[str]:
    """Return the observables that are not converged across the replicas of a condition."""
    names = (caveats or {}).get("unconverged_observables", [])
    _require(isinstance(names, list) and len(names) <= 256)
    return [_short_str(name, 128) for name in names]


def _project_caveats_summary(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    _require(type(raw["canonical_fluctuations"]) is bool and type(raw["any_drift_significant"]) is bool)
    counts_raw = raw["drift_significant_counts"]
    _require(isinstance(counts_raw, dict))
    counts = {k: _nonneg_int(counts_raw[k]) for k in DRIFT_FLAGS if k in DRIFT_FIELDS or k in counts_raw}
    nc_reasons = raw.get("non_canonical_reasons", [])
    _require(isinstance(nc_reasons, list) and len(nc_reasons) <= 32)
    omitted_obs = raw.get("omitted_observables", [])
    _require(isinstance(omitted_obs, list) and len(omitted_obs) <= 32)
    omitted_reasons = raw.get("omitted_reasons", [])
    _require(isinstance(omitted_reasons, list) and len(omitted_reasons) <= 32)
    reliability: dict[str, Any] = {k: _nonneg_int(raw[k]) for k in RELIABILITY_COUNTS if k in raw}
    if unconverged := project_unconverged(raw):
        reliability["unconverged_observables"] = unconverged
    return dict(
        total_runs=_nonneg_int(raw["total_runs"]),
        canonical_fluctuations=raw["canonical_fluctuations"],
        non_canonical_runs=_nonneg_int(raw["non_canonical_runs"]),
        non_canonical_reason=_opt_str(raw.get("non_canonical_reason"), 512),
        non_canonical_reasons=[_short_str(x, 256) for x in nc_reasons],
        any_drift_significant=raw["any_drift_significant"],
        runs_with_drift=_nonneg_int(raw["runs_with_drift"]),
        drift_significant_counts=counts,
        drift_significant_series_count=_nonneg_int(raw["drift_significant_series_count"]),
        omitted_observables=[_short_str(x, 64) for x in omitted_obs],
        omitted_reasons=[_short_str(x, 256) for x in omitted_reasons],
        missing_caveats_runs=_nonneg_int(raw["missing_caveats_runs"]),
        **reliability,
    )


def _project_seed_summary(raw: Any, seed: int) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    prov_raw = raw["provenance"]
    _require(isinstance(prov_raw, dict))
    _require(type(prov_raw["seed"]) is int and prov_raw["seed"] == seed)
    _require(prov_raw["backend"] in ("cpu", "gpu", "auto"))
    _require(_numeric(prov_raw["dt"]) and type(prov_raw["annealing"]) is bool)
    provenance: dict[str, Any] = dict(
        schema_version=_short_str(prov_raw["schema_version"]),
        app_version=_short_str(prov_raw["app_version"]),
        seed=prov_raw["seed"],
        dt=prov_raw["dt"],
        backend=prov_raw["backend"],
        annealing=prov_raw["annealing"],
    )
    if "kinetic_only_pressure_through_step" in prov_raw:
        kstep = prov_raw["kinetic_only_pressure_through_step"]
        _require(kstep is None or (type(kstep) is int and 0 <= kstep < 2**64))
        provenance["kinetic_only_pressure_through_step"] = kstep
    if "trajectory_analyses" in prov_raw:
        provenance["trajectory_analyses"] = project_trajectory_analyses(prov_raw["trajectory_analyses"])

    caveats = _project_run_caveats(raw["caveats"])

    stats_raw = raw.get("statistics")
    statistics_out = None
    if stats_raw is not None:
        _require(isinstance(stats_raw, dict))
        _require(_numeric(stats_raw["equilibration_discard"]) and _numeric(stats_raw["number_density"]))
        _require(type(stats_raw["canonical_fluctuations"]) is bool)
        thermo_stats: dict[str, Any] | None = None
        if stats_raw.get("thermo") is not None:
            ts_raw = stats_raw["thermo"]
            _require(isinstance(ts_raw, dict))
            cv = ts_raw.get("cv_per_particle")
            _require(cv is None or _numeric(cv))
            thermo_stats = {k: _project_series_stats(ts_raw[k]) for k in DRIFT_FIELDS}
            if ts_raw.get("density") is not None:
                thermo_stats["density"] = _project_series_stats(ts_raw["density"])
            thermo_stats["ensemble"] = _short_str(ts_raw["ensemble"], 32)
            thermo_stats["cv_per_particle"] = cv
            if ts_raw.get("cv_omitted_reason") is not None:
                thermo_stats["cv_omitted_reason"] = _short_str(ts_raw["cv_omitted_reason"], 256)
        statistics_out = dict(
            equilibration_discard=stats_raw["equilibration_discard"],
            number_density=stats_raw["number_density"],
            ensemble=_short_str(stats_raw["ensemble"], 32),
            canonical_fluctuations=stats_raw["canonical_fluctuations"],
            thermo=thermo_stats,
        )
        project_non_thermo_stats(stats_raw, statistics_out)

    thermo_raw = raw.get("thermodynamics")
    thermodynamics = None
    if thermo_raw is not None:
        _require(isinstance(thermo_raw, dict))
        thermo_keys = (
            "kinetic_energy",
            "potential_energy",
            "total_energy",
            "temperature",
            "msqv",
            "pressure",
            "samples_recorded",
        )
        thermodynamics = {k: thermo_raw[k] for k in thermo_keys}
        _require(all(_numeric(v) for v in thermodynamics.values()))
        _require(type(thermodynamics["samples_recorded"]) is int and thermodynamics["samples_recorded"] >= 0)

    box = raw["box_size"]
    _require(isinstance(box, list) and len(box) in (2, 3) and all(_numeric(v) for v in box))
    _require(raw["backend"] in ("cpu", "gpu", "auto"))
    _require(type(raw["step"]) is int and 0 <= raw["step"] < 2**64)
    _require(_numeric(raw["sim_time"]))
    _require(type(raw["particle_count"]) is int and raw["particle_count"] >= 0)
    _require(type(raw["is_3d"]) is bool)
    projected = dict(
        schema_version=_short_str(raw["schema_version"]),
        backend=raw["backend"],
        step=raw["step"],
        sim_time=raw["sim_time"],
        particle_count=raw["particle_count"],
        is_3d=raw["is_3d"],
        box_size=list(box),
        boundary=_short_str(raw["boundary"]),
        integrator=_short_str(raw["integrator"]),
        thermostat=_short_str(raw["thermostat"]),
        provenance=provenance,
        caveats=caveats,
        thermodynamics=thermodynamics,
        statistics=statistics_out,
    )
    project_seed_observables(raw, projected)
    return projected


def _project_openmm(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    _require(type(raw["passed"]) is bool)
    _require(_numeric(raw["max_abs_force_error"]) and raw["max_abs_force_error"] >= 0)
    _require(_numeric(raw["max_abs_energy_error"]) and raw["max_abs_energy_error"] >= 0)
    _require(type(raw["signal_frames"]) is int and raw["signal_frames"] >= 0)
    reason = raw.get("reason")
    _require(reason is None or (isinstance(reason, str) and re.fullmatch("[a-z_]{1,64}", reason)))
    return dict(
        passed=raw["passed"],
        max_abs_force_error=raw["max_abs_force_error"],
        max_abs_energy_error=raw["max_abs_energy_error"],
        signal_frames=raw["signal_frames"],
        reason=reason,
    )


def _project_qm_input(raw_input: Any) -> dict[str, Any]:
    _require(isinstance(raw_input, dict))
    projected: dict[str, Any] = {}
    file_val = raw_input.get("file")
    _require(file_val is None or (isinstance(file_val, str) and 1 <= len(file_val) <= 128))
    projected["file"] = file_val
    sha_val = raw_input.get("sha256")
    _require(sha_val is None or (isinstance(sha_val, str) and bool(SHA256_RE.fullmatch(sha_val))))
    projected["sha256"] = sha_val
    for int_key in ("step", "seed", "condition"):
        if int_key in raw_input and raw_input[int_key] is not None:
            val = raw_input[int_key]
            limit = 1_000_000 if int_key == "condition" else 2**64
            _require(type(val) is int and 0 <= val < limit)
            projected[int_key] = val
    for list_key in ("steps", "ids"):
        if list_key in raw_input and raw_input[list_key] is not None:
            vals = raw_input[list_key]
            _require(
                isinstance(vals, list)
                and len(vals) <= 256
                and all(type(v) is int and 0 <= v < 2**64 for v in vals)
            )
            projected[list_key] = list(vals)
    study_schema = raw_input.get("study_schema")
    if study_schema is not None:
        _require(study_schema in (SCHEMA_V1, SCHEMA_V2))
        projected["study_schema"] = study_schema
    return projected


def _project_qm_solver(raw_solver: Any) -> dict[str, Any]:
    _require(isinstance(raw_solver, dict))
    raw_pkgs = raw_solver.get("packages", {})
    _require(isinstance(raw_pkgs, dict) and len(raw_pkgs) <= 32)
    packages: dict[str, str] = {}
    for pkg, ver in raw_pkgs.items():
        packages[_short_str(pkg, 64)] = _short_str(ver, 64)
    method = _short_str(raw_solver.get("method"), 64)
    basis = _opt_str(raw_solver.get("basis"), 64)
    conv_tol = raw_solver.get("conv_tol")
    _require(conv_tol is None or (_numeric(conv_tol) and conv_tol > 0))
    grid_level = raw_solver.get("dft_grid_level")
    _require(grid_level is None or (type(grid_level) is int and 0 <= grid_level <= 9))
    device = _short_str(raw_solver.get("device", "cpu"), 32)
    density_fit = raw_solver.get("density_fit", False)
    _require(type(density_fit) is bool)
    return {
        "packages": packages,
        "method": method,
        "basis": basis,
        "conv_tol": conv_tol,
        "dft_grid_level": grid_level,
        "device": device,
        "density_fit": density_fit,
    }


def _project_qm_summary(raw_summary: Any) -> dict[str, int | float | bool | None]:
    _require(isinstance(raw_summary, dict) and len(raw_summary) <= 32)
    clean: dict[str, int | float | bool | None] = {}
    for key, val in raw_summary.items():
        _require(isinstance(key, str) and bool(QM_KEY_RE.fullmatch(key)))
        _require(val is None or type(val) is bool or _numeric(val))
        clean[key] = val
    return clean


def _project_qm_record(raw: dict[str, Any], descriptor: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(raw, dict) and raw.get("schema") == QM_SCHEMA)
    tool = raw.get("tool")
    _require(isinstance(tool, str) and bool(QM_TOOL_RE.fullmatch(tool)) and tool == descriptor["tool"])
    script_sha = raw.get("script_sha256")
    _require(isinstance(script_sha, str) and bool(SHA256_RE.fullmatch(script_sha)))
    qm_input = _project_qm_input(raw.get("input"))
    _require(qm_input.get("condition") == descriptor["condition"])
    return {
        "file": descriptor["file"],
        "schema": QM_SCHEMA,
        "tool": tool,
        "label": descriptor["label"],
        "seed": descriptor["seed"],
        "condition": descriptor["condition"],
        "script_sha256": script_sha,
        "input": qm_input,
        "solver": _project_qm_solver(raw.get("solver")),
        "summary": _project_qm_summary(raw.get("summary")),
    }


def _load_validated_qm_entries(
    directory: int, seeds: list[int], conditions: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    raw_manifest = _json(directory, "manifest.json", MAX_STUDY_JSON)
    valid_conditions = {c["condition_index"] for c in conditions} if conditions else {0}
    return _validate_qm_results(
        raw_manifest.get("qm_results"),
        seeds,
        _check_regular_fd(directory),
        condition_indices=valid_conditions,
    )


def _linked_qm_results(
    directory: int,
    seeds: list[int],
    conditions: list[dict[str, Any]],
    seed: int,
    cond_idx: int | None = None,
) -> list[dict[str, Any]]:
    return [
        _project_qm_record(_json(directory, entry["file"], MAX_JSON), entry)
        for entry in _load_validated_qm_entries(directory, seeds, conditions)
        if entry["seed"] == seed and (cond_idx is None or entry["condition"] == cond_idx)
    ]


def qm_results_data(
    root: int,
    study: str,
    tool: str | None = None,
    seed: int | None = None,
    offset: int = 0,
    limit: int = 20,
    condition: int | None = None,
) -> dict[str, Any]:
    _page(offset, limit)
    if tool is not None and (not isinstance(tool, str) or not QM_TOOL_RE.fullmatch(tool)):
        raise ValueError("invalid QM tool name")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("invalid seed")
    if condition is not None and (type(condition) is not int or not 0 <= condition < 1_000_000):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        if seed is not None:
            _require(seed in meta["seeds"])
        if condition is not None:
            _reject_failed_condition(meta, condition)
            valid_conditions = {c["condition_index"] for c in conditions} if conditions else {0}
            _require(condition in valid_conditions)
        entries = _load_validated_qm_entries(directory, meta["seeds"], conditions)
        filtered = [
            entry
            for entry in entries
            if (tool is None or entry["tool"] == tool)
            and (seed is None or entry["seed"] == seed)
            and (condition is None or entry["condition"] == condition)
        ]
        page_entries = filtered[offset : offset + limit]
        results = [
            _project_qm_record(_json(directory, entry["file"], MAX_JSON), entry) for entry in page_entries
        ]
        next_offset = offset + limit if offset + limit < len(filtered) else None
        return {
            "study": study,
            "total": len(filtered),
            "offset": offset,
            "results": results,
            "next_offset": next_offset,
        }
