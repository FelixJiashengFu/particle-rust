"""Native sweep adapters for order_summary, order_curve, and structure_factor MCP tools."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import bundle_contract as _contract
from research_mcp_projections import (
    _req_num,
    _require,
    combined_analysis_params,
    project_analytics_params,
    project_materials_options,
    project_non_thermo_stats,
    project_order_history,
    project_order_parameters,
    project_peak,
    project_seed_observables,
    project_series_stats,
    project_structure_factor_summary,
    project_trajectory_analyses,
)

MAX_STUDY_JSON = _contract.MAX_STUDY_JSON
MAX_CURVE_POINTS = 1_000_000
JsonReader = Callable[[str, int], dict[str, Any]]

__all__ = [
    "combined_analysis_params",
    "project_analytics_params",
    "project_materials_options",
    "project_non_thermo_stats",
    "project_seed_observables",
    "project_series_stats",
    "project_trajectory_analyses",
    "sweep_order_curve",
    "sweep_order_summary",
    "sweep_structure_factor",
]


def sweep_order_summary(
    read_json: JsonReader,
    sanitize_observables: Callable[[Any], dict[str, Any]],
    study: str,
    cond: dict[str, Any],
    seeds: list[int],
) -> dict[str, Any]:
    """Build ``order_summary`` response for a native ``hive-study/2`` sweep condition."""
    cond_idx = cond["condition_index"]
    summary = read_json("sweep_summary.json", MAX_STUDY_JSON)
    raw_conds = summary.get("conditions")
    _require(isinstance(raw_conds, list))
    assert isinstance(raw_conds, list)
    matches = [c for c in raw_conds if isinstance(c, dict) and c.get("condition_index") == cond_idx]
    _require(len(matches) == 1)
    all_obs = sanitize_observables(matches[0].get("observables", {}))
    order_obs = {k: v for k, v in all_obs.items() if k.startswith(("order_parameters.", "order_history."))}

    run_files = cond.get("run_files") or []
    dimensions: int | None = None
    per_seed_runs: list[dict[str, Any]] = []
    for seed, rfile in zip(seeds, run_files, strict=True):
        run_doc = read_json(rfile, MAX_STUDY_JSON)
        is_3d = run_doc.get("is_3d")
        _require(type(is_3d) is bool)
        dimensions = 3 if is_3d else 2
        op = project_order_parameters(run_doc.get("order_parameters"))
        oh = project_order_history(run_doc.get("order_history"))
        has_oh = oh is not None and (oh["samples_recorded"] > 0 or oh["latest"] is not None)
        if op is not None or has_oh:
            per_seed_runs.append({"seed": seed, "order_parameters": op, "order_history": oh})

    if not order_obs and not per_seed_runs:
        return {
            "study": study,
            "study_kind": "sweep",
            "condition": cond_idx,
            "status": "unavailable",
            "reason": "order_artifacts_unavailable",
            "message": "This sweep condition does not contain bond-order parameters or order history.",
            "dimensions": None,
            "observables": None,
        }
    return {
        "study": study,
        "study_kind": "sweep",
        "status": "available",
        "condition": cond_idx,
        "params": cond["params"],
        "dimensions": dimensions,
        "observables": order_obs,
        "runs": per_seed_runs,
    }


def sweep_order_curve(
    read_json: JsonReader,
    study: str,
    cond: dict[str, Any],
    seeds: list[int],
    seed: int,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    """Build ``order_curve`` response for a native ``hive-study/2`` sweep seed."""
    cond_idx = cond["condition_index"]
    run_files = cond.get("run_files")
    _require(isinstance(run_files, list))
    assert isinstance(run_files, list)
    run_doc = read_json(run_files[seeds.index(seed)], MAX_STUDY_JSON)
    is_3d = run_doc.get("is_3d")
    _require(type(is_3d) is bool)
    dimensions = 3 if is_3d else 2
    oh = project_order_history(run_doc.get("order_history"))
    metric_name = oh["metric"] if oh is not None else ("q6" if is_3d else "psi6")

    curves = run_doc.get("curves")
    raw_hist = curves.get("order_history") if isinstance(curves, dict) else None
    if isinstance(raw_hist, list) and len(raw_hist) > 0:
        _require(len(raw_hist) <= MAX_CURVE_POINTS)
        rows = []
        for pt in raw_hist[offset : offset + limit]:
            _require(isinstance(pt, list) and len(pt) == 2)
            rows.append({"time": _req_num(pt[0]), "value": _req_num(pt[1]), "metric": metric_name})
        last_pt = raw_hist[-1]
        _require(isinstance(last_pt, list) and len(last_pt) == 2)
        latest = (
            oh["latest"] if oh is not None else {"time": _req_num(last_pt[0]), "value": _req_num(last_pt[1])}
        )
        return {
            "study": study,
            "study_kind": "sweep",
            "status": "available",
            "condition": cond_idx,
            "seed": seed,
            "dimensions": dimensions,
            "metric": metric_name,
            "curves_available": True,
            "samples_recorded": len(raw_hist),
            "latest": latest,
            "stats": oh["stats"] if oh is not None else None,
            "offset": offset,
            "total": len(raw_hist),
            "rows": rows,
            "next_offset": offset + limit if offset + limit < len(raw_hist) else None,
        }

    if oh is not None and (oh["samples_recorded"] > 0 or oh["latest"] is not None):
        return {
            "study": study,
            "study_kind": "sweep",
            "status": "available",
            "condition": cond_idx,
            "seed": seed,
            "dimensions": dimensions,
            "metric": metric_name,
            "curves_available": False,
            "samples_recorded": oh["samples_recorded"],
            "latest": oh["latest"],
            "stats": oh["stats"],
            "offset": offset,
            "total": 0,
            "rows": [],
            "next_offset": None,
        }

    return {
        "study": study,
        "study_kind": "sweep",
        "condition": cond_idx,
        "seed": seed,
        "status": "unavailable",
        "reason": "order_artifacts_unavailable",
        "message": "This sweep run does not contain order_history data.",
        "rows": [],
        "next_offset": None,
    }


def sweep_structure_factor(
    read_json: JsonReader,
    study: str,
    cond: dict[str, Any],
    seeds: list[int],
    seed: int | None,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    """Build ``structure_factor`` response for a native ``hive-study/2`` sweep seed."""
    cond_idx = cond["condition_index"]
    target_seed = seeds[0] if seed is None else seed
    _require(target_seed in seeds)
    run_files = cond.get("run_files")
    _require(isinstance(run_files, list))
    assert isinstance(run_files, list)
    run_doc = read_json(run_files[seeds.index(target_seed)], MAX_STUDY_JSON)
    sf_summary = project_structure_factor_summary(run_doc.get("structure_factor"))
    stats_raw = run_doc.get("statistics")
    stats_peak = project_peak(stats_raw.get("structure_factor_peak")) if isinstance(stats_raw, dict) else None
    pair_peaks = sf_summary.get("pair_peaks", {}) if sf_summary is not None else {}

    curves = run_doc.get("curves")
    curves_sf = curves.get("structure_factor") if isinstance(curves, dict) else None
    if isinstance(curves_sf, dict):
        q_arr = curves_sf.get("q")
        s_arr = curves_sf.get("s")
        _require(
            isinstance(q_arr, list)
            and isinstance(s_arr, list)
            and len(q_arr) == len(s_arr)
            and len(q_arr) <= MAX_CURVE_POINTS
        )
        assert isinstance(q_arr, list) and isinstance(s_arr, list)
        if len(q_arr) > 0:
            rows = [
                {"q": _req_num(q_val), "s": _req_num(s_val)}
                for q_val, s_val in zip(
                    q_arr[offset : offset + limit], s_arr[offset : offset + limit], strict=True
                )
            ]
            peak = (
                sf_summary["peak"]
                if sf_summary is not None
                else (project_peak(curves_sf.get("peak")) or stats_peak)
            )
            return {
                "study": study,
                "study_kind": "sweep",
                "status": "available",
                "condition": cond_idx,
                "seed": target_seed,
                "curves_available": True,
                "q_points": len(q_arr),
                "peak": peak,
                "pair_peaks": pair_peaks,
                "offset": offset,
                "total": len(q_arr),
                "rows": rows,
                "next_offset": offset + limit if offset + limit < len(q_arr) else None,
            }

    if sf_summary is not None or stats_peak is not None:
        return {
            "study": study,
            "study_kind": "sweep",
            "status": "available",
            "condition": cond_idx,
            "seed": target_seed,
            "curves_available": False,
            "q_points": sf_summary["q_points"] if sf_summary is not None else 0,
            "peak": sf_summary["peak"] if sf_summary is not None else stats_peak,
            "pair_peaks": pair_peaks,
            "offset": offset,
            "total": 0,
            "rows": [],
            "next_offset": None,
        }

    return {
        "study": study,
        "study_kind": "sweep",
        "condition": cond_idx,
        "seed": target_seed,
        "status": "unavailable",
        "reason": "structure_factor_not_exported",
        "message": "This sweep run does not contain structure_factor data.",
        "rows": [],
        "next_offset": None,
    }
