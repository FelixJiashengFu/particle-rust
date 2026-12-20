"""Allowlisted projections for seed summaries, non-thermo statistics, and trajectory provenance."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import bundle_contract as _contract

_numeric = _contract.is_numeric

SERIES_STATS_FIELDS = ("n", "mean", "std", "sem", "inefficiency", "drift", "drift_err", "span", "min", "max")
ORDER_PARAM_FIELDS = (
    "psi4_local_mean",
    "psi6_local_mean",
    "q4_local_mean",
    "q6_local_mean",
    "cutoff_used",
    "qualified_fraction",
    "mean_neighbors",
    "psi4_global",
    "psi6_global",
    "q4_global",
    "q6_global",
)
TRAJ_KEY_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _require(condition: object) -> None:
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


def _nonneg_int(value: Any) -> int:
    _require(type(value) is int and value >= 0)
    assert isinstance(value, int)
    return value


def _short_str(value: Any, max_len: int = 64) -> str:
    _require(isinstance(value, str) and len(value) <= max_len)
    assert isinstance(value, str)
    return value


def _opt_num(value: Any) -> int | float | None:
    if value is None:
        return None
    _require(_numeric(value))
    return value


def _opt_nonneg_int(value: Any) -> int | None:
    return None if value is None else _nonneg_int(value)


def _req_num(value: Any) -> int | float:
    _require(_numeric(value))
    return value


def project_series_stats(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict))
    result: dict[str, Any] = {}
    for key in SERIES_STATS_FIELDS:
        val = raw.get(key)
        if key == "drift_err":
            result[key] = _opt_num(val)
        elif key == "n":
            result[key] = _nonneg_int(val)
        else:
            result[key] = _req_num(val)
    return result


def _project_series_stats(raw: Any) -> dict[str, Any] | None:
    return None if raw is None else project_series_stats(raw)


def project_materials_options(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "species_a": _nonneg_int(raw["species_a"]),
        "species_b": _nonneg_int(raw["species_b"]),
        "cutoff": _req_num(raw["cutoff"]),
        "axis": _nonneg_int(raw["axis"]),
        "bins": _nonneg_int(raw["bins"]),
    }


def project_analytics_params(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    for fk in ("stats_discard", "msd_fit_skip", "rdf_r_max", "dbscan_radius"):
        _require(_numeric(raw[fk]))
    sp_filter = raw.get("dbscan_species_filter")
    if sp_filter is not None:
        _require(isinstance(sp_filter, list) and len(sp_filter) <= 64)
        sp_filter = [_nonneg_int(x) for x in sp_filter]
    pairs_raw = raw.get("materials_pairs", [])
    _require(isinstance(pairs_raw, list) and len(pairs_raw) <= 64)
    return {
        "stats_discard": raw["stats_discard"],
        "msd_fit_skip": raw["msd_fit_skip"],
        "rdf_r_max": raw["rdf_r_max"],
        "rdf_bins": _nonneg_int(raw["rdf_bins"]),
        "sq_q_points": _nonneg_int(raw["sq_q_points"]),
        "density_axis": _nonneg_int(raw["density_axis"]),
        "density_bins": _nonneg_int(raw["density_bins"]),
        "velocity_bins": _nonneg_int(raw["velocity_bins"]),
        "dbscan_radius": raw["dbscan_radius"],
        "dbscan_min_points": _nonneg_int(raw["dbscan_min_points"]),
        "dbscan_species_filter": sp_filter,
        "max_heavy_particles": _nonneg_int(raw["max_heavy_particles"]),
        "materials": project_materials_options(raw.get("materials")),
        "materials_pairs": [project_materials_options(m) for m in pairs_raw],
    }


def project_peak(raw: Any) -> dict[str, int | float] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        _require(len(raw) == 2)
        return {"q": _req_num(raw[0]), "s": _req_num(raw[1])}
    _require(isinstance(raw, dict))
    return {"q": _req_num(raw.get("q")), "s": _req_num(raw.get("s"))}


def _project_map(raw: Any, item_fn: Callable[[Any], Any]) -> dict[str, Any]:
    _require(isinstance(raw, dict) and len(raw) <= 64)
    out: dict[str, Any] = {}
    for key, val in raw.items():
        name = _short_str(key, 64)
        _require(len(name) >= 1)
        projected = item_fn(val)
        _require(projected is not None)
        out[name] = projected
    return out


def _project_diffusion_fit(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "d": _req_num(raw.get("d")),
        "slope": _req_num(raw.get("slope")),
        "intercept": _req_num(raw.get("intercept")),
        "r2": _req_num(raw.get("r2")),
        "alpha": _opt_num(raw.get("alpha")),
        "t_from": _req_num(raw.get("t_from")),
        "t_to": _req_num(raw.get("t_to")),
        "n": _nonneg_int(raw.get("n")),
    }


def _project_rdf_shells(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "first_peak_r": _req_num(raw.get("first_peak_r")),
        "first_peak_g": _req_num(raw.get("first_peak_g")),
        "first_min_r": _opt_num(raw.get("first_min_r")),
        "coordination": _opt_num(raw.get("coordination")),
    }


def project_non_thermo_stats(stats_raw: dict[str, Any], projected: dict[str, Any]) -> None:
    """Project allowlisted non-thermo statistics entries into ``projected``."""
    if "msd_fit_skip" in stats_raw:
        projected["msd_fit_skip"] = _opt_num(stats_raw["msd_fit_skip"])
    if "diffusion" in stats_raw:
        projected["diffusion"] = _project_diffusion_fit(stats_raw["diffusion"])
    if "per_species_diffusion" in stats_raw:
        val = stats_raw["per_species_diffusion"]
        projected["per_species_diffusion"] = (
            None if val is None else _project_map(val, _project_diffusion_fit)
        )
    if "rdf_shells" in stats_raw:
        projected["rdf_shells"] = _project_rdf_shells(stats_raw["rdf_shells"])
    if "pair_rdf_shells" in stats_raw:
        val = stats_raw["pair_rdf_shells"]
        projected["pair_rdf_shells"] = None if val is None else _project_map(val, _project_rdf_shells)
    if "structure_factor_peak" in stats_raw:
        projected["structure_factor_peak"] = project_peak(stats_raw["structure_factor_peak"])
    if "pair_structure_factor_peaks" in stats_raw:
        val = stats_raw["pair_structure_factor_peaks"]
        projected["pair_structure_factor_peaks"] = None if val is None else _project_map(val, project_peak)


def project_order_parameters(raw: Any) -> dict[str, int | float] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {k: _req_num(raw.get(k)) for k in ORDER_PARAM_FIELDS}


def project_order_history(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    latest_raw = raw.get("latest")
    latest = None
    if latest_raw is not None:
        _require(isinstance(latest_raw, dict))
        latest = {"time": _req_num(latest_raw.get("time")), "value": _req_num(latest_raw.get("value"))}
    return {
        "metric": _short_str(raw.get("metric"), 32),
        "samples_recorded": _nonneg_int(raw.get("samples_recorded")),
        "latest": latest,
        "stats": _project_series_stats(raw.get("stats")),
    }


def project_structure_factor_summary(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "q_points": _nonneg_int(raw.get("q_points")),
        "peak": project_peak(raw.get("peak")),
    }
    if "pair_peaks" in raw and raw["pair_peaks"] is not None:
        out["pair_peaks"] = _project_map(raw["pair_peaks"], project_peak)
    return out


def _project_clusters(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    hist_raw = raw.get("size_histogram", [])
    _require(isinstance(hist_raw, list) and len(hist_raw) <= 256)
    hist: list[list[int]] = []
    for entry in hist_raw:
        _require(isinstance(entry, list) and len(entry) == 2)
        hist.append([_nonneg_int(entry[0]), _nonneg_int(entry[1])])
    return {
        "num_clusters": _nonneg_int(raw.get("num_clusters")),
        "noise_count": _nonneg_int(raw.get("noise_count")),
        "mean_size": _req_num(raw.get("mean_size")),
        "largest_cluster": _nonneg_int(raw.get("largest_cluster")),
        "size_histogram": hist,
    }


def _project_density_profile(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "axis": _nonneg_int(raw.get("axis")),
        "bins": _nonneg_int(raw.get("bins")),
        "segregation": _req_num(raw.get("segregation")),
        "species_count": _nonneg_int(raw.get("species_count")),
    }


def _project_materials(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    return {
        "species_a_id": _nonneg_int(raw.get("species_a_id")),
        "species_b_id": _nonneg_int(raw.get("species_b_id")),
        "axis_name": _short_str(raw.get("axis_name"), 16),
        "species_a": _nonneg_int(raw.get("species_a")),
        "species_b": _nonneg_int(raw.get("species_b")),
        "species_a_name": _short_str(raw.get("species_a_name"), 64),
        "species_b_name": _short_str(raw.get("species_b_name"), 64),
        "cutoff": _req_num(raw.get("cutoff")),
        "axis": _nonneg_int(raw.get("axis")),
        "bins": _nonneg_int(raw.get("bins")),
        "count_a": _nonneg_int(raw.get("count_a")),
        "count_b": _nonneg_int(raw.get("count_b")),
        "pair_count": _nonneg_int(raw.get("pair_count")),
        "coordination_a": _opt_num(raw.get("coordination_a")),
        "coordination_b": _opt_num(raw.get("coordination_b")),
        "aggregate_count": _opt_nonneg_int(raw.get("aggregate_count")),
        "largest_aggregate": _opt_nonneg_int(raw.get("largest_aggregate")),
        "overlap": _opt_num(raw.get("overlap")),
        "axis_min": _req_num(raw.get("axis_min")),
        "axis_length": _req_num(raw.get("axis_length")),
    }


def _project_bonds(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    per_pair_raw = raw.get("per_pair", [])
    _require(isinstance(per_pair_raw, list) and len(per_pair_raw) <= 64)
    per_pair = []
    for item in per_pair_raw:
        _require(isinstance(item, dict))
        per_pair.append(
            {
                "pair": _short_str(item.get("pair"), 64),
                "count": _nonneg_int(item.get("count")),
                "mean_length": _req_num(item.get("mean_length")),
                "min_length": _req_num(item.get("min_length")),
                "max_length": _req_num(item.get("max_length")),
                "std_length": _req_num(item.get("std_length")),
            }
        )
    return {
        "total_bonds": _nonneg_int(raw.get("total_bonds")),
        "periodic_wrapping_bonds": _nonneg_int(raw.get("periodic_wrapping_bonds")),
        "mean_length": _opt_num(raw.get("mean_length")),
        "min_length": _opt_num(raw.get("min_length")),
        "max_length": _opt_num(raw.get("max_length")),
        "std_length": _opt_num(raw.get("std_length")),
        "per_pair": per_pair,
    }


def _project_msd_point(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "time": _req_num(raw.get("time")),
        "msd": _req_num(raw.get("msd")),
        "diffusion_coeff": _req_num(raw.get("diffusion_coeff")),
    }
    for key in ("per_species_msd", "per_species_diffusion"):
        if key in raw and raw[key] is not None:
            arr = raw[key]
            _require(isinstance(arr, list) and len(arr) <= 64)
            out[key] = [_req_num(v) for v in arr]
    return out


def _project_msd(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    raw_psd = raw.get("per_species_diffusion")
    return {
        "samples_recorded": _nonneg_int(raw.get("samples_recorded")),
        "latest": _project_msd_point(raw.get("latest")),
        "diffusion": _project_diffusion_fit(raw.get("diffusion")),
        "per_species_diffusion": None if raw_psd is None else _project_map(raw_psd, _project_diffusion_fit),
    }


def _project_rdf(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    raw_ps = raw.get("pair_shells")
    return {
        "r_max": _req_num(raw.get("r_max")),
        "bins": _nonneg_int(raw.get("bins")),
        "pair_count": _nonneg_int(raw.get("pair_count")),
        "shells": _project_rdf_shells(raw.get("shells")),
        "pair_shells": None if raw_ps is None else _project_map(raw_ps, _project_rdf_shells),
    }


def _project_species_velocity(entry: Any) -> dict[str, int | float]:
    _require(isinstance(entry, dict))
    return {
        "count": _nonneg_int(entry.get("count")),
        "mass": _req_num(entry.get("mass")),
        "mean_speed": _req_num(entry.get("mean_speed")),
        "rms_speed": _req_num(entry.get("rms_speed")),
    }


def _project_velocity_histogram(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    out: dict[str, Any] = {
        "mean_speed": _req_num(raw.get("mean_speed")),
        "rms_speed": _req_num(raw.get("rms_speed")),
        "bins": _nonneg_int(raw.get("bins")),
    }
    if raw.get("per_species") is not None:
        out["per_species"] = _project_map(raw["per_species"], _project_species_velocity)
    return out


_TOP_LEVEL_PROJECTORS: tuple[tuple[str, Callable[[Any], Any]], ...] = (
    ("order_parameters", project_order_parameters),
    ("order_history", project_order_history),
    ("structure_factor", project_structure_factor_summary),
    ("clusters", _project_clusters),
    ("density_profile", _project_density_profile),
    ("materials", _project_materials),
    ("bonds", _project_bonds),
    ("msd", _project_msd),
    ("rdf", _project_rdf),
    ("velocity_histogram", _project_velocity_histogram),
)


def project_seed_observables(raw: dict[str, Any], projected: dict[str, Any]) -> None:
    """Project allowlisted compact top-level observables and wall_seconds into ``projected``."""
    if "wall_seconds" in raw:
        ws = _opt_num(raw["wall_seconds"])
        _require(ws is None or ws >= 0)
        projected["wall_seconds"] = ws
    for key, projector in _TOP_LEVEL_PROJECTORS:
        if key in raw:
            projected[key] = projector(raw[key])


def _sanitize_traj_value(value: Any, depth: int = 0) -> Any:
    _require(depth <= 4)
    if value is None or type(value) is bool:
        return value
    if _numeric(value):
        return value
    if isinstance(value, str):
        return _short_str(value, 128)
    if isinstance(value, list):
        _require(len(value) <= 64)
        return [_sanitize_traj_value(item, depth + 1) for item in value]
    if isinstance(value, dict):
        _require(len(value) <= 64)
        out: dict[str, Any] = {}
        for k, v in value.items():
            _require(isinstance(k, str) and bool(TRAJ_KEY_RE.fullmatch(k)))
            out[k] = _sanitize_traj_value(v, depth + 1)
        return out
    raise ValueError("invalid trajectory_analyses value")


def project_trajectory_analyses(raw: Any) -> dict[str, Any] | None:
    """Validate and project ``provenance.trajectory_analyses`` with strict bounds."""
    if raw is None:
        return None
    _require(isinstance(raw, dict) and len(raw) <= 32)
    out: dict[str, Any] = {}
    for key, val in raw.items():
        _require(isinstance(key, str) and bool(TRAJ_KEY_RE.fullmatch(key)))
        out[key] = _sanitize_traj_value(val, depth=1)
    return out


def combined_analysis_params(
    analytics_params: dict[str, Any] | None,
    trajectory_analyses: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Mirror ``crates/hive-app/src/experiment/trajectory_compat.rs::combined_analysis_params``."""
    ta = trajectory_analyses if trajectory_analyses else None
    if analytics_params is not None and ta is not None:
        return {"analytics_params": analytics_params, "trajectory_analyses": ta}
    if analytics_params is not None:
        return analytics_params
    if ta is not None:
        return {"trajectory_analyses": ta}
    return None
