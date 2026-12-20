"""Serve completed HIVE research, sweep, lab, and zao bundles over read-only MCP stdio (macOS/Linux)."""

import argparse
import csv
import json
import math
import os
import re
import stat
import statistics
import sys
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any

try:
    import bundle_contract as _contract
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bundle_contract as _contract

MAX_JSON = _contract.MAX_JSON
MAX_STUDY_JSON = _contract.MAX_STUDY_JSON
MAX_CSV = _contract.MAX_CSV
MAX_SEEDS = _contract.MAX_SEEDS
MAX_CONDITIONS = _contract.MAX_CONDITIONS
SCHEMA_V1 = _contract.SCHEMA_V1
SCHEMA_V2 = _contract.SCHEMA_V2
QM_SCHEMA = _contract.QM_SCHEMA
SHA256_RE = _contract.SHA256_RE
QM_TOOL_RE = _contract.QM_TOOL_RE
QM_KEY_RE = _contract.QM_KEY_RE
_numeric = _contract.is_numeric
_safe_filename = _contract.is_safe_flat_filename
_validate_params = _contract.validate_params
_validate_seeds = _contract.validate_seeds
_validate_qm_results = _contract.validate_qm_results
validate_legacy_v1_manifest = _contract.validate_legacy_v1_manifest
validate_manifest_v2 = _contract.validate_manifest_v2
ORDER = (
    "step",
    "time",
    "dimensions",
    "particles",
    "cutoff",
    "min_neighbors",
    "qualified_sites",
    "qualified_fraction",
    "mean_coordination",
)
SPECTRUM = ("k_min", "k_max", "k_mean", "modes", "frames", "particles", "dimensions", "s_k")
THERMO = (
    "step",
    "time",
    "kinetic_energy",
    "potential_energy",
    "total_energy",
    "temperature",
    "msqv",
    "pressure",
)
ORDER_OBSERVABLES = ("mean_abs_psi6", "global_psi6", "mean_q6", "global_q6")
DRIFT_FIELDS = ("temperature", "kinetic", "potential", "total", "pressure")
SERIES_STATS_FIELDS = ("n", "mean", "std", "sem", "inefficiency", "drift", "drift_err", "span", "min", "max")
LAB_META_COLS = frozenset({"condition", "value", "seed", "step", "time", "centers", "fitted"})
LAB_MODES = ("condition", "seed", "step", "h", "k", "l", "kx", "ky", "kz", "s_k")
LAB_SUMMARY_REQUIRED = frozenset(
    {"condition", "value", "metric", "seeds", "mean", "sem", "paired_delta_vs_0", "paired_sem"}
)
STUDY_NAME_RE = re.compile(r"[\w-][\w .-]{0,127}")
METRIC_RE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
COLUMN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
LAB_WARNING_RE = re.compile(r"[a-z0-9_:-]{1,64}")
SIGNED_INT_RE = re.compile(r"-?[0-9]{1,20}")
THERMO_SPECIES_COL_RE = re.compile(r"(?![=+\-@])(?:(?![\"',])[\x21-\x7e]){1,64}_(?:msqv|count)")


class _PublicError(ValueError):
    """Static, path-free error message safe to surface outside _bundle."""


def _require(condition):
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


@contextmanager
def _directory(name, parent=None):
    # Directory descriptors pin each level. Open one component at a time.
    # https://docs.python.org/3/library/os.html#os.open
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("directory descriptors and O_NOFOLLOW are required, use macOS or Linux")
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _regular(info, maximum):
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= maximum)


@contextmanager
def _read(directory, name, maximum):
    _require(_safe_filename(name))
    _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), maximum)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "r", encoding="utf-8", newline="") as src:
        _regular(os.fstat(fd), maximum)
        yield src


def _json(directory, name, maximum=MAX_JSON):
    with _read(directory, name, maximum) as src:
        obj = json.loads(src.read(maximum + 1))
    _require(isinstance(obj, dict))
    return obj


def _check_regular_fd(directory):
    def _check(name, maximum):
        _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), maximum)

    return _check


def _validate_v1(directory, raw):
    return validate_legacy_v1_manifest(raw, check_file=_check_regular_fd(directory))


def _validate_v2(directory, raw):
    return validate_manifest_v2(raw, check_file=_check_regular_fd(directory))


@contextmanager
def _bundle_context(root, study):
    if not isinstance(study, str) or not STUDY_NAME_RE.fullmatch(study):
        raise ValueError("expected a single study name from list_studies")
    try:
        with _directory(study, root) as directory:
            raw = _json(directory, "manifest.json")
            schema = raw.get("schema")
            if schema == SCHEMA_V1:
                meta = _validate_v1(directory, raw)
                yield directory, meta, []
            elif schema == SCHEMA_V2:
                meta, conditions = _validate_v2(directory, raw)
                yield directory, meta, conditions
            else:
                raise ValueError("unsupported manifest schema")
    except _PublicError:
        raise
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
        csv.Error,
    ):
        # Don't expose absolute file paths, unrelated content, or parser excerpts.
        raise ValueError("unavailable study, invalid bundle or unknown seed") from None


@contextmanager
def _bundle(root, study):
    with _bundle_context(root, study) as (directory, meta, _):
        yield directory, meta


def _page(offset, limit):
    if (
        type(offset) is not int
        or type(limit) is not int
        or not 0 <= offset <= 1_000_000
        or not 1 <= limit <= 50
    ):
        raise ValueError("offset must be 0..1000000 and limit must be 1..50")


def _warnings_list(warnings):
    _require(
        isinstance(warnings, list)
        and len(warnings) <= 12
        and all(isinstance(w, str) and re.fullmatch("[a-z_]{1,64}", w) for w in warnings)
    )
    return list(warnings)


def _diagnostic(row, fields):
    result = {key: row[key] for key in fields}
    _require(all(v is None or _numeric(v) for v in result.values()))
    return dict(result, warnings=_warnings_list(row["warnings"]))


def _parse_observable_diag(obs, seeds, expected_suffix):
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
    fields = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
    for seed, row in zip(seeds, obs["runs"], strict=True):
        _require(isinstance(row, dict) and row.get("file") == f"seed-{seed}{expected_suffix}")
        runs.append(dict(seed=seed, **_diagnostic(row, fields)))
    checks = obs["replicas"]
    _require((checks is None) == (len(runs) == 1))
    if checks is not None:
        _require(isinstance(checks, dict))
        checks = _diagnostic(
            checks, ("count", "common_start_step", "common_n", "rhat", "rhat_bulk", "rhat_folded")
        )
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


def _short_str(value, max_len=64):
    _require(isinstance(value, str) and len(value) <= max_len)
    return value


def _opt_str(value, max_len=256):
    if value is None:
        return None
    return _short_str(value, max_len)


def _project_series_stats(raw):
    _require(isinstance(raw, dict))
    result = {}
    for key in SERIES_STATS_FIELDS:
        val = raw.get(key)
        if key == "drift_err":
            _require(val is None or _numeric(val))
        elif key == "n":
            _require(type(val) is int and val >= 0)
        else:
            _require(_numeric(val))
        result[key] = val
    return result


def _nonneg_int(value):
    _require(type(value) is int and value >= 0)
    return value


def _project_run_caveats(cav_raw):
    _require(isinstance(cav_raw, dict) and type(cav_raw["canonical_fluctuations"]) is bool)
    drift_raw = cav_raw.get("drift_significant")
    drift = None
    if drift_raw is not None:
        _require(isinstance(drift_raw, dict))
        drift = {k: drift_raw[k] for k in DRIFT_FIELDS}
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
    )


def _project_materials_options(raw):
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    _require(_numeric(raw["cutoff"]))
    return dict(
        species_a=_nonneg_int(raw["species_a"]),
        species_b=_nonneg_int(raw["species_b"]),
        cutoff=raw["cutoff"],
        axis=_nonneg_int(raw["axis"]),
        bins=_nonneg_int(raw["bins"]),
    )


def _project_analytics_params(raw):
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
    return dict(
        stats_discard=raw["stats_discard"],
        msd_fit_skip=raw["msd_fit_skip"],
        rdf_r_max=raw["rdf_r_max"],
        rdf_bins=_nonneg_int(raw["rdf_bins"]),
        sq_q_points=_nonneg_int(raw["sq_q_points"]),
        density_axis=_nonneg_int(raw["density_axis"]),
        density_bins=_nonneg_int(raw["density_bins"]),
        velocity_bins=_nonneg_int(raw["velocity_bins"]),
        dbscan_radius=raw["dbscan_radius"],
        dbscan_min_points=_nonneg_int(raw["dbscan_min_points"]),
        dbscan_species_filter=sp_filter,
        max_heavy_particles=_nonneg_int(raw["max_heavy_particles"]),
        materials=_project_materials_options(raw.get("materials")),
        materials_pairs=[_project_materials_options(m) for m in pairs_raw],
    )


def _project_provenance_summary(raw):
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


def _project_caveats_summary(raw):
    if raw is None:
        return None
    _require(isinstance(raw, dict))
    _require(type(raw["canonical_fluctuations"]) is bool and type(raw["any_drift_significant"]) is bool)
    counts_raw = raw["drift_significant_counts"]
    _require(isinstance(counts_raw, dict))
    counts = {k: _nonneg_int(counts_raw[k]) for k in DRIFT_FIELDS}
    nc_reasons = raw.get("non_canonical_reasons", [])
    _require(isinstance(nc_reasons, list) and len(nc_reasons) <= 32)
    omitted_obs = raw.get("omitted_observables", [])
    _require(isinstance(omitted_obs, list) and len(omitted_obs) <= 32)
    omitted_reasons = raw.get("omitted_reasons", [])
    _require(isinstance(omitted_reasons, list) and len(omitted_reasons) <= 32)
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
    )


def _project_seed_summary(raw, seed):
    _require(isinstance(raw, dict))
    prov_raw = raw["provenance"]
    _require(isinstance(prov_raw, dict))
    _require(type(prov_raw["seed"]) is int and prov_raw["seed"] == seed)
    _require(prov_raw["backend"] in ("cpu", "gpu", "auto"))
    _require(_numeric(prov_raw["dt"]) and type(prov_raw["annealing"]) is bool)
    provenance = dict(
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

    caveats = _project_run_caveats(raw["caveats"])

    stats_raw = raw.get("statistics")
    statistics = None
    if stats_raw is not None:
        _require(isinstance(stats_raw, dict))
        _require(_numeric(stats_raw["equilibration_discard"]) and _numeric(stats_raw["number_density"]))
        _require(type(stats_raw["canonical_fluctuations"]) is bool)
        thermo_stats = None
        if stats_raw.get("thermo") is not None:
            ts_raw = stats_raw["thermo"]
            _require(isinstance(ts_raw, dict))
            cv = ts_raw.get("cv_per_particle")
            _require(cv is None or _numeric(cv))
            thermo_stats = {k: _project_series_stats(ts_raw[k]) for k in DRIFT_FIELDS}
            thermo_stats["ensemble"] = _short_str(ts_raw["ensemble"], 32)
            thermo_stats["cv_per_particle"] = cv
        statistics = dict(
            equilibration_discard=stats_raw["equilibration_discard"],
            number_density=stats_raw["number_density"],
            ensemble=_short_str(stats_raw["ensemble"], 32),
            canonical_fluctuations=stats_raw["canonical_fluctuations"],
            thermo=thermo_stats,
        )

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
    return dict(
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
        statistics=statistics,
    )


def _project_openmm(raw):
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


_project_qm_summary = _contract._validate_qm_summary


def _project_qm_record(raw: dict[str, Any], descriptor: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(raw, dict) and raw.get("schema") == QM_SCHEMA)
    tool = raw.get("tool")
    _require(isinstance(tool, str) and bool(QM_TOOL_RE.fullmatch(tool)) and tool == descriptor["tool"])
    script_sha = raw.get("script_sha256")
    _require(isinstance(script_sha, str) and bool(SHA256_RE.fullmatch(script_sha)))
    return dict(
        file=descriptor["file"],
        schema=QM_SCHEMA,
        tool=tool,
        label=descriptor["label"],
        seed=descriptor["seed"],
        condition=descriptor["condition"],
        script_sha256=script_sha,
        input=_project_qm_input(raw.get("input")),
        solver=_project_qm_solver(raw.get("solver")),
        summary=_project_qm_summary(raw.get("summary")),
    )


def _load_validated_qm_entries(
    directory: int, seeds: list[int], conditions: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    raw_manifest = _json(directory, "manifest.json")
    valid_conditions = {c["condition_index"] for c in conditions} if conditions else {0}
    return _validate_qm_results(
        raw_manifest.get("qm_results"),
        seeds,
        _check_regular_fd(directory),
        condition_indices=valid_conditions,
    )


def _linked_qm_results(
    directory: int, seeds: list[int], conditions: list[dict[str, Any]], seed: int, cond_idx: int | None = None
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
    condition: int | None = None,
    offset: int = 0,
    limit: int = 20,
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
        page = filtered[offset : offset + limit]
        results = [_project_qm_record(_json(directory, e["file"], MAX_JSON), e) for e in page]
        next_off = offset + limit if offset + limit < len(filtered) else None
        return dict(study=study, total=len(filtered), offset=offset, results=results, next_offset=next_off)


def _resolve_condition(conditions, condition):
    _require(len(conditions) >= 1)
    if condition is None:
        return conditions[0]
    _require(type(condition) is int and condition >= 0)
    matches = [c for c in conditions if c["condition_index"] == condition]
    _require(len(matches) == 1)
    return matches[0]


def _read_thermo_csv(directory, filename, offset, limit):
    with _read(directory, filename, MAX_CSV) as src:
        records = csv.reader((line for line in src if not line.startswith("#")), strict=True)
        keys = tuple(next(records, ()))
        _require(len(keys) >= 2 and len(set(keys)) == len(keys) and {"step", "time"}.issubset(keys))
        _require(all(k in THERMO or THERMO_SPECIES_COL_RE.fullmatch(k) for k in keys))
        rows = []
        for record in islice(records, offset, offset + limit + 1):
            row: dict[str, int | float] = {}
            for key, value in zip(keys, record, strict=True):
                _require(len(value) <= 64)
                if key.endswith("_count"):
                    _require(value.isascii() and value.isdigit())
                    x: int | float = int(value)
                else:
                    x = int(value) if value.isascii() and value.isdigit() else float(value)
                    _require(_numeric(x))
                row[key] = x
            rows.append(row)
        return rows[:limit], (offset + limit if len(rows) > limit else None)


def _parse_lab_sample_row(keys, record):
    row: dict[str, int | float | None] = {}
    int_cols = ("condition", "seed", "step", "centers", "fitted")
    for key, value in zip(keys, record, strict=True):
        _require(len(value) <= 64)
        if key in int_cols:
            _require(value.isascii() and value.isdigit())
            row[key] = int(value)
        elif key == "time":
            val = float(value)
            _require(_numeric(val))
            row[key] = val
        else:
            row[key] = _parse_optional_float(value)
    return row


def _read_lab_samples_curve(directory, cond_idx, seed, offset, limit):
    with _read(directory, "samples.csv", MAX_CSV) as src:
        records = csv.reader(src, strict=True)
        keys = tuple(next(records, ()))
        _require(
            len(keys) >= 4
            and len(set(keys)) == len(keys)
            and {"condition", "seed", "step", "time"}.issubset(keys)
            and all(COLUMN_RE.fullmatch(k) for k in keys)
        )
        cond_col = keys.index("condition")
        seed_col = keys.index("seed")
        matching = (
            rec
            for rec in records
            if len(rec) == len(keys)
            and rec[cond_col].isascii()
            and rec[cond_col].isdigit()
            and int(rec[cond_col]) == cond_idx
            and rec[seed_col].isascii()
            and rec[seed_col].isdigit()
            and int(rec[seed_col]) == seed
        )
        rows = [_parse_lab_sample_row(keys, rec) for rec in islice(matching, offset, offset + limit + 1)]
        return rows[:limit], (offset + limit if len(rows) > limit else None)


def _thermo_curve(root, study, seed, offset, limit, condition=None):
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if kind == "zao":
            raise _PublicError("thermo_curve is not supported for zao conformer bundles")
        _require(seed in meta["seeds"])
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            rows, next_offset = _read_thermo_csv(directory, f"seed-{seed}.csv", offset, limit)
            return dict(study=study, seed=seed, offset=offset, rows=rows, next_offset=next_offset)
        cond = _resolve_condition(conditions, condition)
        cond_idx = cond["condition_index"]
        if kind == "sweep":
            thermo_files = cond.get("thermo_files")
            if not thermo_files:
                return dict(
                    study=study,
                    study_kind="sweep",
                    condition=cond_idx,
                    seed=seed,
                    status="unavailable",
                    reason="thermo_files_missing",
                    message="This sweep bundle does not list per-seed thermo CSV files in manifest.json.",
                    rows=[],
                    next_offset=None,
                )
            tfile = thermo_files[meta["seeds"].index(seed)]
            rows, next_offset = _read_thermo_csv(directory, tfile, offset, limit)
            return dict(
                study=study,
                study_kind="sweep",
                condition=cond_idx,
                seed=seed,
                offset=offset,
                rows=rows,
                next_offset=next_offset,
            )
        if kind == "lab":
            rows, next_offset = _read_lab_samples_curve(directory, cond_idx, seed, offset, limit)
            return dict(
                study=study,
                study_kind="lab",
                condition=cond_idx,
                seed=seed,
                offset=offset,
                rows=rows,
                next_offset=next_offset,
            )
        raise ValueError("unsupported study_kind")


def _sign_test(positive, negative):
    """Two-sided binomial test of equal sign probabilities, excluding ties."""
    n = positive + negative
    if not n:
        return None
    term = tail = 1
    for i in range(1, min(positive, negative) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return min(1.0, (2 * tail) / (1 << n))


def _holm_bonferroni(p_values: list[float | None]) -> list[float | None]:
    """Step-down Holm-Bonferroni adjustment matching hive_analytics::holm_bonferroni."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p) and 0.0 <= p <= 1.0]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out


def _benjamini_hochberg_fdr(p_values: list[float | None]) -> list[float | None]:
    """Step-up Benjamini-Hochberg FDR adjustment matching hive_analytics::benjamini_hochberg_fdr."""
    out: list[float | None] = [None] * len(p_values)
    valid = [(i, p) for i, p in enumerate(p_values) if p is not None and math.isfinite(p) and 0.0 <= p <= 1.0]
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda item: (item[1], item[0]))
    running_min = 1.0
    for pos in range(m - 1, -1, -1):
        idx, p = valid[pos]
        rank = pos + 1
        q = min(1.0, p * m / rank)
        running_min = min(running_min, q)
        out[idx] = running_min
    return out


def _summarize_caveats(caveats_list: list[dict[str, Any] | None]) -> dict[str, Any]:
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
            for k in DRIFT_FIELDS:
                if drift[k]:
                    drift_counts[k] += 1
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
    if not cav["canonical_fluctuations"]:
        sets["non_canonical"].add(seed)
        reason = cav["non_canonical_reason"]
        reasons.append(f"non_canonical_fluctuations: {reason}" if reason else "non_canonical_fluctuations")
    drift = cav["drift_significant"]
    if drift is not None:
        flagged = [k for k in DRIFT_FIELDS if drift[k]]
        for k in flagged:
            drift_by_obs[k].add(seed)
        if flagged:
            sets["drift"].add(seed)
            reasons.append(f"drift_significant: {', '.join(flagged)}")
    if cav["omitted_observables"]:
        counters["omitted"] += 1
        sets["omitted"].add(seed)
        reasons.append(f"omitted_observables: {', '.join(cav['omitted_observables'])}")
    return reasons


def _aggregate_sweep_caveats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mirror crates/hive-app/src/paired_sweep.rs::aggregate_caveats."""
    summary = _summarize_caveats([r["caveats"] for r in runs])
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
        has_caveats=bool(flagged_runs),
        non_canonical_seeds=sorted(sets["non_canonical"]),
        drift_significant_seeds=sorted(sets["drift"]),
        drift_significant_by_observable={k: sorted(v) for k, v in drift_by_obs.items()},
        omitted_observables_count=counters["omitted"],
        omitted_observables_seeds=sorted(sets["omitted"]),
        missing_caveats_seeds=sorted(sets["missing"]),
        analytics_params_mismatch=counters["mismatch"] > 0,
        analytics_params_mismatch_count=counters["mismatch"],
        analytics_params_mismatch_seeds=sorted(sets["mismatch"]),
        flagged_runs=flagged_runs,
    )


def _paired_summary(pairs):
    deltas = [row["delta"] for row in pairs]
    positive = sum(d > 0 for d in deltas)
    negative = sum(d < 0 for d in deltas)
    deviation = statistics.stdev(deltas)
    _require(math.isfinite(deviation))
    p = _sign_test(positive, negative)
    return dict(
        n=len(pairs),
        mean_delta=statistics.mean(deltas),
        median_delta=statistics.median(deltas),
        sd_delta=deviation,
        sem_delta=deviation / math.sqrt(len(pairs)),
        positive=positive,
        negative=negative,
        ties=len(pairs) - positive - negative,
        sign_test_p=None if p == 0 else p,
        p_underflow=p == 0,
    )


def _curve(root, study, seed, suffix, offset, limit):
    _page(offset, limit)
    with _bundle(root, study) as (directory, meta):
        _require(meta["study_kind"] == "research")
        _require(seed in meta["seeds"])
        with _read(directory, f"seed-{seed}-{suffix}.csv", MAX_CSV) as src:
            records = csv.reader(src, strict=True)
            keys = tuple(next(records, ()))
            if suffix == "sk":
                _require(keys == SPECTRUM)
            else:
                _require(
                    keys
                    in (
                        ORDER + ("mean_abs_psi6", "global_psi6"),
                        ORDER + ("mean_q4", "global_q4", "mean_q6", "global_q6"),
                    )
                )
            rows = []
            for record in islice(records, offset, offset + limit + 1):
                row: dict[str, int | float | None] = {}
                for key, value in zip(keys, record, strict=True):
                    _require(len(value) <= 64)
                    if not value and suffix == "order" and key not in ORDER:
                        row[key] = None
                    else:
                        x = int(value) if value.isdigit() else float(value)
                        _require(_numeric(x))
                        row[key] = x
                if suffix == "order":
                    _require(row["dimensions"] == (2 if "global_psi6" in row else 3))
                    qfrac = row["qualified_fraction"]
                    _require(qfrac is not None and 0 <= qfrac <= 1)
                    _require(
                        all((row[k] is None) == (row["qualified_sites"] == 0) for k in keys[len(ORDER) :])
                    )
                rows.append(row)
            return dict(
                study=study,
                seed=seed,
                offset=offset,
                rows=rows[:limit],
                next_offset=offset + limit if len(rows) > limit else None,
            )


def _parse_lab_mode_row(record):
    row: dict[str, int | float] = {}
    for key, value in zip(LAB_MODES, record, strict=True):
        _require(len(value) <= 64)
        if key in ("condition", "seed", "step"):
            _require(value.isascii() and value.isdigit())
            row[key] = int(value)
        elif key in ("h", "k", "l"):
            _require(SIGNED_INT_RE.fullmatch(value))
            row[key] = int(value)
        else:
            x = float(value)
            _require(_numeric(x))
            row[key] = x
    return row


def _read_lab_modes_csv(directory, condition, seed, offset, limit):
    with _read(directory, "modes.csv", MAX_CSV) as src:
        records = csv.reader(src, strict=True)
        keys = tuple(next(records, ()))
        _require(keys == LAB_MODES)

        def _matches(rec):
            if len(rec) != len(LAB_MODES):
                return False
            if condition is not None:
                _require(rec[0].isascii() and rec[0].isdigit())
                if int(rec[0]) != condition:
                    return False
            if seed is not None:
                _require(rec[1].isascii() and rec[1].isdigit())
                if int(rec[1]) != seed:
                    return False
            return True

        filtered = (rec for rec in records if _matches(rec))
        rows = [_parse_lab_mode_row(rec) for rec in islice(filtered, offset, offset + limit + 1)]
        return rows[:limit], (offset + limit if len(rows) > limit else None)


def structure_factor_data(root, study, seed=None, offset=0, limit=20, condition=None):
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            _require(seed is not None and seed in meta["seeds"])
            return _curve(root, study, seed, "sk", offset, limit)
        if kind == "lab":
            if condition is not None:
                _resolve_condition(conditions, condition)
            if seed is not None:
                _require(seed in meta["seeds"])
            try:
                os.stat("modes.csv", dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return dict(
                    study=study,
                    study_kind="lab",
                    status="unavailable",
                    reason="modes_csv_missing",
                    message="This lab bundle does not contain modes.csv.",
                    rows=[],
                    next_offset=None,
                )
            rows, next_offset = _read_lab_modes_csv(directory, condition, seed, offset, limit)
            return dict(
                study=study,
                study_kind="lab",
                condition=condition,
                seed=seed,
                offset=offset,
                rows=rows,
                next_offset=next_offset,
            )
        return dict(
            study=study,
            study_kind=kind,
            status="unavailable",
            reason="structure_factor_not_exported",
            message=(
                f"{kind!r} bundles do not export per-seed structure-factor CSV curves. "
                "Use `study_conditions` or `seed_summary` for sweep observables, "
                "or run a `research` or `lab` study."
            ),
            rows=[],
            next_offset=None,
        )


def order_curve_data(root, study, seed, offset=0, limit=20):
    _page(offset, limit)
    with _bundle_context(root, study) as (_, meta, _):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            return _curve(root, study, seed, "order", offset, limit)
        return dict(
            study=study,
            study_kind=kind,
            status="unavailable",
            reason="order_artifacts_unavailable",
            message=(
                f"{kind!r} bundles do not include legacy bond-order curves (`seed-{{seed}}-order.csv`). "
                "Run a `research` study with `tools/research.py` to generate bond-order time series."
            ),
            rows=[],
            next_offset=None,
        )


def list_studies_data(root, offset=0, limit=10):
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


def _parse_observable_entry(obs, seeds):
    _require(isinstance(obs, dict))
    source = obs.get("source", "thermo")
    _require(source in ("thermo", "order"))
    suffix = "-order.csv" if source == "order" else ".csv"
    return source, _parse_observable_diag(obs, seeds, suffix)


def _parse_observables_map(raw_obs, seeds):
    observables = {}
    for name, obs in raw_obs.items():
        _require(isinstance(name, str) and COLUMN_RE.fullmatch(name))
        source, parsed = _parse_observable_entry(obs, seeds)
        observables[name] = dict(source=source, **parsed)
    return observables


def sampling_diagnostics_data(root, study, column=None):  # noqa: C901 - legacy function predating C901 gate
    if column is not None and not COLUMN_RE.fullmatch(column):
        raise ValueError("invalid observable column name")
    with _bundle(root, study) as (directory, meta):
        if meta["schema"] == "hive-research/1":
            data = _json(directory, "diagnostics.json")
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
                    return dict(
                        study=study,
                        **parsed,
                        sk_start_step=sk_start,
                        sk_window_mode=sk_mode,
                        warnings=bundle_warnings,
                    )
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

        # hive-study/2
        if not meta["diagnostics_available"]:
            return dict(
                study=study,
                study_kind=meta["study_kind"],
                status="unavailable",
                reason="diagnostics_not_run",
                message="Run `python tools/research.py diagnose <study_dir>` to attach PyMBAR and R-hat diagnostics.",
                conditions=[],
            )

        data = _json(directory, "diagnostics.json")
        _require(data.get("schema") == "hive-diagnostics/2")
        _require(isinstance(data.get("column"), str) and COLUMN_RE.fullmatch(data["column"]))
        _require(type(data.get("detect")) is bool)
        has_sk_start = "sk_start_step" in data
        sk_start = data.get("sk_start_step")
        _require(sk_start is None or (type(sk_start) is int and 0 <= sk_start < 2**64))
        has_sk_mode = "sk_window_mode" in data
        sk_mode = data.get("sk_window_mode")
        _require(sk_mode is None or sk_mode in ("auto", "manual"))
        has_warnings = "warnings" in data
        bundle_warnings = _warnings_list(data["warnings"]) if has_warnings else None
        raw_obs = data.get("observables")
        _require(raw_obs is None or isinstance(raw_obs, dict))

        raw_conds = data.get("conditions")
        _require(isinstance(raw_conds, list) and len(raw_conds) == meta["condition_count"])
        conditions = []
        run_fields = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
        rep_fields = ("count", "common_start_step", "common_n", "rhat", "rhat_bulk", "rhat_folded")
        for cond in raw_conds:
            _require(isinstance(cond, dict))
            idx = cond.get("condition_index")
            _require(type(idx) is int and idx >= 0)
            params = _validate_params(cond.get("params", {}))
            raw_runs = cond.get("runs")
            _require(isinstance(raw_runs, list) and len(raw_runs) == len(meta["seeds"]))
            runs = []
            for seed, row in zip(meta["seeds"], raw_runs, strict=True):
                _require(row.get("seed") == seed)
                runs.append(dict(seed=seed, **_diagnostic(row, run_fields)))
            checks = cond.get("replicas")
            _require((checks is None) == (len(runs) == 1))
            if checks is not None:
                checks = _diagnostic(checks, rep_fields)
            conditions.append(dict(condition_index=idx, params=params, runs=runs, replicas=checks))
        engine = data.get("engine")
        if engine is not None:
            _require(engine in ("native", "pymbar"))

        extra_meta: dict[str, Any] = {}
        if has_sk_start:
            extra_meta["sk_start_step"] = sk_start
        if has_sk_mode:
            extra_meta["sk_window_mode"] = sk_mode
        if has_warnings:
            extra_meta["warnings"] = bundle_warnings

        if column is not None:
            if raw_obs is not None and column in raw_obs:
                _require(len(conditions) == 1)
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
                        )
                    ],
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
                conditions=conditions,
                **extra_meta,
            )

        result: dict[str, Any] = dict(
            study=study,
            study_kind=meta["study_kind"],
            status="available",
            column=data["column"],
            detect=data["detect"],
            engine=engine,
            conditions=conditions,
            **extra_meta,
        )
        if raw_obs is not None:
            result["observables"] = _parse_observables_map(raw_obs, meta["seeds"])
        return result


def _parse_optional_float(raw):
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 64)
    val = float(raw)
    _require(math.isfinite(val))
    return val


def _parse_optional_prob(raw):
    val = _parse_optional_float(raw)
    if val is not None:
        _require(0.0 <= val <= 1.0)
    return val


def _parse_optional_int(raw):
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 32 and raw.isascii() and raw.isdigit())
    return int(raw)


def _parse_optional_bool(raw):
    if raw is None or raw == "":
        return None
    _require(raw in ("true", "false"))
    return raw == "true"


def _parse_optional_lab_warnings(raw):
    if raw is None:
        return None
    _require(isinstance(raw, str) and len(raw) <= 1024)
    if raw == "":
        return []
    parts = raw.split(";")
    _require(len(parts) <= 32 and all(LAB_WARNING_RE.fullmatch(p) for p in parts))
    return parts


def _sanitize_observables(obs):
    _require(isinstance(obs, dict))
    clean = {}
    for key, stats_obj in obs.items():
        _require(isinstance(key, str) and 1 <= len(key) <= 128)
        _require(isinstance(stats_obj, dict))
        entry = {}
        for sk, sv in stats_obj.items():
            if sk in ("std", "sem"):
                _require(sv is None or _numeric(sv))
                entry[sk] = sv
            elif sk in ("mean", "min", "max", "n"):
                _require(_numeric(sv))
                entry[sk] = sv
        clean[key] = entry
    return clean


def _parse_sweep_conditions(directory):
    summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
    raw_conds = summary.get("conditions")
    _require(isinstance(raw_conds, list) and 1 <= len(raw_conds) <= MAX_CONDITIONS)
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


def _parse_lab_summary_row(row):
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


def _parse_lab_summary_csv(directory, manifest_conds, default_seeds):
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
            metric_name = row["metric"]
            _require(isinstance(metric_name, str) and METRIC_RE.fullmatch(metric_name))
            n_seeds = _parse_optional_int(row["seeds"])
            _require(n_seeds is not None)
            seeds_by_cond[idx] = n_seeds
            parsed = _parse_lab_summary_row(row)
            obs_by_cond[idx][metric_name] = parsed
            meta_by_cond[idx] = dict(
                baseline_condition=parsed["baseline_condition"],
                equilibrated=parsed["equilibrated"],
                equilibration_warnings=parsed["equilibration_warnings"],
            )
    return obs_by_cond, seeds_by_cond, meta_by_cond


def study_conditions_data(root, study, offset=0, limit=20):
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


def _extract_metric(result, metric):
    value = result
    for key in metric.split("."):
        _require(isinstance(value, dict) and key in value)
        value = value[key]
    _require(_numeric(value))
    return float(value)


def _sweep_condition_data(directory, summary, index, metrics):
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
        result = _json(directory, filename, MAX_JSON)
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
        runs.append(dict(condition_index=index, seed=seed, file=filename, caveats=cav, analytics_params=ap))
    _require(seen_seeds == set(summary["seeds"]))
    runs.sort(key=lambda r: r["seed"])
    return dict(params=params, values=values, runs=runs)


def _lab_drift_seeds_from_study(study_json, cond_indices):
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


def _aggregate_lab_caveats(cond_indices, meta_by_cond, study_json):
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
    drift_seeds = _lab_drift_seeds_from_study(study_json, cond_indices)
    all_eq = all(eq_flags) if eq_flags else None
    return dict(
        has_caveats=bool(flagged or drift_seeds),
        all_equilibrated=all_eq,
        unequilibrated_conditions=unequilibrated,
        equilibration_warnings=sorted(warnings_set),
        drift_significant_seeds=drift_seeds,
        flagged_conditions=flagged,
    )


def _lab_conditions_data(directory, manifest_conds, seeds, indices, metrics):
    by_idx = {c["condition_index"]: c for c in manifest_conds}
    for idx in indices:
        _require(idx in by_idx)
    needed = set(indices)
    per_cond: dict[int, dict[str, dict[int, list[float]]]] = {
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
            for m in metrics:
                raw_val = row[m]
                _require(raw_val != "" and len(raw_val) <= 64)
                val = float(raw_val)
                _require(math.isfinite(val))
                per_cond[cidx][m][seed].append(val)
    result: dict[int, dict[str, Any]] = {}
    for idx in needed:
        means: dict[str, dict[int, float]] = {}
        for m in metrics:
            lengths = {len(vals) for vals in per_cond[idx][m].values()}
            _require(len(lengths) == 1 and next(iter(lengths)) > 0)
            means[m] = {s: statistics.mean(vals) for s, vals in per_cond[idx][m].items()}
        result[idx] = dict(params=by_idx[idx]["params"], values=means)
    _, _, meta_by_cond = _parse_lab_summary_csv(directory, manifest_conds, len(seeds))
    study_json = _json(directory, "study.json", MAX_STUDY_JSON)
    return result, meta_by_cond, study_json


def _validate_paired_candidates(baseline, candidate, candidates, all_conditions):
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


def _validate_paired_metrics(metric, metrics):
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


def _validate_paired_inputs(baseline, candidate, metric, candidates, all_conditions, metrics, p_adjust):
    if type(baseline) is not int or baseline < 0:
        raise ValueError("baseline must be a nonnegative integer")
    if type(all_conditions) is not bool:
        raise ValueError("all_conditions must be a boolean")
    if p_adjust not in ("holm", "bh"):
        raise ValueError("p_adjust must be 'holm' or 'bh'")
    cand_list = _validate_paired_candidates(baseline, candidate, candidates, all_conditions)
    metric_list = _validate_paired_metrics(metric, metrics)
    return cand_list, metric_list


def _resolve_all_candidates(all_indices, baseline):
    cands = sorted({idx for idx in all_indices if idx != baseline})
    _require(len(cands) >= 1)
    return cands


def _build_pairs(seeds, a_vals, b_vals):
    pairs = [
        dict(seed=s, baseline=a_vals[s], candidate=b_vals[s], delta=b_vals[s] - a_vals[s]) for s in seeds
    ]
    _require(all(math.isfinite(row["delta"]) for row in pairs))
    return pairs


def _build_batch_report(
    study, kind, steps, baseline, base_params, cand_list, metric_list, pending, overall_caveats, p_adjust
):
    raw_ps = [0.0 if item["summary"]["p_underflow"] else item["summary"]["sign_test_p"] for item in pending]
    holm_ps = _holm_bonferroni(raw_ps)
    bh_ps = _benjamini_hochberg_fdr(raw_ps)
    comparisons = []
    for i, item in enumerate(pending):
        selected = holm_ps[i] if p_adjust == "holm" else bh_ps[i]
        summary = dict(
            item["summary"],
            sign_test_p_adjusted=selected,
            sign_test_p_holm=holm_ps[i],
            sign_test_p_bh=bh_ps[i],
        )
        comparisons.append(
            dict(
                metric=item["metric"],
                steps=steps,
                baseline_condition=baseline,
                candidate_condition=item["candidate_condition"],
                baseline_params=base_params,
                candidate_params=item["candidate_params"],
                summary=summary,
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
        caveats=overall_caveats,
        comparisons=comparisons,
    )


def _load_paired_bundle_data(
    directory, kind, seeds, manifest_conds, baseline, cand_list, all_conditions, metric_list
):
    if kind == "sweep":
        summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
        _require(_validate_seeds(summary.get("seeds")) == seeds)
        resolved = (
            _resolve_all_candidates([c["condition_index"] for c in summary["conditions"]], baseline)
            if all_conditions
            else cand_list
        )
        base_data = _sweep_condition_data(directory, summary, baseline, metric_list)
        cand_data = {idx: _sweep_condition_data(directory, summary, idx, metric_list) for idx in resolved}
        pair_cav = {
            idx: _aggregate_sweep_caveats([*base_data["runs"], *cand_data[idx]["runs"]]) for idx in resolved
        }
        all_runs = list(base_data["runs"])
        for idx in resolved:
            all_runs.extend(cand_data[idx]["runs"])
        overall_cav = _aggregate_sweep_caveats(all_runs)
        return resolved, base_data, cand_data, pair_cav, overall_cav

    if kind == "lab":
        resolved = (
            _resolve_all_candidates([c["condition_index"] for c in manifest_conds], baseline)
            if all_conditions
            else cand_list
        )
        all_data, meta_by_cond, study_json = _lab_conditions_data(
            directory, manifest_conds, seeds, [baseline, *resolved], metric_list
        )
        base_data = all_data[baseline]
        cand_data = {idx: all_data[idx] for idx in resolved}
        pair_cav = {
            idx: _aggregate_lab_caveats([baseline, idx], meta_by_cond, study_json) for idx in resolved
        }
        overall_cav = _aggregate_lab_caveats([baseline, *resolved], meta_by_cond, study_json)
        return resolved, base_data, cand_data, pair_cav, overall_cav

    raise ValueError("paired_comparison requires a multi-condition sweep or lab study")


def paired_comparison_data(
    root,
    study,
    baseline,
    candidate=None,
    metric=None,
    *,
    candidates=None,
    all_conditions=False,
    metrics=None,
    p_adjust="holm",
):
    cand_list, metric_list = _validate_paired_inputs(
        baseline, candidate, metric, candidates, all_conditions, metrics, p_adjust
    )
    with _bundle_context(root, study) as (directory, meta, manifest_conds):
        kind = meta["study_kind"]
        if kind not in ("sweep", "lab"):
            raise _PublicError("paired_comparison requires a multi-condition sweep or lab study")
        seeds = meta["seeds"]
        _require(len(seeds) >= 2)
        resolved, base_data, cand_data, pair_cav, overall_cav = _load_paired_bundle_data(
            directory, kind, seeds, manifest_conds, baseline, cand_list, all_conditions, metric_list
        )
        sorted_seeds = sorted(seeds)
        is_batch = all_conditions or len(resolved) > 1 or len(metric_list) > 1
        if not is_batch:
            cidx = resolved[0]
            m = metric_list[0]
            pairs = _build_pairs(sorted_seeds, base_data["values"][m], cand_data[cidx]["values"][m])
            return dict(
                study=study,
                study_kind=kind,
                metric=m,
                steps=meta["steps"],
                baseline_condition=baseline,
                candidate_condition=cidx,
                baseline_params=base_data["params"],
                candidate_params=cand_data[cidx]["params"],
                summary=_paired_summary(pairs),
                pairs=pairs,
                caveats=pair_cav[cidx],
            )
        pending = []
        for cidx in resolved:
            for m in metric_list:
                pairs = _build_pairs(sorted_seeds, base_data["values"][m], cand_data[cidx]["values"][m])
                pending.append(
                    dict(
                        metric=m,
                        candidate_condition=cidx,
                        candidate_params=cand_data[cidx]["params"],
                        summary=_paired_summary(pairs),
                        pairs=pairs,
                        caveats=pair_cav[cidx],
                    )
                )
        return _build_batch_report(
            study,
            kind,
            meta["steps"],
            baseline,
            base_data["params"],
            resolved,
            metric_list,
            pending,
            overall_cav,
            p_adjust,
        )


def _zao_opt_int(raw, key, *, minimum=0, maximum=2**64 - 1):
    val = raw.get(key)
    if val is None:
        return None
    _require(type(val) is int and minimum <= val <= maximum)
    return val


def _project_zao_molecule(raw):
    _require(isinstance(raw, dict) and raw.get("schema") == "particle-dance/zao-1")
    canonical = raw.get("canonical")
    _require(isinstance(canonical, str) and 1 <= len(canonical) <= 4096)
    method = raw.get("method")
    _require(method is None or method in ("MMFF94s", "UFF"))
    coords = raw.get("coordinates")
    _require(coords is None or coords == "angstrom")
    energy_unit = raw.get("energy_unit")
    _require(energy_unit is None or energy_unit == "kcal/mol")
    return dict(
        schema="particle-dance/zao-1",
        version=_opt_str(raw.get("version"), 64),
        source=_opt_str(raw.get("source"), 64),
        smiles=_opt_str(raw.get("smiles"), 2048),
        canonical=canonical,
        atoms=_zao_opt_int(raw, "atoms", minimum=1, maximum=100_000),
        requested=_zao_opt_int(raw, "requested", minimum=1, maximum=100),
        conformers=_zao_opt_int(raw, "conformers", minimum=1, maximum=99),
        coordinates=coords,
        method=method,
        energy_unit=energy_unit,
        seed=_zao_opt_int(raw, "seed", minimum=0),
        unspecified_stereo=_zao_opt_int(raw, "unspecified_stereo", minimum=0, maximum=100_000),
        embedding_dimensions=_zao_opt_int(raw, "embedding_dimensions", minimum=1, maximum=65_536),
        embedding_input=_opt_str(raw.get("embedding_input"), 128),
    )


def _parse_zao_bool(raw_val):
    lowered = raw_val.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError("invalid boolean value in energies.csv")


def _parse_zao_energies(directory, expected_count):
    rows = []
    with _read(directory, "energies.csv", MAX_CSV) as src:
        reader = csv.reader(src, strict=True)
        header = tuple(next(reader, ()))
        _require(header == ("conformer", "energy_kcal_mol", "relative_kcal_mol", "converged"))
        for expected_idx, record in enumerate(reader, start=1):
            _require(len(record) == 4 and all(len(v) <= 64 for v in record))
            _require(record[0].isascii() and record[0].isdigit())
            conf_id = int(record[0])
            _require(conf_id == expected_idx)
            energy = float(record[1])
            rel = float(record[2])
            _require(math.isfinite(energy) and math.isfinite(rel) and rel >= 0.0)
            rows.append(
                dict(
                    conformer=conf_id,
                    energy_kcal_mol=energy,
                    relative_kcal_mol=rel,
                    converged=_parse_zao_bool(record[3]),
                )
            )
    _require(len(rows) >= 1)
    if expected_count is not None:
        _require(len(rows) == expected_count)
    return rows


def _parse_zao_embedding_meta(directory):
    try:
        os.stat("embedding.csv", dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return dict(available=False, dimensions=None)
    count = 0
    with _read(directory, "embedding.csv", MAX_CSV) as src:
        reader = csv.reader(src, strict=True)
        header = tuple(next(reader, ()))
        _require(header == ("dimension", "value"))
        for record in reader:
            _require(len(record) == 2 and all(len(v) <= 64 for v in record))
            _require(COLUMN_RE.fullmatch(record[0]))
            val = float(record[1])
            _require(math.isfinite(val))
            count += 1
    _require(count >= 1)
    return dict(available=True, dimensions=count)


def zao_conformer_summary_data(root, study):
    with _bundle(root, study) as (directory, meta):
        if meta["study_kind"] != "zao":
            raise _PublicError("zao_conformer_summary requires a zao study")
        molecule = _project_zao_molecule(_json(directory, "molecule.json", MAX_JSON))
        conformers = _parse_zao_energies(directory, molecule.get("conformers"))
        embedding = _parse_zao_embedding_meta(directory)
        if molecule.get("embedding_dimensions") is not None:
            _require(embedding["available"] and embedding["dimensions"] == molecule["embedding_dimensions"])
        return dict(
            study=study,
            study_kind="zao",
            units=meta.get("units"),
            length_unit=meta.get("length_unit"),
            energy_unit=meta.get("energy_unit"),
            molecule=molecule,
            conformers=conformers,
            embedding=embedding,
        )


def _project_lab_seed_equilibration(raw):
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


def _extract_lab_study_seed_info(study_json, cond_idx, seed):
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


def _read_lab_seed_means(directory, cond_idx, seed):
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


def seed_summary_data(root, study, seed, condition=None):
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
            linked_qm = _linked_qm_results(directory, meta["seeds"], conditions, seed)
            return dict(study=study, seed=seed, **summary, openmm=openmm, qm_results=linked_qm)
        cond = _resolve_condition(conditions, condition)
        cond_idx = cond["condition_index"]
        linked_qm = _linked_qm_results(directory, meta["seeds"], conditions, seed, cond_idx)
        base = dict(study=study, study_kind=kind, condition=cond_idx, params=cond["params"], seed=seed)
        base["qm_results"] = linked_qm
        if kind == "sweep":
            run_files = cond.get("run_files")
            _require(run_files is not None)
            rfile = run_files[meta["seeds"].index(seed)]
            return {**base, **_project_seed_summary(_json(directory, rfile, MAX_JSON), seed)}
        if kind == "lab":
            study_json = _json(directory, "study.json", MAX_STUDY_JSON)
            eq_info, frames_info = _extract_lab_study_seed_info(study_json, cond_idx, seed)
            samples_count, metric_means = _read_lab_seed_means(directory, cond_idx, seed)
            return dict(
                **base,
                samples_count=samples_count,
                equilibration=eq_info,
                frames=frames_info,
                metric_means=metric_means,
            )
        raise ValueError("unsupported study_kind")


def _parse_order_summary_v1(study, data, seeds):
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


def order_summary_data(root, study):
    with _bundle_context(root, study) as (directory, meta, _):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            if meta["schema"] == SCHEMA_V2 and not meta["diagnostics_available"]:
                return dict(
                    study=study,
                    study_kind="research",
                    status="unavailable",
                    reason="diagnostics_not_run",
                    message=(
                        "Run `python tools/research.py diagnose <study_dir>` to attach bond-order diagnostics."
                    ),
                    dimensions=None,
                    observables=None,
                )
            data = _json(directory, "diagnostics.json")
            return _parse_order_summary_v1(study, data, meta["seeds"])
        return dict(
            study=study,
            study_kind=kind,
            status="unavailable",
            reason="order_artifacts_unavailable",
            message=(
                f"{kind!r} bundles do not include legacy bond-order diagnostics (`seed-{{seed}}-order.csv`). "
                "Run a `research` study with `tools/research.py` to generate bond-order summaries."
            ),
            dimensions=None,
            observables=None,
        )


def server(root):  # noqa: C901 - legacy function predating C901 gate
    # https://pypi.org/project/mcp/1.30.0/ (FastMCP v1)
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    mcp = FastMCP("Particle/Dance Research", log_level="WARNING")

    @mcp.tool(annotations=read_only)
    def list_studies(offset: int = 0, limit: int = 10) -> dict[str, object]:
        """List research, sweep, lab, and zao studies with seeds, kind, units, and OpenMM status. Limit 1..50."""
        return list_studies_data(root, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def sampling_diagnostics(study: str, column: str | None = None) -> dict[str, object]:
        """Return per-seed or per-condition sampling errors and replica checks, or unavailable status."""
        return sampling_diagnostics_data(root, study, column=column)

    @mcp.tool(annotations=read_only)
    def study_conditions(study: str, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Return paginated condition parameters, rigor metadata, and observable summaries. Limit 1..50."""
        return study_conditions_data(root, study, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def paired_comparison(
        study: str,
        baseline: int,
        candidate: int | None = None,
        metric: str | None = None,
        candidates: list[int] | None = None,
        all_conditions: bool = False,
        metrics: list[str] | None = None,
        p_adjust: str = "holm",
    ) -> dict[str, object]:
        """Compare conditions by matched seed with sign test, Holm/BH adjustments, and aggregated caveats."""
        return paired_comparison_data(
            root,
            study,
            baseline,
            candidate,
            metric,
            candidates=candidates,
            all_conditions=all_conditions,
            metrics=metrics,
            p_adjust=p_adjust,
        )

    @mcp.tool(annotations=read_only)
    def thermo_curve(
        study: str, seed: int, offset: int = 0, limit: int = 20, condition: int | None = None
    ) -> dict[str, object]:
        """Read thermodynamic time-series rows for research, sweep, or lab bundles. Limit 1..50."""
        return _thermo_curve(root, study, seed, offset, limit, condition=condition)

    @mcp.tool(annotations=read_only)
    def seed_summary(study: str, seed: int, condition: int | None = None) -> dict[str, object]:
        """Read allowlisted provenance, summary stats, caveats, or lab equilibration for one seed."""
        return seed_summary_data(root, study, seed, condition=condition)

    @mcp.tool(annotations=read_only)
    def qm_results(
        study: str,
        tool: str | None = None,
        seed: int | None = None,
        condition: int | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> dict[str, object]:
        """Read validated, paginated hive-qm/1 records attached to a study bundle. Limit 1..50."""
        return qm_results_data(
            root, study, tool=tool, seed=seed, condition=condition, offset=offset, limit=limit
        )

    @mcp.tool(annotations=read_only)
    def order_summary(study: str) -> dict[str, object]:
        """Read post-t0 bond-order ensemble summary from diagnostics.json, or unavailable status."""
        return order_summary_data(root, study)

    @mcp.tool(annotations=read_only)
    def order_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read local and global bond order versus step, or unavailable status on native bundles. Limit 1..50."""
        return order_curve_data(root, study, seed, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def structure_factor(
        study: str,
        seed: int | None = None,
        offset: int = 0,
        limit: int = 20,
        condition: int | None = None,
    ) -> dict[str, object]:
        """Read S(k) shells for research bundles, modes.csv for lab bundles, or unavailable status. Limit 1..50."""
        return structure_factor_data(root, study, seed=seed, offset=offset, limit=limit, condition=condition)

    @mcp.tool(annotations=read_only)
    def zao_conformer_summary(study: str) -> dict[str, object]:
        """Read allowlisted ZAO molecule metadata, ranked conformer energies, and embedding dimensions."""
        return zao_conformer_summary_data(root, study)

    return mcp


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True, help="dedicated parent of result bundles")
    args = cli.parse_args()
    try:
        with _directory(args.root) as root_fd:
            server(root_fd).run(transport="stdio")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
