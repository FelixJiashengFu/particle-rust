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
LAB_INT_COLS = frozenset({"condition", "seed", "step", "centers", "fitted"})
SUPPORTED_TOOLS_BY_KIND: dict[str, tuple[str, ...]] = {
    "research": (
        "list_studies",
        "study_conditions",
        "sampling_diagnostics",
        "thermo_curve",
        "seed_summary",
        "qm_results",
        "order_summary",
        "order_curve",
        "structure_factor",
    ),
    "sweep": (
        "list_studies",
        "study_conditions",
        "paired_comparison",
        "sampling_diagnostics",
        "thermo_curve",
        "seed_summary",
        "qm_results",
    ),
    "lab": (
        "list_studies",
        "study_conditions",
        "paired_comparison",
        "sampling_diagnostics",
        "thermo_curve",
        "qm_results",
    ),
    "zao": (
        "list_studies",
        "study_conditions",
        "sampling_diagnostics",
        "qm_results",
        "zao_conformer_summary",
    ),
}
STUDY_NAME_RE = re.compile(r"[\w-][\w .-]{0,127}")
METRIC_RE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
COLUMN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
THERMO_SPECIES_COL_RE = re.compile(r"(?![=+\-@])(?:(?![\"',])[\x21-\x7e]){1,64}_(?:msqv|count)")


class _PublicError(ValueError):
    """Static, path-free error message safe to surface outside _bundle."""


def _require(condition):
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


def _unavailable_tool(study, study_kind, tool, reason, message):
    return dict(
        study=study,
        study_kind=study_kind,
        tool=tool,
        status="unavailable",
        reason=reason,
        message=message,
        supported_tools=list(SUPPORTED_TOOLS_BY_KIND[study_kind]),
    )


def _validate_condition_arg(condition):
    if condition is not None and (type(condition) is not int or not 0 <= condition < 1_000_000):
        raise ValueError("condition must be a nonnegative integer")


def _load_v2_conditions(directory):
    raw_manifest = _json(directory, "manifest.json")
    _, conditions = _validate_v2(directory, raw_manifest)
    return conditions


def _resolve_condition_entry(conditions, condition):
    if condition is None:
        if len(conditions) == 1:
            condition = 0
        else:
            raise _PublicError("condition is required for multi-condition studies")
    matches = [c for c in conditions if c["condition_index"] == condition]
    _require(len(matches) == 1)
    return matches[0]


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
def _bundle(root, study):
    if not isinstance(study, str) or not STUDY_NAME_RE.fullmatch(study):
        raise ValueError("expected a single study name from list_studies")
    try:
        with _directory(study, root) as directory:
            raw = _json(directory, "manifest.json")
            schema = raw.get("schema")
            if schema == SCHEMA_V1:
                meta = _validate_v1(directory, raw)
                yield directory, meta
            elif schema == SCHEMA_V2:
                meta, _ = _validate_v2(directory, raw)
                yield directory, meta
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

    cav_raw = raw["caveats"]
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
    caveats = dict(
        canonical_fluctuations=cav_raw["canonical_fluctuations"],
        non_canonical_reason=_opt_str(cav_raw.get("non_canonical_reason"), 256),
        drift_significant=drift,
        omitted_reason=_opt_str(cav_raw.get("omitted_reason"), 256),
        omitted_observables=omitted,
    )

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
    for int_key in ("step", "seed"):
        if int_key in raw_input and raw_input[int_key] is not None:
            val = raw_input[int_key]
            _require(type(val) is int and 0 <= val < 2**64)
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
    return {
        "file": descriptor["file"],
        "schema": QM_SCHEMA,
        "tool": tool,
        "label": descriptor["label"],
        "seed": descriptor["seed"],
        "script_sha256": script_sha,
        "input": _project_qm_input(raw.get("input")),
        "solver": _project_qm_solver(raw.get("solver")),
        "summary": _project_qm_summary(raw.get("summary")),
    }


def _load_validated_qm_entries(directory: int, seeds: list[int]) -> list[dict[str, Any]]:
    raw_manifest = _json(directory, "manifest.json")
    return _validate_qm_results(raw_manifest.get("qm_results"), seeds, _check_regular_fd(directory))


def qm_results_data(
    root: int,
    study: str,
    tool: str | None = None,
    seed: int | None = None,
    offset: int = 0,
    limit: int = 20,
) -> dict[str, Any]:
    _page(offset, limit)
    if tool is not None and (not isinstance(tool, str) or not QM_TOOL_RE.fullmatch(tool)):
        raise ValueError("invalid QM tool name")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("invalid seed")
    with _bundle(root, study) as (directory, meta):
        if seed is not None:
            _require(seed in meta["seeds"])
        entries = _load_validated_qm_entries(directory, meta["seeds"])
        filtered = [
            entry
            for entry in entries
            if (tool is None or entry["tool"] == tool) and (seed is None or entry["seed"] == seed)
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


def _parse_lab_cell(key, value):
    _require(len(value) <= 64)
    if key in LAB_INT_COLS:
        _require(value.isascii() and value.isdigit())
        return int(value)
    if value == "":
        return None
    x: int | float = int(value) if value.isascii() and value.isdigit() else float(value)
    _require(_numeric(x))
    return x


def _read_lab_samples_csv(directory, cond_idx, seed, offset, limit):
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

        def _matching():
            for record in records:
                _require(len(record) == len(keys))
                raw_cond = record[cond_col]
                raw_seed = record[seed_col]
                _require(raw_cond.isascii() and raw_cond.isdigit())
                _require(raw_seed.isascii() and raw_seed.isdigit())
                if int(raw_cond) == cond_idx and int(raw_seed) == seed:
                    yield record

        rows = []
        for record in islice(_matching(), offset, offset + limit + 1):
            rows.append({key: _parse_lab_cell(key, val) for key, val in zip(keys, record, strict=True)})
        return rows[:limit], (offset + limit if len(rows) > limit else None)


def _thermo_curve(root, study, seed, offset, limit, condition=None):
    _page(offset, limit)
    _validate_condition_arg(condition)
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind == "zao":
            return _unavailable_tool(
                study,
                kind,
                "thermo_curve",
                "unsupported_study_kind",
                "thermo_curve is not available for zao conformer bundles; use list_studies, study_conditions, qm_results, or zao_conformer_summary.",
            )
        if kind == "research":
            _require(condition in (None, 0))
            _require(seed in meta["seeds"])
            rows, next_offset = _read_thermo_csv(directory, f"seed-{seed}.csv", offset, limit)
            return dict(study=study, seed=seed, offset=offset, rows=rows, next_offset=next_offset)
        if kind == "sweep":
            cond = _resolve_condition_entry(_load_v2_conditions(directory), condition)
            _require(seed in meta["seeds"])
            seed_idx = meta["seeds"].index(seed)
            cond_idx = cond["condition_index"]
            thermo_files = cond["thermo_files"]
            _require(thermo_files is not None)
            thermo_file = thermo_files[seed_idx]
            _require(thermo_file == f"run_c{cond_idx:03}_s{seed}_thermo.csv")
            rows, next_offset = _read_thermo_csv(directory, thermo_file, offset, limit)
            return dict(
                study=study,
                study_kind=kind,
                condition=cond_idx,
                seed=seed,
                offset=offset,
                rows=rows,
                next_offset=next_offset,
            )
        if kind == "lab":
            cond = _resolve_condition_entry(_load_v2_conditions(directory), condition)
            _require(seed in meta["seeds"])
            cond_idx = cond["condition_index"]
            rows, next_offset = _read_lab_samples_csv(directory, cond_idx, seed, offset, limit)
            return dict(
                study=study,
                study_kind=kind,
                condition=cond_idx,
                seed=seed,
                offset=offset,
                rows=rows,
                next_offset=next_offset,
            )
        raise ValueError("unsupported study_kind")


def seed_summary_data(root, study, seed, condition=None):
    _validate_condition_arg(condition)
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind in ("lab", "zao"):
            return _unavailable_tool(
                study,
                kind,
                "seed_summary",
                "unsupported_study_kind",
                f"seed_summary is only available for research and sweep bundles; study_kind '{kind}' does not store per-seed run summary JSON files.",
            )
        if kind == "research":
            _require(condition in (None, 0))
            _require(seed in meta["seeds"])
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
        if kind == "sweep":
            cond = _resolve_condition_entry(_load_v2_conditions(directory), condition)
            _require(seed in meta["seeds"])
            seed_idx = meta["seeds"].index(seed)
            cond_idx = cond["condition_index"]
            run_files = cond["run_files"]
            _require(run_files is not None)
            run_file = run_files[seed_idx]
            _require(run_file == f"run_c{cond_idx:03}_s{seed}.json")
            summary = _project_seed_summary(_json(directory, run_file), seed)
            linked_qm = [
                _project_qm_record(_json(directory, entry["file"], MAX_JSON), entry)
                for entry in _load_validated_qm_entries(directory, meta["seeds"])
                if entry["seed"] == seed
            ]
            return dict(
                study=study,
                study_kind=kind,
                condition=cond_idx,
                seed=seed,
                **summary,
                openmm=None,
                qm_results=linked_qm,
            )
        raise ValueError("unsupported study_kind")


def _parse_order_summary_entry(col, obs, seeds):
    _require(isinstance(obs, dict))
    parsed = _parse_observable_diag(obs, seeds, "-order.csv")
    dim = obs.get("dimensions")
    _require(dim in (2, 3))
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
    entry = dict(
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
    return dim, entry


def order_summary_data(root, study):
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "research":
            return _unavailable_tool(
                study,
                kind,
                "order_summary",
                "unsupported_study_kind",
                f"order_summary is only available for research bundles; study_kind '{kind}' does not include bond-order diagnostics.",
            )
        if meta["schema"] == SCHEMA_V2 and not meta["diagnostics_available"]:
            return _unavailable_tool(
                study,
                kind,
                "order_summary",
                "diagnostics_not_run",
                "Run `python tools/research.py diagnose <study_dir>` to attach diagnostics.",
            )
        data = _json(directory, "diagnostics.json")
        raw_obs = data.get("observables")
        if raw_obs is None:
            return dict(study=study, dimensions=None, observables=None)
        _require(isinstance(raw_obs, dict))
        order_obs = {}
        dimensions = None
        for col in ORDER_OBSERVABLES:
            if col not in raw_obs:
                continue
            dim, entry = _parse_order_summary_entry(col, raw_obs[col], meta["seeds"])
            if dimensions is None:
                dimensions = dim
            else:
                _require(dim == dimensions)
            order_obs[col] = entry
        if not order_obs:
            return dict(study=study, dimensions=None, observables=None)
        return dict(study=study, dimensions=dimensions, observables=order_obs)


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
        kind = meta["study_kind"]
        if kind != "research":
            tool = "order_curve" if suffix == "order" else "structure_factor"
            artifact = "bond-order curves" if suffix == "order" else "structure-factor S(k) curves"
            return _unavailable_tool(
                study,
                kind,
                tool,
                "unsupported_study_kind",
                f"{tool} is only available for research bundles; study_kind '{kind}' does not include {artifact}.",
            )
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
                conditions=conditions,
                **extra_meta,
            )

        result: dict[str, Any] = dict(
            study=study,
            study_kind=meta["study_kind"],
            status="available",
            column=data["column"],
            detect=data["detect"],
            conditions=conditions,
            **extra_meta,
        )
        if raw_obs is not None:
            result["observables"] = _parse_observables_map(raw_obs, meta["seeds"])
        return result


def _parse_optional_float(raw):
    if raw == "":
        return None
    _require(len(raw) <= 64)
    val = float(raw)
    _require(math.isfinite(val))
    return val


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


def study_conditions_data(root, study, offset=0, limit=20):
    _page(offset, limit)
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        axes = meta.get("parameter_axes", [])
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            all_conds = [dict(condition_index=0, params={}, n_seeds=len(meta["seeds"]), observables={})]
        elif kind == "zao":
            all_conds = []
        elif kind == "sweep":
            summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
            raw_conds = summary.get("conditions")
            _require(isinstance(raw_conds, list) and 1 <= len(raw_conds) <= MAX_CONDITIONS)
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
                        observables=_sanitize_observables(cond.get("observables", {})),
                    )
                )
        elif kind == "lab":
            raw_manifest = _json(directory, "manifest.json")
            _, manifest_conds = _validate_v2(directory, raw_manifest)
            obs_by_cond: dict[int, dict[str, Any]] = {c["condition_index"]: {} for c in manifest_conds}
            seeds_by_cond = {c["condition_index"]: len(meta["seeds"]) for c in manifest_conds}
            with _read(directory, "summary.csv", MAX_CSV) as src:
                reader = csv.DictReader(src)
                expected_cols = {
                    "condition",
                    "value",
                    "metric",
                    "seeds",
                    "mean",
                    "sem",
                    "paired_delta_vs_0",
                    "paired_sem",
                }
                _require(reader.fieldnames is not None and expected_cols.issubset(reader.fieldnames))
                for row in reader:
                    idx = int(row["condition"])
                    _require(idx in obs_by_cond)
                    metric_name = row["metric"]
                    _require(METRIC_RE.fullmatch(metric_name))
                    seeds_by_cond[idx] = int(row["seeds"])
                    obs_by_cond[idx][metric_name] = dict(
                        mean=_parse_optional_float(row["mean"]),
                        sem=_parse_optional_float(row["sem"]),
                        paired_delta_vs_0=_parse_optional_float(row["paired_delta_vs_0"]),
                        paired_sem=_parse_optional_float(row["paired_sem"]),
                    )
            all_conds = [
                dict(
                    condition_index=c["condition_index"],
                    params=c["params"],
                    n_seeds=seeds_by_cond[c["condition_index"]],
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
            total_conditions=len(all_conds),
            offset=offset,
            conditions=page,
            next_offset=next_offset,
        )


def _sweep_condition_values(directory, summary, index, metric):
    matches = [c for c in summary["conditions"] if c["condition_index"] == index]
    _require(len(matches) == 1)
    params = _validate_params(matches[0].get("params", {}))
    fixed = _validate_params(summary.get("fixed_overrides", {}))
    expected = {**fixed, **params}
    values = {}
    for run in summary["runs"]:
        if run["condition_index"] != index:
            continue
        seed = run["seed"]
        filename = f"run_c{index:03}_s{seed}.json"
        _require(type(seed) is int and seed >= 0 and seed not in values)
        _require(run.get("file") == filename)
        result = _json(directory, filename, MAX_JSON)
        source = result["provenance"]
        _require(
            source["seed"] == seed
            and result["step"] == summary["steps"]
            and source["overrides"]["params"] == expected
        )
        value = result
        for key in metric.split("."):
            _require(isinstance(value, dict) and key in value)
            value = value[key]
        _require(_numeric(value))
        values[seed] = float(value)
    _require(set(values) == set(summary["seeds"]))
    return params, values


def _lab_condition_values(directory, manifest_conds, seeds, index, metric):
    matches = [c for c in manifest_conds if c["condition_index"] == index]
    _require(len(matches) == 1)
    params = matches[0]["params"]
    per_seed: dict[int, list[float]] = {s: [] for s in seeds}
    with _read(directory, "samples.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        _require(
            reader.fieldnames is not None and metric in reader.fieldnames and metric not in LAB_META_COLS
        )
        for row in reader:
            if int(row["condition"]) != index:
                continue
            seed = int(row["seed"])
            _require(seed in per_seed)
            raw_val = row[metric]
            _require(raw_val != "" and len(raw_val) <= 64)
            val = float(raw_val)
            _require(math.isfinite(val))
            per_seed[seed].append(val)
    lengths = {len(vals) for vals in per_seed.values()}
    _require(len(lengths) == 1 and next(iter(lengths)) > 0)
    return params, {s: statistics.mean(vals) for s, vals in per_seed.items()}


def paired_comparison_data(root, study, baseline, candidate, metric):
    if (
        type(baseline) is not int
        or type(candidate) is not int
        or baseline < 0
        or candidate < 0
        or baseline == candidate
    ):
        raise ValueError("select two different nonnegative condition indices")
    if not isinstance(metric, str) or not METRIC_RE.fullmatch(metric):
        raise ValueError("invalid metric name")

    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind not in ("sweep", "lab"):
            raise _PublicError("paired_comparison requires a multi-condition sweep or lab study")
        seeds = meta["seeds"]
        _require(len(seeds) >= 2)
        if kind == "sweep":
            summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
            _require(_validate_seeds(summary.get("seeds")) == seeds)
            a_params, a = _sweep_condition_values(directory, summary, baseline, metric)
            b_params, b = _sweep_condition_values(directory, summary, candidate, metric)
        else:
            raw_manifest = _json(directory, "manifest.json")
            _, manifest_conds = _validate_v2(directory, raw_manifest)
            a_params, a = _lab_condition_values(directory, manifest_conds, seeds, baseline, metric)
            b_params, b = _lab_condition_values(directory, manifest_conds, seeds, candidate, metric)

        pairs = [dict(seed=s, baseline=a[s], candidate=b[s], delta=b[s] - a[s]) for s in sorted(seeds)]
        _require(all(math.isfinite(row["delta"]) for row in pairs))
        return dict(
            study=study,
            study_kind=kind,
            metric=metric,
            steps=meta["steps"],
            baseline_condition=baseline,
            candidate_condition=candidate,
            baseline_params=a_params,
            candidate_params=b_params,
            summary=_paired_summary(pairs),
            pairs=pairs,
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
        """Return paginated condition parameters and observable summaries for a study. Limit 1..50."""
        return study_conditions_data(root, study, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def paired_comparison(study: str, baseline: int, candidate: int, metric: str) -> dict[str, object]:
        """Compare two conditions by matched simulation seed with exact two-sided sign test."""
        return paired_comparison_data(root, study, baseline, candidate, metric)

    @mcp.tool(annotations=read_only)
    def thermo_curve(
        study: str,
        seed: int,
        condition: int | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> dict[str, object]:
        """Read paginated thermodynamic/sample rows for research, sweep, or lab bundles (unavailable for zao). Limit 1..50."""
        return _thermo_curve(root, study, seed, offset, limit, condition=condition)

    @mcp.tool(annotations=read_only)
    def seed_summary(study: str, seed: int, condition: int | None = None) -> dict[str, object]:
        """Read allowlisted provenance, summary stats, caveats, OpenMM checks, and linked QM summaries for research or sweep bundles (unavailable for lab/zao)."""
        return seed_summary_data(root, study, seed, condition=condition)

    @mcp.tool(annotations=read_only)
    def qm_results(
        study: str,
        tool: str | None = None,
        seed: int | None = None,
        offset: int = 0,
        limit: int = 20,
    ) -> dict[str, object]:
        """Read validated, paginated hive-qm/1 records attached to a study bundle. Limit 1..50."""
        return qm_results_data(root, study, tool=tool, seed=seed, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def order_summary(study: str) -> dict[str, object]:
        """Read post-t0 bond-order ensemble summary for research bundles (unavailable for sweep/lab/zao)."""
        return order_summary_data(root, study)

    @mcp.tool(annotations=read_only)
    def order_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read local and global bond order versus step for research bundles (unavailable for sweep/lab/zao). Limit 1..50."""
        return _curve(root, study, seed, "order", offset, limit)

    @mcp.tool(annotations=read_only)
    def structure_factor(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read S(k) shells and mode counts for research bundles (unavailable for sweep/lab/zao). Limit 1..50."""
        return _curve(root, study, seed, "sk", offset, limit)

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
