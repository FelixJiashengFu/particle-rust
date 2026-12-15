"""Serve completed HIVE research, sweep, and lab bundles over read-only MCP stdio (macOS/Linux)."""

import argparse
import csv
import json
import math
import os
import re
import stat
import statistics
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from typing import Any

MAX_JSON = 1024 * 1024
MAX_STUDY_JSON = 16 * MAX_JSON
MAX_CSV = 64 * MAX_JSON
MAX_SEEDS = 64
MAX_CONDITIONS = 256
MAX_AXES = 16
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
MANIFEST = ("seeds", "steps", "backend", "cutoff", "thermo_every", "xyz_every")
LAB_META_COLS = frozenset({"condition", "value", "seed", "step", "time", "centers", "fitted"})
FILENAME_RE = re.compile(r"[a-zA-Z0-9_.-]{1,128}")
STUDY_NAME_RE = re.compile(r"[\w-][\w .-]{0,127}")
METRIC_RE = re.compile(r"[A-Za-z0-9_.-]{1,128}")
COLUMN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def _require(condition):
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


def _safe_filename(name):
    return isinstance(name, str) and name not in (".", "..") and bool(FILENAME_RE.fullmatch(name))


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


def _numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def _validate_seeds(seeds):
    _require(isinstance(seeds, list) and 1 <= len(seeds) <= MAX_SEEDS)
    _require(all(type(s) is int and 0 <= s < 2**64 for s in seeds))
    _require(len(set(seeds)) == len(seeds))
    return seeds


def _validate_params(params):
    _require(isinstance(params, dict) and len(params) <= 64)
    clean = {}
    for k, v in params.items():
        _require(isinstance(k, str) and 1 <= len(k) <= 128)
        _require(_numeric(v))
        clean[k] = v
    return clean


def _validate_v1(directory, raw):
    meta = {key: raw[key] for key in MANIFEST}
    seeds = _validate_seeds(meta["seeds"])
    _require(meta["backend"] in ("cpu", "gpu", "auto"))
    _require(_numeric(meta["cutoff"]) and meta["cutoff"] > 0)
    _require(
        all(type(meta[k]) is int and 0 < meta[k] < 2**64 for k in ("steps", "xyz_every", "thermo_every"))
    )
    meta["schema"] = "hive-research/1"
    meta["study_kind"] = "research"
    if "units" in raw:
        _require(raw["units"] == "reduced")
        meta["units"] = raw["units"]
    if "config_sha256" in raw:
        _require(isinstance(raw["config_sha256"], str) and re.fullmatch("[0-9a-f]{64}", raw["config_sha256"]))
        meta["config_sha256"] = raw["config_sha256"]
    meta["openmm_passed"] = raw.get("openmm_passed")
    _require(meta["openmm_passed"] is None or type(meta["openmm_passed"]) is bool)
    if "sk_start_step" in raw:
        _require(type(raw["sk_start_step"]) is int and 0 <= raw["sk_start_step"] < 2**64)
        meta["sk_start_step"] = raw["sk_start_step"]
    if "sk_window_mode" in raw:
        _require(raw["sk_window_mode"] in ("auto", "manual"))
        meta["sk_window_mode"] = raw["sk_window_mode"]
    _regular(os.stat("diagnostics.json", dir_fd=directory, follow_symlinks=False), MAX_JSON)
    for seed in seeds:
        for suffix in (".csv", "-order.csv", "-sk.csv"):
            name = f"seed-{seed}{suffix}"
            _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), MAX_CSV)
    return meta


def _validate_v2(directory, raw):  # noqa: C901 - legacy function predating C901 gate
    kind = raw.get("study_kind")
    _require(kind in ("research", "sweep", "lab"))
    seeds = _validate_seeds(raw.get("seeds"))
    steps = raw.get("steps")
    _require(type(steps) is int and 0 < steps < 2**64)
    backend = raw.get("backend")
    _require(backend in ("cpu", "gpu", "auto"))
    binary_version = raw.get("binary_version")
    _require(isinstance(binary_version, str) and bool(re.fullmatch(r"[0-9A-Za-z._+-]{1,64}", binary_version)))

    raw_axes = raw.get("parameter_axes", [])
    _require(isinstance(raw_axes, list) and len(raw_axes) <= MAX_AXES)
    axes = []
    for axis in raw_axes:
        _require(isinstance(axis, dict))
        path = axis.get("path")
        values = axis.get("values")
        _require(isinstance(path, str) and 1 <= len(path) <= 128)
        _require(
            isinstance(values, list)
            and 1 <= len(values) <= MAX_CONDITIONS
            and all(_numeric(v) for v in values)
        )
        axes.append({"path": path, "values": values})

    raw_conditions = raw.get("conditions")
    _require(isinstance(raw_conditions, list) and 1 <= len(raw_conditions) <= MAX_CONDITIONS)
    seen_indices = set()
    conditions = []
    for cond in raw_conditions:
        _require(isinstance(cond, dict))
        idx = cond.get("condition_index")
        _require(type(idx) is int and 0 <= idx < 1_000_000 and idx not in seen_indices)
        seen_indices.add(idx)
        params = _validate_params(cond.get("params", {}))
        run_files = cond.get("run_files")
        if run_files is not None:
            _require(
                isinstance(run_files, list)
                and len(run_files) == len(seeds)
                and all(_safe_filename(f) for f in run_files)
            )
        conditions.append({"condition_index": idx, "params": params, "run_files": run_files})

    artifacts = raw.get("artifacts")
    _require(isinstance(artifacts, dict))
    for v in artifacts.values():
        _require(v is None or _safe_filename(v))

    if kind == "sweep":
        _require(artifacts.get("sweep_summary") == "sweep_summary.json")
        _require(artifacts.get("sweep_table") == "sweep_table.csv")
        _regular(os.stat("sweep_summary.json", dir_fd=directory, follow_symlinks=False), MAX_STUDY_JSON)
        _regular(os.stat("sweep_table.csv", dir_fd=directory, follow_symlinks=False), MAX_CSV)
        for cond in conditions:
            if cond["run_files"] is not None:
                for fname in cond["run_files"]:
                    _regular(os.stat(fname, dir_fd=directory, follow_symlinks=False), MAX_JSON)
    elif kind == "lab":
        _require(artifacts.get("study_json") == "study.json")
        _require(artifacts.get("summary_csv") == "summary.csv")
        _require(artifacts.get("samples_csv") == "samples.csv")
        _regular(os.stat("study.json", dir_fd=directory, follow_symlinks=False), MAX_STUDY_JSON)
        _regular(os.stat("summary.csv", dir_fd=directory, follow_symlinks=False), MAX_CSV)
        _regular(os.stat("samples.csv", dir_fd=directory, follow_symlinks=False), MAX_CSV)
    elif kind == "research":
        _regular(os.stat("config.yml", dir_fd=directory, follow_symlinks=False), MAX_JSON)
        for seed in seeds:
            for suffix in (".csv", "-order.csv", "-sk.csv"):
                name = f"seed-{seed}{suffix}"
                _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), MAX_CSV)

    ro_crate = artifacts.get("ro_crate")
    if ro_crate is not None:
        _regular(os.stat(ro_crate, dir_fd=directory, follow_symlinks=False), MAX_JSON)

    diag_meta = raw.get("diagnostics")
    diag_available = False
    if diag_meta is not None:
        _require(isinstance(diag_meta, dict))
        status = diag_meta.get("status")
        _require(status in ("available", "unavailable"))
        if status == "available":
            _require(diag_meta.get("file") == "diagnostics.json")
            _regular(os.stat("diagnostics.json", dir_fd=directory, follow_symlinks=False), MAX_JSON)
            diag_available = True
    elif artifacts.get("diagnostics") == "diagnostics.json":
        _regular(os.stat("diagnostics.json", dir_fd=directory, follow_symlinks=False), MAX_JSON)
        diag_available = True

    meta = {
        "schema": "hive-study/2",
        "study_kind": kind,
        "backend": backend,
        "seeds": seeds,
        "steps": steps,
        "binary_version": binary_version,
        "parameter_axes": axes,
        "condition_count": len(conditions),
        "diagnostics_available": diag_available,
    }
    if "name" in raw and raw["name"] is not None:
        _require(isinstance(raw["name"], str) and 1 <= len(raw["name"]) <= 256)
        meta["name"] = raw["name"]
    if "preset" in raw and raw["preset"] is not None:
        _require(isinstance(raw["preset"], str) and 1 <= len(raw["preset"]) <= 128)
        meta["preset"] = raw["preset"]
    if "units" in raw:
        _require(raw["units"] == "reduced")
        meta["units"] = raw["units"]
    if "config_sha256" in raw and raw["config_sha256"] is not None:
        _require(isinstance(raw["config_sha256"], str) and re.fullmatch("[0-9a-f]{64}", raw["config_sha256"]))
        meta["config_sha256"] = raw["config_sha256"]
    openmm_passed = raw.get("openmm_passed")
    _require(openmm_passed is None or type(openmm_passed) is bool)
    meta["openmm_passed"] = openmm_passed
    return meta, conditions


@contextmanager
def _bundle(root, study):
    if not isinstance(study, str) or not STUDY_NAME_RE.fullmatch(study):
        raise ValueError("expected a single study name from list_studies")
    try:
        with _directory(study, root) as directory:
            raw = _json(directory, "manifest.json")
            schema = raw.get("schema")
            if schema == "hive-research/1":
                meta = _validate_v1(directory, raw)
                yield directory, meta
            elif schema == "hive-study/2":
                meta, _ = _validate_v2(directory, raw)
                yield directory, meta
            else:
                raise ValueError("unsupported manifest schema")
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
    return dict(column=obs["column"], detect=obs["detect"], runs=runs, replicas=checks)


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


def _thermo_curve(root, study, seed, offset, limit):
    _page(offset, limit)
    with _bundle(root, study) as (directory, meta):
        _require(seed in meta["seeds"])
        with _read(directory, f"seed-{seed}.csv", MAX_CSV) as src:
            records = csv.reader((line for line in src if not line.startswith("#")), strict=True)
            keys = tuple(next(records, ()))
            _require(len(keys) >= 2 and len(set(keys)) == len(keys) and {"step", "time"}.issubset(keys))
            _require(all(k in THERMO or re.fullmatch("[A-Za-z0-9_]{1,64}_msqv", k) for k in keys))
            rows = []
            for record in islice(records, offset, offset + limit + 1):
                row = {}
                for key, value in zip(keys, record, strict=True):
                    _require(len(value) <= 64)
                    x = int(value) if value.isdigit() else float(value)
                    _require(_numeric(x))
                    row[key] = x
                rows.append(row)
            return dict(
                study=study,
                seed=seed,
                offset=offset,
                rows=rows[:limit],
                next_offset=offset + limit if len(rows) > limit else None,
            )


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
                    obs = raw_obs[column]
                    _require(isinstance(obs, dict))
                    suffix = "-order.csv" if obs.get("source") == "order" else ".csv"
                    parsed = _parse_observable_diag(obs, meta["seeds"], suffix)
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
            observables = None
            if raw_obs is not None:
                observables = {}
                for name, obs in raw_obs.items():
                    _require(isinstance(name, str) and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", name))
                    _require(isinstance(obs, dict))
                    source = obs.get("source", "thermo")
                    _require(source in ("thermo", "order"))
                    suffix = "-order.csv" if source == "order" else ".csv"
                    parsed = _parse_observable_diag(obs, meta["seeds"], suffix)
                    observables[name] = dict(source=source, **parsed)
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
        _require(column is None or column == data.get("column"))
        _require(isinstance(data.get("column"), str) and COLUMN_RE.fullmatch(data["column"]))
        _require(type(data.get("detect")) is bool)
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
        return dict(
            study=study,
            study_kind=meta["study_kind"],
            status="available",
            column=data["column"],
            detect=data["detect"],
            conditions=conditions,
        )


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
            if sk in ("mean", "std", "sem", "min", "max", "n"):
                _require(_numeric(sv))
                entry[sk] = sv
        clean[key] = entry
    return clean


def study_conditions_data(root, study, offset=0, limit=20):
    _page(offset, limit)
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        axes = meta.get("parameter_axes", [])
        if meta["schema"] == "hive-research/1" or kind == "research":
            all_conds = [dict(condition_index=0, params={}, n_seeds=len(meta["seeds"]), observables={})]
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
        seeds = meta["seeds"]
        _require(len(seeds) >= 2)
        if kind == "sweep":
            summary = _json(directory, "sweep_summary.json", MAX_STUDY_JSON)
            _require(_validate_seeds(summary.get("seeds")) == seeds)
            a_params, a = _sweep_condition_values(directory, summary, baseline, metric)
            b_params, b = _sweep_condition_values(directory, summary, candidate, metric)
        elif kind == "lab":
            raw_manifest = _json(directory, "manifest.json")
            _, manifest_conds = _validate_v2(directory, raw_manifest)
            a_params, a = _lab_condition_values(directory, manifest_conds, seeds, baseline, metric)
            b_params, b = _lab_condition_values(directory, manifest_conds, seeds, candidate, metric)
        else:
            raise ValueError("paired_comparison requires a multi-condition sweep or lab study")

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


def server(root):  # noqa: C901 - legacy function predating C901 gate
    # https://pypi.org/project/mcp/1.30.0/ (FastMCP v1)
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    mcp = FastMCP("Particle/Dance Research", log_level="WARNING")

    @mcp.tool(annotations=read_only)
    def list_studies(offset: int = 0, limit: int = 10) -> dict[str, object]:
        """List research, sweep, and lab studies with seeds, kind, and OpenMM status. Limit 1..50."""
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
    def thermo_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read thermodynamic time-series rows from seed-{seed}.csv. Limit 1..50."""
        return _thermo_curve(root, study, seed, offset, limit)

    @mcp.tool(annotations=read_only)
    def seed_summary(study: str, seed: int) -> dict[str, object]:
        """Read allowlisted provenance, summary stats, caveats, and OpenMM error magnitudes for one seed."""
        with _bundle(root, study) as (directory, meta):
            _require(seed in meta["seeds"])
            summary = _project_seed_summary(_json(directory, f"seed-{seed}.json"), seed)
            openmm_name = f"seed-{seed}-openmm.json"
            try:
                os.stat(openmm_name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                openmm = None
            else:
                openmm = _project_openmm(_json(directory, openmm_name))
            return dict(study=study, seed=seed, **summary, openmm=openmm)

    @mcp.tool(annotations=read_only)
    def order_summary(study: str) -> dict[str, object]:
        """Read post-t0 bond-order ensemble summary, R-hat, warnings, and qualified_fraction range from diagnostics.json."""
        with _bundle(root, study) as (directory, meta):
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
                obs = raw_obs[col]
                _require(isinstance(obs, dict))
                parsed = _parse_observable_diag(obs, meta["seeds"], "-order.csv")
                dim = obs.get("dimensions")
                _require(dim in (2, 3))
                if dimensions is None:
                    dimensions = dim
                else:
                    _require(dim == dimensions)
                ens_mean = obs.get("ensemble_mean")
                ens_sem = obs.get("ensemble_sem")
                qf_min = obs.get("qualified_fraction_min")
                qf_max = obs.get("qualified_fraction_max")
                _require(ens_mean is None or _numeric(ens_mean))
                _require(ens_sem is None or _numeric(ens_sem))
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
                    ensemble_mean=ens_mean,
                    ensemble_sem=ens_sem,
                    rhat=rep["rhat"] if rep is not None else None,
                    common_start_step=(
                        rep["common_start_step"] if rep is not None else parsed["runs"][0]["t0_step"]
                    ),
                    qualified_fraction=dict(min=qf_min, max=qf_max),
                    warnings=warnings,
                    runs=parsed["runs"],
                    replicas=rep,
                )
            if not order_obs:
                return dict(study=study, dimensions=None, observables=None)
            return dict(study=study, dimensions=dimensions, observables=order_obs)

    @mcp.tool(annotations=read_only)
    def order_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read local and global bond order versus step. Check qualified_fraction. Limit 1..50."""
        return _curve(root, study, seed, "order", offset, limit)

    @mcp.tool(annotations=read_only)
    def structure_factor(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read S(k) shells and mode counts. k is inverse simulation length. Limit 1..50."""
        return _curve(root, study, seed, "sk", offset, limit)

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
