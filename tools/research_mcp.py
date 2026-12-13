"""Serve completed HIVE research bundles over read-only MCP stdio (macOS/Linux)."""

import argparse
from contextlib import contextmanager
import csv
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import stat

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations


MAX_JSON = 1024 * 1024
MAX_CSV = 64 * MAX_JSON
MAX_SEEDS = 64
ORDER = ("step", "time", "dimensions", "particles", "cutoff", "min_neighbors",
         "qualified_sites", "qualified_fraction", "mean_coordination")
SPECTRUM = ("k_min", "k_max", "k_mean", "modes", "frames", "particles", "dimensions", "s_k")
THERMO = ("step", "time", "kinetic_energy", "potential_energy", "total_energy",
          "temperature", "msqv", "pressure")
ORDER_OBSERVABLES = ("mean_abs_psi6", "global_psi6", "mean_q6", "global_q6")
DRIFT_FIELDS = ("temperature", "kinetic", "potential", "total", "pressure")
SERIES_STATS_FIELDS = ("n", "mean", "std", "sem", "inefficiency", "drift", "drift_err", "span", "min", "max")
MANIFEST = ("seeds", "steps", "backend", "cutoff", "thermo_every", "xyz_every")
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)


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
    _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), maximum)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "r", encoding="utf-8", newline="") as src:
        _regular(os.fstat(fd), maximum)
        yield src


def _json(directory, name):
    with _read(directory, name, MAX_JSON) as src:
        obj = json.loads(src.read(MAX_JSON + 1))
    _require(isinstance(obj, dict))
    return obj


def _numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


@contextmanager
def _bundle(root, study):
    if not re.fullmatch(r"[\w-][\w .-]{0,127}", study):
        raise ValueError("expected a single study name from list_studies")
    try:
        with _directory(study, root) as directory:
            raw = _json(directory, "manifest.json")
            _require(raw.get("schema") == "hive-research/1")
            meta = {key: raw[key] for key in MANIFEST}
            seeds = meta["seeds"]
            _require(isinstance(seeds, list) and 1 <= len(seeds) <= MAX_SEEDS)
            _require(all(type(s) is int and 0 <= s < 2**64 for s in seeds))
            _require(len(set(seeds)) == len(seeds))
            _require(meta["backend"] in ("cpu", "gpu", "auto"))
            _require(_numeric(meta["cutoff"]) and meta["cutoff"] > 0)
            _require(all(type(meta[k]) is int and 0 < meta[k] < 2**64
                         for k in ("steps", "xyz_every", "thermo_every")))
            # Report audit failures and configuration identity without exposing commands or paths.
            if "units" in raw:
                _require(raw["units"] == "reduced")
                meta["units"] = raw["units"]
            if "config_sha256" in raw:
                _require(re.fullmatch("[0-9a-f]{64}", raw["config_sha256"]))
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
            yield directory, meta
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, csv.Error):
        # Don't expose absolute file paths, unrelated content, or parser excerpts.
        raise ValueError("unavailable study, invalid bundle or unknown seed") from None


def _page(offset, limit):
    if not 0 <= offset <= 1_000_000 or not 1 <= limit <= 50:
        raise ValueError("offset must be 0..1000000 and limit must be 1..50")


def _warnings_list(warnings):
    _require(isinstance(warnings, list) and len(warnings) <= 12
             and all(isinstance(w, str) and re.fullmatch("[a-z_]{1,64}", w) for w in warnings))
    return list(warnings)


def _diagnostic(row, fields):
    result = {key: row[key] for key in fields}
    _require(all(v is None or _numeric(v) for v in result.values()))
    return dict(result, warnings=_warnings_list(row["warnings"]))


def _parse_observable_diag(obs, seeds, expected_suffix):
    _require(isinstance(obs, dict))
    _require(isinstance(obs.get("column"), str) and re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", obs["column"]))
    _require(type(obs.get("detect")) is bool and isinstance(obs.get("runs"), list)
             and len(obs["runs"]) == len(seeds))
    runs = []
    fields = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
    for seed, row in zip(seeds, obs["runs"], strict=True):
        _require(isinstance(row, dict) and row.get("file") == f"seed-{seed}{expected_suffix}")
        runs.append(dict(seed=seed, **_diagnostic(row, fields)))
    checks = obs["replicas"]
    _require((checks is None) == (len(runs) == 1))
    if checks is not None:
        _require(isinstance(checks, dict))
        checks = _diagnostic(checks, ("count", "common_start_step", "common_n",
                                      "rhat", "rhat_bulk", "rhat_folded"))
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
        thermo_keys = ("kinetic_energy", "potential_energy", "total_energy",
                       "temperature", "msqv", "pressure", "samples_recorded")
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
            return dict(study=study, seed=seed, offset=offset, rows=rows[:limit],
                        next_offset=offset + limit if len(rows) > limit else None)


def _curve(root, study, seed, suffix, offset, limit):
    _page(offset, limit)
    with _bundle(root, study) as (directory, meta):
        _require(seed in meta["seeds"])
        with _read(directory, f"seed-{seed}-{suffix}.csv", MAX_CSV) as src:
            records = csv.reader(src, strict=True)
            keys = tuple(next(records, ()))
            if suffix == "sk":
                _require(keys == SPECTRUM)
            else:
                _require(keys in (ORDER + ("mean_abs_psi6", "global_psi6"),
                                  ORDER + ("mean_q4", "global_q4", "mean_q6", "global_q6")))
            rows = []
            for record in islice(records, offset, offset + limit + 1):
                row = {}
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
                    _require(0 <= row["qualified_fraction"] <= 1)
                    _require(all((row[k] is None) == (row["qualified_sites"] == 0)
                                 for k in keys[len(ORDER):]))
                rows.append(row)
            return dict(study=study, seed=seed, offset=offset, rows=rows[:limit],
                        next_offset=offset + limit if len(rows) > limit else None)


def server(root):
    # https://pypi.org/project/mcp/1.30.0/ (FastMCP v1)
    mcp = FastMCP("Particle HIVE Research", log_level="WARNING")

    @mcp.tool(annotations=READ_ONLY)
    def list_studies(offset: int = 0, limit: int = 10) -> dict[str, object]:
        """List studies and seeds. Flag failed OpenMM checks (null means unchecked). Limit 1..50."""
        _page(offset, limit)
        studies = []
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

    @mcp.tool(annotations=READ_ONLY)
    def sampling_diagnostics(study: str, column: str | None = None) -> dict[str, object]:
        """Return per-seed sampling errors and replica checks across observables. Retain warnings in conclusions."""
        if column is not None and not re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", column):
            raise ValueError("invalid observable column name")
        with _bundle(root, study) as (directory, meta):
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
                    return dict(study=study, **parsed, sk_start_step=sk_start,
                                sk_window_mode=sk_mode, warnings=bundle_warnings)
                _require(column == data.get("column"))
                parsed = _parse_observable_diag(data, meta["seeds"], ".csv")
                return dict(study=study, **parsed, sk_start_step=sk_start,
                            sk_window_mode=sk_mode, warnings=bundle_warnings)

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
            return dict(study=study, **primary, sk_start_step=sk_start,
                        sk_window_mode=sk_mode, warnings=bundle_warnings,
                        observables=observables)

    @mcp.tool(annotations=READ_ONLY)
    def thermo_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read thermodynamic time-series rows from seed-{seed}.csv. Limit 1..50."""
        return _thermo_curve(root, study, seed, offset, limit)

    @mcp.tool(annotations=READ_ONLY)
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

    @mcp.tool(annotations=READ_ONLY)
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
                    common_start_step=(rep["common_start_step"] if rep is not None
                                       else parsed["runs"][0]["t0_step"]),
                    qualified_fraction=dict(min=qf_min, max=qf_max),
                    warnings=warnings,
                    runs=parsed["runs"],
                    replicas=rep,
                )
            if not order_obs:
                return dict(study=study, dimensions=None, observables=None)
            return dict(study=study, dimensions=dimensions, observables=order_obs)

    @mcp.tool(annotations=READ_ONLY)
    def order_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read local and global bond order versus step. Check qualified_fraction. Limit 1..50."""
        return _curve(root, study, seed, "order", offset, limit)

    @mcp.tool(annotations=READ_ONLY)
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
