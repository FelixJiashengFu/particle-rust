"""Serve completed HIVE research, sweep, and lab bundles over read-only MCP stdio (macOS/Linux)."""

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
import statistics


MAX_JSON = 1024 * 1024
MAX_STUDY_JSON = 16 * MAX_JSON
MAX_CSV = 64 * MAX_JSON
MAX_SEEDS = 64
MAX_CONDITIONS = 256
MAX_AXES = 16
ORDER = ("step", "time", "dimensions", "particles", "cutoff", "min_neighbors",
         "qualified_sites", "qualified_fraction", "mean_coordination")
SPECTRUM = ("k_min", "k_max", "k_mean", "modes", "frames", "particles", "dimensions", "s_k")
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
    _require(all(type(meta[k]) is int and 0 < meta[k] < 2**64
                 for k in ("steps", "xyz_every", "thermo_every")))
    meta["schema"] = "hive-research/1"
    meta["study_kind"] = "research"
    if "units" in raw:
        _require(raw["units"] == "reduced")
        meta["units"] = raw["units"]
    if "config_sha256" in raw:
        _require(isinstance(raw["config_sha256"], str)
                 and re.fullmatch("[0-9a-f]{64}", raw["config_sha256"]))
        meta["config_sha256"] = raw["config_sha256"]
    meta["openmm_passed"] = raw.get("openmm_passed")
    _require(meta["openmm_passed"] is None or type(meta["openmm_passed"]) is bool)
    _regular(os.stat("diagnostics.json", dir_fd=directory, follow_symlinks=False), MAX_JSON)
    for seed in seeds:
        for suffix in (".csv", "-order.csv", "-sk.csv"):
            name = f"seed-{seed}{suffix}"
            _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), MAX_CSV)
    return meta


def _validate_v2(directory, raw):
    kind = raw.get("study_kind")
    _require(kind in ("research", "sweep", "lab"))
    seeds = _validate_seeds(raw.get("seeds"))
    steps = raw.get("steps")
    _require(type(steps) is int and 0 < steps < 2**64)
    backend = raw.get("backend")
    _require(backend in ("cpu", "gpu", "auto"))
    binary_version = raw.get("binary_version")
    _require(isinstance(binary_version, str)
             and bool(re.fullmatch(r"[0-9A-Za-z._+-]{1,64}", binary_version)))

    raw_axes = raw.get("parameter_axes", [])
    _require(isinstance(raw_axes, list) and len(raw_axes) <= MAX_AXES)
    axes = []
    for axis in raw_axes:
        _require(isinstance(axis, dict))
        path = axis.get("path")
        values = axis.get("values")
        _require(isinstance(path, str) and 1 <= len(path) <= 128)
        _require(isinstance(values, list) and 1 <= len(values) <= MAX_CONDITIONS
                 and all(_numeric(v) for v in values))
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
            _require(isinstance(run_files, list) and len(run_files) == len(seeds)
                     and all(_safe_filename(f) for f in run_files))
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
        _require(isinstance(raw["config_sha256"], str)
                 and re.fullmatch("[0-9a-f]{64}", raw["config_sha256"]))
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
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, csv.Error):
        # Don't expose absolute file paths, unrelated content, or parser excerpts.
        raise ValueError("unavailable study, invalid bundle or unknown seed") from None


def _page(offset, limit):
    if (type(offset) is not int or type(limit) is not int
            or not 0 <= offset <= 1_000_000 or not 1 <= limit <= 50):
        raise ValueError("offset must be 0..1000000 and limit must be 1..50")


def _diagnostic(row, fields):
    result = {key: row[key] for key in fields}
    _require(all(v is None or _numeric(v) for v in result.values()))
    warnings = row["warnings"]
    _require(isinstance(warnings, list) and len(warnings) <= 12
             and all(isinstance(w, str) and re.fullmatch("[a-z_]{1,64}", w) for w in warnings))
    return dict(result, warnings=warnings)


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


def list_studies_data(root, offset=0, limit=10):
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


def sampling_diagnostics_data(root, study):
    with _bundle(root, study) as (directory, meta):
        if meta["schema"] == "hive-research/1":
            data = _json(directory, "diagnostics.json")
            _require(isinstance(data.get("column"), str) and COLUMN_RE.fullmatch(data["column"]))
            _require(type(data.get("detect")) is bool and len(data["runs"]) == len(meta["seeds"]))
            runs = []
            for seed, row in zip(meta["seeds"], data["runs"], strict=True):
                _require(row["file"] == f"seed-{seed}.csv")
                fields = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
                runs.append(dict(seed=seed, **_diagnostic(row, fields)))
            checks = data["replicas"]
            _require((checks is None) == (len(runs) == 1))
            if checks is not None:
                checks = _diagnostic(checks, ("count", "common_start_step", "common_n",
                                              "rhat", "rhat_bulk", "rhat_folded"))
            return dict(study=study, column=data["column"], detect=data["detect"],
                        runs=runs, replicas=checks)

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
                all_conds.append(dict(
                    condition_index=idx,
                    params=_validate_params(cond.get("params", {})),
                    n_seeds=n_seeds,
                    observables=_sanitize_observables(cond.get("observables", {})),
                ))
        elif kind == "lab":
            raw_manifest = _json(directory, "manifest.json")
            _, manifest_conds = _validate_v2(directory, raw_manifest)
            obs_by_cond = {c["condition_index"]: {} for c in manifest_conds}
            seeds_by_cond = {c["condition_index"]: len(meta["seeds"]) for c in manifest_conds}
            with _read(directory, "summary.csv", MAX_CSV) as src:
                reader = csv.DictReader(src)
                expected_cols = {"condition", "value", "metric", "seeds", "mean", "sem",
                                 "paired_delta_vs_0", "paired_sem"}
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

        page = all_conds[offset:offset + limit]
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
        _require(source["seed"] == seed and result["step"] == summary["steps"]
                 and source["overrides"]["params"] == expected)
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
    per_seed = {s: [] for s in seeds}
    with _read(directory, "samples.csv", MAX_CSV) as src:
        reader = csv.DictReader(src)
        _require(reader.fieldnames is not None
                 and metric in reader.fieldnames
                 and metric not in LAB_META_COLS)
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
    if (type(baseline) is not int or type(candidate) is not int
            or baseline < 0 or candidate < 0 or baseline == candidate):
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

        pairs = [
            dict(seed=s, baseline=a[s], candidate=b[s], delta=b[s] - a[s])
            for s in sorted(seeds)
        ]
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


def server(root):
    # https://pypi.org/project/mcp/1.30.0/ (FastMCP v1)
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    mcp = FastMCP("Particle HIVE Research", log_level="WARNING")

    @mcp.tool(annotations=read_only)
    def list_studies(offset: int = 0, limit: int = 10) -> dict[str, object]:
        """List research, sweep, and lab studies with seeds, kind, and OpenMM status. Limit 1..50."""
        return list_studies_data(root, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def sampling_diagnostics(study: str) -> dict[str, object]:
        """Return per-seed or per-condition sampling errors and replica checks, or unavailable status."""
        return sampling_diagnostics_data(root, study)

    @mcp.tool(annotations=read_only)
    def study_conditions(study: str, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Return paginated condition parameters and observable summaries for a study. Limit 1..50."""
        return study_conditions_data(root, study, offset=offset, limit=limit)

    @mcp.tool(annotations=read_only)
    def paired_comparison(study: str, baseline: int, candidate: int, metric: str) -> dict[str, object]:
        """Compare two conditions by matched simulation seed with exact two-sided sign test."""
        return paired_comparison_data(root, study, baseline, candidate, metric)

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
