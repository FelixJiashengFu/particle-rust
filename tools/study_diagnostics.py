"""Per-condition multi-observable diagnostics helpers for sweep and lab hive-study/2 bundles."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

LAB_METRIC_COLUMNS = (
    "potential_per_site",
    "temperature",
    "coordination",
    "mismatch_percent",
    "distance",
    "distance_sd",
    "angle_rms_deg",
    "shift_rms",
    "d2_min",
)
SKIPPED_INCOMPLETE_METRIC_WARNING = "skipped_incomplete_metric"
RUN_DIAG_FIELDS = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
REP_DIAG_FIELDS = ("count", "common_start_step", "common_n", "rhat", "rhat_bulk", "rhat_folded")
MAX_CONDITION_OBSERVABLES = 32


def _csv_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader((line for line in stream if not line.startswith("#")), strict=True)
        return next(rows, [])


def _is_finite_str(raw: str) -> bool:
    if raw == "":
        return False
    try:
        return math.isfinite(float(raw))
    except ValueError:
        return False


def _read_lab_samples(samples_path: Path) -> tuple[list[str], dict[tuple[int, int], list[dict[str, str]]]]:
    grouped: dict[tuple[int, int], list[dict[str, str]]] = {}
    with samples_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or ())
        if not {"condition", "seed", "step", "time"}.issubset(fieldnames):
            raise ValueError("samples.csv missing required condition/seed/step/time columns")
        for row in reader:
            cond = int(row["condition"])
            seed = int(row["seed"])
            grouped.setdefault((cond, seed), []).append(row)
    return fieldnames, grouped


def _extract_lab_seed_rows(
    rows: list[dict[str, str]] | None,
    idx: int,
    seed: int,
    col: str,
    *,
    start_step: int,
    stop_step: int | None,
    min_samples: int,
    strict: bool,
) -> list[tuple[str, str, str]] | None:
    if not rows:
        if strict:
            raise ValueError(f"samples.csv missing rows for condition {idx}, seed {seed}")
        return None
    series_rows: list[tuple[str, str, str]] = []
    in_window = 0
    for row in rows:
        raw_val = row.get(col, "")
        if raw_val == "":
            if strict:
                raise ValueError(f"missing {col} value in samples.csv for condition {idx}, seed {seed}")
            return None
        if not strict and not _is_finite_str(raw_val):
            return None
        step = int(row["step"])
        if step >= start_step and (stop_step is None or step <= stop_step):
            in_window += 1
        series_rows.append((row["step"], row["time"], raw_val))
    if in_window < min_samples:
        if strict:
            raise ValueError(
                f"insufficient samples for condition {idx}, seed {seed}: "
                f"found {in_window} sample(s) in samples.csv, at least {min_samples} "
                f"required (re-run lab with --samples {min_samples} or higher)"
            )
        return None
    return series_rows


def _extract_lab_paths(
    tmp_dir: Path,
    idx: int,
    seeds: list[int],
    col: str,
    grouped: dict[tuple[int, int], list[dict[str, str]]],
    *,
    start_step: int,
    stop_step: int | None,
    min_samples: int,
    strict: bool,
) -> list[Path] | None:
    paths: list[Path] = []
    for seed in seeds:
        series_rows = _extract_lab_seed_rows(
            grouped.get((idx, seed)),
            idx,
            seed,
            col,
            start_step=start_step,
            stop_step=stop_step,
            min_samples=min_samples,
            strict=strict,
        )
        if series_rows is None:
            return None
        csv_path = tmp_dir / f"cond-{idx:03}-seed-{seed}-{col}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(["step", "time", col])
            writer.writerows(series_rows)
        paths.append(csv_path)
    return paths


def diagnose_sweep_conditions(
    directory: Path,
    conditions: list[dict[str, Any]],
    seeds: list[int],
    *,
    column: str,
    start_step: int,
    stop_step: int | None,
    detect: bool,
    sampling: Any,
    safe_file: Callable[[Path, str], Path],
) -> tuple[list[dict[str, Any]], str | None]:
    """Diagnose standard thermodynamic observables plus explicit `column` per sweep condition."""
    base_cols = tuple(
        getattr(
            sampling,
            "THERMO_COLUMNS",
            ("potential_energy", "temperature", "pressure", "kinetic_energy"),
        )
    )
    target_cols = list(base_cols)
    if "potential_energy" not in target_cols:
        target_cols.insert(0, "potential_energy")
    if column not in target_cols:
        target_cols.append(column)

    condition_reports: list[dict[str, Any]] = []
    pymbar_version: str | None = None
    for cond in conditions:
        idx = cond["condition_index"]
        thermo_files = cond.get("thermo_files") or [f"run_c{idx:03}_s{s}_thermo.csv" for s in seeds]
        if len(thermo_files) != len(seeds):
            raise ValueError(f"condition {idx}: thermo_files count does not match seeds")
        paths = [safe_file(directory, name) for name in thermo_files]
        header = set(_csv_header(paths[0]))
        cond_obs: dict[str, dict[str, Any]] = {}
        for col in target_cols:
            if col != column and header and col not in header:
                continue
            diag = sampling.diagnose(
                paths, column=col, start_step=start_step, stop_step=stop_step, detect=detect
            )
            pymbar_version = diag.get("pymbar_version")
            runs = [dict(seed=seed, **row) for seed, row in zip(seeds, diag["runs"], strict=True)]
            cond_obs[col] = {"runs": runs, "replicas": diag["replicas"]}
        primary = cond_obs[column]
        condition_reports.append(
            {
                "condition_index": idx,
                "params": cond.get("params", {}),
                "runs": primary["runs"],
                "replicas": primary["replicas"],
                "observables": cond_obs,
            }
        )
    return condition_reports, pymbar_version


def diagnose_lab_conditions(
    directory: Path,
    conditions: list[dict[str, Any]],
    seeds: list[int],
    *,
    column: str,
    start_step: int,
    stop_step: int | None,
    detect: bool,
    sampling: Any,
    safe_file: Callable[[Path, str], Path],
) -> tuple[list[dict[str, Any]], str | None, list[str]]:
    """Diagnose lab thermodynamic and finite structural metrics per condition."""
    min_samples = getattr(sampling, "MIN_SAMPLES", 8)
    samples_path = safe_file(directory, "samples.csv")
    fieldnames, grouped = _read_lab_samples(samples_path)
    if column not in fieldnames:
        raise ValueError(f"samples.csv missing required columns for {column}")

    target_cols = list(LAB_METRIC_COLUMNS)
    if column not in target_cols:
        target_cols.append(column)

    condition_reports: list[dict[str, Any]] = []
    pymbar_version: str | None = None
    skipped_incomplete = False
    with TemporaryDirectory(prefix=".hive-diag-") as tmp:
        tmp_dir = Path(tmp)
        for cond in conditions:
            idx = cond["condition_index"]
            cond_obs: dict[str, dict[str, Any]] = {}
            for col in target_cols:
                strict = col == column
                if not strict and col not in fieldnames:
                    continue
                paths = _extract_lab_paths(
                    tmp_dir,
                    idx,
                    seeds,
                    col,
                    grouped,
                    start_step=start_step,
                    stop_step=stop_step,
                    min_samples=min_samples,
                    strict=strict,
                )
                if paths is None:
                    skipped_incomplete = True
                    continue
                try:
                    diag = sampling.diagnose(
                        paths, column=col, start_step=start_step, stop_step=stop_step, detect=detect
                    )
                except ValueError:
                    if strict:
                        raise
                    skipped_incomplete = True
                    continue
                pymbar_version = diag.get("pymbar_version")
                runs = [
                    dict(seed=seed, **(row | {"file": "samples.csv"}))
                    for seed, row in zip(seeds, diag["runs"], strict=True)
                ]
                cond_obs[col] = {"runs": runs, "replicas": diag["replicas"]}
            primary = cond_obs[column]
            condition_reports.append(
                {
                    "condition_index": idx,
                    "params": cond.get("params", {}),
                    "runs": primary["runs"],
                    "replicas": primary["replicas"],
                    "observables": cond_obs,
                }
            )
    warnings = [SKIPPED_INCOMPLETE_METRIC_WARNING] if skipped_incomplete else []
    return condition_reports, pymbar_version, warnings


def parse_condition_observables(
    raw_obs: Any,
    seeds: list[int],
    *,
    column_re: Any,
    require: Callable[[object], None],
    diagnostic: Callable[[dict[str, Any], tuple[str, ...]], dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Validate and parse a per-condition `observables` mapping from hive-diagnostics/2."""
    require(isinstance(raw_obs, dict) and len(raw_obs) <= MAX_CONDITION_OBSERVABLES)
    parsed: dict[str, dict[str, Any]] = {}
    for name, entry in raw_obs.items():
        require(isinstance(name, str) and column_re.fullmatch(name))
        require(isinstance(entry, dict))
        raw_runs = entry.get("runs")
        require(isinstance(raw_runs, list) and len(raw_runs) == len(seeds))
        runs = []
        for seed, row in zip(seeds, raw_runs, strict=True):
            require(isinstance(row, dict) and row.get("seed") == seed)
            runs.append(dict(seed=seed, **diagnostic(row, RUN_DIAG_FIELDS)))
        checks = entry.get("replicas")
        require((checks is None) == (len(runs) == 1))
        if checks is not None:
            require(isinstance(checks, dict))
            checks = diagnostic(checks, REP_DIAG_FIELDS)
        parsed[name] = dict(runs=runs, replicas=checks)
    return parsed


def project_condition_observable(
    conditions: list[dict[str, Any]],
    column: str,
) -> list[dict[str, Any]] | None:
    """Project per-condition `observables[column]` into top-level condition runs/replicas."""
    if not conditions:
        return None
    if not all(isinstance(c.get("observables"), dict) and column in c["observables"] for c in conditions):
        return None
    return [
        dict(
            condition_index=c["condition_index"],
            params=c["params"],
            runs=c["observables"][column]["runs"],
            replicas=c["observables"][column]["replicas"],
        )
        for c in conditions
    ]


def _parse_v2_conditions(
    raw_conds: Any,
    meta: dict[str, Any],
    *,
    column_re: Any,
    require: Callable[[object], None],
    validate_params: Callable[[Any], dict[str, Any]],
    diagnostic: Callable[[dict[str, Any], tuple[str, ...]], dict[str, Any]],
) -> list[dict[str, Any]]:
    require(isinstance(raw_conds, list) and len(raw_conds) == meta["condition_count"])
    conditions: list[dict[str, Any]] = []
    for cond in raw_conds:
        require(isinstance(cond, dict))
        idx = cond.get("condition_index")
        require(type(idx) is int and idx >= 0)
        params = validate_params(cond.get("params", {}))
        raw_runs = cond.get("runs")
        require(isinstance(raw_runs, list) and len(raw_runs) == len(meta["seeds"]))
        runs = []
        for seed, row in zip(meta["seeds"], raw_runs, strict=True):
            require(isinstance(row, dict) and row.get("seed") == seed)
            runs.append(dict(seed=seed, **diagnostic(row, RUN_DIAG_FIELDS)))
        checks = cond.get("replicas")
        require((checks is None) == (len(runs) == 1))
        if checks is not None:
            require(isinstance(checks, dict))
            checks = diagnostic(checks, REP_DIAG_FIELDS)
        cond_entry: dict[str, Any] = dict(condition_index=idx, params=params, runs=runs, replicas=checks)
        raw_cond_obs = cond.get("observables")
        if raw_cond_obs is not None:
            cond_entry["observables"] = parse_condition_observables(
                raw_cond_obs, meta["seeds"], column_re=column_re, require=require, diagnostic=diagnostic
            )
        conditions.append(cond_entry)
    return conditions


def _extract_v2_extra_meta(
    data: dict[str, Any],
    *,
    require: Callable[[object], None],
    warnings_list: Callable[[Any], list[str]],
) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if "sk_start_step" in data:
        sk_start = data.get("sk_start_step")
        require(sk_start is None or (type(sk_start) is int and 0 <= sk_start < 2**64))
        extra["sk_start_step"] = sk_start
    if "sk_window_mode" in data:
        sk_mode = data.get("sk_window_mode")
        require(sk_mode is None or sk_mode in ("auto", "manual"))
        extra["sk_window_mode"] = sk_mode
    if "warnings" in data:
        extra["warnings"] = warnings_list(data["warnings"])
    return extra


def parse_v2_sampling_diagnostics(
    study: str,
    meta: dict[str, Any],
    data: dict[str, Any],
    column: str | None,
    *,
    column_re: Any,
    require: Callable[[object], None],
    validate_params: Callable[[Any], dict[str, Any]],
    warnings_list: Callable[[Any], list[str]],
    diagnostic: Callable[[dict[str, Any], tuple[str, ...]], dict[str, Any]],
    parse_observable_entry: Callable[[Any, list[int]], tuple[str, dict[str, Any]]],
    parse_observables_map: Callable[[Any, list[int]], dict[str, Any]],
) -> dict[str, Any]:
    """Parse a `hive-diagnostics/2` document with top-level and/or per-condition observables."""
    require(data.get("schema") == "hive-diagnostics/2")
    require(isinstance(data.get("column"), str) and column_re.fullmatch(data["column"]))
    require(type(data.get("detect")) is bool)
    extra_meta = _extract_v2_extra_meta(data, require=require, warnings_list=warnings_list)
    raw_obs = data.get("observables")
    require(raw_obs is None or isinstance(raw_obs, dict))
    conditions = _parse_v2_conditions(
        data.get("conditions"),
        meta,
        column_re=column_re,
        require=require,
        validate_params=validate_params,
        diagnostic=diagnostic,
    )
    engine = data.get("engine")
    if engine is not None:
        require(engine in ("native", "pymbar"))

    if column is not None:
        if raw_obs is not None and column in raw_obs:
            require(len(conditions) == 1)
            _, parsed = parse_observable_entry(raw_obs[column], meta["seeds"])
            require(parsed["column"] == column)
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
        projected = project_condition_observable(conditions, column)
        if projected is not None:
            return dict(
                study=study,
                study_kind=meta["study_kind"],
                status="available",
                column=column,
                detect=data["detect"],
                engine=engine,
                conditions=projected,
                **extra_meta,
            )
        require(column == data.get("column"))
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
        result["observables"] = parse_observables_map(raw_obs, meta["seeds"])
    return result
