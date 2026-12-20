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
LAB_THERMO_COLUMNS = ("potential_per_site", "temperature")
SKIPPED_INCOMPLETE_METRIC_WARNING = "skipped_incomplete_metric"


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


def _ensemble_fields(source: dict[str, Any]) -> dict[str, Any]:
    return {
        key: source[key]
        for key in ("ensemble_mean", "ensemble_sem", "within_chain_sem")
        if key in source
    }


def _read_lab_samples(
    samples_path: Path, source_name: str = "samples.csv"
) -> tuple[list[str], dict[tuple[int, int], list[dict[str, str]]]]:
    grouped: dict[tuple[int, int], list[dict[str, str]]] = {}
    with samples_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or ())
        if not {"condition", "seed", "step", "time"}.issubset(fieldnames):
            raise ValueError(f"{source_name} missing required condition/seed/step/time columns")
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
    source_name: str,
    start_step: int,
    stop_step: int | None,
    min_samples: int,
    strict: bool,
) -> list[tuple[str, str, str]] | None:
    if not rows:
        if strict:
            raise ValueError(f"{source_name} missing rows for condition {idx}, seed {seed}")
        return None
    series_rows: list[tuple[str, str, str]] = []
    in_window = 0
    for row in rows:
        raw_val = row.get(col, "")
        if raw_val == "":
            if strict:
                raise ValueError(f"missing {col} value in {source_name} for condition {idx}, seed {seed}")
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
                f"found {in_window} sample(s) in {source_name}, at least {min_samples} "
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
    source_name: str,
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
            source_name=source_name,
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
            cond_obs[col] = {"runs": runs, "replicas": diag["replicas"], **_ensemble_fields(diag)}
        primary = cond_obs[column]
        condition_reports.append(
            {
                "condition_index": idx,
                "params": cond.get("params", {}),
                "runs": primary["runs"],
                "replicas": primary["replicas"],
                **_ensemble_fields(primary),
                "observables": cond_obs,
            }
        )
    return condition_reports, pymbar_version


def _diagnose_lab_metric(
    tmp_dir: Path,
    idx: int,
    seeds: list[int],
    col: str,
    source_name: str,
    fieldnames: list[str],
    grouped: dict[tuple[int, int], list[dict[str, str]]],
    *,
    strict: bool,
    start_step: int,
    stop_step: int | None,
    min_samples: int,
    detect: bool,
    sampling: Any,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    if not strict and col not in fieldnames:
        return None, None, False
    paths = _extract_lab_paths(
        tmp_dir,
        idx,
        seeds,
        col,
        grouped,
        source_name=source_name,
        start_step=start_step,
        stop_step=stop_step,
        min_samples=min_samples,
        strict=strict,
    )
    if paths is None:
        return None, None, True
    try:
        diag = sampling.diagnose(
            paths, column=col, start_step=start_step, stop_step=stop_step, detect=detect
        )
    except ValueError:
        if strict:
            raise
        return None, None, True
    runs = [
        dict(seed=seed, **(row | {"file": source_name}))
        for seed, row in zip(seeds, diag["runs"], strict=True)
    ]
    entry = {"runs": runs, "replicas": diag["replicas"], **_ensemble_fields(diag)}
    return entry, diag.get("pymbar_version"), False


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
    thermo_trace_csv: str | None = None,
) -> tuple[list[dict[str, Any]], str | None, list[str]]:
    """Diagnose lab thermodynamic and finite structural metrics per condition."""
    min_samples = getattr(sampling, "MIN_SAMPLES", 8)
    samples_fields, samples_grouped = _read_lab_samples(safe_file(directory, "samples.csv"), "samples.csv")
    if thermo_trace_csv is not None:
        trace_fields, trace_grouped = _read_lab_samples(
            safe_file(directory, thermo_trace_csv), thermo_trace_csv
        )
    else:
        trace_fields, trace_grouped = [], {}

    def _source_for(col_name: str) -> tuple[str, list[str], dict[tuple[int, int], list[dict[str, str]]]]:
        if thermo_trace_csv is not None and col_name in LAB_THERMO_COLUMNS:
            return thermo_trace_csv, trace_fields, trace_grouped
        return "samples.csv", samples_fields, samples_grouped

    primary_src, primary_fields, _ = _source_for(column)
    if column not in primary_fields:
        raise ValueError(f"{primary_src} missing required columns for {column}")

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
                source_name, fieldnames, grouped = _source_for(col)
                entry, ver, skipped = _diagnose_lab_metric(
                    tmp_dir,
                    idx,
                    seeds,
                    col,
                    source_name,
                    fieldnames,
                    grouped,
                    strict=(col == column),
                    start_step=start_step,
                    stop_step=stop_step,
                    min_samples=min_samples,
                    detect=detect,
                    sampling=sampling,
                )
                if skipped:
                    skipped_incomplete = True
                if entry is not None:
                    cond_obs[col] = entry
                    pymbar_version = ver
            primary = cond_obs[column]
            condition_reports.append(
                {
                    "condition_index": idx,
                    "params": cond.get("params", {}),
                    "runs": primary["runs"],
                    "replicas": primary["replicas"],
                    **_ensemble_fields(primary),
                    "observables": cond_obs,
                }
            )
    warnings = [SKIPPED_INCOMPLETE_METRIC_WARNING] if skipped_incomplete else []
    return condition_reports, pymbar_version, warnings
