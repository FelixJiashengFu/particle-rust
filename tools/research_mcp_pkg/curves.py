"""CSV parsers and curve query handlers for thermo, bond-order, S(k), and lab samples/modes."""

from __future__ import annotations

import csv
import os
from typing import Any

from research_mcp_lab import (
    parse_optional_bool as _parse_optional_bool,
)
from research_mcp_lab import (
    parse_optional_float as _parse_optional_float,
)
from research_mcp_lab import (
    parse_optional_int as _parse_optional_int,
)
from research_mcp_lab import (
    parse_optional_lab_warnings as _parse_optional_lab_warnings,
)
from research_mcp_lab import (
    parse_optional_prob as _parse_optional_prob,
)
from research_mcp_pkg.io import (
    COLUMN_RE,
    LAB_MODES,
    MAX_CSV,
    ORDER,
    SCHEMA_V1,
    SIGNED_INT_RE,
    SPECTRUM,
    THERMO,
    THERMO_SPECIES_COL_RE,
    QueryValidationError,
    _bundle,
    _bundle_context,
    _json,
    _numeric,
    _page,
    _read,
    _require,
    _resolve_condition,
    _unavailable_curve,
)
from research_mcp_pkg.query import (
    CurveQuery,
    lab_modes_stream,
    paginate_curve_items,
    parse_lab_key_int,
    project_row,
    sk_stream,
    step_time_stream,
    validate_columns_against_header,
    validate_sf_query,
    validate_time_curve_query,
)
from research_mcp_sweep import sweep_order_curve, sweep_structure_factor

__all__ = [
    "_curve",
    "_parse_optional_bool",
    "_parse_optional_float",
    "_parse_optional_int",
    "_parse_optional_lab_warnings",
    "_parse_optional_prob",
    "_thermo_curve",
    "order_curve_data",
    "structure_factor_data",
]


def _parse_thermo_row(keys: tuple[str, ...], record: list[str]) -> dict[str, int | float]:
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
    return row


def _read_thermo_csv(
    directory: int, filename: str, offset: int, limit: int, query: CurveQuery | None = None
) -> tuple[list[dict[str, int | float]], int | None, int, int]:
    active = query or CurveQuery()
    with _read(directory, filename, MAX_CSV) as src:
        records = csv.reader((line for line in src if not line.startswith("#")), strict=True)
        keys = tuple(next(records, ()))
        _require(len(keys) >= 2 and len(set(keys)) == len(keys) and {"step", "time"}.issubset(keys))
        _require(all(k in THERMO or THERMO_SPECIES_COL_RE.fullmatch(k) for k in keys))
        cols = validate_columns_against_header(active.columns, keys)
        need_step = active.min_step is not None or active.max_step is not None
        need_time = active.min_time is not None or active.max_time is not None
        stream = step_time_stream(
            records, len(keys), keys.index("step"), keys.index("time"), need_step, need_time
        )
        page_recs, total_rows, matched_rows, next_offset = paginate_curve_items(stream, active, offset, limit)
        rows = [project_row(_parse_thermo_row(keys, rec), cols) for rec in page_recs]
        return rows, next_offset, total_rows, matched_rows


def _parse_lab_sample_row(
    keys: tuple[str, ...],
    record: list[str],
    float_cols: tuple[str, ...] = ("time",),
) -> dict[str, int | float | None]:
    row: dict[str, int | float | None] = {}
    int_cols = ("condition", "seed", "step", "centers", "fitted")
    for key, value in zip(keys, record, strict=True):
        _require(len(value) <= 64)
        if key in int_cols:
            _require(value.isascii() and value.isdigit())
            row[key] = int(value)
        elif key in float_cols:
            val = float(value)
            _require(_numeric(val))
            row[key] = val
        else:
            row[key] = _parse_optional_float(value)
    return row


def _read_lab_samples_curve(
    directory: int,
    cond_idx: int,
    seed: int,
    offset: int,
    limit: int,
    filename: str = "samples.csv",
    require_thermo: bool = False,
    query: CurveQuery | None = None,
) -> tuple[list[dict[str, int | float | None]], int | None, int, int]:
    active = query or CurveQuery()
    fcols: tuple[str, ...] = ("time", "temperature", "potential_per_site") if require_thermo else ("time",)
    req = {"condition", "seed", "step", *fcols}
    with _read(directory, filename, MAX_CSV) as src:
        records = csv.reader(src, strict=True)
        keys = tuple(next(records, ()))
        _require(
            len(set(keys)) == len(keys) and req.issubset(keys) and all(COLUMN_RE.fullmatch(k) for k in keys)
        )
        cols = validate_columns_against_header(active.columns, keys)
        cond_col, seed_col = keys.index("condition"), keys.index("seed")

        def _matches(rec: list[str]) -> bool:
            _require(len(rec) == len(keys))
            row_cond = parse_lab_key_int(rec[cond_col])
            row_seed = parse_lab_key_int(rec[seed_col])
            return row_cond == cond_idx and row_seed == seed

        matching = (rec for rec in records if _matches(rec))
        need_step = active.min_step is not None or active.max_step is not None
        need_time = active.min_time is not None or active.max_time is not None
        stream = step_time_stream(
            matching, len(keys), keys.index("step"), keys.index("time"), need_step, need_time
        )
        page_recs, total_rows, matched_rows, next_offset = paginate_curve_items(stream, active, offset, limit)
        rows = [project_row(_parse_lab_sample_row(keys, rec, fcols), cols) for rec in page_recs]
        return rows, next_offset, total_rows, matched_rows


def _curve_payload(
    study: str,
    offset: int,
    result: tuple[list[Any], int | None, int, int],
    **extra: Any,
) -> dict[str, Any]:
    rows, next_offset, total_rows, matched_rows = result
    return dict(
        study=study,
        **extra,
        offset=offset,
        total_rows=total_rows,
        matched_rows=matched_rows,
        rows=rows,
        next_offset=next_offset,
    )


def _thermo_curve(
    root: int,
    study: str,
    seed: int,
    offset: int,
    limit: int,
    condition: int | None = None,
    min_step: int | None = None,
    max_step: int | None = None,
    min_time: float | None = None,
    max_time: float | None = None,
    stride: int = 1,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    query = validate_time_curve_query(
        min_step=min_step,
        max_step=max_step,
        min_time=min_time,
        max_time=max_time,
        stride=stride,
        columns=columns,
    )
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if kind == "zao":
            return _unavailable_curve(
                study,
                "zao",
                "not_applicable",
                "ZAO conformer bundles do not contain thermodynamic time series.",
            )
        _require(seed in meta["seeds"])
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            res = _read_thermo_csv(directory, f"seed-{seed}.csv", offset, limit, query)
            return _curve_payload(study, offset, res, seed=seed)
        cond = _resolve_condition(meta, conditions, condition)
        cond_idx = cond["condition_index"]
        if kind == "sweep":
            thermo_files = cond.get("thermo_files")
            if not thermo_files:
                return _unavailable_curve(
                    study,
                    "sweep",
                    "thermo_files_missing",
                    "This sweep bundle does not list per-seed thermo CSV files in manifest.json.",
                    condition=cond_idx,
                    seed=seed,
                )
            tfile = thermo_files[meta["seeds"].index(seed)]
            res = _read_thermo_csv(directory, tfile, offset, limit, query)
            return _curve_payload(study, offset, res, study_kind="sweep", condition=cond_idx, seed=seed)
        if kind == "lab":
            trace_csv = meta.get("thermo_trace_csv")
            lab_res = (
                _read_lab_samples_curve(directory, cond_idx, seed, offset, limit, trace_csv, True, query)
                if trace_csv is not None
                else _read_lab_samples_curve(directory, cond_idx, seed, offset, limit, query=query)
            )
            return _curve_payload(study, offset, lab_res, study_kind="lab", condition=cond_idx, seed=seed)
        raise ValueError("unsupported study_kind")


def _parse_research_curve_row(
    keys: tuple[str, ...], record: list[str], suffix: str
) -> dict[str, int | float | None]:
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
        _require(all((row[k] is None) == (row["qualified_sites"] == 0) for k in keys[len(ORDER) :]))
    return row


def _curve(
    root: int,
    study: str,
    seed: int,
    suffix: str,
    offset: int,
    limit: int,
    query: CurveQuery | None = None,
) -> dict[str, Any]:
    _page(offset, limit)
    active = query or CurveQuery()
    if suffix == "sk" and (active.min_step is not None or active.max_step is not None):
        raise QueryValidationError("step filtering is only supported for lab modes.csv in structure_factor")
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
            cols = validate_columns_against_header(active.columns, keys)
            if suffix == "sk":
                need_k = active.min_k is not None or active.max_k is not None
                stream = sk_stream(records, len(keys), keys.index("k_mean"), need_k)
            else:
                need_step = active.min_step is not None or active.max_step is not None
                need_time = active.min_time is not None or active.max_time is not None
                stream = step_time_stream(
                    records, len(keys), keys.index("step"), keys.index("time"), need_step, need_time
                )
            page_recs, total_rows, matched_rows, next_offset = paginate_curve_items(
                stream, active, offset, limit
            )
            rows = [project_row(_parse_research_curve_row(keys, rec, suffix), cols) for rec in page_recs]
            return _curve_payload(study, offset, (rows, next_offset, total_rows, matched_rows), seed=seed)


def _parse_lab_mode_row(record: list[str]) -> dict[str, int | float]:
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


def _read_lab_modes_csv(
    directory: int,
    condition: int | None,
    seed: int | None,
    offset: int,
    limit: int,
    query: CurveQuery | None = None,
) -> tuple[list[dict[str, int | float]], int | None, int, int]:
    active = query or CurveQuery()
    with _read(directory, "modes.csv", MAX_CSV) as src:
        records = csv.reader(src, strict=True)
        keys = tuple(next(records, ()))
        _require(keys == LAB_MODES)
        cols = validate_columns_against_header(active.columns, keys)
        need_step = active.min_step is not None or active.max_step is not None
        need_k = active.min_k is not None or active.max_k is not None
        stream = lab_modes_stream(records, condition, seed, need_step, need_k)
        page_recs, total_rows, matched_rows, next_offset = paginate_curve_items(stream, active, offset, limit)
        rows = [project_row(_parse_lab_mode_row(rec), cols) for rec in page_recs]
        return rows, next_offset, total_rows, matched_rows


def structure_factor_data(
    root: int,
    study: str,
    seed: int | None = None,
    offset: int = 0,
    limit: int = 20,
    condition: int | None = None,
    min_k: float | None = None,
    max_k: float | None = None,
    min_step: int | None = None,
    max_step: int | None = None,
    stride: int = 1,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    query = validate_sf_query(
        min_k=min_k,
        max_k=max_k,
        min_step=min_step,
        max_step=max_step,
        stride=stride,
        columns=columns,
    )
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            _require(seed is not None and seed in meta["seeds"])
            assert seed is not None
            return _curve(root, study, seed, "sk", offset, limit, query=query)
        if kind == "lab":
            if condition is not None:
                _resolve_condition(meta, conditions, condition)
            if seed is not None:
                _require(seed in meta["seeds"])
            try:
                os.stat("modes.csv", dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                return _unavailable_curve(
                    study, "lab", "modes_csv_missing", "This lab bundle does not contain modes.csv."
                )
            res = _read_lab_modes_csv(directory, condition, seed, offset, limit, query)
            return _curve_payload(study, offset, res, study_kind="lab", condition=condition, seed=seed)
        if kind == "sweep":
            cond = _resolve_condition(meta, conditions, condition)
            return sweep_structure_factor(
                lambda name, lim: _json(directory, name, lim),
                study,
                cond,
                meta["seeds"],
                seed,
                offset,
                limit,
                query=query,
            )
        return _unavailable_curve(
            study,
            kind,
            "structure_factor_not_exported",
            f"{kind!r} bundles do not export structure-factor data.",
        )


def order_curve_data(
    root: int,
    study: str,
    seed: int,
    offset: int = 0,
    limit: int = 20,
    condition: int | None = None,
    min_step: int | None = None,
    max_step: int | None = None,
    min_time: float | None = None,
    max_time: float | None = None,
    stride: int = 1,
    columns: list[str] | None = None,
) -> dict[str, Any]:
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    query = validate_time_curve_query(
        min_step=min_step,
        max_step=max_step,
        min_time=min_time,
        max_time=max_time,
        stride=stride,
        columns=columns,
    )
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            return _curve(root, study, seed, "order", offset, limit, query=query)
        if kind == "sweep":
            _require(seed in meta["seeds"])
            cond = _resolve_condition(meta, conditions, condition)
            return sweep_order_curve(
                lambda name, lim: _json(directory, name, lim),
                study,
                cond,
                meta["seeds"],
                seed,
                offset,
                limit,
                query=query,
            )
        return _unavailable_curve(
            study,
            kind,
            "order_artifacts_unavailable",
            f"{kind!r} bundles do not include bond-order curves.",
        )
