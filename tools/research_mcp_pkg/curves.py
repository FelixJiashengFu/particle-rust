"""CSV parsers and curve query handlers for thermo, bond-order, S(k), and lab samples/modes."""

from __future__ import annotations

import csv
import math
import os
from itertools import islice
from typing import Any

from research_mcp_pkg.io import (
    COLUMN_RE,
    LAB_MODES,
    LAB_WARNING_RE,
    MAX_CSV,
    ORDER,
    SCHEMA_V1,
    SIGNED_INT_RE,
    SPECTRUM,
    THERMO,
    THERMO_SPECIES_COL_RE,
    _bundle,
    _bundle_context,
    _json,
    _numeric,
    _page,
    _PublicError,
    _read,
    _require,
    _resolve_condition,
)
from research_mcp_sweep import sweep_order_curve, sweep_structure_factor


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 64)
    val = float(raw)
    _require(math.isfinite(val))
    return val


def _parse_optional_prob(raw: Any) -> float | None:
    val = _parse_optional_float(raw)
    if val is not None:
        _require(0.0 <= val <= 1.0)
    return val


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    _require(isinstance(raw, str) and len(raw) <= 32 and raw.isascii() and raw.isdigit())
    return int(raw)


def _parse_optional_bool(raw: Any) -> bool | None:
    if raw is None or raw == "":
        return None
    _require(raw in ("true", "false"))
    return raw == "true"


def _parse_optional_lab_warnings(raw: Any) -> list[str] | None:
    if raw is None:
        return None
    _require(isinstance(raw, str) and len(raw) <= 1024)
    if raw == "":
        return []
    parts = raw.split(";")
    _require(len(parts) <= 32 and all(LAB_WARNING_RE.fullmatch(p) for p in parts))
    return parts


def _read_thermo_csv(
    directory: int, filename: str, offset: int, limit: int
) -> tuple[list[dict[str, int | float]], int | None]:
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
) -> tuple[list[dict[str, int | float | None]], int | None]:
    fcols: tuple[str, ...] = ("time", "temperature", "potential_per_site") if require_thermo else ("time",)
    req = {"condition", "seed", "step", *fcols}
    with _read(directory, filename, MAX_CSV) as src:
        records = csv.reader(src, strict=True)
        keys = tuple(next(records, ()))
        _require(
            len(set(keys)) == len(keys) and req.issubset(keys) and all(COLUMN_RE.fullmatch(k) for k in keys)
        )
        cond_col, seed_col = keys.index("condition"), keys.index("seed")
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
        rows = [
            _parse_lab_sample_row(keys, rec, fcols) for rec in islice(matching, offset, offset + limit + 1)
        ]
        return rows[:limit], (offset + limit if len(rows) > limit else None)


def _thermo_curve(
    root: int,
    study: str,
    seed: int,
    offset: int,
    limit: int,
    condition: int | None = None,
) -> dict[str, Any]:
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
            trace_csv = meta.get("thermo_trace_csv")
            lab_rows, next_offset = (
                _read_lab_samples_curve(directory, cond_idx, seed, offset, limit, trace_csv, True)
                if trace_csv is not None
                else _read_lab_samples_curve(directory, cond_idx, seed, offset, limit)
            )
            return dict(
                study=study,
                study_kind="lab",
                condition=cond_idx,
                seed=seed,
                offset=offset,
                rows=lab_rows,
                next_offset=next_offset,
            )
        raise ValueError("unsupported study_kind")


def _curve(root: int, study: str, seed: int, suffix: str, offset: int, limit: int) -> dict[str, Any]:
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
    directory: int, condition: int | None, seed: int | None, offset: int, limit: int
) -> tuple[list[dict[str, int | float]], int | None]:
    with _read(directory, "modes.csv", MAX_CSV) as src:
        records = csv.reader(src, strict=True)
        keys = tuple(next(records, ()))
        _require(keys == LAB_MODES)

        def _matches(rec: list[str]) -> bool:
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


def structure_factor_data(
    root: int,
    study: str,
    seed: int | None = None,
    offset: int = 0,
    limit: int = 20,
    condition: int | None = None,
) -> dict[str, Any]:
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            _require(seed is not None and seed in meta["seeds"])
            assert seed is not None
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
        if kind == "sweep":
            cond = _resolve_condition(conditions, condition)
            return sweep_structure_factor(
                lambda name, lim: _json(directory, name, lim), study, cond, meta["seeds"], seed, offset, limit
            )
        return dict(
            study=study,
            study_kind=kind,
            status="unavailable",
            reason="structure_factor_not_exported",
            message=f"{kind!r} bundles do not export structure-factor data.",
            rows=[],
            next_offset=None,
        )


def order_curve_data(
    root: int, study: str, seed: int, offset: int = 0, limit: int = 20, condition: int | None = None
) -> dict[str, Any]:
    _page(offset, limit)
    if condition is not None and (type(condition) is not int or condition < 0):
        raise ValueError("condition must be a nonnegative integer")
    with _bundle_context(root, study) as (directory, meta, conditions):
        kind = meta["study_kind"]
        if meta["schema"] == SCHEMA_V1 or kind == "research":
            _require(condition is None or condition == 0)
            return _curve(root, study, seed, "order", offset, limit)
        if kind == "sweep":
            _require(seed in meta["seeds"])
            cond = _resolve_condition(conditions, condition)
            return sweep_order_curve(
                lambda name, lim: _json(directory, name, lim), study, cond, meta["seeds"], seed, offset, limit
            )
        return dict(
            study=study,
            study_kind=kind,
            status="unavailable",
            reason="order_artifacts_unavailable",
            message=f"{kind!r} bundles do not include bond-order curves.",
            rows=[],
            next_offset=None,
        )
