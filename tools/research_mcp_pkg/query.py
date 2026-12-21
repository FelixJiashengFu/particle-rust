"""Fail-closed query validation, filtering, sorting, striding, and projection helpers for MCP tools."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from research_mcp_lab import LAB_EQUILIBRATION_STATUSES
from research_mcp_pkg.io import LAB_MODES, METRIC_RE, QueryValidationError, _numeric, _require

MAX_PARAM_FILTERS = 32
MAX_OBSERVABLES = 64
MAX_COLUMNS = 64
MAX_STRIDE = 1_000_000
VALID_CAVEAT_FLAGS = frozenset({"canonical_fluctuations", "any_drift_significant"})
VALID_SORT_ORDERS = frozenset({"asc", "desc"})
_RANGE_KEYS = frozenset({"min", "max"})


@dataclass(frozen=True)
class ConditionQuery:
    param_filters: dict[str, int | float | dict[str, int | float]] | None = None
    equilibration_statuses: frozenset[str] | None = None
    caveat_filter: dict[str, bool] | None = None
    observables: tuple[str, ...] | None = None
    sort_by: str | None = None
    sort_order: str = "asc"


@dataclass(frozen=True)
class CurveQuery:
    min_step: int | None = None
    max_step: int | None = None
    min_time: float | None = None
    max_time: float | None = None
    min_k: float | None = None
    max_k: float | None = None
    stride: int = 1
    columns: tuple[str, ...] | None = None


def _validate_param_filter_spec(key: Any, spec: Any) -> int | float | dict[str, int | float]:
    if not isinstance(key, str) or not 1 <= len(key) <= 128 or not key.isprintable():
        raise QueryValidationError("param_filters keys must be 1..128 printable characters")
    if _numeric(spec):
        return spec
    if not isinstance(spec, dict) or not spec or not set(spec).issubset(_RANGE_KEYS):
        raise QueryValidationError(f"param_filters[{key!r}] must be a finite number or {{min/max}} dict")
    clean: dict[str, int | float] = {}
    for bound_key, bound_val in spec.items():
        if not _numeric(bound_val):
            raise QueryValidationError(f"param_filters[{key!r}][{bound_key!r}] must be a finite number")
        clean[bound_key] = bound_val
    if "min" in clean and "max" in clean and clean["min"] > clean["max"]:
        raise QueryValidationError(f"param_filters[{key!r}] min must be <= max")
    return clean


def _validate_param_filters(raw: Any) -> dict[str, int | float | dict[str, int | float]] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise QueryValidationError("param_filters must be a mapping")
    if len(raw) > MAX_PARAM_FILTERS:
        raise QueryValidationError(f"param_filters supports at most {MAX_PARAM_FILTERS} entries")
    return {k: _validate_param_filter_spec(k, v) for k, v in raw.items()}


def _validate_equilibration_status(raw: Any) -> frozenset[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        if raw not in LAB_EQUILIBRATION_STATUSES:
            raise QueryValidationError(f"invalid equilibration_status: {raw!r}")
        return frozenset({raw})
    if not isinstance(raw, list) or not 1 <= len(raw) <= len(LAB_EQUILIBRATION_STATUSES):
        raise QueryValidationError(
            "equilibration_status must be a valid status or non-empty list of statuses"
        )
    for item in raw:
        if not isinstance(item, str) or item not in LAB_EQUILIBRATION_STATUSES:
            raise QueryValidationError(f"invalid equilibration_status: {item!r}")
    return frozenset(raw)


def _validate_caveat_filter(raw: Any) -> dict[str, bool] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or len(raw) > len(VALID_CAVEAT_FLAGS):
        raise QueryValidationError("caveat_filter must be a mapping of caveat flags to booleans")
    clean: dict[str, bool] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or key not in VALID_CAVEAT_FLAGS:
            raise QueryValidationError(f"unknown caveat_filter flag: {key!r}")
        if type(val) is not bool:
            raise QueryValidationError(f"caveat_filter[{key!r}] must be a boolean")
        clean[key] = val
    return clean


def _validate_observables_arg(raw: Any) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_OBSERVABLES:
        raise QueryValidationError(f"observables must be a list of 1..{MAX_OBSERVABLES} names")
    out: list[str] = []
    seen: set[str] = set()
    for name in raw:
        if not isinstance(name, str) or not METRIC_RE.fullmatch(name):
            raise QueryValidationError(f"invalid observable name: {name!r}")
        if name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def validate_condition_query(
    *,
    param_filters: dict[str, Any] | None = None,
    equilibration_status: str | list[str] | None = None,
    caveat_filter: dict[str, bool] | None = None,
    observables: list[str] | None = None,
    sort_by: str | None = None,
    sort_order: str = "asc",
) -> ConditionQuery:
    if not isinstance(sort_order, str) or sort_order not in VALID_SORT_ORDERS:
        raise QueryValidationError("sort_order must be 'asc' or 'desc'")
    if sort_by is not None and (
        not isinstance(sort_by, str) or not 1 <= len(sort_by) <= 128 or not sort_by.isprintable()
    ):
        raise QueryValidationError("sort_by must be a 1..128 character string")
    return ConditionQuery(
        param_filters=_validate_param_filters(param_filters),
        equilibration_statuses=_validate_equilibration_status(equilibration_status),
        caveat_filter=_validate_caveat_filter(caveat_filter),
        observables=_validate_observables_arg(observables),
        sort_by=sort_by,
        sort_order=sort_order,
    )


def _validate_int_range(min_val: Any, max_val: Any, label: str) -> tuple[int | None, int | None]:
    for bound_name, val in ((f"min_{label}", min_val), (f"max_{label}", max_val)):
        if val is not None and (type(val) is not int or not 0 <= val < 2**64):
            raise QueryValidationError(f"{bound_name} must be a nonnegative 64-bit integer")
    if min_val is not None and max_val is not None and min_val > max_val:
        raise QueryValidationError(f"min_{label} must be <= max_{label}")
    return min_val, max_val


def _validate_float_range(min_val: Any, max_val: Any, label: str) -> tuple[float | None, float | None]:
    for bound_name, val in ((f"min_{label}", min_val), (f"max_{label}", max_val)):
        if val is not None and not _numeric(val):
            raise QueryValidationError(f"{bound_name} must be a finite number")
    lo = float(min_val) if min_val is not None else None
    hi = float(max_val) if max_val is not None else None
    if lo is not None and hi is not None and lo > hi:
        raise QueryValidationError(f"min_{label} must be <= max_{label}")
    return lo, hi


def _validate_stride(stride: Any) -> int:
    if type(stride) is not int or not 1 <= stride <= MAX_STRIDE:
        raise QueryValidationError(f"stride must be an integer in 1..{MAX_STRIDE}")
    return stride


def _validate_columns_arg(columns: Any) -> tuple[str, ...] | None:
    if columns is None:
        return None
    if not isinstance(columns, list) or not 1 <= len(columns) <= MAX_COLUMNS:
        raise QueryValidationError(f"columns must be a list of 1..{MAX_COLUMNS} column names")
    out: list[str] = []
    seen: set[str] = set()
    for col in columns:
        if not isinstance(col, str) or not 1 <= len(col) <= 128 or not col.isprintable():
            raise QueryValidationError(f"invalid column name: {col!r}")
        if col not in seen:
            seen.add(col)
            out.append(col)
    return tuple(out)


def validate_time_curve_query(
    *,
    min_step: int | None = None,
    max_step: int | None = None,
    min_time: float | None = None,
    max_time: float | None = None,
    stride: int = 1,
    columns: list[str] | None = None,
) -> CurveQuery:
    lo_step, hi_step = _validate_int_range(min_step, max_step, "step")
    lo_time, hi_time = _validate_float_range(min_time, max_time, "time")
    return CurveQuery(
        min_step=lo_step,
        max_step=hi_step,
        min_time=lo_time,
        max_time=hi_time,
        stride=_validate_stride(stride),
        columns=_validate_columns_arg(columns),
    )


def validate_sf_query(
    *,
    min_k: float | None = None,
    max_k: float | None = None,
    min_step: int | None = None,
    max_step: int | None = None,
    stride: int = 1,
    columns: list[str] | None = None,
) -> CurveQuery:
    lo_k, hi_k = _validate_float_range(min_k, max_k, "k")
    lo_step, hi_step = _validate_int_range(min_step, max_step, "step")
    return CurveQuery(
        min_step=lo_step,
        max_step=hi_step,
        min_k=lo_k,
        max_k=hi_k,
        stride=_validate_stride(stride),
        columns=_validate_columns_arg(columns),
    )


def validate_columns_against_header(
    columns: tuple[str, ...] | None, available: Sequence[str]
) -> tuple[str, ...] | None:
    if columns is None:
        return None
    avail_set = set(available)
    for col in columns:
        if col not in avail_set:
            raise QueryValidationError(f"unknown column: {col!r}")
    return columns


def _matches_param_filters(
    params: dict[str, Any], filters: dict[str, int | float | dict[str, int | float]]
) -> bool:
    for key, spec in filters.items():
        if key not in params:
            return False
        val = params[key]
        if not _numeric(val):
            return False
        if isinstance(spec, dict):
            if "min" in spec and val < spec["min"]:
                return False
            if "max" in spec and val > spec["max"]:
                return False
        elif val != spec:
            return False
    return True


def _matches_caveat_filter(cond: dict[str, Any], caveat_filter: dict[str, bool]) -> bool:
    cav = cond.get("caveats")
    if not isinstance(cav, dict):
        return False
    for flag, expected in caveat_filter.items():
        actual = cav.get(flag)
        if type(actual) is not bool or actual is not expected:
            return False
    return True


def _condition_matches(cond: dict[str, Any], query: ConditionQuery) -> bool:
    if query.param_filters and not _matches_param_filters(cond.get("params", {}), query.param_filters):
        return False
    if query.equilibration_statuses is not None:
        if cond.get("equilibration_status") not in query.equilibration_statuses:
            return False
    if query.caveat_filter and not _matches_caveat_filter(cond, query.caveat_filter):
        return False
    return True


def _resolve_sort_target(
    sort_by: str, available_params: set[str], available_obs: set[str]
) -> tuple[str, str]:
    if sort_by == "condition_index":
        return ("index", "condition_index")
    if sort_by.startswith("param:"):
        name = sort_by[len("param:") :]
        if name not in available_params:
            raise QueryValidationError(f"unknown sort_by parameter: {name!r}")
        return ("param", name)
    if sort_by.startswith("observable:"):
        name = sort_by[len("observable:") :]
        if name not in available_obs:
            raise QueryValidationError(f"unknown sort_by observable: {name!r}")
        return ("observable", name)
    if sort_by in available_obs:
        return ("observable", sort_by)
    if sort_by in available_params:
        return ("param", sort_by)
    raise QueryValidationError(f"unknown sort_by field: {sort_by!r}")


def _extract_sort_value(cond: dict[str, Any], kind: str, name: str) -> float | None:
    if kind == "index":
        return float(cond["condition_index"])
    if kind == "param":
        val = cond.get("params", {}).get(name)
        return float(val) if isinstance(val, (int, float)) and _numeric(val) else None
    obs_entry = cond.get("observables", {}).get(name)
    if not isinstance(obs_entry, dict):
        return None
    mean = obs_entry.get("mean")
    return float(mean) if isinstance(mean, (int, float)) and _numeric(mean) else None


def _sort_conditions(
    conds: list[dict[str, Any]], kind: str, name: str, sort_order: str
) -> list[dict[str, Any]]:
    present: list[tuple[float, int, dict[str, Any]]] = []
    missing: list[tuple[int, dict[str, Any]]] = []
    for cond in conds:
        val = _extract_sort_value(cond, kind, name)
        idx = int(cond["condition_index"])
        if val is None:
            missing.append((idx, cond))
        else:
            present.append((val, idx, cond))
    if sort_order == "desc":
        present.sort(key=lambda item: (-item[0], item[1]))
    else:
        present.sort(key=lambda item: (item[0], item[1]))
    missing.sort(key=lambda item: item[0])
    return [item[2] for item in present] + [item[1] for item in missing]


def apply_condition_query(
    all_conds: list[dict[str, Any]],
    query: ConditionQuery,
    offset: int,
    limit: int,
) -> tuple[list[dict[str, Any]], int, int | None]:
    available_params = {k for c in all_conds for k in c.get("params", {})}
    available_obs = {k for c in all_conds for k in c.get("observables", {})}
    if query.observables is not None:
        for name in query.observables:
            if name not in available_obs:
                raise QueryValidationError(f"unknown observable: {name!r}")
    sort_target = (
        _resolve_sort_target(query.sort_by, available_params, available_obs)
        if query.sort_by is not None
        else None
    )

    filtered = [c for c in all_conds if _condition_matches(c, query)]
    if sort_target is not None:
        filtered = _sort_conditions(filtered, sort_target[0], sort_target[1], query.sort_order)

    matched = len(filtered)
    page = filtered[offset : offset + limit]
    if query.observables is not None:
        selected = query.observables
        page = [
            {**c, "observables": {k: c["observables"][k] for k in selected if k in c.get("observables", {})}}
            for c in page
        ]
    next_offset = offset + limit if offset + limit < matched else None
    return page, matched, next_offset


def matches_curve_range(
    query: CurveQuery,
    *,
    step: int | None = None,
    time: float | None = None,
    k_val: float | None = None,
) -> bool:
    if query.min_step is not None and (step is None or step < query.min_step):
        return False
    if query.max_step is not None and (step is None or step > query.max_step):
        return False
    if query.min_time is not None and (time is None or time < query.min_time):
        return False
    if query.max_time is not None and (time is None or time > query.max_time):
        return False
    if query.min_k is not None and (k_val is None or k_val < query.min_k):
        return False
    if query.max_k is not None and (k_val is None or k_val > query.max_k):
        return False
    return True


def project_row(row: dict[str, Any], columns: tuple[str, ...] | None) -> dict[str, Any]:
    if columns is None:
        return row
    return {col: row[col] for col in columns}


def paginate_curve_items(
    items: Iterable[tuple[Any, int | None, float | None, float | None]],
    query: CurveQuery,
    offset: int,
    limit: int,
) -> tuple[list[Any], int, int, int | None]:
    """Count total rows, filter by range, apply stride, and return page items plus counts."""
    total_rows = 0
    range_matches = 0
    matched_rows = 0
    page_items: list[Any] = []
    end = offset + limit
    stride = query.stride
    for payload, step, time, k_val in items:
        total_rows += 1
        if not matches_curve_range(query, step=step, time=time, k_val=k_val):
            continue
        if range_matches % stride == 0:
            if offset <= matched_rows < end:
                page_items.append(payload)
            matched_rows += 1
        range_matches += 1
    next_offset = offset + limit if offset + limit < matched_rows else None
    return page_items, total_rows, matched_rows, next_offset


def parse_lab_key_int(raw: str) -> int:
    _require(len(raw) <= 32 and raw.isascii() and raw.isdigit())
    return int(raw)


def parse_required_int(raw: str) -> int:
    _require(len(raw) <= 64 and raw.isascii() and raw.isdigit())
    return int(raw)


def parse_required_float(raw: str) -> float:
    _require(len(raw) <= 64)
    val = float(raw)
    _require(_numeric(val))
    return val


def step_time_stream(
    records: Iterator[list[str]],
    width: int,
    step_idx: int,
    time_idx: int,
    need_step: bool,
    need_time: bool,
) -> Iterator[tuple[list[str], int | None, float | None, float | None]]:
    for rec in records:
        _require(len(rec) == width)
        step = parse_required_int(rec[step_idx]) if need_step else None
        time = parse_required_float(rec[time_idx]) if need_time else None
        yield rec, step, time, None


def sk_stream(
    records: Iterator[list[str]], width: int, k_idx: int, need_k: bool
) -> Iterator[tuple[list[str], int | None, float | None, float | None]]:
    for rec in records:
        _require(len(rec) == width)
        k_val = parse_required_float(rec[k_idx]) if need_k else None
        yield rec, None, None, k_val


def lab_modes_stream(
    records: Iterator[list[str]],
    condition: int | None,
    seed: int | None,
    need_step: bool,
    need_k: bool,
) -> Iterator[tuple[list[str], int | None, float | None, float | None]]:
    for rec in records:
        _require(len(rec) == len(LAB_MODES))
        row_cond = parse_lab_key_int(rec[0])
        row_seed = parse_lab_key_int(rec[1])
        if condition is not None and row_cond != condition:
            continue
        if seed is not None and row_seed != seed:
            continue
        step = parse_required_int(rec[2]) if need_step else None
        k_val = (
            math.hypot(
                parse_required_float(rec[6]),
                parse_required_float(rec[7]),
                parse_required_float(rec[8]),
            )
            if need_k
            else None
        )
        yield rec, step, None, k_val
