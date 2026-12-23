"""FD-safe I/O primitives, bundle validation context, and shared constants for research_mcp."""

from __future__ import annotations

import csv
import json
import os
import re
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    import bundle_contract as _contract
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
    "volume",
)
ORDER_OBSERVABLES = ("mean_abs_psi6", "global_psi6", "mean_q6", "global_q6")
DRIFT_FIELDS = ("temperature", "kinetic", "potential", "total", "pressure")
# Runs at constant pressure add the density. It is written only when it drifts.
DRIFT_FLAGS = (*DRIFT_FIELDS, "density")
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


class QueryValidationError(ValueError):
    """Fail-closed query parameter validation error safe to surface to MCP callers."""


def _unavailable(study: str, kind: str, reason: str, message: str, **extra: Any) -> dict[str, Any]:
    return dict(study=study, study_kind=kind, status="unavailable", reason=reason, message=message, **extra)


def _unavailable_curve(study: str, kind: str, reason: str, message: str, **extra: Any) -> dict[str, Any]:
    return _unavailable(
        study,
        kind,
        reason,
        message,
        total_rows=0,
        matched_rows=0,
        rows=[],
        next_offset=None,
        **extra,
    )


def _require(condition: Any) -> None:
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


@contextmanager
def _directory(name: Any, parent: int | None = None):
    # Directory descriptors pin each level. Open one component at a time.
    # https://docs.python.org/3/library/os.html#os.open
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("directory descriptors and O_NOFOLLOW are required, use macOS or Linux")
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _regular(info: os.stat_result, maximum: int) -> None:
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and 0 < info.st_size <= maximum)


@contextmanager
def _read(directory: int, name: str, maximum: int):
    _require(_safe_filename(name))
    _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), maximum)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "r", encoding="utf-8", newline="") as src:
        _regular(os.fstat(fd), maximum)
        yield src


def _json(directory: int, name: str, maximum: int = MAX_JSON) -> dict[str, Any]:
    with _read(directory, name, maximum) as src:
        obj = json.loads(src.read(maximum + 1))
    _require(isinstance(obj, dict))
    return obj


def _check_regular_fd(directory: int):
    def _check(name: str, maximum: int) -> None:
        _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), maximum)

    return _check


def _validate_v1(directory: int, raw: dict[str, Any]):
    return validate_legacy_v1_manifest(raw, check_file=_check_regular_fd(directory))


def _validate_v2(directory: int, raw: dict[str, Any]):
    return validate_manifest_v2(raw, check_file=_check_regular_fd(directory))


@contextmanager
def _bundle_context(root: int, study: str):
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
    except QueryValidationError:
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
def _bundle(root: int, study: str):
    with _bundle_context(root, study) as (directory, meta, _):
        yield directory, meta


def _page(offset: int, limit: int) -> None:
    if (
        type(offset) is not int
        or type(limit) is not int
        or not 0 <= offset <= 1_000_000
        or not 1 <= limit <= 50
    ):
        raise ValueError("offset must be 0..1000000 and limit must be 1..50")


def _resolve_condition(conditions: list[dict[str, Any]], condition: int | None) -> dict[str, Any]:
    _require(len(conditions) >= 1)
    if condition is None:
        return conditions[0]
    _require(type(condition) is int and condition >= 0)
    matches = [c for c in conditions if c["condition_index"] == condition]
    _require(len(matches) == 1)
    return matches[0]


def _short_str(value: Any, max_len: int = 64) -> str:
    _require(isinstance(value, str) and len(value) <= max_len)
    return value


def _opt_str(value: Any, max_len: int = 256) -> str | None:
    if value is None:
        return None
    return _short_str(value, max_len)


def _nonneg_int(value: Any) -> int:
    _require(type(value) is int and value >= 0)
    return value


def _warnings_list(warnings: Any) -> list[str]:
    _require(
        isinstance(warnings, list)
        and len(warnings) <= 12
        and all(isinstance(w, str) and re.fullmatch("[a-z_]{1,64}", w) for w in warnings)
    )
    return list(warnings)


def _diagnostic(row: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    result = {key: row[key] for key in fields}
    _require(all(v is None or _numeric(v) for v in result.values()))
    return dict(result, warnings=_warnings_list(row["warnings"]))
