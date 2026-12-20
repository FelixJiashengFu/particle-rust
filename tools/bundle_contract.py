"""Shared study bundle contract, safe file collection, and manifest validators.

Mirrors the native Rust contract in ``crates/hive-app/src/study_bundle.rs`` for
``hive-study/2`` bundles across ``research``, ``sweep``, ``lab``, and ``zao``
study kinds, while isolating read-only validation for legacy ``hive-research/1``
archives.
"""

from __future__ import annotations

import math
import os
import re
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

SCHEMA_V2 = "hive-study/2"
SCHEMA_V1 = "hive-research/1"
QM_SCHEMA = "hive-qm/1"
STUDY_KINDS = frozenset({"research", "sweep", "lab", "zao"})
MD_STUDY_KINDS = frozenset({"research", "sweep", "lab"})

MAX_JSON = 1024 * 1024
MAX_STUDY_JSON = 16 * MAX_JSON
MAX_CSV = 64 * MAX_JSON
MAX_SEEDS = 64
MAX_CONDITIONS = 256
MAX_AXES = 16
MAX_QM_RESULTS = 64

FILENAME_RE = re.compile(r"[a-zA-Z0-9_.-]{1,128}")
VERSION_RE = re.compile(r"[0-9A-Za-z._+-]{1,64}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
QM_TOOL_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
QM_LABEL_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")
QM_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")

LEGACY_V1_MANIFEST_KEYS = ("seeds", "steps", "backend", "cutoff", "thermo_every", "xyz_every")

FileChecker = Callable[[str, int], None]


def _require(condition: object, message: str = "invalid or incomplete research bundle") -> None:
    if not condition:
        raise ValueError(message)


def is_numeric(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)  # type: ignore[arg-type]


def is_safe_flat_filename(name: object) -> bool:
    return isinstance(name, str) and name not in (".", "..") and bool(FILENAME_RE.fullmatch(name))


def validate_seeds(seeds: object) -> list[int]:
    _require(isinstance(seeds, list) and 1 <= len(seeds) <= MAX_SEEDS, "expected 1..64 seeds")
    assert isinstance(seeds, list)
    _require(
        all(type(s) is int and 0 <= s < 2**64 for s in seeds),
        "expected unsigned 64-bit integer seeds",
    )
    _require(len(set(seeds)) == len(seeds), "expected distinct seeds")
    return list(seeds)


def validate_params(params: object) -> dict[str, int | float]:
    _require(isinstance(params, dict) and len(params) <= 64, "invalid parameter mapping")
    assert isinstance(params, dict)
    clean: dict[str, int | float] = {}
    for k, v in params.items():
        _require(isinstance(k, str) and 1 <= len(k) <= 128, "invalid parameter key")
        _require(is_numeric(v), "invalid parameter value")
        clean[k] = v
    return clean


def _collect_dir(directory: Path, *, root: bool, include_ro_crate: bool) -> list[tuple[str, Path]]:
    collected: list[tuple[str, Path]] = []
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        name = entry.name
        st = os.lstat(entry)
        if not is_safe_flat_filename(name) or stat.S_ISLNK(st.st_mode):
            raise ValueError("expected a flat bundle with regular files and no links")
        if root and stat.S_ISDIR(st.st_mode):
            # Mirror study_bundle.rs: allow exactly one level of run_c* subdirectories.
            if not name.startswith("run_c"):
                raise ValueError("expected a flat bundle with regular files and no links")
            for child_rel, child_path in _collect_dir(entry, root=False, include_ro_crate=True):
                collected.append((f"{name}/{child_rel}", child_path))
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise ValueError("expected a flat bundle with regular files and no links")
        if root and name == "SHA256SUMS.txt":
            continue
        if root and not include_ro_crate and name == "ro-crate-metadata.json":
            continue
        collected.append((name, entry))
    collected.sort(key=lambda item: item[0])
    return collected


def collect_bundle_files(directory: Path, *, include_ro_crate: bool = True) -> list[tuple[str, Path]]:
    """Collect regular, non-linked bundle files mirroring ``study_bundle.rs::collect_files``.

    Allows at most one level of ``run_c*`` subdirectories (for ``sweep --out-bundles``),
    rejects symlinks, hardlinks (``st_nlink != 1``), unsafe filenames, directories outside
    ``run_c*``, and nested subdirectories deeper than one level.
    """
    return _collect_dir(Path(directory), root=True, include_ro_crate=include_ro_crate)


def required_v2_files(kind: str, manifest: dict[str, Any]) -> set[str]:
    """Return the complete set of required relative file paths for a ``hive-study/2`` bundle."""
    base = {"manifest.json", "ro-crate-metadata.json"}
    if kind == "sweep":
        required = base | {"sweep_summary.json", "sweep_table.csv"}
    elif kind == "lab":
        required = base | {"study.json", "summary.csv", "samples.csv", "sites.csv", "modes.csv", "index.html"}
    elif kind == "research":
        required = base | {"config.yml", "index.html"}
    elif kind == "zao":
        required = base | {"molecule.json", "energies.csv", "ensemble.sdf"}
    else:
        raise ValueError(f"unsupported study_kind in hive-study/2 manifest: {kind!r}")

    artifacts = manifest.get("artifacts")
    if isinstance(artifacts, dict):
        for value in artifacts.values():
            if isinstance(value, str):
                required.add(value)
    return required


def _validate_v2_axes(raw_axes: Any) -> list[dict[str, Any]]:
    _require(isinstance(raw_axes, list) and len(raw_axes) <= MAX_AXES, "invalid parameter_axes")
    axes: list[dict[str, Any]] = []
    for axis in raw_axes:
        _require(isinstance(axis, dict), "invalid parameter axis entry")
        path = axis.get("path")
        values = axis.get("values")
        _require(isinstance(path, str) and 1 <= len(path) <= 128, "invalid parameter axis path")
        _require(
            isinstance(values, list)
            and 1 <= len(values) <= MAX_CONDITIONS
            and all(is_numeric(v) for v in values),
            "invalid parameter axis values",
        )
        axes.append({"path": path, "values": values})
    return axes


def _validate_v2_conditions(raw_conditions: Any, kind: str, seeds: list[int]) -> list[dict[str, Any]]:
    min_conditions = 0 if kind == "zao" else 1
    _require(
        isinstance(raw_conditions, list) and min_conditions <= len(raw_conditions) <= MAX_CONDITIONS,
        "invalid conditions in manifest",
    )
    assert isinstance(raw_conditions, list)
    seen_indices: set[int] = set()
    conditions: list[dict[str, Any]] = []
    for cond in raw_conditions:
        _require(isinstance(cond, dict), "invalid condition entry")
        idx = cond.get("condition_index")
        _require(type(idx) is int and 0 <= idx < 1_000_000 and idx not in seen_indices)
        seen_indices.add(idx)
        params = validate_params(cond.get("params", {}))
        file_lists: dict[str, list[str] | None] = {}
        for key in ("run_files", "thermo_files", "xyz_files"):
            files = cond.get(key)
            if files is not None:
                _require(
                    isinstance(files, list)
                    and len(files) == len(seeds)
                    and all(is_safe_flat_filename(f) for f in files),
                    f"invalid {key} in condition",
                )
            file_lists[key] = files
        config_file = cond.get("config_file")
        if config_file is not None:
            _require(is_safe_flat_filename(config_file), "invalid config_file in condition")
        conditions.append(
            {
                "condition_index": idx,
                "params": params,
                "run_files": file_lists["run_files"],
                "thermo_files": file_lists["thermo_files"],
                "xyz_files": file_lists["xyz_files"],
                "config_file": config_file,
            }
        )
    return conditions


def _require_artifacts(
    artifacts: dict[str, Any],
    check_file: FileChecker | None,
    specs: tuple[tuple[str, str, int], ...],
) -> None:
    for key, filename, limit in specs:
        _require(artifacts.get(key) == filename)
        if check_file is not None:
            check_file(filename, limit)


def _check_sweep_condition_files(conditions: list[dict[str, Any]], check_file: FileChecker) -> None:
    for cond in conditions:
        for fname in cond["run_files"] or ():
            check_file(fname, MAX_STUDY_JSON)
        for fname in cond["thermo_files"] or ():
            check_file(fname, MAX_CSV)
        for fname in cond.get("xyz_files") or ():
            check_file(fname, MAX_CSV)


def _check_v2_kind_files(
    artifacts: dict[str, Any],
    kind: str,
    seeds: list[int],
    conditions: list[dict[str, Any]],
    check_file: FileChecker,
) -> None:
    if kind == "sweep":
        _check_sweep_condition_files(conditions, check_file)
    elif kind == "lab":
        for key in ("thermo_trace_csv", "sites_csv", "modes_csv"):
            if (fname := artifacts.get(key)) is not None:
                check_file(fname, MAX_CSV)
    elif kind == "research":
        check_file("config.yml", MAX_JSON)
        for seed in seeds:
            for suffix in (".csv", "-order.csv", "-sk.csv"):
                check_file(f"seed-{seed}{suffix}", MAX_CSV)
    elif kind == "zao":
        if (embedding := artifacts.get("embedding_csv")) is not None:
            check_file(embedding, MAX_CSV)


def _validate_v2_artifacts(
    artifacts: Any,
    kind: str,
    seeds: list[int],
    conditions: list[dict[str, Any]],
    check_file: FileChecker | None,
) -> None:
    _require(isinstance(artifacts, dict), "invalid artifact mapping")
    assert isinstance(artifacts, dict)
    for v in artifacts.values():
        _require(v is None or is_safe_flat_filename(v), "unsafe artifact filename")

    required_by_kind: dict[str, tuple[tuple[str, str, int], ...]] = {
        "sweep": (
            ("sweep_summary", "sweep_summary.json", MAX_STUDY_JSON),
            ("sweep_table", "sweep_table.csv", MAX_CSV),
        ),
        "lab": (
            ("study_json", "study.json", MAX_STUDY_JSON),
            ("summary_csv", "summary.csv", MAX_CSV),
            ("samples_csv", "samples.csv", MAX_CSV),
        ),
        "zao": (
            ("molecule_json", "molecule.json", MAX_JSON),
            ("energies_csv", "energies.csv", MAX_CSV),
            ("ensemble_sdf", "ensemble.sdf", MAX_CSV),
        ),
    }
    if kind in required_by_kind:
        _require_artifacts(artifacts, check_file, required_by_kind[kind])

    if check_file is not None:
        _check_v2_kind_files(artifacts, kind, seeds, conditions, check_file)
        if (report_html := artifacts.get("report_html")) is not None:
            check_file(report_html, MAX_STUDY_JSON)
        if (ro_crate := artifacts.get("ro_crate")) is not None:
            check_file(ro_crate, MAX_JSON)


def _validate_v2_diagnostics(
    raw: dict[str, Any],
    artifacts: dict[str, Any],
    check_file: FileChecker | None,
) -> bool:
    diag_meta = raw.get("diagnostics")
    if diag_meta is not None:
        _require(isinstance(diag_meta, dict))
        status = diag_meta.get("status")
        _require(status in ("available", "unavailable"))
        if status == "available":
            _require(diag_meta.get("file") == "diagnostics.json")
            if check_file is not None:
                check_file("diagnostics.json", MAX_JSON)
            return True
        return False
    if artifacts.get("diagnostics") == "diagnostics.json":
        if check_file is not None:
            check_file("diagnostics.json", MAX_JSON)
        return True
    return False


def _validate_qm_summary(raw_summary: Any) -> dict[str, int | float | bool | None]:
    _require(isinstance(raw_summary, dict) and len(raw_summary) <= 32, "invalid qm summary")
    assert isinstance(raw_summary, dict)
    clean: dict[str, int | float | bool | None] = {}
    for key, val in raw_summary.items():
        _require(isinstance(key, str) and bool(QM_KEY_RE.fullmatch(key)), "invalid qm summary key")
        _require(val is None or type(val) is bool or is_numeric(val), "invalid qm summary value")
        clean[key] = val
    return clean


def validate_qm_results(
    raw_qm: Any,
    seeds: list[int],
    check_file: FileChecker | None = None,
    *,
    condition_indices: set[int] | frozenset[int] | None = None,
) -> list[dict[str, Any]]:
    """Validate optional manifest['qm_results'] descriptors and check referenced files."""
    if raw_qm is None:
        return []
    _require(isinstance(raw_qm, list) and len(raw_qm) <= MAX_QM_RESULTS, "invalid qm_results list")
    assert isinstance(raw_qm, list)
    allowed = {0} if condition_indices is None else condition_indices
    seen_files: set[str] = set()
    clean: list[dict[str, Any]] = []
    for item in raw_qm:
        _require(isinstance(item, dict), "invalid qm_results entry")
        fname = item.get("file")
        _require(
            is_safe_flat_filename(fname) and isinstance(fname, str) and fname.endswith(".json"),
            "invalid qm result filename",
        )
        assert isinstance(fname, str)
        _require(fname not in seen_files, "duplicate qm result filename")
        seen_files.add(fname)
        _require(item.get("schema") == QM_SCHEMA, "unsupported qm result schema")
        tool = item.get("tool")
        _require(isinstance(tool, str) and bool(QM_TOOL_RE.fullmatch(tool)), "invalid qm tool name")
        method = item.get("method")
        _require(isinstance(method, str) and 1 <= len(method) <= 64, "invalid qm method")
        basis = item.get("basis")
        _require(basis is None or (isinstance(basis, str) and 1 <= len(basis) <= 64), "invalid qm basis")
        seed = item.get("seed")
        _require(seed is None or (type(seed) is int and seed in seeds), "invalid qm seed")
        condition = item.get("condition")
        _require(
            condition is None or (type(condition) is int and condition in allowed), "invalid qm condition"
        )
        label = item.get("label")
        label_ok = label is None or (isinstance(label, str) and bool(QM_LABEL_RE.fullmatch(label)))
        _require(label_ok, "invalid qm label")
        digest = item.get("sha256")
        sha_ok = digest is None or (isinstance(digest, str) and bool(SHA256_RE.fullmatch(digest)))
        _require(sha_ok, "invalid qm sha256")
        summary = _validate_qm_summary(item.get("summary", {}))
        if check_file is not None:
            check_file(fname, MAX_JSON)
        clean.append(
            dict(
                file=fname,
                schema=QM_SCHEMA,
                tool=tool,
                method=method,
                basis=basis,
                seed=seed,
                condition=condition,
                label=label,
                sha256=digest,
                summary=summary,
            )
        )
    return clean


def _validate_v2_optional_meta(raw: dict[str, Any], kind: str, meta: dict[str, Any]) -> None:
    if "name" in raw and raw["name"] is not None:
        _require(isinstance(raw["name"], str) and 1 <= len(raw["name"]) <= 256)
        meta["name"] = raw["name"]
    if "preset" in raw and raw["preset"] is not None:
        _require(isinstance(raw["preset"], str) and 1 <= len(raw["preset"]) <= 128)
        meta["preset"] = raw["preset"]
    if kind == "zao":
        _require(raw.get("units") == "physical", "unexpected units for zao bundle")
        _require(raw.get("length_unit") == "angstrom", "invalid length_unit for zao bundle")
        _require(raw.get("energy_unit") == "kcal/mol", "invalid energy_unit for zao bundle")
        meta["units"] = "physical"
        meta["length_unit"] = "angstrom"
        meta["energy_unit"] = "kcal/mol"
    else:
        _require(raw.get("units") == "reduced", f"unexpected units for {kind} bundle")
        _require(raw.get("length_unit") is None, f"unexpected length_unit for {kind} bundle")
        _require(raw.get("energy_unit") is None, f"unexpected energy_unit for {kind} bundle")
        meta["units"] = "reduced"
    if "config_sha256" in raw and raw["config_sha256"] is not None:
        _require(isinstance(raw["config_sha256"], str) and bool(SHA256_RE.fullmatch(raw["config_sha256"])))
        meta["config_sha256"] = raw["config_sha256"]
    openmm_passed = raw.get("openmm_passed")
    _require(openmm_passed is None or type(openmm_passed) is bool)
    meta["openmm_passed"] = openmm_passed
    if "sk_start_step" in raw and raw["sk_start_step"] is not None:
        _require(type(raw["sk_start_step"]) is int and 0 <= raw["sk_start_step"] < 2**64)
        meta["sk_start_step"] = raw["sk_start_step"]
    if "sk_window_mode" in raw and raw["sk_window_mode"] is not None:
        _require(raw["sk_window_mode"] in ("auto", "manual"))
        meta["sk_window_mode"] = raw["sk_window_mode"]


def validate_manifest_v2(
    raw: dict[str, Any],
    *,
    check_file: FileChecker | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate a ``hive-study/2`` manifest and optionally check referenced files via ``check_file``.

    Returns ``(meta, conditions)`` containing only allowlisted metadata fields.
    """
    _require(raw.get("schema") == SCHEMA_V2, "unsupported manifest schema")
    kind = raw.get("study_kind")
    _require(
        isinstance(kind, str) and kind in STUDY_KINDS,
        f"unsupported study_kind in hive-study/2 manifest: {kind!r}",
    )
    assert isinstance(kind, str)

    seeds = validate_seeds(raw.get("seeds"))
    steps = raw.get("steps")
    if kind == "zao":
        _require(type(steps) is int and steps == 0, "invalid steps for zao bundle")
    else:
        _require(type(steps) is int and 0 < steps < 2**64, "invalid steps in manifest")

    backend = raw.get("backend")
    _require(
        backend == "zao" if kind == "zao" else backend in ("cpu", "gpu", "auto"),
        "invalid backend for zao bundle" if kind == "zao" else "invalid backend in manifest",
    )

    binary_version = raw.get("binary_version")
    _require(
        isinstance(binary_version, str) and bool(VERSION_RE.fullmatch(binary_version)),
        "invalid binary_version in manifest",
    )

    axes = _validate_v2_axes(raw.get("parameter_axes", []))
    conditions = _validate_v2_conditions(raw.get("conditions"), kind, seeds)
    artifacts = raw.get("artifacts")
    _validate_v2_artifacts(artifacts, kind, seeds, conditions, check_file)
    assert isinstance(artifacts, dict)
    diag_available = _validate_v2_diagnostics(raw, artifacts, check_file)
    valid_conditions = {c["condition_index"] for c in conditions} if conditions else {0}
    qm_entries = validate_qm_results(
        raw.get("qm_results"), seeds, check_file, condition_indices=valid_conditions
    )

    meta: dict[str, Any] = {
        "schema": SCHEMA_V2,
        "study_kind": kind,
        "backend": backend,
        "seeds": seeds,
        "steps": steps,
        "binary_version": binary_version,
        "parameter_axes": axes,
        "condition_count": len(conditions),
        "diagnostics_available": diag_available,
        "qm_count": len(qm_entries),
        "qm_tools": sorted({entry["tool"] for entry in qm_entries}),
    }
    if kind == "lab" and (trace_csv := artifacts.get("thermo_trace_csv")) is not None:
        meta["thermo_trace_csv"] = trace_csv
    _validate_v2_optional_meta(raw, kind, meta)
    return meta, conditions


# Isolated legacy read-only support for archived `hive-research/1` bundles.


def required_legacy_v1_files(manifest: dict[str, Any] | None = None) -> set[str]:
    """Return required files for archived read-only ``hive-research/1`` bundles."""
    required = {"manifest.json", "config.yml", "index.html", "diagnostics.json", "ro-crate-metadata.json"}
    if isinstance(manifest, dict):
        artifacts = manifest.get("artifacts")
        if isinstance(artifacts, dict):
            for value in artifacts.values():
                if isinstance(value, str):
                    required.add(value)
        qm_results = manifest.get("qm_results")
        if isinstance(qm_results, list):
            for entry in qm_results:
                if isinstance(entry, dict) and isinstance(entry.get("file"), str):
                    required.add(entry["file"])
    return required


def validate_legacy_v1_manifest(
    raw: dict[str, Any],
    *,
    check_file: FileChecker | None = None,
) -> dict[str, Any]:
    """Validate an archived ``hive-research/1`` manifest (read-only legacy path)."""
    _require(raw.get("schema") == SCHEMA_V1, "expected hive-research/1 legacy manifest")
    meta: dict[str, Any] = {key: raw[key] for key in LEGACY_V1_MANIFEST_KEYS}
    seeds = validate_seeds(meta["seeds"])
    _require(meta["backend"] in ("cpu", "gpu", "auto"))
    _require(is_numeric(meta["cutoff"]) and meta["cutoff"] > 0)
    _require(
        all(type(meta[k]) is int and 0 < meta[k] < 2**64 for k in ("steps", "xyz_every", "thermo_every"))
    )
    meta["schema"] = SCHEMA_V1
    meta["study_kind"] = "research"
    if "units" in raw:
        _require(raw["units"] == "reduced")
        meta["units"] = raw["units"]
    if "config_sha256" in raw:
        _require(isinstance(raw["config_sha256"], str) and bool(SHA256_RE.fullmatch(raw["config_sha256"])))
        meta["config_sha256"] = raw["config_sha256"]
    meta["openmm_passed"] = raw.get("openmm_passed")
    _require(meta["openmm_passed"] is None or type(meta["openmm_passed"]) is bool)
    if "sk_start_step" in raw:
        _require(type(raw["sk_start_step"]) is int and 0 <= raw["sk_start_step"] < 2**64)
        meta["sk_start_step"] = raw["sk_start_step"]
    if "sk_window_mode" in raw:
        _require(raw["sk_window_mode"] in ("auto", "manual"))
        meta["sk_window_mode"] = raw["sk_window_mode"]
    qm_entries = validate_qm_results(raw.get("qm_results"), seeds, check_file, condition_indices={0})
    meta["qm_count"] = len(qm_entries)
    meta["qm_tools"] = sorted({entry["tool"] for entry in qm_entries})
    if check_file is not None:
        check_file("diagnostics.json", MAX_JSON)
        for seed in seeds:
            for suffix in (".csv", "-order.csv", "-sk.csv"):
                check_file(f"seed-{seed}{suffix}", MAX_CSV)
    return meta
