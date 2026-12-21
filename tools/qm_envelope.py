"""Shared hive-qm/1 provenance envelope and CLI output/attachment helpers for all QM tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

QM_SCHEMA = "hive-qm/1"
TOOL_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
LABEL_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")

_SUMMARY_SCALAR_KEYS = (
    "total_energy_eh",
    "energy_ev",
    "mean_energy_ev",
    "vacuum_energy_eh",
    "delta_energy_eh",
    "initial_energy_eh",
    "energy_change_eh",
    "max_force_eh_per_bohr",
    "force_component_rmse_ev_per_angstrom",
    "max_force_error_ev_per_angstrom",
    "forward_barrier_ev",
    "reverse_barrier_ev",
    "max_abs_drift_eh",
    "depth_ev",
    "equilibrium_angstrom",
    "train_rmse_ev",
    "holdout_rmse_ev",
    "max_abs_error_ev",
    "lowest_excitation_ev",
    "partial_strength_sum",
    "imaginary_wavenumber_cm_inverse",
    "max_wavenumber_cm_inverse",
    "nearest_external_angstrom",
    "grid_error_electrons",
    "wall_seconds",
    "frame_count",
    "mode_count",
    "site_count",
    "state_count",
    "peak_index",
    "steps",
    "scf_calls",
    "electrons",
    "electron_count",
    "both_minima",
)


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of a regular file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_scalar(value: object) -> bool:
    if value is None or type(value) is bool:
        return True
    return type(value) in (int, float) and math.isfinite(value)  # type: ignore[arg-type]


def _safe_pkg_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def validate_label(label: str | None) -> str | None:
    """Validate an optional QM attachment label for flat-filename safety."""
    if label is None:
        return None
    if not isinstance(label, str) or not LABEL_RE.fullmatch(label):
        raise ValueError("label must match [a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")
    return label


def validate_seed_arg(seed: int | None) -> int | None:
    """Validate an optional study seed integer."""
    if seed is None:
        return None
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return seed


def validate_condition_arg(condition: int | None) -> int | None:
    """Validate an optional study condition index."""
    if condition is None:
        return None
    if type(condition) is not int or not 0 <= condition < 1_000_000:
        raise ValueError("condition must be a nonnegative integer (< 1000000)")
    return condition


def qm_artifact_filename(
    tool: str,
    *,
    seed: int | None = None,
    condition: int | None = None,
    label: str | None = None,
) -> str:
    """Build a deterministic flat filename for a QM artifact attached to a study bundle."""
    if not isinstance(tool, str) or not TOOL_NAME_RE.fullmatch(tool):
        raise ValueError(f"invalid QM tool name: {tool!r}")
    validate_seed_arg(seed)
    validate_condition_arg(condition)
    validate_label(label)
    parts: list[str] = []
    if condition is not None:
        parts.append(f"cond-{condition}")
    if seed is not None:
        parts.append(f"seed-{seed}")
    parts.append(f"qm-{tool}")
    if label is not None:
        parts.append(label)
    filename = "-".join(parts) + ".json"
    if len(filename) > 128:
        raise ValueError("generated QM artifact filename exceeds 128 characters; use a shorter --label")
    return filename


def add_output_arguments(cli: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register shared hive-qm/1 output and study-bundle attachment flags."""
    cli.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="write hive-qm/1 JSON atomically to a new file (refuses to overwrite)",
    )
    cli.add_argument(
        "--study-dir",
        type=Path,
        default=None,
        help="attach hive-qm/1 JSON directly to a sealed HIVE study bundle and reseal it",
    )
    cli.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional study seed to link this QM result to (also RNG seed for qm_aimd)",
    )
    cli.add_argument(
        "--condition",
        type=int,
        default=None,
        help="optional study condition index to link this QM result to",
    )
    cli.add_argument(
        "--label",
        type=str,
        default=None,
        help="optional short label included in the attached QM artifact filename",
    )
    return cli


def _resolve_tool_and_script(
    compute: Callable[..., Any],
    tool: str | None,
    script_path: Path | None,
) -> tuple[str, Path]:
    if script_path is None:
        module = sys.modules.get(getattr(compute, "__module__", ""))
        mod_file = getattr(module, "__file__", None)
        if not mod_file:
            raise ValueError("unable to resolve QM script path for provenance")
        script_path = Path(mod_file).resolve()
    else:
        script_path = Path(script_path).resolve()
    resolved_tool = tool or script_path.stem
    if not TOOL_NAME_RE.fullmatch(resolved_tool):
        raise ValueError(f"invalid QM tool identifier: {resolved_tool!r}")
    return resolved_tool, script_path


def _build_input_block(
    tool: str,
    args: argparse.Namespace,
    *,
    study_schema: str | None,
) -> dict[str, Any]:
    input_path = getattr(args, "input", None)
    csv_path = getattr(args, "csv", None) if tool == "quantum_morse" else None
    source_path = input_path if input_path is not None else csv_path
    info: dict[str, Any] = {}
    if source_path is not None:
        src = Path(source_path)
        info["file"] = src.name
        info["sha256"] = file_sha256(src)
    elif tool == "quantum_morse":
        basis = getattr(args, "basis", "cc-pvdz")
        pair = getattr(args, "pair", "H-H")
        spec = json.dumps({"builtin": "h2_scan", "basis": basis, "pair": pair}, sort_keys=True)
        info["file"] = "builtin:h2_scan"
        info["sha256"] = hashlib.sha256(spec.encode("utf-8")).hexdigest()
    else:
        info["file"] = None
        info["sha256"] = None

    product_path = getattr(args, "product", None)
    if product_path is not None:
        prod = Path(product_path)
        info["product_file"] = prod.name
        info["product_sha256"] = file_sha256(prod)

    step = getattr(args, "step", None)
    if step is not None:
        info["step"] = int(step)
    steps = getattr(args, "steps", None)
    if isinstance(steps, list):
        info["steps"] = [int(s) for s in steps]
    ids = getattr(args, "ids", None)
    if ids is not None:
        info["ids"] = [int(i) for i in ids]
    seed = getattr(args, "seed", None)
    if seed is not None:
        info["seed"] = int(seed)
    condition = validate_condition_arg(getattr(args, "condition", None))
    if condition is not None:
        info["condition"] = condition
    if study_schema is not None:
        info["study_schema"] = study_schema
    return info


def _collect_packages(payload: dict[str, Any], frames_list: list[dict[str, Any]] | None) -> dict[str, str]:
    packages: dict[str, str] = {}
    sources: list[dict[str, Any]] = [payload]
    if frames_list:
        sources.append(frames_list[0])
    if isinstance(payload.get("source"), dict):
        sources.append(payload["source"])
    if isinstance(payload.get("backend"), dict):
        sources.append(payload["backend"])
    key_map = (
        ("pyscf_version", "pyscf"),
        ("ase_version", "ase"),
        ("geometric_version", "geometric"),
        ("tblite_version", "tblite"),
        ("cupy", "cupy"),
        ("gpu4pyscf", "gpu4pyscf"),
    )
    for src in sources:
        for raw_key, pkg_name in key_map:
            val = src.get(raw_key)
            if isinstance(val, str) and val:
                packages[pkg_name] = val
    for pkg in ("numpy", "scipy"):
        ver = _safe_pkg_version(pkg)
        if ver is not None and pkg not in packages:
            packages[pkg] = ver
    return packages


def _build_solver_block(
    tool: str,
    args: argparse.Namespace,
    payload: dict[str, Any],
    frames_list: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    packages = _collect_packages(payload, frames_list)
    raw_backend = payload.get("backend")
    backend: dict[str, Any] = raw_backend if isinstance(raw_backend, dict) else {}

    if tool == "periodic_xtb":
        method = str(
            getattr(args, "method", None) or (frames_list[0]["method"] if frames_list else "GFN2-xTB")
        )
        basis = None
        conv_tol: float | None = 0.01
        dft_grid_level: int | None = None
    elif tool == "quantum_morse":
        raw_src = payload.get("source")
        src: dict[str, Any] = raw_src if isinstance(raw_src, dict) else {}
        method = str(src.get("method") or "csv-morse")
        basis = src.get("basis")
        conv_tol = 1e-11 if src.get("method") == "singlet FCI" else None
        dft_grid_level = None
    else:
        method = str(payload.get("method") or getattr(args, "method", "hf"))
        basis = payload.get("basis") or getattr(args, "basis", None)
        conv_tol = payload.get("conv_tol")
        if conv_tol is None:
            conv_tol = 1e-10
        dft_grid_level = payload.get("dft_grid_level")
        if dft_grid_level is None and method != "hf":
            dft_grid_level = 3

    device = str(backend.get("device") or getattr(args, "device", "cpu"))
    density_fit = bool(backend.get("density_fit", getattr(args, "density_fit", False)))
    return {
        "packages": packages,
        "method": method,
        "basis": basis,
        "conv_tol": conv_tol,
        "dft_grid_level": dft_grid_level,
        "device": device,
        "density_fit": density_fit,
    }


def _frames_summary(frames_list: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"frame_count": len(frames_list)}
    if not frames_list:
        return summary
    energies = [float(row["energy_ev"]) for row in frames_list if "energy_ev" in row]
    if energies:
        summary["energy_ev"] = energies[0]
        summary["mean_energy_ev"] = float(sum(energies) / len(energies))
    for key in ("force_component_rmse_ev_per_angstrom", "max_force_error_ev_per_angstrom"):
        vals = [float(row[key]) for row in frames_list if key in row]
        if vals:
            summary[key] = max(vals)
    return summary


def _extract_morse_summary(payload: dict[str, Any], summary: dict[str, Any]) -> None:
    fit_diag = payload.get("fit")
    if not isinstance(fit_diag, dict):
        return
    for key in ("depth_ev", "equilibrium_angstrom", "train_rmse_ev", "holdout_rmse_ev", "max_abs_error_ev"):
        if key in fit_diag and _is_scalar(fit_diag[key]):
            summary[key] = fit_diag[key]


def _extract_engine_summary(payload: dict[str, Any], summary: dict[str, Any]) -> None:
    forces = payload.get("forces_eh_per_bohr")
    if "max_force_eh_per_bohr" in summary or not isinstance(forces, list) or not forces:
        return
    norms = [math.sqrt(sum(float(c) ** 2 for c in vec)) for vec in forces]
    if norms and all(math.isfinite(n) for n in norms):
        summary["max_force_eh_per_bohr"] = max(norms)


def _extract_vibrational_summary(payload: dict[str, Any], summary: dict[str, Any]) -> None:
    lines = payload.get("lines")
    if not isinstance(lines, list):
        return
    summary["mode_count"] = len(lines)
    wavenumbers = [float(row["wavenumber_cm_inverse"]) for row in lines if "wavenumber_cm_inverse" in row]
    if wavenumbers:
        summary["max_wavenumber_cm_inverse"] = max(wavenumbers)


def _extract_nmr_summary(payload: dict[str, Any], summary: dict[str, Any]) -> None:
    if isinstance(payload.get("sites"), list):
        summary["site_count"] = len(payload["sites"])


def _extract_ts_summary(payload: dict[str, Any], summary: dict[str, Any]) -> None:
    raw_freqs = payload.get("wavenumbers_cm_inverse")
    if isinstance(raw_freqs, list) and raw_freqs:
        summary["imaginary_wavenumber_cm_inverse"] = min(float(f) for f in raw_freqs)


def _extract_uvvis_summary(payload: dict[str, Any], summary: dict[str, Any]) -> None:
    transitions = payload.get("transitions")
    if not isinstance(transitions, list):
        return
    summary["state_count"] = len(transitions)
    if transitions and "energy_ev" in transitions[0]:
        summary["lowest_excitation_ev"] = float(transitions[0]["energy_ev"])


_TOOL_SUMMARY_EXTRACTORS: dict[str, Callable[[dict[str, Any], dict[str, Any]], None]] = {
    "quantum_morse": _extract_morse_summary,
    "qm_engine": _extract_engine_summary,
    "qm_ir": _extract_vibrational_summary,
    "qm_raman": _extract_vibrational_summary,
    "qm_nmr": _extract_nmr_summary,
    "qm_ts": _extract_ts_summary,
    "qm_uvvis": _extract_uvvis_summary,
}


def _extract_tool_summary(tool: str, payload: dict[str, Any], summary: dict[str, Any]) -> None:
    extractor = _TOOL_SUMMARY_EXTRACTORS.get(tool)
    if extractor is not None:
        extractor(payload, summary)


def _extract_summary(
    tool: str,
    payload: dict[str, Any],
    frames_list: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if frames_list is not None:
        return _frames_summary(frames_list)
    summary: dict[str, Any] = {}
    for key in _SUMMARY_SCALAR_KEYS:
        val = payload.get(key)
        if key in payload and _is_scalar(val) and val is not None:
            summary[key] = val
    _extract_tool_summary(tool, payload, summary)
    return summary


def build_envelope(
    tool: str,
    script_path: Path,
    args: argparse.Namespace,
    raw_output: Any,
    *,
    study_schema: str | None = None,
) -> dict[str, Any]:
    """Wrap raw QM tool output in the versioned hive-qm/1 provenance envelope."""
    if not TOOL_NAME_RE.fullmatch(tool):
        raise ValueError(f"invalid QM tool name: {tool!r}")
    frames_list: list[dict[str, Any]] | None = None
    if isinstance(raw_output, list):
        frames_list = raw_output
        payload: dict[str, Any] = {"frames": raw_output}
    elif isinstance(raw_output, dict):
        payload = raw_output
    else:
        raise ValueError(f"unsupported QM output type: {type(raw_output).__name__}")

    return {
        "schema": QM_SCHEMA,
        "tool": tool,
        "script_sha256": file_sha256(script_path),
        "input": _build_input_block(tool, args, study_schema=study_schema),
        "solver": _build_solver_block(tool, args, payload, frames_list),
        "summary": _extract_summary(tool, payload, frames_list),
        "payload": payload,
    }


def _write_staged_json(path: Path, envelope: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(envelope, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_qm_cli(
    command: argparse.ArgumentParser,
    compute: Callable[[argparse.Namespace], Any],
    *,
    tool: str | None = None,
    script_path: Path | None = None,
    args: argparse.Namespace | None = None,
) -> dict[str, Any]:
    """Parse CLI args, preflight outputs, compute, wrap in hive-qm/1, and publish or print."""
    from molecular_qm import staged_outputs

    parsed = command.parse_args() if args is None else args
    try:
        resolved_tool, resolved_script = _resolve_tool_and_script(compute, tool, script_path)
        seed = validate_seed_arg(getattr(parsed, "seed", None))
        condition = validate_condition_arg(getattr(parsed, "condition", None))
        label = validate_label(getattr(parsed, "label", None))
        out_json = getattr(parsed, "out_json", None)
        study_dir = getattr(parsed, "study_dir", None)

        study_schema: str | None = None
        if study_dir is not None:
            import research

            study_schema = research.preflight_qm_attachment(
                study_dir, resolved_tool, seed=seed, condition=condition, label=label
            )

        with staged_outputs(
            out_json=out_json,
            message="choose a distinct fresh --out-json path",
        ) as stage:
            raw = compute(parsed)
            envelope = build_envelope(resolved_tool, resolved_script, parsed, raw, study_schema=study_schema)
            if out_json is not None:
                _write_staged_json(stage["out_json"], envelope)
                stage.publish()

        if study_dir is not None:
            import research

            research.attach_qm_result(study_dir, envelope, seed=seed, condition=condition, label=label)

        if out_json is None and study_dir is None:
            print(json.dumps(envelope, indent=2, allow_nan=False))
        return envelope
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, ArithmeticError) as error:
        command.error(str(error))
        raise AssertionError("unreachable") from error  # pragma: no cover
