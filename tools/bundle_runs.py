"""Seeds, failed runs and execution record of a ``hive-study/2`` bundle.

The limits match ``crates/hive-app/src/experiment/grid.rs``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

MAX_SEEDS = 10_000
MAX_AXIS_VALUES = 10_000
MAX_RUNS = 100_000
MAX_CONDITION_INDEX = 1_000_000

PLATFORM_RE = re.compile(r"[0-9A-Za-z._+-]{1,64}")
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", re.ASCII)


def require(condition: object, message: str = "invalid or incomplete research bundle") -> None:
    if not condition:
        raise ValueError(message)


def is_macos_extra(name: str) -> bool:
    """Files that macOS puts next to the real ones, ``._name`` on drives such as exFAT.

    They come and go with the drive, so they are not part of a study.
    """
    return name.startswith("._") or name == ".DS_Store"


def checksum_lines(text: str) -> list[str]:
    """Lines of a checksum file without those that older versions wrote for files of macOS."""
    return [line for line in text.splitlines() if not is_macos_extra(re.split("[ /]", line)[-1])]


def validate_seeds(seeds: object) -> list[int]:
    require(isinstance(seeds, list) and 1 <= len(seeds) <= MAX_SEEDS, f"expected 1..{MAX_SEEDS} seeds")
    assert isinstance(seeds, list)
    require(
        all(type(s) is int and 0 <= s < 2**64 for s in seeds),
        "expected unsigned 64-bit integer seeds",
    )
    require(len(set(seeds)) == len(seeds), "expected distinct seeds")
    return list(seeds)


def validate_failed_runs(raw: object, seeds: list[int], conditions: set[int]) -> list[dict[str, int]]:
    """Check the runs that did not finish. Their conditions must be absent from ``conditions``.

    The result leaves out the error texts, which can contain local paths.
    """
    if raw is None:
        return []
    require(isinstance(raw, list) and len(raw) <= MAX_RUNS, "invalid failed_runs list")
    assert isinstance(raw, list)
    known_seeds = set(seeds)
    failed: set[tuple[int, int]] = set()
    for entry in raw:
        require(isinstance(entry, dict) and isinstance(entry.get("error"), str), "invalid failed_runs entry")
        index, seed = entry.get("condition_index"), entry.get("seed")
        require(type(index) is int and 0 <= index < MAX_CONDITION_INDEX, "invalid failed_runs condition")
        require(index not in conditions, "condition with failed runs listed as complete")
        require(type(seed) is int and seed in known_seeds, "invalid failed_runs seed")
        require((index, seed) not in failed, "duplicate failed_runs entry")
        failed.add((index, seed))
    return [dict(condition_index=index, seed=seed) for index, seed in sorted(failed)]


def validate_execution(raw: object) -> dict[str, str | None] | None:
    """Check the optional record of the machine and time that produced a study."""
    if raw is None:
        return None
    require(isinstance(raw, dict), "invalid execution record")
    assert isinstance(raw, dict)
    platform, timestamp, gpu = (raw.get(k) for k in ("target_platform", "timestamp_utc", "gpu_adapter"))
    require(isinstance(platform, str) and PLATFORM_RE.fullmatch(platform), "invalid target_platform")
    require(isinstance(timestamp, str) and TIMESTAMP_RE.fullmatch(timestamp), "invalid timestamp_utc")
    require(
        gpu is None or (isinstance(gpu, str) and len(gpu) <= 256 and gpu.isprintable()),
        "invalid gpu_adapter",
    )
    return dict(target_platform=platform, timestamp_utc=timestamp, gpu_adapter=gpu)


def validate_run_plan(
    raw: dict[str, Any], seeds: list[int], conditions: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check the optional run records of a manifest and return those that are present."""
    require(len(conditions) * len(seeds) <= MAX_RUNS, "too many runs in manifest")
    failed = validate_failed_runs(raw.get("failed_runs"), seeds, {c["condition_index"] for c in conditions})
    execution = validate_execution(raw.get("execution"))
    found = dict(failed_runs=failed or None, execution=execution)
    return {key: value for key, value in found.items() if value is not None}


def run_problems(summary: Path) -> list[str]:
    """Warning codes for what the program found wrong with a run, from its summary JSON."""
    if not summary.is_file():
        return []
    caveats = json.loads(summary.read_text(encoding="utf-8")).get("caveats") or {}
    found = {
        "unstable_run": caveats.get("instability") is not None,
        "temperature_off_target": bool(caveats.get("temperature_off_target")),
        "drift_not_tested": "drift_significant" in caveats and caveats["drift_significant"] is None,
    }
    return [code for code, present in found.items() if present]
