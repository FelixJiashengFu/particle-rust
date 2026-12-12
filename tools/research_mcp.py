"""Serve completed HIVE research bundles over read-only MCP stdio (macOS/Linux)."""

import argparse
import csv
import json
import math
import os
import re
import stat
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

MAX_JSON = 1024 * 1024
MAX_CSV = 64 * MAX_JSON
MAX_SEEDS = 64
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
MANIFEST = ("seeds", "steps", "backend", "cutoff", "thermo_every", "xyz_every")
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)


def _require(condition):
    if not condition:
        raise ValueError("invalid or incomplete research bundle")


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
    _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), maximum)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "r", encoding="utf-8", newline="") as src:
        _regular(os.fstat(fd), maximum)
        yield src


def _json(directory, name):
    with _read(directory, name, MAX_JSON) as src:
        obj = json.loads(src.read(MAX_JSON + 1))
    _require(isinstance(obj, dict))
    return obj


def _numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


@contextmanager
def _bundle(root, study):
    if not re.fullmatch(r"[\w-][\w .-]{0,127}", study):
        raise ValueError("expected a single study name from list_studies")
    try:
        with _directory(study, root) as directory:
            raw = _json(directory, "manifest.json")
            _require(raw.get("schema") == "hive-research/1")
            meta = {key: raw[key] for key in MANIFEST}
            seeds = meta["seeds"]
            _require(isinstance(seeds, list) and 1 <= len(seeds) <= MAX_SEEDS)
            _require(all(type(s) is int and 0 <= s < 2**64 for s in seeds))
            _require(len(set(seeds)) == len(seeds))
            _require(meta["backend"] in ("cpu", "gpu", "auto"))
            _require(_numeric(meta["cutoff"]) and meta["cutoff"] > 0)
            _require(
                all(
                    type(meta[k]) is int and 0 < meta[k] < 2**64
                    for k in ("steps", "xyz_every", "thermo_every")
                )
            )
            # Report audit failures and configuration identity without exposing commands or paths.
            if "units" in raw:
                _require(raw["units"] == "reduced")
                meta["units"] = raw["units"]
            if "config_sha256" in raw:
                _require(re.fullmatch("[0-9a-f]{64}", raw["config_sha256"]))
                meta["config_sha256"] = raw["config_sha256"]
            meta["openmm_passed"] = raw.get("openmm_passed")
            _require(meta["openmm_passed"] is None or type(meta["openmm_passed"]) is bool)
            _regular(os.stat("diagnostics.json", dir_fd=directory, follow_symlinks=False), MAX_JSON)
            for seed in seeds:
                for suffix in (".csv", "-order.csv", "-sk.csv"):
                    name = f"seed-{seed}{suffix}"
                    _regular(os.stat(name, dir_fd=directory, follow_symlinks=False), MAX_CSV)
            yield directory, meta
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError, csv.Error):
        # Don't expose absolute file paths, unrelated content, or parser excerpts.
        raise ValueError("unavailable study, invalid bundle or unknown seed") from None


def _page(offset, limit):
    if not 0 <= offset <= 1_000_000 or not 1 <= limit <= 50:
        raise ValueError("offset must be 0..1000000 and limit must be 1..50")


def _diagnostic(row, fields):
    result = {key: row[key] for key in fields}
    _require(all(v is None or _numeric(v) for v in result.values()))
    warnings = row["warnings"]
    _require(
        isinstance(warnings, list)
        and len(warnings) <= 12
        and all(re.fullmatch("[a-z_]{1,64}", w) for w in warnings)
    )
    return dict(result, warnings=warnings)


def _curve(root, study, seed, suffix, offset, limit):
    _page(offset, limit)
    with _bundle(root, study) as (directory, meta):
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


def server(root):
    # https://pypi.org/project/mcp/1.30.0/ (FastMCP v1)
    mcp = FastMCP("Particle HIVE Research", log_level="WARNING")

    @mcp.tool(annotations=READ_ONLY)
    def list_studies(offset: int = 0, limit: int = 10) -> dict[str, object]:
        """List studies and seeds. Flag failed OpenMM checks (null means unchecked). Limit 1..50."""
        _page(offset, limit)
        studies: list[dict[str, object]] = []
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

    @mcp.tool(annotations=READ_ONLY)
    def sampling_diagnostics(study: str) -> dict[str, object]:
        """Return per-seed sampling errors and replica checks. Retain warnings in conclusions."""
        with _bundle(root, study) as (directory, meta):
            data = _json(directory, "diagnostics.json")
            _require(re.fullmatch("[A-Za-z_][A-Za-z0-9_]{0,63}", data["column"]))
            _require(type(data["detect"]) is bool and len(data["runs"]) == len(meta["seeds"]))
            runs = []
            for seed, row in zip(meta["seeds"], data["runs"], strict=True):
                _require(row["file"] == f"seed-{seed}.csv")
                fields = ("n", "t0_step", "retained", "mean", "g", "n_eff", "sem", "naive_sem")
                runs.append(dict(seed=seed, **_diagnostic(row, fields)))
            checks = data["replicas"]
            _require((checks is None) == (len(runs) == 1))
            if checks is not None:
                checks = _diagnostic(
                    checks, ("count", "common_start_step", "common_n", "rhat", "rhat_bulk", "rhat_folded")
                )
            return dict(study=study, column=data["column"], detect=data["detect"], runs=runs, replicas=checks)

    @mcp.tool(annotations=READ_ONLY)
    def order_curve(study: str, seed: int, offset: int = 0, limit: int = 20) -> dict[str, object]:
        """Read local and global bond order versus step. Check qualified_fraction. Limit 1..50."""
        return _curve(root, study, seed, "order", offset, limit)

    @mcp.tool(annotations=READ_ONLY)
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
