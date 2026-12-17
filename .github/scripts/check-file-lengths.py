#!/usr/bin/env python3
"""Enforce a 500-line ceiling across workspace Rust and Python files with a downward ratchet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / ".github" / "file-length-allowlist.json"

TARGET_GLOBS: tuple[str, ...] = (
    "crates/*/src/**/*.rs",
    "crates/*/build.rs",
    "crates/*/tests/**/*.rs",
    "tools/**/*.py",
    "tests/python/**/*.py",
)


def count_lines(path: Path) -> int:
    with path.open("rb") as stream:
        return sum(1 for _ in stream)


def collect_target_files(repo_root: Path) -> list[Path]:
    found: set[Path] = set()
    for pattern in TARGET_GLOBS:
        for path in repo_root.glob(pattern):
            if path.is_file():
                found.add(path)
    return sorted(found)


def _check_single_file(
    rel: str,
    lines: int,
    max_lines: int,
    allowlist: dict[str, int],
    allowlist_name: str,
    *,
    update: bool,
) -> tuple[str | None, str | None]:
    if rel not in allowlist:
        if lines > max_lines:
            return f"{rel}: {lines} lines exceeds limit of {max_lines}", None
        return None, None

    ceiling = allowlist[rel]
    if lines > ceiling:
        return f"{rel}: {lines} lines exceeds allowlisted ceiling of {ceiling}", None
    if lines <= max_lines:
        if update:
            del allowlist[rel]
            return None, f"{rel}: removed (now {lines} <= {max_lines} lines)"
        return (
            f"{rel}: {lines} lines is now <= {max_lines}; remove from "
            f"{allowlist_name} (run: python3 .github/scripts/check-file-lengths.py --update)",
            None,
        )
    if lines < ceiling:
        if update:
            allowlist[rel] = lines
            return None, f"{rel}: lowered ceiling {ceiling} -> {lines}"
        return (
            f"{rel}: {lines} lines is below allowlisted ceiling of {ceiling}; "
            f"tighten ceiling to {lines} "
            f"(run: python3 .github/scripts/check-file-lengths.py --update)",
            None,
        )
    return None, None


def evaluate_file_lengths(
    repo_root: Path = REPO_ROOT,
    allowlist_path: Path = ALLOWLIST_PATH,
    *,
    update: bool = False,
) -> tuple[int, list[str], list[str], int, int]:
    """Check workspace file lengths and optionally apply downward-only allowlist updates.

    Returns (exit_code, errors, updates, checked_count, allowlist_count).
    """
    config = json.loads(allowlist_path.read_text(encoding="utf-8"))
    max_lines: int = config["max_lines"]
    allowlist: dict[str, int] = dict(config["allowlist"])

    errors: list[str] = []
    updates: list[str] = []
    seen: set[str] = set()

    for path in collect_target_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        seen.add(rel)
        error, change = _check_single_file(
            rel,
            count_lines(path),
            max_lines,
            allowlist,
            allowlist_path.name,
            update=update,
        )
        if error:
            errors.append(error)
        if change:
            updates.append(change)

    for rel in sorted(list(allowlist)):
        if rel not in seen:
            if update:
                del allowlist[rel]
                updates.append(f"{rel}: removed (file no longer exists)")
            else:
                errors.append(
                    f"{rel}: listed in {allowlist_path.name} but file does not exist "
                    f"(run: python3 .github/scripts/check-file-lengths.py --update)"
                )

    if update and updates:
        sorted_allowlist = dict(sorted(allowlist.items()))
        updated_config = {"max_lines": max_lines, "allowlist": sorted_allowlist}
        allowlist_path.write_text(
            json.dumps(updated_config, indent=2) + "\n",
            encoding="utf-8",
        )

    exit_code = 1 if errors else 0
    return exit_code, errors, updates, len(seen), len(allowlist)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce workspace file-length ceilings with downward ratcheting."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Lower stale ceilings and remove entries at or below max_lines (never raises or adds).",
    )
    args = parser.parse_args(argv)

    config = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    max_lines: int = config["max_lines"]
    exit_code, errors, updates, checked_count, allowlist_count = evaluate_file_lengths(update=args.update)

    for change in updates:
        print(f"UPDATED: {change}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(
            f"\nFile-length ratchet failed with {len(errors)} violation(s). "
            f"Keep new files <= {max_lines} lines, do not grow allowlisted files, "
            f"and run --update to lock in reductions.",
            file=sys.stderr,
        )
        return exit_code

    print(
        f"File-length ratchet passed: {checked_count} workspace files checked "
        f"({allowlist_count} allowlisted, limit={max_lines})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
