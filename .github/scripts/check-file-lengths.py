#!/usr/bin/env python3
"""Enforce a 500-line ceiling on Rust source files with a ratcheted legacy allowlist."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / ".github" / "file-length-allowlist.json"


def count_lines(path: Path) -> int:
    with path.open("rb") as stream:
        return sum(1 for _ in stream)


def main() -> int:
    config = json.loads(ALLOWLIST_PATH.read_text(encoding="utf-8"))
    max_lines: int = config["max_lines"]
    allowlist: dict[str, int] = config["allowlist"]

    errors: list[str] = []
    seen: set[str] = set()

    for path in sorted(REPO_ROOT.glob("crates/*/src/**/*.rs")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        seen.add(rel)
        lines = count_lines(path)
        if rel in allowlist:
            ceiling = allowlist[rel]
            if lines > ceiling:
                errors.append(f"{rel}: {lines} lines exceeds allowlisted ceiling of {ceiling}")
            elif lines <= max_lines:
                errors.append(
                    f"{rel}: {lines} lines is <= {max_lines}; remove it from {ALLOWLIST_PATH.name}"
                )
            elif lines < ceiling:
                errors.append(
                    f"{rel}: {lines} lines is below allowlisted ceiling of {ceiling}; "
                    f"ratchet {ALLOWLIST_PATH.name} down to {lines}"
                )
        elif lines > max_lines:
            errors.append(f"{rel}: {lines} lines exceeds limit of {max_lines}")

    for rel in sorted(allowlist):
        if rel not in seen:
            errors.append(f"{rel}: listed in {ALLOWLIST_PATH.name} but file does not exist")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(
            f"\nFile-length ratchet failed with {len(errors)} violation(s). "
            f"Keep new Rust source files <= {max_lines} lines and do not grow allowlisted files.",
            file=sys.stderr,
        )
        return 1

    print(
        f"File-length ratchet passed: {len(seen)} Rust source files checked "
        f"({len(allowlist)} allowlisted, limit={max_lines})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
