#!/usr/bin/env python3
"""Enforce downward-ratcheting baselines on Rust clippy and Python C901 suppressions."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWLIST_PATH = REPO_ROOT / ".github" / "suppression-allowlist.json"


@dataclass(frozen=True)
class SuppressionRule:
    key: str
    description: str
    globs: tuple[str, ...]
    pattern: re.Pattern[str]


RULES: tuple[SuppressionRule, ...] = (
    SuppressionRule(
        key="expect_clippy_too_many_lines",
        description="#[expect(clippy::too_many_lines)] in Rust crates",
        globs=("crates/**/*.rs",),
        pattern=re.compile(r"#\[expect\([^]]*\bclippy::too_many_lines\b[^]]*\)\]", re.DOTALL),
    ),
    SuppressionRule(
        key="allow_clippy_too_many_lines",
        description="#[allow(clippy::too_many_lines)] in Rust crates",
        globs=("crates/**/*.rs",),
        pattern=re.compile(r"#\[allow\([^]]*\bclippy::too_many_lines\b[^]]*\)\]", re.DOTALL),
    ),
    SuppressionRule(
        key="inner_allow_clippy_too_many_lines",
        description="#![allow(clippy::too_many_lines)] in Rust crates",
        globs=("crates/**/*.rs",),
        pattern=re.compile(r"#!\[allow\([^]]*\bclippy::too_many_lines\b[^]]*\)\]", re.DOTALL),
    ),
    SuppressionRule(
        key="allow_clippy_too_many_arguments",
        description="clippy::too_many_arguments suppressions in Rust crates",
        globs=("crates/**/*.rs",),
        pattern=re.compile(
            r"#!?\[(?:allow|expect)\([^]]*\bclippy::too_many_arguments\b[^]]*\)\]",
            re.DOTALL,
        ),
    ),
    SuppressionRule(
        key="noqa_c901_tools",
        description="# noqa: C901 suppressions in tools/",
        globs=("tools/**/*.py",),
        pattern=re.compile(r"#\s*noqa:[^\n]*\bC901\b"),
    ),
    SuppressionRule(
        key="noqa_c901_tests",
        description="# noqa: C901 suppressions in tests/python/",
        globs=("tests/python/**/*.py",),
        pattern=re.compile(r"#\s*noqa:[^\n]*\bC901\b"),
    ),
)


def scan_rule(repo_root: Path, rule: SuppressionRule) -> dict[str, int]:
    found: dict[str, int] = {}
    paths: set[Path] = set()
    for pattern in rule.globs:
        for path in repo_root.glob(pattern):
            if path.is_file():
                paths.add(path)
    for path in sorted(paths):
        text = path.read_text(encoding="utf-8")
        count = len(rule.pattern.findall(text))
        if count > 0:
            found[path.relative_to(repo_root).as_posix()] = count
    return found


def _evaluate_rule(
    rule: SuppressionRule,
    recorded: dict[str, int],
    actual: dict[str, int],
    *,
    update: bool,
) -> tuple[list[str], list[str], dict[str, int]]:
    errors: list[str] = []
    updates: list[str] = []

    for rel, count in sorted(actual.items()):
        if rel not in recorded:
            errors.append(f"[{rule.key}] {rel}: {count} unapproved suppression(s) found ({rule.description})")
        elif count > recorded[rel]:
            errors.append(f"[{rule.key}] {rel}: {count} suppression(s) exceeds baseline of {recorded[rel]}")
        elif count < recorded[rel]:
            if update:
                old = recorded[rel]
                recorded[rel] = count
                updates.append(f"[{rule.key}] {rel}: lowered baseline {old} -> {count}")
            else:
                errors.append(
                    f"[{rule.key}] {rel}: {count} suppression(s) is below baseline of "
                    f"{recorded[rel]}; tighten baseline to {count} "
                    f"(run: python3 .github/scripts/check-suppressions.py --update)"
                )

    for rel in sorted(list(recorded)):
        if rel not in actual:
            if update:
                old = recorded.pop(rel)
                updates.append(f"[{rule.key}] {rel}: removed (was {old}, now 0)")
            else:
                errors.append(
                    f"[{rule.key}] {rel}: baseline is {recorded[rel]} but 0 found; "
                    f"remove entry (run: python3 .github/scripts/check-suppressions.py --update)"
                )

    return errors, updates, dict(sorted(recorded.items()))


def evaluate_suppressions(
    repo_root: Path = REPO_ROOT,
    allowlist_path: Path = ALLOWLIST_PATH,
    *,
    update: bool = False,
) -> tuple[int, list[str], list[str], dict[str, int]]:
    """Check workspace lint suppressions and optionally apply downward-only updates.

    Returns (exit_code, errors, updates, totals_by_rule).
    """
    config: dict[str, dict[str, int]] = json.loads(allowlist_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    updates: list[str] = []
    totals: dict[str, int] = {}
    updated_config: dict[str, dict[str, int]] = {}

    for rule in RULES:
        recorded = dict(config.get(rule.key, {}))
        actual = scan_rule(repo_root, rule)
        totals[rule.key] = sum(actual.values())
        rule_errors, rule_updates, updated_recorded = _evaluate_rule(rule, recorded, actual, update=update)
        errors.extend(rule_errors)
        updates.extend(rule_updates)
        updated_config[rule.key] = updated_recorded

    if update and updates:
        allowlist_path.write_text(
            json.dumps(updated_config, indent=2) + "\n",
            encoding="utf-8",
        )

    exit_code = 1 if errors else 0
    return exit_code, errors, updates, totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce downward-ratcheting baselines on Rust and Python lint suppressions."
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Lower stale counts and remove zero-count entries (never raises or adds).",
    )
    args = parser.parse_args(argv)

    exit_code, errors, updates, totals = evaluate_suppressions(update=args.update)

    for change in updates:
        print(f"UPDATED: {change}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(
            f"\nSuppression ratchet failed with {len(errors)} violation(s). "
            f"Do not add new too_many_lines, too_many_arguments, or # noqa: C901 suppressions; "
            f"run --update to lock in reductions.",
            file=sys.stderr,
        )
        return exit_code

    summary = ", ".join(f"{key}={totals[key]}" for key in totals)
    print(f"Suppression ratchet passed: {summary}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
