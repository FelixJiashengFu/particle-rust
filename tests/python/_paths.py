"""Shared repository path bootstrap for Python unit tests."""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
REFERENCE_DIR = Path(__file__).resolve().parent / "reference"

for _path in (REFERENCE_DIR, TOOLS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def subprocess_env() -> dict[str, str]:
    """Return environment with tools/ and tests/python/reference/ on PYTHONPATH."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    entries = [str(TOOLS_DIR), str(REFERENCE_DIR)]
    if existing:
        entries.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(entries)
    return env
