"""Atomic sibling-directory staging for in-place study bundle mutations."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_bundle_mutation(directory: Path) -> Iterator[Path]:
    """Copy a sealed study bundle into a sibling temp dir and swap it in only on success.

    Uses ``shutil.copy2`` rather than hardlinks so staged files keep ``st_nlink == 1``
    as required by ``bundle_contract.collect_bundle_files``.
    """
    target = Path(directory)
    if target.is_symlink() or not target.is_dir():
        raise ValueError("expected a regular study directory")
    resolved = target.resolve()
    if resolved == resolved.parent:
        raise ValueError("cannot mutate filesystem root")

    with TemporaryDirectory(prefix=".hive-mutate-", dir=resolved.parent) as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / "stage"
        backup = tmp_path / "backup"
        shutil.copytree(resolved, stage, symlinks=False, copy_function=shutil.copy2)
        yield stage
        resolved.rename(backup)
        try:
            stage.rename(resolved)
        except BaseException:
            try:
                backup.rename(resolved)
            except OSError:
                pass
            raise
