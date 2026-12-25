"""Sibling-directory staging for new studies and for in-place study bundle mutations."""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_study(out: Path, seeds: list[int], finished: list[int]) -> Iterator[Path]:
    """Build a new study in ``<out>.partial`` and rename it to ``out`` on success.

    The caller adds each completed seed to ``finished``. A failure after the first one keeps the
    folder and names it in the error.
    """
    stage = out.with_name(out.name + ".partial")
    if stage.exists() or stage.is_symlink():
        raise ValueError(f"move or delete the unfinished study first: {stage}")
    stage.mkdir()
    try:
        yield stage
        if out.exists() or out.is_symlink():
            raise ValueError(f"output already exists: {out}")
        stage.rename(out)
    except BaseException as exc:
        if not finished:
            shutil.rmtree(stage, ignore_errors=True)
            raise
        place = f"seed {seeds[len(finished)]}" if len(finished) < len(seeds) else "after the last seed"
        kept = ", ".join(map(str, finished))
        raise ValueError(
            f"{place}: {str(exc) or type(exc).__name__}\nThe results of seed(s) {kept} are kept in {stage}"
        ) from exc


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
