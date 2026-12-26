"""Verify workspace documentation links, pinned URLs, and GPU compute stage coverage."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from _paths import REPO_ROOT

ARCH_DOC = REPO_ROOT / "docs" / "ARCHITECTURE.md"
DOCS_DIR = REPO_ROOT / "docs"
RELEASE_NOTES_DIR = DOCS_DIR / "release-notes"
COMPUTE_STAGES_DIR = REPO_ROOT / "crates" / "hive-gpu" / "src" / "compute" / "stages"

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
SELF_PINNED_BLOB_RE = re.compile(
    r"https?://github\.com/FelixJiashengFu/particle-rust(?:-dance)?/blob/v[^\s)]+"
)
BGL_LABEL_RE = re.compile(r'bgl_label:\s*"(bgl_[^"]+)"')


def iter_doc_files() -> list[Path]:
    """Return README.md, README.zh-CN.md, and all Markdown files under docs/."""
    files = [REPO_ROOT / "README.md", REPO_ROOT / "README.zh-CN.md"]
    files.extend(sorted(DOCS_DIR.rglob("*.md")))
    return files


def is_release_note(path: Path) -> bool:
    try:
        path.relative_to(RELEASE_NOTES_DIR)
        return True
    except ValueError:
        return False


class ArchitectureDocTests(unittest.TestCase):
    """Guard against stale links, pinned tag URLs, and missing GPU compute BGLs."""

    doc_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc_text = ARCH_DOC.read_text(encoding="utf-8")

    def test_no_pinned_tag_blob_urls_remain(self) -> None:
        offenders: dict[str, list[str]] = {}
        checked = 0
        for md_path in iter_doc_files():
            if is_release_note(md_path):
                continue
            checked += 1
            text = md_path.read_text(encoding="utf-8")
            pinned = SELF_PINNED_BLOB_RE.findall(text)
            if pinned:
                offenders[md_path.relative_to(REPO_ROOT).as_posix()] = pinned

        self.assertGreater(checked, 0, "Expected documentation files to validate")
        self.assertEqual(
            offenders,
            {},
            f"Documentation must use relative links instead of pinned blob/v* URLs: {offenders}",
        )

    def test_relative_markdown_links_resolve_on_disk(self) -> None:
        broken: list[str] = []
        checked = 0

        for md_path in iter_doc_files():
            rel_doc = md_path.relative_to(REPO_ROOT).as_posix()
            text = md_path.read_text(encoding="utf-8")
            for match in MARKDOWN_LINK_RE.finditer(text):
                raw_target = match.group(1).strip()
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part = raw_target.split("#", 1)[0]
                if not path_part:
                    continue
                checked += 1
                resolved = (md_path.parent / path_part).resolve()
                if not resolved.exists():
                    broken.append(f"{rel_doc}: {raw_target}")

        self.assertGreater(checked, 0, "Expected relative links in repository documentation")
        self.assertEqual(
            broken,
            [],
            f"Broken relative links in documentation: {broken}",
        )

    def test_all_compute_stage_bgl_labels_are_documented(self) -> None:
        discovered: list[str] = []
        for stage_file in sorted(COMPUTE_STAGES_DIR.glob("*.rs")):
            stage_text = stage_file.read_text(encoding="utf-8")
            discovered.extend(BGL_LABEL_RE.findall(stage_text))

        self.assertGreater(
            len(discovered),
            0,
            f"Expected at least one bgl_* label in {COMPUTE_STAGES_DIR}",
        )

        missing = [label for label in discovered if label not in self.doc_text]
        self.assertEqual(
            missing,
            [],
            f"Compute stage bind-group layouts missing from docs/ARCHITECTURE.md: {missing}",
        )


if __name__ == "__main__":
    unittest.main()
