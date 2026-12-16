"""Verify docs/ARCHITECTURE.md stays aligned with repository paths and GPU compute stages."""

import re
import unittest

from _paths import REPO_ROOT

ARCH_DOC = REPO_ROOT / "docs" / "ARCHITECTURE.md"
COMPUTE_STAGES_DIR = REPO_ROOT / "crates" / "hive-gpu" / "src" / "compute" / "stages"

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
BGL_LABEL_RE = re.compile(r'bgl_label:\s*"(bgl_[^"]+)"')


class ArchitectureDocTests(unittest.TestCase):
    """Guard against stale links, pinned tag URLs, and missing GPU compute BGLs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc_text = ARCH_DOC.read_text(encoding="utf-8")

    def test_no_pinned_tag_blob_urls_remain(self) -> None:
        pinned = re.findall(r"https?://[^\s)]+blob/v[^\s)]+", self.doc_text)
        self.assertEqual(
            pinned,
            [],
            f"docs/ARCHITECTURE.md must use relative links instead of pinned blob/v URLs: {pinned}",
        )

    def test_relative_markdown_links_resolve_on_disk(self) -> None:
        broken: list[str] = []
        checked = 0

        for match in MARKDOWN_LINK_RE.finditer(self.doc_text):
            raw_target = match.group(1).strip()
            if not raw_target or raw_target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = raw_target.split("#", 1)[0]
            if not path_part:
                continue
            checked += 1
            resolved = (ARCH_DOC.parent / path_part).resolve()
            if not resolved.exists():
                broken.append(raw_target)

        self.assertGreater(checked, 0, "Expected relative links in docs/ARCHITECTURE.md")
        self.assertEqual(
            broken,
            [],
            f"Broken relative links in docs/ARCHITECTURE.md: {broken}",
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
