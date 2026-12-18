"""Unit tests for the workspace file-length and lint-suppression ratchet scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from _paths import REPO_ROOT

FILE_LENGTH_SCRIPT = REPO_ROOT / ".github" / "scripts" / "check-file-lengths.py"
SUPPRESSION_SCRIPT = REPO_ROOT / ".github" / "scripts" / "check-suppressions.py"


def load_script(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


file_lengths = load_script("check_file_lengths_mod", FILE_LENGTH_SCRIPT)
suppressions = load_script("check_suppressions_mod", SUPPRESSION_SCRIPT)


def write_lines(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x\n" * count, encoding="utf-8")


class FileLengthRatchetTests(unittest.TestCase):
    """Verify check-file-lengths.py scans all surfaces and enforces downward ratcheting."""

    def test_workspace_baseline_passes(self) -> None:
        code, errors, updates, checked, allowlisted = file_lengths.evaluate_file_lengths()
        self.assertEqual(code, 0, f"Unexpected errors: {errors}")
        self.assertEqual(updates, [])
        self.assertGreater(checked, 300)
        self.assertGreater(allowlisted, 0)
        self.assertLessEqual(allowlisted, 59)

    def test_downward_ratchet_and_update_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allowlist_path = root / ".github" / "file-length-allowlist.json"
            allowlist_path.parent.mkdir(parents=True, exist_ok=True)

            build_rs = root / "crates" / "demo" / "build.rs"
            tool_py = root / "tools" / "big_tool.py"
            write_lines(build_rs, 550)
            write_lines(tool_py, 520)

            allowlist_path.write_text(
                json.dumps(
                    {
                        "max_lines": 500,
                        "allowlist": {
                            "crates/demo/build.rs": 550,
                            "tools/big_tool.py": 520,
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            # Baseline passes.
            code, errors, _, _, _ = file_lengths.evaluate_file_lengths(root, allowlist_path)
            self.assertEqual(code, 0, errors)

            # Shrinking by 1 line fails and names file + new ceiling.
            write_lines(build_rs, 549)
            code, errors, _, _, _ = file_lengths.evaluate_file_lengths(root, allowlist_path)
            self.assertEqual(code, 1)
            self.assertTrue(
                any("crates/demo/build.rs" in err and "549" in err for err in errors),
                errors,
            )

            # Dropping to <= 500 fails until removed.
            write_lines(tool_py, 500)
            code, errors, _, _, _ = file_lengths.evaluate_file_lengths(root, allowlist_path)
            self.assertEqual(code, 1)
            self.assertTrue(any("tools/big_tool.py" in err for err in errors), errors)

            # --update lowers stale ceiling and removes <= 500 entry.
            code, errors, updates, _, allow_count = file_lengths.evaluate_file_lengths(
                root, allowlist_path, update=True
            )
            self.assertEqual(code, 0, errors)
            self.assertEqual(len(updates), 2)
            self.assertEqual(allow_count, 1)

            updated = json.loads(allowlist_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["allowlist"], {"crates/demo/build.rs": 549})

            # --update never raises an existing ceiling or adds a new oversized file.
            write_lines(build_rs, 551)
            write_lines(root / "tests" / "python" / "test_new_big.py", 505)
            code, errors, updates, _, _ = file_lengths.evaluate_file_lengths(
                root, allowlist_path, update=True
            )
            self.assertEqual(code, 1)
            self.assertEqual(updates, [])
            self.assertEqual(len(errors), 2)
            after = json.loads(allowlist_path.read_text(encoding="utf-8"))
            self.assertEqual(after["allowlist"], {"crates/demo/build.rs": 549})


class SuppressionRatchetTests(unittest.TestCase):
    """Verify check-suppressions.py blocks new suppressions and enforces downward ratcheting."""

    def test_workspace_baseline_passes(self) -> None:
        code, errors, updates, totals = suppressions.evaluate_suppressions()
        self.assertEqual(code, 0, f"Unexpected errors: {errors}")
        self.assertEqual(updates, [])
        self.assertEqual(totals["expect_clippy_too_many_lines"], 10)
        self.assertEqual(totals["allow_clippy_too_many_arguments"], 27)
        self.assertEqual(totals["inner_allow_clippy_too_many_lines"], 18)
        self.assertEqual(totals["noqa_c901_tools"], 13)

    def test_blocks_growth_and_enforces_downward_ratchet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            allowlist_path = root / ".github" / "suppression-allowlist.json"
            allowlist_path.parent.mkdir(parents=True, exist_ok=True)

            rust_file = root / "crates" / "demo" / "src" / "lib.rs"
            rust_file.parent.mkdir(parents=True, exist_ok=True)
            rust_file.write_text(
                '#[expect(\n    clippy::too_many_lines,\n    reason = "legacy"\n)]\n'
                "#[allow(clippy::too_many_arguments)]\n"
                "fn f() {}\n",
                encoding="utf-8",
            )
            noqa_marker = "# " + "noqa: C901"
            tool_file = root / "tools" / "demo.py"
            tool_file.parent.mkdir(parents=True, exist_ok=True)
            tool_file.write_text(f"def g():  {noqa_marker}\n    pass\n", encoding="utf-8")

            baseline = {
                "expect_clippy_too_many_lines": {"crates/demo/src/lib.rs": 1},
                "allow_clippy_too_many_lines": {},
                "inner_allow_clippy_too_many_lines": {},
                "allow_clippy_too_many_arguments": {"crates/demo/src/lib.rs": 1},
                "noqa_c901_tools": {"tools/demo.py": 1},
                "noqa_c901_tests": {},
            }
            allowlist_path.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")

            # Baseline passes.
            code, errors, _, _ = suppressions.evaluate_suppressions(root, allowlist_path)
            self.assertEqual(code, 0, errors)

            # Adding a new suppression anywhere fails even with --update.
            new_test = root / "tests" / "python" / "test_demo.py"
            new_test.parent.mkdir(parents=True, exist_ok=True)
            new_test.write_text(f"def h():  {noqa_marker}\n    pass\n", encoding="utf-8")
            code, errors, updates, _ = suppressions.evaluate_suppressions(root, allowlist_path, update=True)
            self.assertEqual(code, 1)
            self.assertEqual(updates, [])
            self.assertTrue(any("test_demo.py" in err for err in errors), errors)
            new_test.unlink()

            # Removing a suppression fails until --update locks it in.
            tool_file.write_text("def g():\n    pass\n", encoding="utf-8")
            code, errors, _, _ = suppressions.evaluate_suppressions(root, allowlist_path)
            self.assertEqual(code, 1)
            self.assertTrue(any("tools/demo.py" in err for err in errors), errors)

            code, errors, updates, _ = suppressions.evaluate_suppressions(root, allowlist_path, update=True)
            self.assertEqual(code, 0, errors)
            self.assertEqual(len(updates), 1)
            after = json.loads(allowlist_path.read_text(encoding="utf-8"))
            self.assertEqual(after["noqa_c901_tools"], {})


if __name__ == "__main__":
    unittest.main()
