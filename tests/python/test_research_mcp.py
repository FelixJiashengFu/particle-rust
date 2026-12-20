"""Facade tests and unittest discovery loader for tests/python/research_mcp/."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import _paths


class ResearchMCPFacadeTests(unittest.TestCase):
    """Verify the thin tools/research_mcp.py compatibility facade and isolated-mode CLI."""

    def test_facade_reexports_public_and_test_symbols(self) -> None:
        import research_mcp

        for symbol in (
            "_bundle",
            "_bundle_context",
            "_curve",
            "_directory",
            "_thermo_curve",
            "list_studies_data",
            "order_curve_data",
            "order_summary_data",
            "paired_comparison_data",
            "qm_results_data",
            "sampling_diagnostics_data",
            "seed_summary_data",
            "server",
            "structure_factor_data",
            "study_conditions_data",
            "zao_conformer_summary_data",
        ):
            self.assertTrue(hasattr(research_mcp, symbol), f"missing re-export: {symbol}")

    def test_isolated_mode_cli_help(self) -> None:
        entrypoint = _paths.TOOLS_DIR / "research_mcp.py"
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(entrypoint), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--root", result.stdout)


def load_tests(
    loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None
) -> unittest.TestSuite:
    suite = unittest.TestSuite()
    suite.addTests(tests)
    sub_dir = Path(__file__).resolve().parent / "research_mcp"
    suite.addTests(
        unittest.TestLoader().discover(
            start_dir=str(sub_dir), top_level_dir=str(sub_dir), pattern="test_*.py"
        )
    )
    return suite


if __name__ == "__main__":
    unittest.main()
