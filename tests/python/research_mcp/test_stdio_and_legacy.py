"""End-to-end MCP stdio session, legacy v1 compatibility, and unsafe file rejection tests."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
_TESTS_PYTHON_DIR = str(Path(__file__).resolve().parents[1])
for _entry in (_TESTS_PYTHON_DIR, _HERE):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import _paths  # noqa: E402
from fixtures import (  # noqa: E402
    make_lab_bundle,
    make_rich_v1_bundle,
    make_sweep_bundle,
    make_v1_bundle,
    make_v2_research_bundle,
)

EXPECTED_TOOLS = {
    "list_studies",
    "order_curve",
    "structure_factor",
    "sampling_diagnostics",
    "study_conditions",
    "paired_comparison",
    "thermo_curve",
    "seed_summary",
    "order_summary",
    "qm_results",
    "zao_conformer_summary",
}


@unittest.skipUnless(os.name == "posix" and find_spec("mcp"), "requires mcp and POSIX")
class ResearchMCPTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.study = make_v1_bundle(self.root, "film-01")

    def test_stdio_session(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import TextContent

        make_v1_bundle(self.root, "film-02")
        make_sweep_bundle(self.root, "sweep-01")
        make_lab_bundle(self.root, "lab-01")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (make_v1_bundle(self.root, "incomplete") / "seed-7-order.csv").unlink()
        (make_v1_bundle(self.root, "invalid") / "manifest.json").write_text('{"schema":"other/1"}')
        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise() -> None:
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual({t.name for t in tools}, EXPECTED_TOOLS)
                    self.assertTrue(
                        all(t.annotations is not None and t.annotations.readOnlyHint for t in tools)
                    )

                    async def call(name: str, **args: Any) -> Any:
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        block = result.content[0]
                        if not isinstance(block, TextContent):
                            self.fail(f"expected TextContent, got {type(block).__name__}")
                        self.assertEqual(result.structuredContent, json.loads(block.text))
                        return result.structuredContent

                    page = await call("list_studies", limit=1)
                    self.assertEqual(page["next_offset"], 1)
                    self.assertNotIn("note", page["studies"][0])
                    self.assertIs(page["studies"][0]["openmm_passed"], False)
                    self.assertEqual(page["studies"][0]["config_sha256"], "a" * 64)
                    name = page["studies"][0]["study"]
                    self.assertEqual(name, "film-01")
                    all_studies = await call("list_studies", limit=10)
                    self.assertEqual(
                        [s["study"] for s in all_studies["studies"]],
                        ["film-01", "film-02", "lab-01", "sweep-01"],
                    )
                    diagnostics = await call("sampling_diagnostics", study=name)
                    self.assertEqual(diagnostics["runs"][0]["warnings"], ["low_effective_count"])
                    unavail = await call("sampling_diagnostics", study="sweep-01")
                    self.assertEqual(unavail["status"], "unavailable")
                    conds = await call("study_conditions", study="sweep-01", limit=2)
                    self.assertEqual(conds["next_offset"], 2)
                    paired = await call(
                        "paired_comparison",
                        study="sweep-01",
                        baseline=0,
                        candidate=1,
                        metric="statistics.thermo.potential.mean",
                    )
                    self.assertEqual(paired["summary"]["mean_delta"], 2.0)
                    spectrum = await call("structure_factor", study=name, seed=7)
                    self.assertEqual(spectrum["rows"][0]["s_k"], 1.42)
                    order = await call("order_curve", study=name, seed=7, limit=1)
                    self.assertIsNone(order["rows"][0]["global_psi6"])
                    final = await call("order_curve", study=name, seed=7, offset=order["next_offset"])
                    self.assertEqual(final["rows"][0]["global_psi6"], 0.41)
                    self.assertIsNone(final["next_offset"])
                    bad_requests: list[dict[str, Any]] = [
                        dict(study="../film-01"),
                        dict(study=str(self.study)),
                        dict(study="alias"),
                        dict(study="incomplete"),
                        dict(study="invalid"),
                        dict(seed=12),
                        dict(limit=51),
                        dict(offset=-1),
                    ]
                    for args in bad_requests:
                        request = dict(study=name, seed=7) | args
                        result = await session.call_tool("order_curve", request)
                        self.assertTrue(result.isError, request)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_unsafe_files_and_invalid_numbers(self) -> None:
        from research_mcp import _bundle, _curve, _directory

        file = self.study / "seed-7-sk.csv"
        outside = self.root.parent / "outside.csv"
        file.rename(outside)
        with _directory(self.root) as root:
            for action in (file.symlink_to, file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root, self.study.name):
                        self.fail("link was followed")
                file.unlink()
            os.mkfifo(file)
            with self.assertRaises(ValueError):
                _curve(root, self.study.name, 7, "sk", 0, 1)
            file.unlink()
            for invalid in ("NaN", "Infinity", "not a number"):
                file.write_text(outside.read_text().replace("1.42", invalid))
                with self.assertRaises(ValueError):
                    _curve(root, self.study.name, 7, "sk", 0, 1)


@unittest.skipUnless(os.name == "posix" and find_spec("mcp"), "requires mcp and POSIX")
class ResearchMCPLegacyTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.study = make_v1_bundle(self.root, "film-01")

    def test_stdio_session(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import TextContent

        make_v1_bundle(self.root, "film-02")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (make_v1_bundle(self.root, "incomplete") / "seed-7-order.csv").unlink()
        (make_v1_bundle(self.root, "invalid") / "manifest.json").write_text('{"schema":"other/1"}')
        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise() -> None:
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual({t.name for t in tools}, EXPECTED_TOOLS)
                    self.assertTrue(
                        all(t.annotations is not None and t.annotations.readOnlyHint for t in tools)
                    )

                    async def call(name: str, **args: Any) -> Any:
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        block = result.content[0]
                        if not isinstance(block, TextContent):
                            self.fail(f"expected TextContent, got {type(block).__name__}")
                        self.assertEqual(result.structuredContent, json.loads(block.text))
                        return result.structuredContent

                    page = await call("list_studies", limit=1)
                    self.assertEqual(page["next_offset"], 1)
                    self.assertNotIn("note", page["studies"][0])
                    self.assertIs(page["studies"][0]["openmm_passed"], False)
                    self.assertEqual(page["studies"][0]["config_sha256"], "a" * 64)
                    name = page["studies"][0]["study"]
                    self.assertEqual(name, "film-01")
                    second = await call("list_studies", offset=1)
                    self.assertEqual([s["study"] for s in second["studies"]], ["film-02"])
                    # Legacy hive-research/1 compatibility: missing multi-observable fields are null.
                    diagnostics = await call("sampling_diagnostics", study=name)
                    self.assertEqual(diagnostics["runs"][0]["warnings"], ["low_effective_count"])
                    self.assertIsNone(diagnostics["observables"])
                    self.assertIsNone(diagnostics["sk_start_step"])
                    self.assertIsNone(diagnostics["ensemble_mean"])
                    self.assertIsNone(diagnostics["ensemble_sem"])
                    self.assertIsNone(diagnostics["within_chain_sem"])
                    diag_col = await call("sampling_diagnostics", study=name, column="temperature")
                    self.assertEqual(diag_col["column"], "temperature")
                    self.assertIsNone(diag_col["ensemble_mean"])
                    self.assertIsNone(diag_col["ensemble_sem"])
                    self.assertIsNone(diag_col["within_chain_sem"])
                    bad_col = await session.call_tool(
                        "sampling_diagnostics", dict(study=name, column="pressure")
                    )
                    self.assertTrue(bad_col.isError)
                    legacy_order_sum = await call("order_summary", study=name)
                    self.assertIsNone(legacy_order_sum["dimensions"])
                    self.assertIsNone(legacy_order_sum["observables"])
                    thermo = await call("thermo_curve", study=name, seed=7)
                    self.assertEqual(thermo["rows"][0]["temperature"], 1)
                    spectrum = await call("structure_factor", study=name, seed=7)
                    self.assertEqual(spectrum["rows"][0]["s_k"], 1.42)
                    order = await call("order_curve", study=name, seed=7, limit=1)
                    self.assertIsNone(order["rows"][0]["global_psi6"])
                    final = await call("order_curve", study=name, seed=7, offset=order["next_offset"])
                    self.assertEqual(final["rows"][0]["global_psi6"], 0.41)
                    self.assertIsNone(final["next_offset"])
                    bad_requests: list[dict[str, Any]] = [
                        dict(study="../film-01"),
                        dict(study=str(self.study)),
                        dict(study="alias"),
                        dict(study="incomplete"),
                        dict(study="invalid"),
                        dict(seed=12),
                        dict(limit=51),
                        dict(offset=-1),
                    ]
                    for args in bad_requests:
                        request = dict(study=name, seed=7) | args
                        result = await session.call_tool("order_curve", request)
                        self.assertTrue(result.isError, request)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_expanded_tools_allowlisting_and_multi_observable(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        make_rich_v1_bundle(self.root, "rich-01")
        make_v2_research_bundle(self.root, "rich-v2")
        server = _paths.TOOLS_DIR / "research_mcp.py"
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise() -> None:
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()

                    async def call(name: str, **args: Any) -> Any:
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        return result.structuredContent

                    studies = await call("list_studies", limit=10)
                    rich = next(s for s in studies["studies"] if s["study"] == "rich-01")
                    self.assertEqual(rich["sk_start_step"], 40)
                    self.assertEqual(rich["sk_window_mode"], "auto")

                    all_diag = await call("sampling_diagnostics", study="rich-01")
                    self.assertIn("temperature", all_diag["observables"])
                    self.assertIn("mean_q6", all_diag["observables"])
                    self.assertEqual(all_diag["sk_start_step"], 40)
                    self.assertAlmostEqual(all_diag["ensemble_mean"], -2.49)
                    self.assertAlmostEqual(all_diag["ensemble_sem"], 0.01)
                    self.assertAlmostEqual(all_diag["within_chain_sem"], 0.03201562118716424)
                    pe_obs = all_diag["observables"]["potential_energy"]
                    self.assertAlmostEqual(pe_obs["ensemble_mean"], -2.49)
                    self.assertAlmostEqual(pe_obs["ensemble_sem"], 0.01)
                    self.assertAlmostEqual(pe_obs["within_chain_sem"], 0.03201562118716424)

                    q6_diag = await call("sampling_diagnostics", study="rich-01", column="mean_q6")
                    self.assertEqual(q6_diag["column"], "mean_q6")
                    self.assertEqual(len(q6_diag["runs"]), 2)
                    self.assertAlmostEqual(q6_diag["ensemble_mean"], 0.43)
                    self.assertAlmostEqual(q6_diag["ensemble_sem"], 0.01)
                    self.assertIsNone(q6_diag["within_chain_sem"])

                    thermo1 = await call("thermo_curve", study="rich-01", seed=17, limit=1)
                    self.assertEqual(thermo1["rows"][0]["step"], 0)
                    self.assertEqual(thermo1["rows"][0]["A_msqv"], 2.4)
                    self.assertEqual(thermo1["rows"][0]["A_count"], 216)
                    self.assertEqual(thermo1["next_offset"], 1)
                    thermo2 = await call("thermo_curve", study="rich-01", seed=17, offset=1)
                    self.assertEqual(thermo2["rows"][0]["step"], 4)
                    self.assertIsNone(thermo2["next_offset"])

                    s17 = await call("seed_summary", study="rich-01", seed=17)
                    self.assertNotIn("unexpected_key", s17)
                    self.assertNotIn("config_path", s17["provenance"])
                    self.assertTrue(s17["caveats"]["canonical_fluctuations"])
                    self.assertEqual(s17["openmm"]["passed"], True)
                    self.assertAlmostEqual(s17["openmm"]["max_abs_force_error"], 0.0003)
                    self.assertEqual(s17["openmm"]["signal_frames"], 4)
                    self.assertNotIn("frames", s17["openmm"])
                    self.assertNotIn("extra", s17["openmm"])

                    s42 = await call("seed_summary", study="rich-01", seed=42)
                    self.assertIsNone(s42["openmm"])

                    os_res = await call("order_summary", study="rich-01")
                    self.assertEqual(os_res["dimensions"], 3)
                    q6 = os_res["observables"]["mean_q6"]
                    self.assertAlmostEqual(q6["ensemble_mean"], 0.43)
                    self.assertAlmostEqual(q6["ensemble_sem"], 0.01)
                    self.assertIsNone(q6["within_chain_sem"])
                    self.assertEqual(q6["qualified_fraction"], {"min": 0.95, "max": 1.0})
                    self.assertIn("short_tail", q6["warnings"])

                    v2_diag = await call("sampling_diagnostics", study="rich-v2")
                    self.assertEqual(v2_diag["status"], "available")
                    self.assertIn("temperature", v2_diag["observables"])
                    self.assertIn("mean_q6", v2_diag["observables"])
                    self.assertEqual(v2_diag["sk_start_step"], 40)
                    self.assertEqual(v2_diag["sk_window_mode"], "auto")
                    self.assertEqual(v2_diag["warnings"], ["short_sk_window"])

                    v2_temp = await call("sampling_diagnostics", study="rich-v2", column="temperature")
                    self.assertEqual(v2_temp["column"], "temperature")
                    self.assertEqual(len(v2_temp["runs"]), 2)

                    v2_q6 = await call("sampling_diagnostics", study="rich-v2", column="mean_q6")
                    self.assertEqual(v2_q6["column"], "mean_q6")
                    self.assertEqual(len(v2_q6["runs"]), 2)

                    v2_os = await call("order_summary", study="rich-v2")
                    self.assertEqual(v2_os["dimensions"], 3)
                    self.assertAlmostEqual(v2_os["observables"]["mean_q6"]["ensemble_mean"], 0.43)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_unsafe_files_and_invalid_numbers(self) -> None:
        from research_mcp import _bundle, _curve, _directory, _thermo_curve, sampling_diagnostics_data
        from research_mcp import server as make_server

        file = self.study / "seed-7-sk.csv"
        outside = self.root.parent / "outside.csv"
        file.rename(outside)
        with _directory(self.root) as root:
            for action in (file.symlink_to, file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root, self.study.name):
                        self.fail("link was followed")
                file.unlink()
            os.mkfifo(file)
            with self.assertRaises(ValueError):
                _curve(root, self.study.name, 7, "sk", 0, 1)
            file.unlink()
            for invalid in ("NaN", "Infinity", "not a number"):
                file.write_text(outside.read_text().replace("1.42", invalid))
                with self.assertRaises(ValueError):
                    _curve(root, self.study.name, 7, "sk", 0, 1)
            file.write_text(outside.read_text())
            thermo = self.study / "seed-7.csv"
            thermo.write_text("step,time,temperature\n0,0,NaN\n")
            with self.assertRaises(ValueError):
                _thermo_curve(root, self.study.name, 7, 0, 10)
            thermo.write_text("step,time,temperature\n0,0,1\n")

        # Symlink / hardlink / FIFO rejection for optional seed-17-openmm.json
        rich = make_rich_v1_bundle(self.root, "rich-sec")
        openmm = rich / "seed-17-openmm.json"
        outside_json = self.root.parent / "outside.json"
        openmm.rename(outside_json)

        with _directory(self.root) as root:
            mcp = make_server(root)
            seed_summary_fn = mcp._tool_manager._tools["seed_summary"].fn
            for action in (openmm.symlink_to, openmm.hardlink_to):
                action(outside_json)
                with self.assertRaises(ValueError):
                    seed_summary_fn("rich-sec", 17)
                openmm.unlink()
            os.mkfifo(openmm)
            with self.assertRaises(ValueError):
                seed_summary_fn("rich-sec", 17)
            openmm.unlink()

            # Non-finite ensemble fields in diagnostics.json must be rejected.
            diag_path = rich / "diagnostics.json"
            original_diag = diag_path.read_text(encoding="utf-8")
            for field in ("ensemble_mean", "ensemble_sem", "within_chain_sem"):
                for bad_token in ("NaN", "Infinity"):
                    parsed = json.loads(original_diag)
                    parsed[field] = 0.123456
                    corrupted = json.dumps(parsed).replace("0.123456", bad_token, 1)
                    diag_path.write_text(corrupted, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        sampling_diagnostics_data(root, "rich-sec")
            diag_path.write_text(original_diag, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
