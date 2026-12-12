"""Exercise the real MCP stdio transport against isolated result bundles."""

import asyncio
import json
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory


@unittest.skipUnless(os.name == "posix" and find_spec("mcp"), "requires mcp and POSIX")
class ResearchMCPTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.study = self.bundle("film-01")

    def bundle(self, name):
        folder = self.root / name
        folder.mkdir()
        metadata = dict(
            schema="hive-research/1",
            steps=100,
            backend="cpu",
            cutoff=1.25,
            seeds=[7],
            thermo_every=2,
            xyz_every=10,
            note="do not return this",
            openmm_passed=False,
            units="reduced",
            config_sha256="a" * 64,
        )
        (folder / "manifest.json").write_text(json.dumps(metadata))
        diagnostics = dict(
            column="temperature",
            detect=True,
            replicas=None,
            runs=[
                dict(
                    file="seed-7.csv",
                    n=51,
                    retained=32,
                    t0_step=38,
                    mean=1,
                    g=2,
                    n_eff=16,
                    sem=0.02,
                    naive_sem=0.014,
                    warnings=["low_effective_count"],
                )
            ],
        )
        (folder / "diagnostics.json").write_text(json.dumps(diagnostics))
        (folder / "seed-7.csv").write_text("step,time,temperature\n0,0,1\n")
        (folder / "seed-7-order.csv").write_text(
            "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
            "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6\n"
            "0,0,2,10,1.25,3,0,0,0.8,,\n10,0.1,2,10,1.25,3,10,1,4,0.82,0.41\n"
        )
        (folder / "seed-7-sk.csv").write_text(
            "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.1,0.2,0.15,3,11,10,2,1.42\n"
        )
        return folder

    def test_stdio_session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self.bundle("film-02")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (self.bundle("incomplete") / "seed-7-order.csv").unlink()
        (self.bundle("invalid") / "manifest.json").write_text('{"schema":"other/1"}')
        server = (Path(__file__).resolve().parents[2] / "tools" / "research_mcp.py").resolve()
        params = StdioServerParameters(
            command=sys.executable, args=["-I", "-B", str(server), "--root", str(self.root)]
        )

        async def exercise():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual(
                        {t.name for t in tools},
                        {
                            "list_studies",
                            "order_curve",
                            "structure_factor",
                            "sampling_diagnostics",
                        },
                    )
                    self.assertTrue(all(t.annotations.readOnlyHint for t in tools))

                    async def call(name, **args):
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        self.assertEqual(result.structuredContent, json.loads(result.content[0].text))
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
                    diagnostics = await call("sampling_diagnostics", study=name)
                    self.assertEqual(diagnostics["runs"][0]["warnings"], ["low_effective_count"])
                    spectrum = await call("structure_factor", study=name, seed=7)
                    self.assertEqual(spectrum["rows"][0]["s_k"], 1.42)
                    order = await call("order_curve", study=name, seed=7, limit=1)
                    self.assertIsNone(order["rows"][0]["global_psi6"])
                    final = await call("order_curve", study=name, seed=7, offset=order["next_offset"])
                    self.assertEqual(final["rows"][0]["global_psi6"], 0.41)
                    self.assertIsNone(final["next_offset"])
                    for args in [
                        dict(study="../film-01"),
                        dict(study=str(self.study)),
                        dict(study="alias"),
                        dict(study="incomplete"),
                        dict(study="invalid"),
                        dict(seed=12),
                        dict(limit=51),
                        dict(offset=-1),
                    ]:
                        request = dict(study=name, seed=7) | args
                        result = await session.call_tool("order_curve", request)
                        self.assertTrue(result.isError, request)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_unsafe_files_and_invalid_numbers(self):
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


if __name__ == "__main__":
    unittest.main()
