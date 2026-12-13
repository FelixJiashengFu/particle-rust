"""Exercise the real MCP stdio transport against isolated result bundles."""

import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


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
        metadata = dict(schema="hive-research/1", steps=100, backend="cpu", cutoff=1.25,
                        seeds=[7], thermo_every=2, xyz_every=10, note="do not return this",
                        openmm_passed=False, units="reduced", config_sha256="a" * 64)
        (folder / "manifest.json").write_text(json.dumps(metadata))
        diagnostics = dict(column="temperature", detect=True, replicas=None, runs=[
            dict(file="seed-7.csv", n=51, retained=32, t0_step=38, mean=1, g=2, n_eff=16,
                 sem=0.02, naive_sem=0.014, warnings=["low_effective_count"])])
        (folder / "diagnostics.json").write_text(json.dumps(diagnostics))
        (folder / "seed-7.csv").write_text("step,time,temperature\n0,0,1\n")
        (folder / "seed-7-order.csv").write_text(
            "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
            "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6\n"
            "0,0,2,10,1.25,3,0,0,0.8,,\n10,0.1,2,10,1.25,3,10,1,4,0.82,0.41\n")
        (folder / "seed-7-sk.csv").write_text(
            "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n"
            "0.1,0.2,0.15,3,11,10,2,1.42\n")
        return folder

    def test_stdio_session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self.bundle("film-02")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (self.bundle("incomplete") / "seed-7-order.csv").unlink()
        (self.bundle("invalid") / "manifest.json").write_text('{"schema":"other/1"}')
        server = Path(__file__).with_name("research_mcp.py").resolve()
        params = StdioServerParameters(command=sys.executable, args=[
            "-I", "-B", str(server), "--root", str(self.root)])

        async def exercise():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = (await session.list_tools()).tools
                    self.assertEqual({t.name for t in tools}, {
                        "list_studies", "order_curve", "structure_factor", "sampling_diagnostics",
                        "thermo_curve", "seed_summary", "order_summary",
                    })
                    self.assertTrue(all(t.annotations.readOnlyHint for t in tools))

                    async def call(name, **args):
                        result = await session.call_tool(name, args)
                        self.assertFalse(result.isError, result.content)
                        self.assertEqual(result.structuredContent,
                                         json.loads(result.content[0].text))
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
                    diag_col = await call("sampling_diagnostics", study=name, column="temperature")
                    self.assertEqual(diag_col["column"], "temperature")
                    bad_col = await session.call_tool("sampling_diagnostics",
                                                      dict(study=name, column="pressure"))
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
                    final = await call("order_curve", study=name, seed=7,
                                       offset=order["next_offset"])
                    self.assertEqual(final["rows"][0]["global_psi6"], 0.41)
                    self.assertIsNone(final["next_offset"])
                    for args in [dict(study="../film-01"), dict(study=str(self.study)),
                                 dict(study="alias"), dict(study="incomplete"),
                                 dict(study="invalid"), dict(seed=12), dict(limit=51),
                                 dict(offset=-1)]:
                        request = dict(study=name, seed=7) | args
                        result = await session.call_tool("order_curve", request)
                        self.assertTrue(result.isError, request)

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def _rich_bundle(self, name="rich-01"):
        folder = self.root / name
        folder.mkdir()
        metadata = dict(
            schema="hive-research/1", steps=100, backend="cpu", cutoff=1.7,
            seeds=[17, 42], thermo_every=4, xyz_every=20, openmm_passed=True,
            units="reduced", config_sha256="b" * 64, sk_start_step=40, sk_window_mode="auto",
        )
        (folder / "manifest.json").write_text(json.dumps(metadata))
        pe_runs = [
            dict(file="seed-17.csv", n=26, retained=16, t0_step=40, mean=-2.5, g=1.4, n_eff=11.4,
                 sem=0.05, naive_sem=0.04, warnings=["low_effective_count"]),
            dict(file="seed-42.csv", n=26, retained=18, t0_step=32, mean=-2.48, g=1.3, n_eff=13.8,
                 sem=0.04, naive_sem=0.035, warnings=["low_effective_count"]),
        ]
        pe_rep = dict(count=2, common_start_step=40, common_n=16, rhat=1.004,
                      rhat_bulk=1.004, rhat_folded=1.002, warnings=[])
        q6_runs = [
            dict(file="seed-17-order.csv", n=6, retained=6, t0_step=0, mean=0.42, g=None, n_eff=None,
                 sem=None, naive_sem=None, warnings=["short_tail"]),
            dict(file="seed-42-order.csv", n=6, retained=6, t0_step=0, mean=0.44, g=None, n_eff=None,
                 sem=None, naive_sem=None, warnings=["short_tail"]),
        ]
        q6_rep = dict(count=2, common_start_step=0, common_n=6, rhat=None,
                      rhat_bulk=None, rhat_folded=None, warnings=["short_tail"])
        diagnostics = dict(
            column="potential_energy", detect=True, runs=pe_runs, replicas=pe_rep,
            sk_start_step=40, sk_window_mode="auto", warnings=[],
            observables={
                "potential_energy": dict(column="potential_energy", source="thermo", detect=True,
                                         runs=pe_runs, replicas=pe_rep),
                "temperature": dict(column="temperature", source="thermo", detect=True,
                                    runs=pe_runs, replicas=pe_rep),
                "mean_q6": dict(column="mean_q6", source="order", dimensions=3, detect=True,
                                runs=q6_runs, replicas=q6_rep, ensemble_mean=0.43,
                                ensemble_sem=0.01, qualified_fraction_min=0.95,
                                qualified_fraction_max=1.0),
            },
        )
        (folder / "diagnostics.json").write_text(json.dumps(diagnostics))
        series_stats = dict(n=16, mean=0.8, std=0.05, sem=0.01, inefficiency=1.2,
                            drift=0.0001, drift_err=0.001, span=0.2, min=0.7, max=0.9)
        for seed in (17, 42):
            (folder / f"seed-{seed}.csv").write_text(
                "# provenance comment\n"
                "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,A_msqv\n"
                "0,0.0,1.2,-2.4,-1.2,0.8,2.4,0.5,2.4\n"
                "4,0.008,1.25,-2.5,-1.25,0.83,2.5,0.52,2.5\n"
            )
            (folder / f"seed-{seed}-order.csv").write_text(
                "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
                "qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6\n"
                "0,0.0,3,216,1.7,3,216,1.0,12.0,0.1,0.05,0.42,0.08\n"
            )
            (folder / f"seed-{seed}-sk.csv").write_text(
                "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n"
                "0.7,0.9,0.785,6,4,216,3,0.95\n"
            )
            seed_json = dict(
                schema_version="2", name="secret-name", backend="cpu", step=100, sim_time=0.2,
                particle_count=216, is_3d=True, box_size=[8.0, 8.0, 8.0], boundary="Periodic",
                integrator="Langevin", thermostat="None", unexpected_key="must-not-leak",
                provenance=dict(
                    schema_version="2", app_version="0.10.0", seed=seed, dt=0.002,
                    backend="cpu", annealing=False, config_path="/secret/path/config.yml",
                    overrides={"params": {}},
                ),
                caveats=dict(
                    canonical_fluctuations=True, non_canonical_reason=None,
                    drift_significant=dict(temperature=False, kinetic=False, potential=False,
                                           total=False, pressure=False),
                    omitted_reason=None, omitted_observables=[],
                ),
                thermodynamics=dict(
                    kinetic_energy=1.25, potential_energy=-2.5, total_energy=-1.25,
                    temperature=0.83, msqv=2.5, pressure=0.52, samples_recorded=26,
                ),
                statistics=dict(
                    equilibration_discard=0.2, number_density=0.421875, ensemble="Nvt",
                    canonical_fluctuations=True,
                    thermo=dict(temperature=series_stats, kinetic=series_stats,
                                potential=series_stats, total=series_stats,
                                pressure=series_stats, ensemble="Nvt", cv_per_particle=1.5),
                ),
            )
            (folder / f"seed-{seed}.json").write_text(json.dumps(seed_json))
        (folder / "seed-17-openmm.json").write_text(json.dumps(dict(
            openmm="8.6.1", platform="Reference", sigma=1.0, epsilon=1.0, rc=2.5,
            units="reduced", passed=True, signal_frames=4, max_abs_force_error=0.0003,
            max_abs_energy_error=0.0001, frames=[{"step": 0}], extra="leak",
        )))
        return folder

    def test_expanded_tools_allowlisting_and_multi_observable(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._rich_bundle("rich-01")
        server = Path(__file__).with_name("research_mcp.py").resolve()
        params = StdioServerParameters(command=sys.executable, args=[
            "-I", "-B", str(server), "--root", str(self.root)])

        async def exercise():
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()

                    async def call(name, **args):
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

                    q6_diag = await call("sampling_diagnostics", study="rich-01", column="mean_q6")
                    self.assertEqual(q6_diag["column"], "mean_q6")
                    self.assertEqual(len(q6_diag["runs"]), 2)

                    thermo1 = await call("thermo_curve", study="rich-01", seed=17, limit=1)
                    self.assertEqual(thermo1["rows"][0]["step"], 0)
                    self.assertEqual(thermo1["rows"][0]["A_msqv"], 2.4)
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
                    self.assertEqual(q6["qualified_fraction"], {"min": 0.95, "max": 1.0})
                    self.assertIn("short_tail", q6["warnings"])

        asyncio.run(asyncio.wait_for(exercise(), timeout=30))

    def test_unsafe_files_and_invalid_numbers(self):
        from research_mcp import _bundle, _curve, _directory, _thermo_curve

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
        rich = self._rich_bundle("rich-sec")
        openmm = rich / "seed-17-openmm.json"
        outside_json = self.root.parent / "outside.json"
        openmm.rename(outside_json)
        from research_mcp import server as make_server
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


if __name__ == "__main__":
    unittest.main()
