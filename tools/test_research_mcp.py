"""Exercise the read-only MCP server and multi-format bundle validation."""

import asyncio
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest


def make_v1_bundle(root, name):
    folder = root / name
    folder.mkdir()
    metadata = dict(schema="hive-research/1", steps=100, backend="cpu", cutoff=1.25,
                    seeds=[7], thermo_every=2, xyz_every=10, note="do not return this",
                    openmm_passed=False, units="reduced", config_sha256="a" * 64)
    (folder / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    diagnostics = dict(column="temperature", detect=True, replicas=None, runs=[
        dict(file="seed-7.csv", n=51, retained=32, t0_step=38, mean=1, g=2, n_eff=16,
             sem=0.02, naive_sem=0.014, warnings=["low_effective_count"])])
    (folder / "diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
    (folder / "seed-7.csv").write_text("step,time,temperature\n0,0,1\n", encoding="utf-8")
    (folder / "seed-7-order.csv").write_text(
        "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
        "qualified_fraction,mean_coordination,mean_abs_psi6,global_psi6\n"
        "0,0,2,10,1.25,3,0,0,0.8,,\n10,0.1,2,10,1.25,3,10,1,4,0.82,0.41\n",
        encoding="utf-8",
    )
    (folder / "seed-7-sk.csv").write_text(
        "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n"
        "0.1,0.2,0.15,3,11,10,2,1.42\n",
        encoding="utf-8",
    )
    return folder


def make_sweep_bundle(root, name, *, with_diagnostics=False):
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    cond_vals = [
        (0, 1.0, [10.0, 20.0, 30.0]),
        (1, 2.0, [11.0, 22.0, 33.0]),
        (2, 3.0, [15.0, 25.0, 35.0]),
    ]
    conditions_summary = []
    conditions_manifest = []
    runs = []
    for idx, val, metrics in cond_vals:
        params = {"simulation.targetVelocity": val}
        run_files = []
        thermo_files = []
        for seed, metric_val in zip(seeds, metrics, strict=True):
            rfile = f"run_c{idx:03}_s{seed}.json"
            tfile = f"run_c{idx:03}_s{seed}_thermo.csv"
            run_files.append(rfile)
            thermo_files.append(tfile)
            runs.append(dict(condition_index=idx, seed=seed, file=rfile, wall_seconds=0.1))
            run_doc = dict(
                step=40,
                provenance=dict(seed=seed, overrides=dict(params={"simulation.count": 32, **params})),
                statistics=dict(thermo=dict(potential=dict(mean=metric_val))),
            )
            (folder / rfile).write_text(json.dumps(run_doc), encoding="utf-8")
            (folder / tfile).write_text("step,time,potential_energy\n0,0,-1.0\n", encoding="utf-8")
        mean_val = sum(metrics) / len(metrics)
        conditions_summary.append(dict(
            condition_index=idx,
            params=params,
            n_seeds=len(seeds),
            run_files=run_files,
            observables={"statistics.thermo.potential.mean": dict(mean=mean_val, std=1.0, sem=0.5)},
        ))
        conditions_manifest.append(dict(
            condition_index=idx,
            params=params,
            run_files=run_files,
            thermo_files=thermo_files,
        ))

    sweep_summary = dict(
        name="Sweep Study",
        backend="gpu",
        steps=40,
        seeds=seeds,
        fixed_overrides={"simulation.count": 32},
        axes=[dict(path="simulation.targetVelocity", values=[1.0, 2.0, 3.0])],
        total_runs=len(runs),
        wall_seconds=1.2,
        conditions=conditions_summary,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(sweep_summary), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index,n_seeds\n0,3\n1,3\n2,3\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8")

    diag_status = dict(status="unavailable", file=None)
    diag_artifact = None
    if with_diagnostics:
        diag_doc = dict(
            schema="hive-diagnostics/2",
            study_kind="sweep",
            column="potential_energy",
            detect=True,
            pymbar_version="4.0.3",
            conditions=[
                dict(
                    condition_index=idx,
                    params={"simulation.targetVelocity": val},
                    runs=[
                        dict(seed=seed, file=f"run_c{idx:03}_s{seed}_thermo.csv", n=20,
                             t0_step=4, retained=16, mean=-1.0, g=1.5, n_eff=10.6,
                             sem=0.05, naive_sem=0.04, warnings=["low_effective_count"])
                        for seed in seeds
                    ],
                    replicas=dict(count=3, common_start_step=4, common_n=16,
                                  rhat=1.005, rhat_bulk=1.004, rhat_folded=1.005, warnings=[]),
                )
                for idx, val, _ in cond_vals
            ],
        )
        (folder / "diagnostics.json").write_text(json.dumps(diag_doc), encoding="utf-8")
        diag_status = dict(status="available", file="diagnostics.json", column="potential_energy")
        diag_artifact = "diagnostics.json"

    manifest = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name="Sweep Study",
        backend="gpu",
        seeds=seeds,
        steps=40,
        units="reduced",
        binary_version="0.10.0",
        parameter_axes=[dict(path="simulation.targetVelocity", values=[1.0, 2.0, 3.0])],
        conditions=conditions_manifest,
        artifacts=dict(
            sweep_summary="sweep_summary.json",
            sweep_table="sweep_table.csv",
            diagnostics=diag_artifact,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=diag_status,
        openmm_passed=None,
        note="do not expose this",
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def make_lab_bundle(root, name):
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    (folder / "study.json").write_text(json.dumps({"version": "0.10.0", "name": "Graphene"}), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem\n"
        "0,4,angle_rms_deg,3,6.0,0.2,,\n"
        "1,65,angle_rms_deg,3,2.0,0.1,-4.0,0.1\n",
        encoding="utf-8",
    )
    (folder / "samples.csv").write_text(
        "condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site\n"
        "0,4,17,10,0.1,10,10,5.0,-1.0\n"
        "0,4,17,20,0.2,10,10,7.0,-1.0\n"
        "0,4,42,10,0.1,10,10,5.5,-1.1\n"
        "0,4,42,20,0.2,10,10,6.5,-1.1\n"
        "0,4,73,10,0.1,10,10,6.0,-1.2\n"
        "0,4,73,20,0.2,10,10,6.0,-1.2\n"
        "1,65,17,10,0.1,10,10,1.5,-1.5\n"
        "1,65,17,20,0.2,10,10,2.5,-1.5\n"
        "1,65,42,10,0.1,10,10,1.5,-1.6\n"
        "1,65,42,20,0.2,10,10,2.5,-1.6\n"
        "1,65,73,10,0.1,10,10,2.0,-1.7\n"
        "1,65,73,20,0.2,10,10,2.0,-1.7\n",
        encoding="utf-8",
    )
    (folder / "ro-crate-metadata.json").write_text(json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8")
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Graphene",
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.10.0",
        parameter_axes=[dict(path="interactions.stillinger_weber.lambda", values=[4.0, 65.0])],
        conditions=[
            dict(condition_index=0, params={"interactions.stillinger_weber.lambda": 4.0}, config_file="condition-00.yml"),
            dict(condition_index=1, params={"interactions.stillinger_weber.lambda": 65.0}, config_file="condition-01.yml"),
        ],
        artifacts=dict(
            study_json="study.json",
            summary_csv="summary.csv",
            samples_csv="samples.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPMultiFormatTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.v1 = make_v1_bundle(self.root, "a-research")
        self.sweep = make_sweep_bundle(self.root, "b-sweep", with_diagnostics=False)
        self.sweep_diag = make_sweep_bundle(self.root, "c-sweep-diag", with_diagnostics=True)
        self.lab = make_lab_bundle(self.root, "d-lab")

    def test_list_studies_and_multi_format_tools(self):
        from research_mcp import (
            _directory,
            list_studies_data,
            paired_comparison_data,
            sampling_diagnostics_data,
            study_conditions_data,
        )

        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd, offset=0, limit=10)
            self.assertIsNone(listed["next_offset"])
            by_name = {s["study"]: s for s in listed["studies"]}
            self.assertEqual(set(by_name), {"a-research", "b-sweep", "c-sweep-diag", "d-lab"})
            self.assertEqual(by_name["a-research"]["study_kind"], "research")
            self.assertEqual(by_name["a-research"]["schema"], "hive-research/1")
            self.assertEqual(by_name["b-sweep"]["study_kind"], "sweep")
            self.assertEqual(by_name["b-sweep"]["schema"], "hive-study/2")
            self.assertNotIn("note", by_name["b-sweep"])
            self.assertFalse(by_name["b-sweep"]["diagnostics_available"])
            self.assertTrue(by_name["c-sweep-diag"]["diagnostics_available"])
            self.assertEqual(by_name["d-lab"]["study_kind"], "lab")

            # Paginated study_conditions on sweep
            page1 = study_conditions_data(root_fd, "b-sweep", offset=0, limit=2)
            self.assertEqual(page1["total_conditions"], 3)
            self.assertEqual(len(page1["conditions"]), 2)
            self.assertEqual(page1["next_offset"], 2)
            page2 = study_conditions_data(root_fd, "b-sweep", offset=2, limit=2)
            self.assertEqual(len(page2["conditions"]), 1)
            self.assertIsNone(page2["next_offset"])

            # study_conditions on lab
            lab_conds = study_conditions_data(root_fd, "d-lab", offset=0, limit=10)
            self.assertEqual(lab_conds["total_conditions"], 2)
            self.assertEqual(lab_conds["conditions"][1]["observables"]["angle_rms_deg"]["mean"], 2.0)
            self.assertEqual(lab_conds["conditions"][1]["observables"]["angle_rms_deg"]["paired_delta_vs_0"], -4.0)

            # paired_comparison on sweep
            sweep_cmp = paired_comparison_data(root_fd, "b-sweep", 0, 1, "statistics.thermo.potential.mean")
            self.assertEqual([p["delta"] for p in sweep_cmp["pairs"]], [1.0, 2.0, 3.0])
            self.assertEqual(sweep_cmp["summary"]["mean_delta"], 2.0)
            self.assertEqual(sweep_cmp["summary"]["sign_test_p"], 0.25)

            # paired_comparison on lab
            lab_cmp = paired_comparison_data(root_fd, "d-lab", 0, 1, "angle_rms_deg")
            self.assertEqual([p["delta"] for p in lab_cmp["pairs"]], [-4.0, -4.0, -4.0])
            self.assertEqual(lab_cmp["summary"]["mean_delta"], -4.0)
            self.assertEqual(lab_cmp["summary"]["sign_test_p"], 0.25)

            # paired_comparison rejected on single-condition research bundle
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "a-research", 0, 1, "temperature")

            # sampling_diagnostics unavailable vs available
            unavail = sampling_diagnostics_data(root_fd, "b-sweep")
            self.assertEqual(unavail["status"], "unavailable")
            self.assertEqual(unavail["reason"], "diagnostics_not_run")
            self.assertEqual(unavail["conditions"], [])

            avail = sampling_diagnostics_data(root_fd, "c-sweep-diag")
            self.assertEqual(avail["status"], "available")
            self.assertEqual(len(avail["conditions"]), 3)
            self.assertEqual(avail["conditions"][0]["replicas"]["rhat"], 1.005)
            self.assertEqual(avail["conditions"][0]["runs"][0]["warnings"], ["low_effective_count"])

    def test_security_rejects_symlinks_hardlinks_and_malformed_v2(self):
        from research_mcp import _bundle, _directory, paired_comparison_data

        # Symlinked study directory rejected
        (self.root / "symlink-sweep").symlink_to(self.sweep)
        with _directory(self.root) as root_fd:
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "symlink-sweep"):
                    self.fail("symlink directory was followed")

            # Symlinked and hardlinked run file inside v2 sweep rejected
            run_file = self.sweep / "run_c000_s17.json"
            outside = self.root.parent / "outside_run.json"
            run_file.rename(outside)
            for action in (run_file.symlink_to, run_file.hardlink_to):
                action(outside)
                with self.assertRaises(ValueError):
                    with _bundle(root_fd, "b-sweep"):
                        self.fail("linked run file was followed")
                run_file.unlink()
            outside.rename(run_file)

            # Path traversal in artifacts rejected
            bad_dir = make_sweep_bundle(self.root, "bad-manifest")
            manifest = json.loads((bad_dir / "manifest.json").read_text(encoding="utf-8"))
            manifest["artifacts"]["sweep_summary"] = "../outside.json"
            (bad_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "bad-manifest"):
                    self.fail("path traversal in manifest accepted")

            # Invalid metric name rejected
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "d-lab", 0, 1, "seed")
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "b-sweep", 0, 0, "statistics.thermo.potential.mean")


@unittest.skipUnless(os.name == "posix" and find_spec("mcp"), "requires mcp and POSIX")
class ResearchMCPTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.study = make_v1_bundle(self.root, "film-01")

    def test_stdio_session(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        make_v1_bundle(self.root, "film-02")
        make_sweep_bundle(self.root, "sweep-01")
        make_lab_bundle(self.root, "lab-01")
        (self.root / "unrelated").mkdir()
        (self.root / "alias").symlink_to(self.study)
        (make_v1_bundle(self.root, "incomplete") / "seed-7-order.csv").unlink()
        (make_v1_bundle(self.root, "invalid") / "manifest.json").write_text('{"schema":"other/1"}')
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
                        "study_conditions", "paired_comparison",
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
                    all_studies = await call("list_studies", limit=10)
                    self.assertEqual([s["study"] for s in all_studies["studies"]],
                                     ["film-01", "film-02", "lab-01", "sweep-01"])
                    diagnostics = await call("sampling_diagnostics", study=name)
                    self.assertEqual(diagnostics["runs"][0]["warnings"], ["low_effective_count"])
                    unavail = await call("sampling_diagnostics", study="sweep-01")
                    self.assertEqual(unavail["status"], "unavailable")
                    conds = await call("study_conditions", study="sweep-01", limit=2)
                    self.assertEqual(conds["next_offset"], 2)
                    paired = await call("paired_comparison", study="sweep-01",
                                        baseline=0, candidate=1,
                                        metric="statistics.thermo.potential.mean")
                    self.assertEqual(paired["summary"]["mean_delta"], 2.0)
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
