"""Unit and MCP stdio integration tests for query filters, sorting, windowing, striding, and projection."""

from __future__ import annotations

import asyncio
import json
import math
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
    make_rich_lab_bundle,
    make_rich_sweep_bundle,
    make_rich_v1_bundle,
    make_sweep_bundle,
    make_zao_bundle,
)
from fixtures_sweep import RO_CRATE_DOC, SERIES_STATS  # noqa: E402
from research_mcp import (  # noqa: E402
    _directory,
    _thermo_curve,
    order_curve_data,
    sampling_diagnostics_data,
    structure_factor_data,
    study_conditions_data,
)


def _make_multi_axis_sweep(root: Path, name: str) -> Path:
    folder = make_rich_sweep_bundle(root, name)
    summary = json.loads((folder / "sweep_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    base_cond = summary["conditions"][0]
    base_mcond = manifest["conditions"][0]
    seeds = manifest["seeds"]
    base_runs = {s: json.loads((folder / f"run_c000_s{s}.json").read_text(encoding="utf-8")) for s in seeds}
    specs = [
        (0, {"temperature": 1.0, "density": 0.4}, True, False, -2.0, 0.30),
        (1, {"temperature": 1.0, "density": 0.8}, True, True, -3.5, 0.85),
        (2, {"temperature": 2.0, "density": 0.4}, False, False, -1.2, 0.15),
        (3, {"temperature": 1.0, "density": 0.6}, True, False, -2.8, 0.60),
    ]
    summary_conds = []
    manifest_conds = []
    for idx, params, canonical, drift, pot, q6 in specs:
        cav = {**base_cond["caveats"], "canonical_fluctuations": canonical, "any_drift_significant": drift}
        obs = {
            "statistics.thermo.potential.mean": {
                "mean": pot,
                "std": 0.1,
                "sem": 0.05,
                "min": pot - 0.1,
                "max": pot + 0.1,
                "n": len(seeds),
            },
            "order_parameters.q6_global": {
                "mean": q6,
                "std": 0.02,
                "sem": 0.01,
                "min": q6 - 0.02,
                "max": q6 + 0.02,
                "n": len(seeds),
            },
        }
        summary_conds.append(
            dict(condition_index=idx, params=params, n_seeds=len(seeds), caveats=cav, observables=obs)
        )
        run_files = [f"run_c{idx:03}_s{s}.json" for s in seeds]
        for s, rname in zip(seeds, run_files, strict=True):
            if not (folder / rname).exists():
                (folder / rname).write_text(json.dumps(base_runs[s]), encoding="utf-8")
        manifest_conds.append(dict(base_mcond, condition_index=idx, params=params, run_files=run_files))
    summary["conditions"] = summary_conds
    manifest["conditions"] = manifest_conds
    manifest["parameter_axes"] = [
        {"path": "temperature", "values": [1.0, 2.0]},
        {"path": "density", "values": [0.4, 0.6, 0.8]},
    ]
    (folder / "sweep_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # Attach curves to run_c000_s17.json for sweep order_curve and structure_factor tests.
    run_doc = json.loads((folder / "run_c000_s17.json").read_text(encoding="utf-8"))
    run_doc["order_history"] = {
        "metric": "q6",
        "samples_recorded": 5,
        "latest": {"time": 0.5, "value": 0.55},
        "stats": SERIES_STATS,
    }
    run_doc["structure_factor"] = {"q_points": 5, "peak": {"q": 6.0, "s": 2.4}, "pair_peaks": {}}
    run_doc["curves"] = {
        "order_history": [[0.1, 0.15], [0.2, 0.25], [0.3, 0.35], [0.4, 0.45], [0.5, 0.55]],
        "structure_factor": {"q": [2.0, 4.0, 6.0, 8.0, 10.0], "s": [0.5, 1.2, 2.4, 1.1, 0.9]},
    }
    (folder / "run_c000_s17.json").write_text(json.dumps(run_doc), encoding="utf-8")
    return folder


def _make_rich_research_with_curves(root: Path, name: str) -> Path:
    folder = make_rich_v1_bundle(root, name)
    thermo_lines = [
        "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure",
        *[f"{i * 4},{i * 0.04:.2f},1.0,-2.5,-1.5,{1.0 + i * 0.01:.2f},2.0,0.4" for i in range(26)],
    ]
    (folder / "seed-17.csv").write_text("\n".join(thermo_lines) + "\n", encoding="utf-8")
    order_lines = [
        "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6",
        *[
            f"{i * 20},{i * 0.2:.2f},3,32,1.5,4,30,0.9375,10.0,0.1,0.05,{0.3 + i * 0.05:.2f},0.2"
            for i in range(6)
        ],
    ]
    (folder / "seed-17-order.csv").write_text("\n".join(order_lines) + "\n", encoding="utf-8")
    sk_lines = [
        "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k",
        "0.5,1.5,1.0,6,5,32,3,0.4",
        "2.0,3.0,2.5,12,5,32,3,1.8",
        "4.5,5.5,5.0,18,5,32,3,2.6",
    ]
    (folder / "seed-17-sk.csv").write_text("\n".join(sk_lines) + "\n", encoding="utf-8")
    return folder


def _make_three_state_lab(root: Path, name: str) -> Path:
    folder = make_rich_lab_bundle(root, name)
    study_doc = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    base_c0, base_c1 = study_doc["conditions"][0], study_doc["conditions"][1]
    base_c0["equilibration"]["status"] = "equilibrated"
    base_c0["metrics"] = {
        "angle_rms_deg": {"collapse_reason": None},
        "potential_per_site": {"collapse_reason": None},
    }
    base_c1["equilibration"]["status"] = "inconclusive"
    base_c1["metrics"] = {
        "angle_rms_deg": {"collapse_reason": "insufficient_valid_seeds"},
        "potential_per_site": {"collapse_reason": None},
    }
    c2 = json.loads(json.dumps(base_c1))
    c2["value"] = 120.0
    c2["equilibration"]["status"] = "not_equilibrated"
    c2["metrics"] = {
        "angle_rms_deg": {"collapse_reason": None},
        "potential_per_site": {"collapse_reason": None},
    }
    study_doc["conditions"] = [base_c0, base_c1, c2]
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_status,equilibration_warnings\n"
        "0,4,angle_rms_deg,3,6.0,0.2,,,0,3,3,6,6,,,,,true,equilibrated,\n"
        "0,4,potential_per_site,3,-1.1,0.05,,,0,3,3,6,6,,,,,true,equilibrated,\n"
        "1,65,angle_rms_deg,3,,0.1,,,0,1,3,2,6,,,,,false,inconclusive,low_effective_samples\n"
        "1,65,potential_per_site,3,-1.6,0.05,-0.5,0.05,0,3,3,6,6,-0.6,-0.4,0.25,0.25,false,inconclusive,low_effective_samples\n"
        "2,120,angle_rms_deg,3,-2.5,0.1,-8.5,0.1,0,3,3,6,6,-9.0,-8.0,0.25,0.25,false,not_equilibrated,significant_drift\n"
        "2,120,potential_per_site,3,-2.1,0.05,-1.0,0.05,0,3,3,6,6,-1.1,-0.9,0.25,0.25,false,not_equilibrated,significant_drift\n",
        encoding="utf-8",
    )
    (folder / "modes.csv").write_text(
        "condition,seed,step,h,k,l,kx,ky,kz,s_k\n"
        "0,17,10,1,0,0,1.0,0.0,0.0,1.1\n"
        "0,17,20,0,2,0,0.0,2.0,0.0,2.2\n"
        "0,17,20,3,4,0,3.0,4.0,0.0,3.3\n"
        "0,17,30,0,0,6,0.0,0.0,6.0,4.4\n"
        "1,17,20,1,0,0,1.0,0.0,0.0,5.5\n",
        encoding="utf-8",
    )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["conditions"] = [
        {"condition_index": 0, "params": {"strain": 4.0}},
        {"condition_index": 1, "params": {"strain": 65.0}},
        {"condition_index": 2, "params": {"strain": 120.0}},
    ]
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(json.dumps(RO_CRATE_DOC), encoding="utf-8")
    return folder


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPQueryFiltersAndWindowingTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        _make_rich_research_with_curves(self.root, "research-01")
        _make_multi_axis_sweep(self.root, "sweep-01")
        make_sweep_bundle(self.root, "sweep-basic")
        _make_three_state_lab(self.root, "lab-01")
        make_lab_bundle(self.root, "lab-legacy")
        make_zao_bundle(self.root, "zao-01")

    def test_study_conditions_sweep_filters_sort_projection_and_power(self) -> None:
        with _directory(self.root) as root_fd:
            unfiltered = study_conditions_data(root_fd, "sweep-01")
            self.assertEqual(unfiltered["total_conditions"], 4)
            self.assertEqual(unfiltered["matched_conditions"], 4)

            res = study_conditions_data(
                root_fd,
                "sweep-01",
                param_filters={"temperature": 1.0, "density": {"min": 0.4, "max": 0.7}},
                caveat_filter={"canonical_fluctuations": True, "any_drift_significant": False},
                observables=["order_parameters.q6_global"],
                sort_by="order_parameters.q6_global",
                sort_order="desc",
            )
            self.assertEqual(res["total_conditions"], 4)
            self.assertEqual(res["matched_conditions"], 2)
            self.assertEqual([c["condition_index"] for c in res["conditions"]], [3, 0])
            self.assertEqual(list(res["conditions"][0]["observables"].keys()), ["order_parameters.q6_global"])
            self.assertEqual(res["power"], unfiltered["power"])
            self.assertIsNone(res["next_offset"])

            by_param = study_conditions_data(
                root_fd, "sweep-01", sort_by="param:density", sort_order="asc", limit=2
            )
            self.assertEqual([c["condition_index"] for c in by_param["conditions"]], [0, 2])
            self.assertEqual(by_param["next_offset"], 2)

    def test_study_conditions_lab_equilibration_null_sort_and_collapse_reason(self) -> None:
        with _directory(self.root) as root_fd:
            unfiltered = study_conditions_data(root_fd, "lab-01")
            self.assertEqual(unfiltered["total_conditions"], 3)
            self.assertEqual(unfiltered["matched_conditions"], 3)

            eq_only = study_conditions_data(root_fd, "lab-01", equilibration_status="equilibrated")
            self.assertEqual(eq_only["matched_conditions"], 1)
            self.assertEqual([c["condition_index"] for c in eq_only["conditions"]], [0])
            self.assertEqual(eq_only["power"], unfiltered["power"])

            two_states = study_conditions_data(
                root_fd,
                "lab-01",
                equilibration_status=["equilibrated", "inconclusive"],
                observables=["angle_rms_deg"],
                sort_by="angle_rms_deg",
                sort_order="asc",
            )
            self.assertEqual([c["condition_index"] for c in two_states["conditions"]], [0, 1])
            self.assertEqual(list(two_states["conditions"][1]["observables"].keys()), ["angle_rms_deg"])
            self.assertEqual(
                two_states["conditions"][1]["observables"]["angle_rms_deg"]["collapse_reason"],
                "insufficient_valid_seeds",
            )

            # None must stay last in BOTH asc and desc (never imputed as 0.0, even with negative values).
            asc = study_conditions_data(root_fd, "lab-01", sort_by="angle_rms_deg", sort_order="asc")
            desc = study_conditions_data(root_fd, "lab-01", sort_by="angle_rms_deg", sort_order="desc")
            self.assertEqual([c["condition_index"] for c in asc["conditions"]], [2, 0, 1])
            self.assertEqual([c["condition_index"] for c in desc["conditions"]], [0, 2, 1])

            # Research and ZAO bundles support matched_conditions and param_filters cleanly.
            r_conds = study_conditions_data(root_fd, "research-01", param_filters={"temperature": 1.0})
            self.assertEqual(r_conds["total_conditions"], 1)
            self.assertEqual(r_conds["matched_conditions"], 0)
            z_conds = study_conditions_data(root_fd, "zao-01")
            self.assertEqual(z_conds["total_conditions"], 0)
            self.assertEqual(z_conds["matched_conditions"], 0)

    def test_thermo_and_order_curve_windowing_stride_columns_and_t0_jump(self) -> None:
        with _directory(self.root) as root_fd:
            diag = sampling_diagnostics_data(root_fd, "research-01")
            t0_step = diag["runs"][0]["t0_step"]
            self.assertEqual(t0_step, 40)

            tc = _thermo_curve(
                root_fd,
                "research-01",
                17,
                0,
                50,
                min_step=t0_step,
                stride=2,
                columns=["step", "time", "temperature"],
            )
            self.assertEqual(tc["total_rows"], 26)
            self.assertGreater(tc["matched_rows"], 0)
            self.assertEqual(tc["matched_rows"], len(tc["rows"]))
            self.assertTrue(all(r["step"] >= t0_step for r in tc["rows"]))
            self.assertEqual(set(tc["rows"][0].keys()), {"step", "time", "temperature"})
            self.assertEqual(tc["rows"][1]["step"] - tc["rows"][0]["step"], 8)

            oc = order_curve_data(
                root_fd,
                "research-01",
                17,
                min_step=20,
                max_step=80,
                stride=2,
                columns=["step", "mean_q6"],
            )
            self.assertEqual(oc["total_rows"], 6)
            self.assertEqual(oc["matched_rows"], 2)
            self.assertEqual([r["step"] for r in oc["rows"]], [20, 60])
            self.assertEqual(set(oc["rows"][0].keys()), {"step", "mean_q6"})

            # Lab thermo_curve (samples.csv)
            lab_tc = _thermo_curve(
                root_fd, "lab-01", 17, 0, 10, condition=0, min_step=20, columns=["step", "time"]
            )
            self.assertEqual(lab_tc["total_rows"], 2)
            self.assertEqual(lab_tc["matched_rows"], 1)
            self.assertEqual(lab_tc["rows"], [{"step": 20, "time": 0.2}])

            # Sweep order_curve (curves.order_history)
            sw_oc = order_curve_data(
                root_fd,
                "sweep-01",
                17,
                condition=0,
                min_time=0.2,
                max_time=0.5,
                stride=2,
                columns=["time", "value"],
            )
            self.assertEqual(sw_oc["total_rows"], 5)
            self.assertEqual(sw_oc["matched_rows"], 2)
            self.assertEqual(sw_oc["rows"], [{"time": 0.2, "value": 0.25}, {"time": 0.4, "value": 0.45}])

            # ZAO unavailable curve reports zero counts cleanly.
            zao_tc = _thermo_curve(root_fd, "zao-01", 17, 0, 10)
            self.assertEqual(zao_tc["status"], "unavailable")
            self.assertEqual(zao_tc["total_rows"], 0)
            self.assertEqual(zao_tc["matched_rows"], 0)

    def test_structure_factor_windowing_stride_and_columns_across_kinds(self) -> None:
        with _directory(self.root) as root_fd:
            # Research sk.csv
            r_sf = structure_factor_data(
                root_fd, "research-01", seed=17, min_k=2.0, max_k=6.0, columns=["k_mean", "s_k"]
            )
            self.assertEqual(r_sf["total_rows"], 3)
            self.assertEqual(r_sf["matched_rows"], 2)
            self.assertEqual(set(r_sf["rows"][0].keys()), {"k_mean", "s_k"})
            self.assertTrue(all(2.0 <= r["k_mean"] <= 6.0 for r in r_sf["rows"]))

            # Lab modes.csv: |k| = hypot(kx, ky, kz) + min_step/max_step
            lab_sf = structure_factor_data(
                root_fd,
                "lab-01",
                seed=17,
                condition=0,
                min_k=1.5,
                max_k=5.5,
                min_step=20,
                max_step=20,
                columns=["step", "kx", "ky", "s_k"],
            )
            self.assertEqual(lab_sf["total_rows"], 4)
            self.assertEqual(lab_sf["matched_rows"], 2)
            self.assertEqual([r["s_k"] for r in lab_sf["rows"]], [2.2, 3.3])
            self.assertEqual(set(lab_sf["rows"][0].keys()), {"step", "kx", "ky", "s_k"})

            # Sweep curves.structure_factor
            sw_sf = structure_factor_data(
                root_fd, "sweep-01", seed=17, condition=0, min_k=4.0, max_k=10.0, stride=2, columns=["q", "s"]
            )
            self.assertEqual(sw_sf["total_rows"], 5)
            self.assertEqual(sw_sf["matched_rows"], 2)
            self.assertEqual(sw_sf["rows"], [{"q": 4.0, "s": 1.2}, {"q": 8.0, "s": 1.1}])

    def test_fail_closed_validation(self) -> None:
        with _directory(self.root) as root_fd:
            bad_calls = [
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, min_step=50, max_step=10),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, min_time=math.nan),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, stride=0),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, stride=True),
                lambda: _thermo_curve(root_fd, "research-01", 17, 0, 10, columns=["does_not_exist"]),
                lambda: order_curve_data(root_fd, "sweep-01", 17, condition=0, min_step=10),
                lambda: structure_factor_data(root_fd, "research-01", seed=17, min_step=10),
                lambda: structure_factor_data(root_fd, "sweep-01", seed=17, condition=0, min_step=10),
                lambda: structure_factor_data(
                    root_fd, "sweep-01", seed=17, condition=0, min_k=5.0, max_k=1.0
                ),
                lambda: structure_factor_data(root_fd, "sweep-01", seed=17, condition=0, columns=["bogus"]),
                lambda: study_conditions_data(
                    root_fd, "sweep-01", param_filters={"t": {"min": 2.0, "max": 1.0}}
                ),
                lambda: study_conditions_data(root_fd, "sweep-01", param_filters={"t": math.inf}),
                lambda: study_conditions_data(
                    root_fd, "sweep-01", param_filters={f"p{i}": 1.0 for i in range(40)}
                ),
                lambda: study_conditions_data(root_fd, "lab-01", equilibration_status="maybe"),
                lambda: study_conditions_data(root_fd, "sweep-01", caveat_filter={"unknown_flag": True}),
                lambda: study_conditions_data(root_fd, "sweep-01", observables=["no_such_metric"]),
                lambda: study_conditions_data(root_fd, "sweep-01", sort_by="no_such_field"),
                lambda: study_conditions_data(root_fd, "sweep-01", sort_order="sideways"),
            ]
            for fn in bad_calls:
                with self.assertRaises(ValueError):
                    fn()

    @unittest.skipUnless(find_spec("mcp"), "requires mcp SDK")
    def test_mcp_stdio_session_query_filters_and_windowing(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from mcp.types import TextContent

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
                        block = result.content[0]
                        assert isinstance(block, TextContent)
                        return json.loads(block.text)

                    conds = await call(
                        "study_conditions",
                        study="sweep-01",
                        param_filters={"temperature": 1.0},
                        caveat_filter={"any_drift_significant": False},
                        observables=["order_parameters.q6_global"],
                        sort_by="order_parameters.q6_global",
                        sort_order="desc",
                    )
                    self.assertEqual(conds["matched_conditions"], 2)
                    self.assertEqual([c["condition_index"] for c in conds["conditions"]], [3, 0])

                    tc = await call(
                        "thermo_curve",
                        study="research-01",
                        seed=17,
                        min_step=40,
                        stride=3,
                        columns=["step", "temperature"],
                    )
                    self.assertEqual(tc["total_rows"], 26)
                    self.assertEqual(tc["matched_rows"], len(tc["rows"]))
                    self.assertEqual(set(tc["rows"][0].keys()), {"step", "temperature"})

                    sf = await call(
                        "structure_factor",
                        study="lab-01",
                        seed=17,
                        condition=0,
                        min_k=1.5,
                        max_k=5.5,
                        min_step=20,
                        columns=["step", "s_k"],
                    )
                    self.assertEqual(sf["total_rows"], 4)
                    self.assertEqual(sf["matched_rows"], 2)
                    self.assertEqual([r["s_k"] for r in sf["rows"]], [2.2, 3.3])

                    bad = await session.call_tool(
                        "thermo_curve", {"study": "research-01", "seed": 17, "stride": 0}
                    )
                    self.assertTrue(bad.isError)

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
