"""Large sweeps, sweeps with failed runs, and folders that cannot be read."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fixtures_sweep import RO_CRATE_DOC, SERIES_STATS, make_sweep_bundle

METRIC = "statistics.thermo.potential.mean"


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def make_large_sweep(root: Path, name: str, conditions: int, seeds: int) -> Path:
    """Write a sweep whose metric in condition c and seed s is ``c + s / 1000``."""
    folder = root / name
    folder.mkdir()
    seed_list = list(range(1, seeds + 1))
    indices = range(conditions)
    params = {index: {"simulation.targetVelocity": float(index)} for index in indices}
    diagnosis = dict(n=20, t0_step=4, retained=16, mean=-1.0, g=1.5, n_eff=10.6, sem=0.05, naive_sem=0.04)
    checks = dict(
        count=seeds,
        common_start_step=4,
        common_n=16,
        rhat=1.0,
        rhat_bulk=1.0,
        rhat_folded=1.0,
        warnings=[],
    )
    runs, listed, diagnosed = [], [], []
    for index in indices:
        files = [f"run_c{index:03}_s{seed}.json" for seed in seed_list]
        for seed, file in zip(seed_list, files, strict=True):
            order = dict(metric="psi6", samples_recorded=4, latest=None, stats=SERIES_STATS)
            run = dict(
                step=40,
                is_3d=False,
                order_history=order,
                provenance=dict(seed=seed, overrides=dict(params=params[index])),
                statistics=dict(thermo=dict(potential=dict(mean=index + seed / 1000))),
            )
            write_json(folder / file, run)
            runs.append(dict(condition_index=index, seed=seed, file=file))
        listed.append(dict(condition_index=index, params=params[index], run_files=files))
        warned = [dict(diagnosis, seed=s, warnings=["low_effective_count"]) for s in seed_list]
        diagnosed.append(dict(condition_index=index, params=params[index], runs=warned, replicas=checks))
    axis = dict(path="simulation.targetVelocity", values=[float(i) for i in indices])
    summary = dict(
        steps=40,
        seeds=seed_list,
        fixed_overrides={},
        conditions=[dict(entry, n_seeds=seeds, observables={}) for entry in listed],
        runs=runs,
    )
    write_json(folder / "sweep_summary.json", summary)
    diagnostics = dict(
        schema="hive-diagnostics/2", column="potential_energy", detect=True, conditions=diagnosed
    )
    write_json(folder / "diagnostics.json", diagnostics)
    write_json(folder / "ro-crate-metadata.json", RO_CRATE_DOC)
    (folder / "sweep_table.csv").write_text("condition_index\n", encoding="utf-8")
    manifest = dict(
        schema="hive-study/2",
        study_kind="sweep",
        backend="cpu",
        seeds=seed_list,
        steps=40,
        units="reduced",
        binary_version="0.18.0",
        parameter_axes=[axis],
        conditions=listed,
        artifacts=dict(sweep_summary="sweep_summary.json", sweep_table="sweep_table.csv"),
        diagnostics=dict(status="available", file="diagnostics.json"),
    )
    write_json(folder / "manifest.json", manifest)
    return folder


def edit_json(path: Path, **changes: Any) -> None:
    write_json(path, json.loads(path.read_text(encoding="utf-8")) | changes)


@unittest.skipUnless(os.name == "posix", "requires directory descriptors")
class LargeAndFailedSweepTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()

    def call(self, function: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from research_mcp import _directory

        with _directory(self.root) as root_fd:
            return function(root_fd, *args, **kwargs)

    def test_listing_names_folders_it_cannot_read(self) -> None:
        from research_mcp import list_studies_data

        make_sweep_bundle(self.root, "m-good")
        (self.root / "a-partial").mkdir()
        (self.root / ".hidden").mkdir()
        (self.root / "notes.txt").write_text("text", encoding="utf-8")
        (self.root / "copy (2)").mkdir()
        os.symlink(self.root / "m-good", self.root / "link")
        for name in ("broken", "future", "gone", "huge"):
            make_sweep_bundle(self.root, name)
        (self.root / "broken" / "manifest.json").write_text("{", encoding="utf-8")
        edit_json(self.root / "future" / "manifest.json", schema="hive-study/9")
        (self.root / "gone" / "sweep_table.csv").unlink()
        os.truncate(self.root / "huge" / "run_c001_s42.json", 16 * 1024 * 1024 + 1)

        listed = self.call(list_studies_data)
        self.assertEqual([entry["study"] for entry in listed["studies"]], ["m-good"])
        self.assertEqual(
            {entry["study"]: entry["reason"] for entry in listed["skipped"]},
            {
                "a-partial": "no_manifest",
                "broken": "invalid_bundle",
                "copy ?2?": "invalid_name",
                "future": "unsupported_schema",
                "gone": "missing_file",
                "huge": "file_too_large",
                "link": "symbolic_link",
            },
        )
        self.assertNotIn(str(self.root), json.dumps(listed))

    def test_pages_report_each_skipped_folder_once(self) -> None:
        from research_mcp import list_studies_data

        for name in ("b", "d", "e", "g"):
            make_sweep_bundle(self.root, name)
        for name in ("a", "c", "f", "h"):
            (self.root / name).mkdir()
        studies, skipped, offset = [], [], 0
        while offset is not None:
            page = self.call(list_studies_data, offset=offset, limit=1)
            studies += [entry["study"] for entry in page["studies"]]
            skipped += [entry["study"] for entry in page["skipped"]]
            offset = page["next_offset"]
        self.assertEqual(studies, ["b", "d", "e", "g"])
        self.assertEqual(skipped, ["a", "c", "f", "h"])

    def test_study_files_above_the_former_limits_are_read(self) -> None:
        from research_mcp import (
            list_studies_data,
            paired_comparison_data,
            sampling_diagnostics_data,
            study_conditions_data,
        )

        folder = make_large_sweep(self.root, "large", 2, 2)
        names = ("manifest.json", "diagnostics.json", "sweep_summary.json", "ro-crate-metadata.json")
        for name in names:
            with (folder / name).open("a", encoding="utf-8") as stream:
                stream.write(" " * (16 * 1024 * 1024 + 1))
        listed = self.call(list_studies_data)
        self.assertEqual(listed["skipped"], [])
        self.assertEqual(self.call(study_conditions_data, "large")["total_conditions"], 2)
        self.assertEqual(len(self.call(sampling_diagnostics_data, "large")["conditions"]), 2)
        report = self.call(paired_comparison_data, "large", 0, 1, METRIC)
        self.assertAlmostEqual(report["summary"]["mean_delta"], 1.0)

    def test_long_runs_do_not_hide_their_study(self) -> None:
        from research_mcp import _thermo_curve, list_studies_data, order_summary_data

        folder = make_large_sweep(self.root, "long", 2, 2)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        for condition in manifest["conditions"]:
            stems = [name.removesuffix(".json") for name in condition["run_files"]]
            condition["thermo_files"] = [f"{stem}_thermo.csv" for stem in stems]
            condition["xyz_files"] = [f"{stem}.xyz" for stem in stems]
            for name in (*condition["thermo_files"], *condition["xyz_files"]):
                (folder / name).write_text("step,time\n0,0.0\n", encoding="utf-8")
        write_json(folder / "manifest.json", manifest)
        for name in ("run_c000_s1_thermo.csv", "run_c000_s1.xyz"):
            os.truncate(folder / name, 64 * 1024 * 1024 + 1)

        listed = self.call(list_studies_data)
        self.assertEqual([entry["study"] for entry in listed["studies"]], ["long"])
        self.assertEqual(len(self.call(order_summary_data, "long", condition=0)["runs"]), 2)
        self.assertEqual(self.call(_thermo_curve, "long", 2, 0, 5)["total_rows"], 1)
        with self.assertRaisesRegex(ValueError, "exceeds the size limit"):
            self.call(_thermo_curve, "long", 1, 0, 5)
        (folder / "run_c000_s1.xyz").unlink()
        self.assertEqual(self.call(list_studies_data)["skipped"], [dict(study="long", reason="missing_file")])

    def test_replies_stay_short_for_many_seeds(self) -> None:
        from research_mcp import (
            list_studies_data,
            order_summary_data,
            paired_comparison_data,
            sampling_diagnostics_data,
        )

        make_large_sweep(self.root, "seeds", 2, 100)
        entry = self.call(list_studies_data)["studies"][0]
        self.assertEqual((len(entry["seeds"]), entry["seeds_total"]), (64, 100))

        condition = self.call(sampling_diagnostics_data, "seeds")["conditions"][0]
        self.assertEqual((len(condition["runs"]), condition["runs_total"]), (64, 100))
        self.assertEqual(condition["run_warnings"], {"low_effective_count": 100})

        order = self.call(order_summary_data, "seeds", condition=1)
        self.assertEqual((len(order["runs"]), order["runs_total"]), (64, 100))

        report = self.call(paired_comparison_data, "seeds", 0, 1, METRIC)
        self.assertEqual((len(report["pairs"]), report["pairs_total"]), (64, 100))
        self.assertEqual(report["summary"]["n"], 100)
        self.assertEqual(len(report["caveats"]["missing_caveats_seeds"]), 100)
        caveats = report["caveats"]
        self.assertEqual((len(caveats["flagged_runs"]), caveats["flagged_runs_total"]), (128, 200))

    def test_diagnostics_and_comparisons_of_many_conditions_come_in_parts(self) -> None:
        from research_mcp import list_studies_data, paired_comparison_data, sampling_diagnostics_data

        make_large_sweep(self.root, "grid", 258, 2)
        axis = self.call(list_studies_data)["studies"][0]["parameter_axes"][0]
        self.assertEqual((len(axis["values"]), axis["values_total"]), (64, 258))

        found, offset = [], 0
        while offset is not None:
            page = self.call(sampling_diagnostics_data, "grid", offset=offset)
            self.assertLessEqual(len(page["conditions"]), 50)
            self.assertEqual(page["total_conditions"], 258)
            found += [entry["condition_index"] for entry in page["conditions"]]
            offset = page["next_offset"]
        self.assertEqual(found, list(range(258)))
        with self.assertRaisesRegex(ValueError, "past the last of 258"):
            self.call(sampling_diagnostics_data, "grid", offset=258)

        with self.assertRaisesRegex(
            ValueError, "257 candidate conditions, pass at most 256.*only the comparisons of one call"
        ):
            self.call(paired_comparison_data, "grid", 0, metric=METRIC, all_conditions=True)
        some = self.call(paired_comparison_data, "grid", 0, metric=METRIC, candidates=[200, 257])
        deltas = [entry["summary"]["mean_delta"] for entry in some["comparisons"]]
        self.assertAlmostEqual(deltas[0], 200.0)
        self.assertAlmostEqual(deltas[1], 257.0)

    def test_every_tool_names_the_failed_runs_of_a_missing_condition(self) -> None:
        from research_mcp import (
            _thermo_curve,
            list_studies_data,
            order_curve_data,
            order_summary_data,
            paired_comparison_data,
            qm_results_data,
            seed_summary_data,
            structure_factor_data,
            study_conditions_data,
        )

        folder = make_large_sweep(self.root, "gap", 4, 3)
        failed = [dict(condition_index=1, seed=seed, error="/home/me: lost") for seed in (3, 2)]
        for name in ("manifest.json", "sweep_summary.json", "diagnostics.json"):
            document = json.loads((folder / name).read_text(encoding="utf-8"))
            kept = [c for c in document["conditions"] if c["condition_index"] != 1]
            edit_json(folder / name, conditions=kept, failed_runs=failed)

        message = r"^condition 1 was left out because 2 of its runs failed \(seed 2, 3\)$"
        calls: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = [
            (paired_comparison_data, (0, 1, METRIC), {}),
            (paired_comparison_data, (1, 0, METRIC), {}),
            (paired_comparison_data, (0,), dict(candidates=[2, 1], metric=METRIC)),
            (seed_summary_data, (2,), dict(condition=1)),
            (_thermo_curve, (2, 0, 5), dict(condition=1)),
            (order_curve_data, (2,), dict(condition=1)),
            (structure_factor_data, (2,), dict(condition=1)),
            (order_summary_data, (), dict(condition=1)),
            (qm_results_data, (), dict(condition=1)),
        ]
        for function, args, kwargs in calls:
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(ValueError, message):
                    self.call(function, "gap", *args, **kwargs)

        report = self.call(paired_comparison_data, "gap", 0, metric=METRIC, all_conditions=True)
        self.assertEqual(report["candidate_conditions"], [2, 3])
        expected = [dict(condition_index=1, seed=2), dict(condition_index=1, seed=3)]
        self.assertEqual(report["failed_runs"], expected)
        conditions = self.call(study_conditions_data, "gap")
        self.assertEqual([c["condition_index"] for c in conditions["conditions"]], [0, 2, 3])
        self.assertEqual(conditions["failed_runs"], expected)
        self.assertEqual(self.call(list_studies_data)["studies"][0]["failed_runs"], expected)


if __name__ == "__main__":
    unittest.main()
