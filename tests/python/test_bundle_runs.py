"""Limits, failed runs, execution record and saved configuration of a study bundle."""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import _paths
import bundle_contract
import bundle_runs
import research
from _bundle_fixtures import make_sweep_bundle
from research_mcp import _directory, study_conditions_data
from research_mcp_pkg.paired import run_lengths
from research_report import SUPPORTED_LOCALES, warning_text

CRATES = _paths.REPO_ROOT / "crates"


def rust_constant(path: str, name: str) -> int:
    source = (CRATES / path).read_text(encoding="utf-8")
    match = re.search(rf"const {name}: usize = ([0-9_* ]+);", source)
    assert match is not None, name
    product = 1
    for factor in match.group(1).split("*"):
        product *= int(factor)
    return product


class BundleRunsTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def edit_manifest(self, folder: Path, **changes: Any) -> None:
        path = folder / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(manifest | changes), encoding="utf-8")
        research._seal(folder, name="sweep", overwrite=(folder / "SHA256SUMS.txt").exists())

    def test_limits_match_the_sweep_command(self) -> None:
        grid = "hive-app/src/experiment/grid.rs"
        self.assertEqual(bundle_runs.MAX_SEEDS, rust_constant(grid, "MAX_SWEEP_SEEDS"))
        self.assertEqual(bundle_runs.MAX_AXIS_VALUES, rust_constant(grid, "MAX_SWEEP_AXIS_VALUES"))
        self.assertEqual(bundle_runs.MAX_RUNS, rust_constant(grid, "MAX_SWEEP_JOBS"))
        self.assertLessEqual(rust_constant(grid, "MAX_SWEEP_CONDITIONS"), bundle_contract.MAX_CONDITIONS)
        sweep = "hive-analytics/src/sweep.rs"
        self.assertEqual(bundle_contract.MAX_RUN_JSON, rust_constant(sweep, "MAX_JSON_BYTES"))
        self.assertEqual(bundle_contract.MAX_STUDY_JSON, rust_constant(sweep, "MAX_STUDY_JSON_BYTES"))

    def test_verify_accepts_more_than_64_seeds_and_256_values(self) -> None:
        folder = make_sweep_bundle(self.root, "large")
        seeds = list(range(65))
        values = [index / 100 for index in range(257)]
        conditions = [
            dict(
                condition_index=index,
                params={"simulation.targetVelocity": value},
                run_files=[f"run_c{index:03}_s{seed}.json" for seed in seeds],
            )
            for index, value in enumerate(values)
        ]
        axes = [dict(path="simulation.targetVelocity", values=values)]
        self.edit_manifest(folder, seeds=seeds, conditions=conditions, parameter_axes=axes)
        self.assertGreater(research.verify(folder), 0)

    def test_a_sweep_without_a_name_is_accepted(self) -> None:
        folder = make_sweep_bundle(self.root, "nameless")
        self.edit_manifest(folder, name="")
        self.assertGreater(research.verify(folder), 0)

    def test_files_that_macos_adds_do_not_matter(self) -> None:
        folder = make_sweep_bundle(self.root, "exfat")
        research._seal(folder, name="sweep", overwrite=(folder / "SHA256SUMS.txt").exists())
        count = research.verify(folder)
        for name in ("._manifest.json", ".DS_Store"):
            (folder / name).write_text("extra", encoding="utf-8")
        self.assertEqual(research.verify(folder), count)
        # Older versions listed them, and they vanish when the study moves to another drive.
        sums = folder / "SHA256SUMS.txt"
        extra = "0" * 64 + "  ._manifest.json\n" + "0" * 64 + "  run_c000_s1/._rdf.csv\n"
        sums.write_text(extra + sums.read_text(encoding="ascii"), encoding="ascii")
        self.assertEqual(research.verify(folder), count)
        (folder / "run_c000_s1_extra.csv").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected files"):
            research.verify(folder)

    def test_conditions_and_comparisons_tell_the_length_of_their_runs(self) -> None:
        folder = make_sweep_bundle(self.root, "time")
        path = folder / "sweep_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["conditions"][1]["steps"] = 7
        path.write_text(json.dumps(summary), encoding="utf-8")
        with _directory(self.root) as root:
            conditions = study_conditions_data(root, "time")["conditions"]
        self.assertEqual([c.get("steps") for c in conditions[:2]], [None, 7])
        self.assertEqual(run_lengths({}, {}, 20), dict(steps=20))
        self.assertEqual(run_lengths({}, dict(steps=7), 20), dict(steps=7, baseline_steps=20))

    def test_problems_of_a_run_are_named_in_every_language(self) -> None:
        path = self.root / "seed-1.json"
        self.assertEqual(bundle_runs.run_problems(path), [])
        for caveats, expected in (
            (dict(drift_significant=dict(total=True)), []),
            (dict(instability=dict(capped=3), drift_significant=None), ["unstable_run", "drift_not_tested"]),
            (dict(temperature_off_target=True), ["temperature_off_target"]),
        ):
            path.write_text(json.dumps(dict(caveats=caveats)), encoding="utf-8")
            found = bundle_runs.run_problems(path)
            self.assertEqual(found, expected)
            for code in found:
                texts = {warning_text(code, lang) for lang in SUPPORTED_LOCALES}
                self.assertEqual(len(texts), len(SUPPORTED_LOCALES), code)

    def test_run_count_is_bounded(self) -> None:
        seeds = list(range(1000))
        conditions = [dict(condition_index=index) for index in range(101)]
        with self.assertRaisesRegex(ValueError, "too many runs"):
            bundle_runs.validate_run_plan({}, seeds, conditions)
        self.assertEqual(bundle_runs.validate_run_plan({}, seeds, conditions[:100]), {})

    def test_failed_runs_leave_a_gap_and_hide_the_error_text(self) -> None:
        folder = make_sweep_bundle(self.root, "gap")
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        kept = [c for c in manifest["conditions"] if c["condition_index"] != 1]
        failed = [
            dict(condition_index=1, seed=42, error="/home/me/x: disk full"),
            dict(condition_index=1, seed=17, error="disk full"),
        ]
        self.edit_manifest(folder, conditions=kept, failed_runs=failed)
        research.verify(folder)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        meta, conditions = bundle_contract.validate_manifest_v2(manifest)
        self.assertEqual([c["condition_index"] for c in conditions], [0, 2])
        self.assertEqual(
            meta["failed_runs"], [dict(condition_index=1, seed=17), dict(condition_index=1, seed=42)]
        )

    def test_invalid_failed_runs_are_rejected(self) -> None:
        good = dict(condition_index=1, seed=7, error="overlap")
        self.assertEqual(
            bundle_runs.validate_failed_runs([good], [7, 8], {0}), [dict(condition_index=1, seed=7)]
        )
        bad: list[Any] = [
            good,
            [dict(good, condition_index=0)],
            [dict(good, condition_index=-1)],
            [dict(good, seed=9)],
            [dict(good, seed=True)],
            [dict(good, error=None)],
            [good, good],
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                bundle_runs.validate_failed_runs(raw, [7, 8], {0})

    def test_execution_record(self) -> None:
        record = dict(target_platform="aarch64-macos", timestamp_utc="2026-12-25T10:00:00Z")
        self.assertEqual(bundle_runs.validate_execution(record), dict(record, gpu_adapter=None))
        with_gpu = dict(record, gpu_adapter="Apple M2")
        self.assertEqual(bundle_runs.validate_execution(with_gpu), with_gpu)
        # Some drivers report no name. That must not make a study unreadable.
        unnamed = dict(record, gpu_adapter="")
        self.assertEqual(bundle_runs.validate_execution(unnamed), unnamed)
        for change in (
            dict(target_platform="/usr/lib"),
            dict(timestamp_utc="yesterday"),
            dict(gpu_adapter="line\nbreak"),
            dict(gpu_adapter="x" * 257),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                bundle_runs.validate_execution(with_gpu | change)

    def test_verify_compares_the_saved_configuration_with_its_hash(self) -> None:
        folder = make_sweep_bundle(self.root, "config")
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        conditions = [dict(c, config_file="config.yml") for c in manifest["conditions"]]
        text = "simulation:\n  count: 32\n"
        digest = hashlib.sha256(text.encode()).hexdigest()

        self.edit_manifest(folder, conditions=conditions, config_sha256=digest)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            research.verify(folder)
        (folder / "config.yml").write_text(text, encoding="utf-8")
        self.edit_manifest(folder)
        research.verify(folder)
        self.edit_manifest(folder, config_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "config.yml differs"):
            research.verify(folder)


if __name__ == "__main__":
    unittest.main()
