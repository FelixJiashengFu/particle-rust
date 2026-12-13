import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import _paths  # noqa: F401
from paired_sweep import MAX_JSON_BYTES, compare, sign_test, summarize


class PairedSweepTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.manifest = dict(steps=30, seeds=[17, 42, 73], conditions=[], runs=[], fixed_overrides={"a": 1})
        for index, values in enumerate(([100, 5, 60], [101, 7, 63])):
            params = {"b": index}
            self.manifest["conditions"].append(dict(condition_index=index, params=params))
            entries = []
            for seed, value in zip(self.manifest["seeds"], values):
                filename = f"run_c{index:03}_s{seed}.json"
                entries.append(dict(condition_index=index, seed=seed, file=filename))
                data = dict(
                    step=30,
                    provenance=dict(seed=seed, overrides={"params": {"a": 1, **params}}),
                    materials=dict(pair_count=value),
                )
                (self.path / filename).write_text(json.dumps(data), encoding="utf-8")
            self.manifest["runs"].extend(entries[::-1] if index else entries)

    def result(self, metric="materials.pair_count"):
        (self.path / "sweep_summary.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        return compare(self.path, 0, 1, metric)

    def test_match_by_seed_and_use_within_pair_differences(self):
        result = self.result()
        self.assertEqual([p["delta"] for p in result["pairs"]], [1, 2, 3])
        summary = result["summary"]
        self.assertEqual(summary["mean_delta"], 2)
        self.assertAlmostEqual(summary["sem_delta"], 1 / 3**0.5)
        self.assertEqual(summary["sign_test_p"], 0.25)

    def test_exact_signs_and_ties(self):
        self.assertEqual(sign_test(1, 4), 0.375)
        self.assertEqual(sign_test(2, 2), 1)
        self.assertEqual(sign_test(5000, 5000), 1)
        summary = summarize([dict(delta=0), dict(delta=0)])
        self.assertIsNone(summary["sign_test_p"])
        self.assertEqual(summary["ties"], 2)
        self.assertTrue(summarize([dict(delta=1)] * 1100)["p_underflow"])

    def test_missing_duplicate_or_mismatched_runs(self):
        runs = self.manifest["runs"]
        last = runs.pop()
        with self.assertRaisesRegex(ValueError, "seed set"):
            self.result()
        runs.extend([last, last])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.result()
        runs.pop()
        self.manifest["fixed_overrides"]["a"] = 2
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.result()

    def test_missing_or_invalid_observable(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            self.result("statistics.thermo.temperature.mean")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.result("materials")
        path = self.path / self.manifest["runs"][0]["file"]
        data = json.loads(path.read_text(encoding="utf-8"))
        for value in (True, None, float("nan")):
            data["materials"]["pair_count"] = value
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite"):
                self.result()

    def test_rejects_oversized_manifest_and_run_json(self):
        run_path = self.path / self.manifest["runs"][0]["file"]
        data = json.loads(run_path.read_text(encoding="utf-8"))
        data["padding"] = "A" * (MAX_JSON_BYTES + 1)
        run_path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "maximum allowed size"):
            self.result()

        manifest_path = self.path / "sweep_summary.json"
        manifest_path.write_text(" " * (MAX_JSON_BYTES + 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "maximum allowed size"):
            compare(self.path, 0, 1, "materials.pair_count")

    def test_rejects_non_regular_manifest_directory(self):
        manifest_path = self.path / "sweep_summary.json"
        manifest_path.mkdir()
        with self.assertRaises((OSError, ValueError)):
            compare(self.path, 0, 1, "materials.pair_count")

    def test_rejects_symlinked_manifest_and_run_files(self):
        if not hasattr(os, "symlink"):
            self.skipTest("symlinks unsupported on this platform")
        with TemporaryDirectory() as ext_dir:
            ext_path = Path(ext_dir)
            manifest_path = self.path / "sweep_summary.json"
            ext_manifest = ext_path / "ext_summary.json"
            ext_manifest.write_text(json.dumps(self.manifest), encoding="utf-8")
            try:
                os.symlink(ext_manifest, manifest_path)
            except OSError as exc:
                self.skipTest(f"cannot create symlinks: {exc}")
            with self.assertRaises((OSError, ValueError)):
                compare(self.path, 0, 1, "materials.pair_count")

            manifest_path.unlink()
            manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
            run_path = self.path / self.manifest["runs"][0]["file"]
            ext_run = ext_path / "ext_run.json"
            ext_run.write_text(run_path.read_text(encoding="utf-8"), encoding="utf-8")
            run_path.unlink()
            os.symlink(ext_run, run_path)
            with self.assertRaises((OSError, ValueError)):
                compare(self.path, 0, 1, "materials.pair_count")


if __name__ == "__main__":
    unittest.main()
