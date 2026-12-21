"""Condition-scoped QM attachment and MCP query tests across sweep, lab, and research bundles."""

from __future__ import annotations

import json
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

_TESTS_PY = str(Path(__file__).resolve().parent.parent)
if _TESTS_PY not in sys.path:
    sys.path.insert(0, _TESTS_PY)

import _paths  # noqa: E402, F401
from _bundle_fixtures import (  # noqa: E402
    make_sealed_lab_bundle,
    make_sealed_research_bundle,
    make_sealed_sweep_bundle,
)


class ResearchMCPQMConditionScopingTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()

    def test_attachment_preserves_embedded_condition_and_rejects_conflicts(self) -> None:
        import research

        bundle = make_sealed_sweep_bundle(self.root, "embedded")
        envelope = {
            "schema": "hive-qm/1",
            "tool": "molecular_qm",
            "script_sha256": "a" * 64,
            "input": {"condition": 0},
            "solver": {"method": "hf"},
            "summary": {"total_energy_eh": -5.0},
        }
        checksums = (bundle / "SHA256SUMS.txt").read_bytes()
        with self.assertRaisesRegex(ValueError, "condition conflicts"):
            research.attach_qm_result(bundle, envelope, condition=1)
        for invalid in (False, -1, 99):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                research.attach_qm_result(bundle, {**envelope, "input": {"condition": invalid}})
        self.assertEqual((bundle / "SHA256SUMS.txt").read_bytes(), checksums)
        research.verify(bundle)
        path = research.attach_qm_result(bundle, envelope)
        self.assertEqual(path.name, "cond-0-qm-molecular_qm.json")
        self.assertEqual(envelope["input"], {"condition": 0})
        descriptor = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))["qm_results"][0]
        self.assertEqual(descriptor["condition"], 0)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["input"]["condition"], 0)

    def test_projection_refuses_inconsistent_condition(self) -> None:
        from research_mcp_pkg.projections import _project_qm_record

        descriptor = dict(tool="molecular_qm", file="qm.json", label=None, seed=None, condition=1)
        record = dict(
            schema="hive-qm/1",
            tool="molecular_qm",
            script_sha256="a" * 64,
            solver={"method": "hf"},
            summary={},
            input={"condition": 1},
        )
        self.assertEqual(_project_qm_record(record, descriptor)["condition"], 1)
        for bad_input in ({}, {"condition": 0}, {"condition": True}):
            with self.subTest(bad_input=bad_input), self.assertRaises(ValueError):
                _project_qm_record({**record, "input": bad_input}, descriptor)
        with self.assertRaises(ValueError):
            _project_qm_record(record, {**descriptor, "condition": None})

    @unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
    def test_qm_condition_scoping_in_seed_summary_and_qm_results(self) -> None:
        import research
        from research_mcp import _directory, qm_results_data, seed_summary_data

        def _make_env(tool: str, energy: float) -> dict[str, object]:
            return {
                "schema": "hive-qm/1",
                "tool": tool,
                "script_sha256": "b" * 64,
                "input": {"file": "frame.xyz", "sha256": "c" * 64},
                "solver": {
                    "packages": {"numpy": "2.0.0"},
                    "method": "GFN2-xTB" if tool == "periodic_xtb" else "pbe",
                    "basis": None if tool == "periodic_xtb" else "sto-3g",
                    "conv_tol": 1e-10,
                    "dft_grid_level": None if tool == "periodic_xtb" else 3,
                    "device": "cpu",
                    "density_fit": False,
                },
                "summary": {"total_energy_eh": energy},
                "payload": {"total_energy_eh": energy},
            }

        sweep_dir = make_sealed_sweep_bundle(self.root, "qm-sweep")
        lab_dir = make_sealed_lab_bundle(self.root, "qm-lab")
        res_dir = make_sealed_research_bundle(self.root, "qm-research-unscoped")

        for bundle in (sweep_dir, lab_dir):
            research.attach_qm_result(
                bundle, _make_env("molecular_qm", -10.0), seed=17, condition=0, label="sp"
            )
            research.attach_qm_result(
                bundle, _make_env("molecular_qm", -20.0), seed=17, condition=1, label="sp"
            )
            research.attach_qm_result(
                bundle, _make_env("periodic_xtb", -30.0), seed=42, condition=1, label="sp"
            )
        # Legacy unscoped attachment (condition=None) on single-condition research bundle.
        research.attach_qm_result(res_dir, _make_env("molecular_qm", -5.0), seed=17, label="legacy")

        with _directory(self.root) as root_fd:
            for study_name in ("qm-sweep", "qm-lab"):
                with self.subTest(study=study_name):
                    s17_c0 = seed_summary_data(root_fd, study_name, 17, condition=0)
                    self.assertEqual(len(s17_c0["qm_results"]), 1)
                    self.assertEqual(s17_c0["qm_results"][0]["condition"], 0)
                    self.assertEqual(s17_c0["qm_results"][0]["input"]["condition"], 0)
                    self.assertEqual(s17_c0["qm_results"][0]["summary"]["total_energy_eh"], -10.0)

                    s17_c1 = seed_summary_data(root_fd, study_name, 17, condition=1)
                    self.assertEqual(len(s17_c1["qm_results"]), 1)
                    self.assertEqual(s17_c1["qm_results"][0]["condition"], 1)
                    self.assertEqual(s17_c1["qm_results"][0]["input"]["condition"], 1)
                    self.assertEqual(s17_c1["qm_results"][0]["summary"]["total_energy_eh"], -20.0)

                    s42_c0 = seed_summary_data(root_fd, study_name, 42, condition=0)
                    self.assertEqual(s42_c0["qm_results"], [])
                    s42_c1 = seed_summary_data(root_fd, study_name, 42, condition=1)
                    self.assertEqual(len(s42_c1["qm_results"]), 1)
                    self.assertEqual(s42_c1["qm_results"][0]["tool"], "periodic_xtb")

                    all_qm = qm_results_data(root_fd, study_name)
                    self.assertEqual(all_qm["total"], 3)
                    page = qm_results_data(root_fd, study_name, None, None, 1, 1)
                    self.assertEqual(page["results"], all_qm["results"][1:2])
                    self.assertEqual(page["next_offset"], 2)
                    c1_qm = qm_results_data(root_fd, study_name, condition=1)
                    self.assertEqual(c1_qm["total"], 2)
                    self.assertTrue(all(r["condition"] == 1 for r in c1_qm["results"]))
                    c1_s17 = qm_results_data(root_fd, study_name, seed=17, condition=1)
                    self.assertEqual(c1_s17["total"], 1)
                    self.assertEqual(c1_s17["results"][0]["file"], "cond-1-seed-17-qm-molecular_qm-sp.json")
                    c1_xtb = qm_results_data(root_fd, study_name, tool="periodic_xtb", condition=1)
                    self.assertEqual(c1_xtb["total"], 1)
                    self.assertEqual(c1_xtb["results"][0]["seed"], 42)

                    for bad_cond in (-1, True, 99):
                        with self.assertRaises(ValueError):
                            qm_results_data(root_fd, study_name, condition=bad_cond)

            if find_spec("mcp") is not None:
                from research_mcp import server

                mcp = server(root_fd)
                qm_fn = mcp._tool_manager._tools["qm_results"].fn
                self.assertEqual(qm_fn("qm-sweep", None, None, 1, 1)["next_offset"], 2)
                self.assertEqual(qm_fn("qm-sweep", condition=1)["total"], 2)
                self.assertEqual(qm_fn("qm-lab", seed=17, condition=1)["total"], 1)

            # Single-condition research bundle retains legacy seed-only matching for unscoped entries.
            res_s17 = seed_summary_data(root_fd, "qm-research-unscoped", 17)
            self.assertEqual(len(res_s17["qm_results"]), 1)
            self.assertIsNone(res_s17["qm_results"][0]["condition"])
            self.assertEqual(qm_results_data(root_fd, "qm-research-unscoped")["total"], 1)
            with self.assertRaises(ValueError):
                qm_results_data(root_fd, "qm-research-unscoped", condition=1)


if __name__ == "__main__":
    unittest.main()
