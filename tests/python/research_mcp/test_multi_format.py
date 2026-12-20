"""Multi-format study listing, ZAO conformer summary, and v2 multi-observable diagnostics tests."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fixtures import (  # noqa: E402
    make_lab_bundle,
    make_sweep_bundle,
    make_v1_bundle,
    make_v2_research_bundle,
    make_zao_bundle,
)


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPMultiFormatTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.v1 = make_v1_bundle(self.root, "a-research")
        self.sweep = make_sweep_bundle(self.root, "b-sweep", with_diagnostics=False)
        self.sweep_diag = make_sweep_bundle(self.root, "c-sweep-diag", with_diagnostics=True)
        self.lab = make_lab_bundle(self.root, "d-lab")
        self.zao = make_zao_bundle(self.root, "e-zao")

    def test_list_studies_and_multi_format_tools(self) -> None:
        from research_mcp import (
            _directory,
            _thermo_curve,
            list_studies_data,
            paired_comparison_data,
            sampling_diagnostics_data,
            study_conditions_data,
            zao_conformer_summary_data,
        )

        with _directory(self.root) as root_fd:
            listed = list_studies_data(root_fd, offset=0, limit=10)
            self.assertIsNone(listed["next_offset"])
            by_name = {s["study"]: s for s in listed["studies"]}
            self.assertEqual(set(by_name), {"a-research", "b-sweep", "c-sweep-diag", "d-lab", "e-zao"})
            self.assertEqual(by_name["a-research"]["study_kind"], "research")
            self.assertEqual(by_name["a-research"]["schema"], "hive-research/1")
            self.assertEqual(by_name["b-sweep"]["study_kind"], "sweep")
            self.assertEqual(by_name["b-sweep"]["schema"], "hive-study/2")
            self.assertNotIn("note", by_name["b-sweep"])
            self.assertFalse(by_name["b-sweep"]["diagnostics_available"])
            self.assertTrue(by_name["c-sweep-diag"]["diagnostics_available"])
            self.assertEqual(by_name["d-lab"]["study_kind"], "lab")
            self.assertEqual(by_name["e-zao"]["study_kind"], "zao")
            self.assertEqual(by_name["e-zao"]["units"], "physical")
            self.assertEqual(by_name["e-zao"]["length_unit"], "angstrom")
            self.assertEqual(by_name["e-zao"]["energy_unit"], "kcal/mol")
            self.assertNotIn("note", by_name["e-zao"])
            self.assertFalse(by_name["e-zao"]["diagnostics_available"])

            zao_conds = study_conditions_data(root_fd, "e-zao", offset=0, limit=10)
            self.assertEqual(zao_conds["study_kind"], "zao")
            self.assertEqual(zao_conds["total_conditions"], 0)
            self.assertEqual(zao_conds["conditions"], [])
            zao_diag = sampling_diagnostics_data(root_fd, "e-zao")
            self.assertEqual(zao_diag["status"], "unavailable")

            # zao_conformer_summary returns allowlisted molecule metadata, energies, and embedding dims
            zao_summary = zao_conformer_summary_data(root_fd, "e-zao")
            self.assertEqual(zao_summary["study_kind"], "zao")
            self.assertEqual(zao_summary["units"], "physical")
            self.assertEqual(zao_summary["length_unit"], "angstrom")
            self.assertEqual(zao_summary["energy_unit"], "kcal/mol")
            self.assertEqual(zao_summary["molecule"]["canonical"], "CC(=O)Oc1ccccc1C(=O)O")
            self.assertEqual(zao_summary["molecule"]["method"], "MMFF94s")
            self.assertNotIn("secret", zao_summary["molecule"])
            self.assertEqual(len(zao_summary["conformers"]), 2)
            self.assertEqual(zao_summary["conformers"][0]["energy_kcal_mol"], 10.5)
            self.assertEqual(zao_summary["conformers"][1]["relative_kcal_mol"], 1.25)
            self.assertEqual(zao_summary["embedding"], {"available": True, "dimensions": 2})

            # ZAO bundle without embedding.csv reports available=False
            make_zao_bundle(self.root, "f-zao-no-emb", with_embedding=False)
            zao_no_emb = zao_conformer_summary_data(root_fd, "f-zao-no-emb")
            self.assertEqual(zao_no_emb["embedding"], {"available": False, "dimensions": None})

            for res, kind in (
                (_thermo_curve(root_fd, "e-zao", 42, 0, 10), "zao"),
                (paired_comparison_data(root_fd, "e-zao", 0, 1, "energy_kcal_mol"), "zao"),
                (zao_conformer_summary_data(root_fd, "b-sweep"), "sweep"),
            ):
                self.assertEqual((res["status"], res["study_kind"]), ("unavailable", kind))
                self.assertEqual((res["reason"], bool(res["message"])), ("not_applicable", True))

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
            self.assertEqual(
                lab_conds["conditions"][1]["observables"]["angle_rms_deg"]["paired_delta_vs_0"], -4.0
            )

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

            pc_res = paired_comparison_data(root_fd, "a-research", 0, 1, "temperature")
            self.assertEqual((pc_res["status"], pc_res["study_kind"]), ("unavailable", "research"))
            self.assertEqual((pc_res["reason"], bool(pc_res["message"])), ("not_applicable", True))

            # sampling_diagnostics unavailable vs available
            unavail = sampling_diagnostics_data(root_fd, "b-sweep")
            self.assertEqual(unavail["status"], "unavailable")
            self.assertEqual(unavail["reason"], "diagnostics_not_run")
            self.assertEqual(unavail["conditions"], [])

            avail = sampling_diagnostics_data(root_fd, "c-sweep-diag")
            self.assertEqual(avail["status"], "available")
            self.assertIsNone(avail["engine"])
            self.assertEqual(len(avail["conditions"]), 3)
            self.assertEqual(avail["conditions"][0]["replicas"]["rhat"], 1.005)
            self.assertEqual(avail["conditions"][0]["runs"][0]["warnings"], ["low_effective_count"])
            self.assertNotIn("observables", avail)
            self.assertNotIn("sk_start_step", avail)
            self.assertNotIn("sk_window_mode", avail)
            self.assertNotIn("warnings", avail)
            avail_col = sampling_diagnostics_data(root_fd, "c-sweep-diag", column="potential_energy")
            self.assertEqual(avail_col["column"], "potential_energy")
            with self.assertRaises(ValueError):
                sampling_diagnostics_data(root_fd, "c-sweep-diag", column="temperature")

    def test_v2_research_multi_observable_diagnostics(self) -> None:
        from research_mcp import _directory, sampling_diagnostics_data

        make_v2_research_bundle(self.root, "f-research-v2")
        with _directory(self.root) as root_fd:
            all_diag = sampling_diagnostics_data(root_fd, "f-research-v2")
            self.assertEqual(all_diag["status"], "available")
            self.assertEqual(all_diag["study_kind"], "research")
            self.assertEqual(all_diag["column"], "potential_energy")
            self.assertEqual(len(all_diag["conditions"]), 1)
            self.assertEqual(all_diag["sk_start_step"], 40)
            self.assertEqual(all_diag["sk_window_mode"], "auto")
            self.assertEqual(all_diag["warnings"], ["short_sk_window"])
            self.assertIn("potential_energy", all_diag["observables"])
            self.assertIn("temperature", all_diag["observables"])
            self.assertIn("mean_q6", all_diag["observables"])
            self.assertEqual(all_diag["observables"]["temperature"]["source"], "thermo")
            self.assertEqual(all_diag["observables"]["mean_q6"]["source"], "order")

            temp_diag = sampling_diagnostics_data(root_fd, "f-research-v2", column="temperature")
            self.assertEqual(temp_diag["status"], "available")
            self.assertEqual(temp_diag["study_kind"], "research")
            self.assertEqual(temp_diag["column"], "temperature")
            self.assertEqual(len(temp_diag["runs"]), 2)
            self.assertAlmostEqual(temp_diag["runs"][0]["mean"], 0.81)
            self.assertEqual(len(temp_diag["conditions"]), 1)
            self.assertAlmostEqual(temp_diag["conditions"][0]["runs"][0]["mean"], 0.81)
            self.assertEqual(temp_diag["sk_start_step"], 40)
            self.assertEqual(temp_diag["sk_window_mode"], "auto")
            self.assertEqual(temp_diag["warnings"], ["short_sk_window"])

            q6_diag = sampling_diagnostics_data(root_fd, "f-research-v2", column="mean_q6")
            self.assertEqual(q6_diag["column"], "mean_q6")
            self.assertEqual(len(q6_diag["runs"]), 2)
            self.assertAlmostEqual(q6_diag["runs"][0]["mean"], 0.42)
            self.assertEqual(len(q6_diag["conditions"]), 1)
            self.assertEqual(q6_diag["sk_start_step"], 40)

            with self.assertRaises(ValueError):
                sampling_diagnostics_data(root_fd, "f-research-v2", column="nonexistent")

            # Verify both native (pymbar_version=None) and pymbar engines are accepted
            diag_path = self.sweep_diag / "diagnostics.json"
            original_diag = json.loads(diag_path.read_text(encoding="utf-8"))
            for eng, ver in (("native", None), ("pymbar", "4.0.3")):
                diag_path.write_text(
                    json.dumps(original_diag | {"engine": eng, "pymbar_version": ver}),
                    encoding="utf-8",
                )
                parsed = sampling_diagnostics_data(root_fd, "c-sweep-diag")
                self.assertEqual(parsed["status"], "available")
                self.assertEqual(parsed["engine"], eng)
            diag_path.write_text(
                json.dumps(original_diag | {"engine": "invalid_engine"}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                sampling_diagnostics_data(root_fd, "c-sweep-diag")
            diag_path.write_text(json.dumps(original_diag), encoding="utf-8")

    def test_v2_sweep_and_lab_per_condition_observables(self) -> None:
        from importlib.util import find_spec
        from types import SimpleNamespace
        from unittest.mock import patch

        from _multi_obs_fixtures import assert_mcp_sweep_and_lab_multi_observable, stub_diagnose

        if find_spec("pymbar"):
            assert_mcp_sweep_and_lab_multi_observable(self, self.root)
        else:
            with patch.dict(sys.modules, {"sampling": SimpleNamespace(diagnose=stub_diagnose)}):
                assert_mcp_sweep_and_lab_multi_observable(self, self.root)


if __name__ == "__main__":
    unittest.main()
