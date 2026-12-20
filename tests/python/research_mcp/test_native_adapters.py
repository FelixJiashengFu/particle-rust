"""Native sweep, lab, and ZAO adapter tests including batch paired comparisons and caveats."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _research_mcp_lab_fixtures import make_three_state_lab_bundle  # noqa: E402
from fixtures import (  # noqa: E402
    make_lab_bundle,
    make_rich_lab_bundle,
    make_rich_sweep_bundle,
    make_zao_bundle,
)


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPNativeAdaptersTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.sweep = make_rich_sweep_bundle(self.root, "rich-sweep")
        self.lab_19 = make_rich_lab_bundle(self.root, "rich-lab")
        self.lab_8 = make_lab_bundle(self.root, "legacy-lab")
        self.zao = make_zao_bundle(self.root, "rich-zao")

    def test_sweep_and_lab_study_conditions_rigor_and_backward_compat(self) -> None:
        from research_mcp import _directory, study_conditions_data

        with _directory(self.root) as root_fd:
            sw = study_conditions_data(root_fd, "rich-sweep", offset=0, limit=10)
            self.assertEqual(sw["provenance_summary"]["preset_id"], "01_morse_liquids")
            self.assertNotIn("config_path", sw["provenance_summary"])
            self.assertNotIn("extra_prov_key", sw["provenance_summary"])
            self.assertEqual(sw["analytics_params"]["rdf_bins"], 80)
            self.assertNotIn("extra_ap", sw["analytics_params"])
            self.assertTrue(sw["conditions"][0]["caveats"]["canonical_fluctuations"])
            self.assertTrue(sw["conditions"][1]["caveats"]["any_drift_significant"])
            self.assertEqual(sw["conditions"][1]["caveats"]["omitted_observables"], ["rdf"])
            self.assertFalse(sw["conditions"][2]["caveats"]["canonical_fluctuations"])
            self.assertNotIn("untrusted_caveat_key", sw["conditions"][0]["caveats"])

            # 19-column lab summary.csv
            lab19 = study_conditions_data(root_fd, "rich-lab", offset=0, limit=10)
            c0 = lab19["conditions"][0]
            c1 = lab19["conditions"][1]
            self.assertIs(c0["equilibrated"], True)
            self.assertIsNone(c0["equilibration_status"])
            self.assertEqual(c0["equilibration_warnings"], [])
            self.assertIs(c1["equilibrated"], False)
            self.assertIsNone(c1["equilibration_status"])
            self.assertEqual(c1["equilibration_warnings"], ["significant_drift", "low_effective_samples"])
            obs1 = c1["observables"]["angle_rms_deg"]
            self.assertIsNone(obs1["equilibration_status"])
            self.assertEqual(obs1["baseline_condition"], 0)
            self.assertEqual(obs1["valid_seeds"], 3)
            self.assertEqual(obs1["total_seeds"], 3)
            self.assertEqual(obs1["valid_frames"], 6)
            self.assertEqual(obs1["total_frames"], 6)
            self.assertAlmostEqual(obs1["paired_ci95_low"], -4.43)
            self.assertAlmostEqual(obs1["paired_ci95_high"], -3.57)
            self.assertAlmostEqual(obs1["sign_test_p"], 0.25)
            self.assertAlmostEqual(obs1["holm_p"], 0.25)

            # Older 8-column lab summary.csv still parses with None for optional columns
            lab8 = study_conditions_data(root_fd, "legacy-lab", offset=0, limit=10)
            self.assertIsNone(lab8["conditions"][0]["equilibrated"])
            self.assertIsNone(lab8["conditions"][0]["equilibration_status"])
            self.assertIsNone(lab8["conditions"][0]["equilibration_warnings"])
            obs8 = lab8["conditions"][1]["observables"]["angle_rms_deg"]
            self.assertEqual(obs8["mean"], 2.0)
            self.assertIsNone(obs8["equilibration_status"])
            self.assertIsNone(obs8["holm_p"])
            self.assertIsNone(obs8["valid_frames"])

    def test_paired_comparison_batch_holm_bh_and_caveats(self) -> None:
        from research_mcp import _directory, paired_comparison_data

        with _directory(self.root) as root_fd:
            # Batch sweep: 2 candidates x 2 metrics = 4 comparisons
            metrics = ["statistics.thermo.potential.mean", "statistics.thermo.temperature.mean"]
            batch = paired_comparison_data(
                root_fd, "rich-sweep", 0, all_conditions=True, metrics=metrics, p_adjust="bh"
            )
            self.assertEqual(batch["comparison_count"], 4)
            self.assertEqual(batch["p_adjust_method"], "bh")
            self.assertEqual(batch["candidate_conditions"], [1, 2])
            # Raw sign_test_p values for 5 seeds:
            # c1 pot: 5/5 pos -> 0.0625; c1 temp: 2 pos, 2 neg, 1 tie -> 1.0
            # c2 pot: 5/5 pos -> 0.0625; c2 temp: 5/5 pos -> 0.0625
            # Sorted valid ps: [0.0625, 0.0625, 0.0625, 1.0] (m=4)
            # Holm: [0.25, 0.25, 0.25, 1.0]; BH: [0.0625*4/3=0.083333..., ..., 1.0]
            by_key = {(c["candidate_condition"], c["metric"]): c["summary"] for c in batch["comparisons"]}
            self.assertAlmostEqual(by_key[(1, metrics[0])]["sign_test_p_holm"], 0.25, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[0])]["sign_test_p_bh"], 0.0625 * 4 / 3, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[0])]["sign_test_p_adjusted"], 0.0625 * 4 / 3, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[1])]["sign_test_p_holm"], 1.0, places=12)
            self.assertAlmostEqual(by_key[(1, metrics[1])]["sign_test_p_bh"], 1.0, places=12)

            cav = batch["caveats"]
            self.assertTrue(cav["has_caveats"])
            self.assertFalse(cav["canonical_fluctuations"])
            self.assertEqual(cav["non_canonical_runs"], 1)
            self.assertEqual(cav["non_canonical_seeds"], [42])
            self.assertEqual(cav["runs_with_drift"], 1)
            self.assertEqual(cav["drift_significant_seeds"], [17])
            self.assertEqual(cav["omitted_observables_count"], 1)
            self.assertEqual(cav["omitted_observables_seeds"], [42])
            self.assertTrue(cav["analytics_params_mismatch"])
            self.assertEqual(cav["analytics_params_mismatch_count"], 1)
            self.assertEqual(cav["analytics_params_mismatch_seeds"], [73])

            # Lab batched paired comparison + caveats
            lab_batch = paired_comparison_data(
                root_fd,
                "rich-lab",
                0,
                candidates=[1],
                metrics=["angle_rms_deg", "potential_per_site"],
                p_adjust="holm",
            )
            self.assertEqual(lab_batch["comparison_count"], 2)
            self.assertTrue(lab_batch["caveats"]["has_caveats"])
            self.assertEqual(lab_batch["caveats"]["unequilibrated_conditions"], [1])
            self.assertEqual(lab_batch["caveats"]["drift_significant_seeds"], [17])
            self.assertAlmostEqual(lab_batch["comparisons"][0]["summary"]["sign_test_p_holm"], 0.5, places=12)

    def test_native_thermo_seed_structure_and_unavailable_tools(self) -> None:
        from research_mcp import (
            _directory,
            _thermo_curve,
            order_curve_data,
            order_summary_data,
            seed_summary_data,
            structure_factor_data,
        )

        with _directory(self.root) as root_fd:
            # Sweep thermo_curve and seed_summary with condition + seed
            tc_sw = _thermo_curve(root_fd, "rich-sweep", 17, 0, 1, condition=1)
            self.assertEqual(tc_sw["condition"], 1)
            self.assertEqual(tc_sw["rows"][0]["potential_energy"], 11.0)
            self.assertEqual(tc_sw["next_offset"], 1)
            ss_sw = seed_summary_data(root_fd, "rich-sweep", 17, condition=1)
            self.assertEqual(ss_sw["condition"], 1)
            self.assertTrue(ss_sw["caveats"]["drift_significant"]["temperature"])
            self.assertNotIn("extra_untrusted", ss_sw)
            self.assertNotIn("config_path", ss_sw["provenance"])

            # Lab thermo_curve, seed_summary, and structure_factor (modes.csv)
            tc_lab = _thermo_curve(root_fd, "rich-lab", 17, 0, 1, condition=1)
            self.assertEqual(tc_lab["rows"][0]["angle_rms_deg"], 1.5)
            self.assertEqual(tc_lab["next_offset"], 1)
            ss_lab = seed_summary_data(root_fd, "rich-lab", 17, condition=1)
            self.assertIs(ss_lab["equilibration"]["equilibrated"], False)
            self.assertTrue(ss_lab["equilibration"]["temperature"]["drift_significant"])
            self.assertEqual(ss_lab["frames"]["total_frames"], 2)
            self.assertAlmostEqual(ss_lab["metric_means"]["angle_rms_deg"], 2.0)
            self.assertNotIn("secret_key", ss_lab)

            sf_lab = structure_factor_data(root_fd, "rich-lab", seed=17, offset=0, limit=1, condition=0)
            self.assertEqual(sf_lab["rows"][0]["h"], -1)
            self.assertEqual(sf_lab["rows"][0]["s_k"], 1.25)
            self.assertEqual(sf_lab["next_offset"], 1)
            sf_lab_c1 = structure_factor_data(root_fd, "rich-lab", condition=1)
            self.assertEqual(len(sf_lab_c1["rows"]), 1)
            self.assertEqual(sf_lab_c1["rows"][0]["h"], -2)

            # Unavailable structured responses instead of ValueError
            for study in ("rich-sweep", "rich-lab", "rich-zao"):
                self.assertEqual(order_summary_data(root_fd, study)["status"], "unavailable")
                self.assertEqual(order_curve_data(root_fd, study, 17)["status"], "unavailable")
            self.assertEqual(structure_factor_data(root_fd, "rich-sweep", seed=17)["status"], "unavailable")
            self.assertEqual(structure_factor_data(root_fd, "legacy-lab", seed=17)["status"], "unavailable")

    def test_malformed_caveats_and_symlink_rejection_on_native_files(self) -> None:
        from research_mcp import (
            _bundle,
            _directory,
            _thermo_curve,
            structure_factor_data,
            study_conditions_data,
        )

        with _directory(self.root) as root_fd:
            # Symlinked sweep thermo file rejected
            tfile = self.sweep / "run_c000_s17_thermo.csv"
            outside = self.root.parent / "outside_thermo.csv"
            tfile.rename(outside)
            tfile.symlink_to(outside)
            with self.assertRaises(ValueError):
                _thermo_curve(root_fd, "rich-sweep", 17, 0, 10, condition=0)
            tfile.unlink()
            outside.rename(tfile)

            # Symlinked lab modes.csv rejected
            mfile = self.lab_19 / "modes.csv"
            outside_m = self.root.parent / "outside_modes.csv"
            mfile.rename(outside_m)
            mfile.symlink_to(outside_m)
            with self.assertRaises(ValueError):
                with _bundle(root_fd, "rich-lab"):
                    self.fail("symlinked modes.csv was followed")
            with self.assertRaises(ValueError):
                structure_factor_data(root_fd, "rich-lab", condition=0)
            mfile.unlink()
            outside_m.rename(mfile)

            # Malformed sweep caveats rejected
            bad_sweep = make_rich_sweep_bundle(self.root, "bad-caveats")
            sw_path = bad_sweep / "sweep_summary.json"
            doc = json.loads(sw_path.read_text(encoding="utf-8"))
            doc["conditions"][0]["caveats"]["canonical_fluctuations"] = "yes"
            sw_path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                study_conditions_data(root_fd, "bad-caveats")

            # Malformed lab equilibration_warnings rejected
            bad_lab = make_rich_lab_bundle(self.root, "bad-lab-warn")
            sum_path = bad_lab / "summary.csv"
            sum_path.write_text(
                sum_path.read_text(encoding="utf-8").replace("significant_drift", "bad warning!"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                study_conditions_data(root_fd, "bad-lab-warn")

    def test_lab_three_state_status_and_observable_metrics(self) -> None:
        from research_mcp import (
            _directory,
            paired_comparison_data,
            seed_summary_data,
            study_conditions_data,
        )

        make_three_state_lab_bundle(self.root, "lab-20col", include_csv_status=True)
        make_three_state_lab_bundle(self.root, "lab-fallback", include_csv_status=False)

        with _directory(self.root) as root_fd:
            # 20-column study_conditions exposes exact three-state status on conditions and observables
            sc = study_conditions_data(root_fd, "lab-20col", offset=0, limit=10)
            expected = [
                (True, "equilibrated"),
                (False, "inconclusive"),
                (False, "not_equilibrated"),
            ]
            for idx, (exp_eq, exp_status) in enumerate(expected):
                cond = sc["conditions"][idx]
                self.assertIs(cond["equilibrated"], exp_eq)
                self.assertEqual(cond["equilibration_status"], exp_status)
                self.assertEqual(cond["observables"]["angle_rms_deg"]["equilibration_status"], exp_status)

            # 19-column CSV without status keeps study_conditions status=None (no study.json read)
            sc_fb = study_conditions_data(root_fd, "lab-fallback", offset=0, limit=10)
            for cond in sc_fb["conditions"]:
                self.assertIsNone(cond["equilibration_status"])

            # Single-pair and batch paired_comparison separate inconclusive vs not_equilibrated
            single_inc = paired_comparison_data(root_fd, "lab-20col", 0, 1, "angle_rms_deg")
            self.assertEqual(single_inc["caveats"]["inconclusive_conditions"], [1])
            self.assertEqual(single_inc["caveats"]["not_equilibrated_conditions"], [])
            self.assertEqual(single_inc["caveats"]["unequilibrated_conditions"], [1])
            self.assertEqual(
                single_inc["caveats"]["flagged_conditions"][0]["equilibration_status"], "inconclusive"
            )

            single_fail = paired_comparison_data(root_fd, "lab-20col", 0, 2, "angle_rms_deg")
            self.assertEqual(single_fail["caveats"]["inconclusive_conditions"], [])
            self.assertEqual(single_fail["caveats"]["not_equilibrated_conditions"], [2])
            self.assertEqual(
                single_fail["caveats"]["flagged_conditions"][0]["equilibration_status"], "not_equilibrated"
            )

            batch = paired_comparison_data(
                root_fd, "lab-20col", 0, all_conditions=True, metric="angle_rms_deg"
            )
            self.assertEqual(batch["caveats"]["unequilibrated_conditions"], [1, 2])
            self.assertEqual(batch["caveats"]["inconclusive_conditions"], [1])
            self.assertEqual(batch["caveats"]["not_equilibrated_conditions"], [2])
            self.assertEqual(
                [f["equilibration_status"] for f in batch["caveats"]["flagged_conditions"]],
                ["inconclusive", "not_equilibrated"],
            )

            # paired_comparison falls back to study.json status when summary.csv omits equilibration_status
            fb_batch = paired_comparison_data(
                root_fd, "lab-fallback", 0, all_conditions=True, metric="angle_rms_deg"
            )
            self.assertEqual(fb_batch["caveats"]["inconclusive_conditions"], [1])
            self.assertEqual(fb_batch["caveats"]["not_equilibrated_conditions"], [2])
            self.assertEqual(
                [f["equilibration_status"] for f in fb_batch["caveats"]["flagged_conditions"]],
                ["inconclusive", "not_equilibrated"],
            )

            # seed_summary exposes condition-level status + observable_summaries while keeping per-seed fields
            ss_inc = seed_summary_data(root_fd, "lab-20col", 17, condition=1)
            eq_inc = ss_inc["equilibration"]
            self.assertEqual(eq_inc["status"], "inconclusive")
            self.assertIs(eq_inc["equilibrated"], False)
            self.assertNotIn("untrusted_eq_key", eq_inc)
            self.assertIsNone(eq_inc["observable_summaries"]["temperature"]["rhat"])
            self.assertEqual(
                eq_inc["observable_summaries"]["temperature"]["warnings"],
                ["low_effective_samples", "short_tail"],
            )
            self.assertNotIn("untrusted_obs_key", eq_inc["observable_summaries"]["temperature"])

            ss_fail = seed_summary_data(root_fd, "lab-20col", 17, condition=2)
            eq_fail = ss_fail["equilibration"]
            self.assertEqual(eq_fail["status"], "not_equilibrated")
            self.assertTrue(eq_fail["temperature"]["drift_significant"])
            t_sum = eq_fail["observable_summaries"]["temperature"]
            p_sum = eq_fail["observable_summaries"]["potential_per_site"]
            self.assertAlmostEqual(t_sum["rhat"], 2.085)
            self.assertAlmostEqual(t_sum["rhat_bulk"], 2.085)
            self.assertAlmostEqual(t_sum["rhat_folded"], 1.41)
            self.assertAlmostEqual(t_sum["max_abs_drift_z"], 9.0)
            self.assertAlmostEqual(t_sum["min_n_eff"], 5.0)
            self.assertAlmostEqual(t_sum["mean_g"], 1.2)
            self.assertIs(t_sum["any_drift_significant"], True)
            self.assertEqual(t_sum["warnings"], ["high_rhat", "significant_drift"])
            self.assertAlmostEqual(p_sum["rhat"], 1.92)
            self.assertIs(p_sum["any_drift_significant"], False)

    def test_lab_three_state_invalid_status_and_nonfinite_metrics_rejected(self) -> None:
        from research_mcp import (
            _directory,
            paired_comparison_data,
            seed_summary_data,
            study_conditions_data,
        )

        with _directory(self.root) as root_fd:
            # Non-allowlisted equilibration_status in summary.csv rejected
            bad_csv = make_three_state_lab_bundle(self.root, "bad-csv-status", include_csv_status=True)
            sum_path = bad_csv / "summary.csv"
            sum_path.write_text(
                sum_path.read_text(encoding="utf-8").replace("inconclusive", "maybe_ok"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                study_conditions_data(root_fd, "bad-csv-status")
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "bad-csv-status", 0, 1, "angle_rms_deg")

            # Non-allowlisted status in study.json rejected by seed_summary and paired_comparison fallback
            bad_json = make_three_state_lab_bundle(self.root, "bad-json-status", include_csv_status=False)
            sj_path = bad_json / "study.json"
            doc = json.loads(sj_path.read_text(encoding="utf-8"))
            doc["conditions"][1]["equilibration"]["status"] = "bogus_status"
            sj_path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                seed_summary_data(root_fd, "bad-json-status", 17, condition=1)
            with self.assertRaises(ValueError):
                paired_comparison_data(root_fd, "bad-json-status", 0, 1, "angle_rms_deg")

            # Non-finite observable metric value in study.json rejected by seed_summary
            bad_rhat = make_three_state_lab_bundle(self.root, "bad-rhat", include_csv_status=True)
            rhat_path = bad_rhat / "study.json"
            rhat_path.write_text(
                rhat_path.read_text(encoding="utf-8").replace("2.085", "NaN"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                seed_summary_data(root_fd, "bad-rhat", 17, condition=2)

            # Malformed any_drift_significant or observable warnings rejected by seed_summary
            bad_obs = make_three_state_lab_bundle(self.root, "bad-obs", include_csv_status=True)
            obs_path = bad_obs / "study.json"
            doc_obs = json.loads(obs_path.read_text(encoding="utf-8"))
            doc_obs["conditions"][2]["equilibration"]["temperature"]["any_drift_significant"] = "yes"
            obs_path.write_text(json.dumps(doc_obs), encoding="utf-8")
            with self.assertRaises(ValueError):
                seed_summary_data(root_fd, "bad-obs", 17, condition=2)

            # Legacy 19-col and 8-col bundles return None for missing status without error
            ss_legacy19 = seed_summary_data(root_fd, "rich-lab", 17, condition=1)
            self.assertIsNone(ss_legacy19["equilibration"]["status"])
            self.assertIsNone(ss_legacy19["equilibration"]["observable_summaries"]["temperature"]["rhat"])
            pc_legacy8 = paired_comparison_data(root_fd, "legacy-lab", 0, 1, "angle_rms_deg")
            self.assertEqual(pc_legacy8["caveats"]["inconclusive_conditions"], [])
            self.assertEqual(pc_legacy8["caveats"]["not_equilibrated_conditions"], [])

    @unittest.skipUnless(os.environ.get("HIVE_BIN"), "requires HIVE_BIN for native CLI parity")
    def test_paired_comparison_cli_parity_with_native_binary(self) -> None:
        from research_mcp import _directory, paired_comparison_data

        hive_bin = os.environ["HIVE_BIN"]
        sweep_dir = self.root / "cli-morse"
        subprocess.run(
            [
                hive_bin,
                "sweep",
                "--preset",
                "01_morse_liquids",
                "--backend",
                "cpu",
                "--steps",
                "40",
                "--seeds",
                "17,42,73",
                "--set",
                "simulation.count=32",
                "--param",
                "simulation.targetVelocity=0.5,1.0,1.5",
                "--out-dir",
                str(sweep_dir),
            ],
            check=True,
            capture_output=True,
        )
        metrics = ["statistics.thermo.temperature.mean", "statistics.thermo.potential.mean"]
        with _directory(self.root) as root_fd:
            for p_adjust in ("holm", "bh"):
                cli_raw = subprocess.check_output(
                    [
                        hive_bin,
                        "paired-sweep",
                        str(sweep_dir),
                        "--baseline",
                        "0",
                        "--all-conditions",
                        "--metric",
                        metrics[0],
                        "--metric",
                        metrics[1],
                        "--p-adjust",
                        p_adjust,
                    ],
                    text=True,
                )
                cli = json.loads(cli_raw)
                mcp = paired_comparison_data(
                    root_fd, "cli-morse", 0, all_conditions=True, metrics=metrics, p_adjust=p_adjust
                )
                self.assertEqual(mcp["comparison_count"], cli["comparison_count"])
                self.assertEqual(mcp["caveats"], cli["caveats"])
                for mc, cc in zip(mcp["comparisons"], cli["comparisons"], strict=True):
                    self.assertEqual(mc["caveats"], cc["caveats"])
                    for key in ("sign_test_p", "sign_test_p_adjusted", "sign_test_p_holm", "sign_test_p_bh"):
                        mv, cv = mc["summary"][key], cc["summary"][key]
                        if mv is None or cv is None:
                            self.assertEqual(mv, cv)
                        else:
                            self.assertTrue(math.isclose(mv, cv, rel_tol=1e-12, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
