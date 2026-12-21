"""Regression tests for strict no-imputation and collapse_reason in MCP Lab bundle readers."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fixtures import make_lab_bundle  # noqa: E402


def _sample_rows_for_no_imputation() -> list[str]:
    rows = [
        "condition,value,seed,step,time,centers,fitted,angle_rms_deg,distance_sd,shift_rms,potential_per_site"
    ]
    # Condition 0: 3 seeds x 4 frames, all angle/distance/potential valid; shift_rms all blank (no_reference_angle)
    for seed, base_angle, base_pot in ((17, 6.0, -1.0), (42, 7.0, -1.1), (73, 8.0, -1.2)):
        for frame in range(4):
            step = (frame + 1) * 10
            rows.append(
                f"0,4,{seed},{step},{step / 100:.2f},10,10,{base_angle},{0.2 + frame * 0.01},,{base_pot}"
            )
    # Condition 1: 3 seeds x 4 frames:
    # - angle_rms_deg: seed 73 missing 1 of 4 frames (3/4 valid -> 2 complete seeds, 11/12 frames)
    # - distance_sd: seeds 42 and 73 each missing 1 frame (only 1 complete seed -> <2 pairs)
    # - shift_rms: all blank (0/12 frames -> no_reference_angle)
    # - potential_per_site: all valid
    for seed, cand_angle, cand_pot in ((17, 2.0, -1.5), (42, 3.0, -1.6), (73, 4.0, -1.7)):
        for frame in range(4):
            step = (frame + 1) * 10
            angle_cell = "" if (seed == 73 and frame == 3) else str(cand_angle)
            dist_cell = "" if (seed in (42, 73) and frame == 2) else f"{0.1 + frame * 0.01}"
            rows.append(f"1,65,{seed},{step},{step / 100:.2f},10,10,{angle_cell},{dist_cell},,{cand_pot}")
    return rows


def make_no_imputation_lab_bundle(root: Path, name: str) -> Path:
    folder = root / name
    folder.mkdir()
    seeds = [17, 42, 73]
    partial_angle_reason = "partial_missing_fits (11/12 frames, 2/3 complete seeds)"
    partial_dist_reason = "partial_missing_fits (10/12 frames, 1/3 complete seeds)"
    study_doc: dict[str, Any] = dict(
        version="0.12.1",
        name="Disordered Lab",
        conditions=[
            dict(
                value=4.0,
                trials=[
                    dict(
                        seed=s,
                        total_frames=4,
                        valid_frames=dict(angle_rms_deg=4, distance_sd=4, shift_rms=0, potential_per_site=4),
                    )
                    for s in seeds
                ],
                metrics=dict(
                    angle_rms_deg=dict(collapse_reason=None),
                    distance_sd=dict(collapse_reason=None),
                    shift_rms=dict(collapse_reason="no_reference_angle"),
                    potential_per_site=dict(collapse_reason=None),
                ),
            ),
            dict(
                value=65.0,
                trials=[
                    dict(
                        seed=s,
                        total_frames=4,
                        valid_frames=dict(
                            angle_rms_deg=3 if s == 73 else 4,
                            distance_sd=3 if s in (42, 73) else 4,
                            shift_rms=0,
                            potential_per_site=4,
                        ),
                    )
                    for s in seeds
                ],
                metrics=dict(
                    angle_rms_deg=dict(collapse_reason=partial_angle_reason),
                    distance_sd=dict(collapse_reason=partial_dist_reason),
                    shift_rms=dict(collapse_reason="no_reference_angle"),
                    potential_per_site=dict(collapse_reason=None),
                ),
            ),
        ],
    )
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n"
        "0,4,angle_rms_deg,3,7.0,0.5,,,0,3,3,12,12,,,,,true,\n"
        "0,4,distance_sd,3,0.215,0.0,,,0,3,3,12,12,,,,,true,\n"
        "0,4,shift_rms,3,,,,,0,0,3,0,12,,,,,true,\n"
        "0,4,potential_per_site,3,-1.1,0.05,,,0,3,3,12,12,,,,,true,\n"
        "1,65,angle_rms_deg,3,,,,,0,2,3,11,12,,,,,true,\n"
        "1,65,distance_sd,3,,,,,0,1,3,10,12,,,,,true,\n"
        "1,65,shift_rms,3,,,,,0,0,3,0,12,,,,,true,\n"
        "1,65,potential_per_site,3,-1.6,0.05,-0.5,0.0,0,3,3,12,12,-0.5,-0.5,0.25,0.25,true,\n",
        encoding="utf-8",
    )
    (folder / "samples.csv").write_text("\n".join(_sample_rows_for_no_imputation()) + "\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name="Disordered Lab",
        backend="cpu",
        seeds=seeds,
        steps=40,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[dict(path="interactions.stillinger_weber.lambda", values=[4.0, 65.0])],
        conditions=[
            dict(
                condition_index=0,
                params={"interactions.stillinger_weber.lambda": 4.0},
                config_file="condition-00.yml",
            ),
            dict(
                condition_index=1,
                params={"interactions.stillinger_weber.lambda": 65.0},
                config_file="condition-01.yml",
            ),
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
class ResearchMCPLabNoImputationTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()
        self.legacy_lab = make_lab_bundle(self.root, "legacy-lab")

    def test_lab_strict_no_imputation_and_collapse_reason(self) -> None:
        from research_mcp import (
            _directory,
            paired_comparison_data,
            seed_summary_data,
            study_conditions_data,
        )

        make_no_imputation_lab_bundle(self.root, "disordered-lab")
        partial_reason = "partial_missing_fits (11/12 frames, 2/3 complete seeds)"
        dist_reason = "partial_missing_fits (10/12 frames, 1/3 complete seeds)"
        with _directory(self.root) as root_fd:
            # 1. study_conditions_data exposes collapse_reason from study.json (and None on legacy bundles)
            conds = study_conditions_data(root_fd, "disordered-lab", offset=0, limit=10)
            c0_obs = conds["conditions"][0]["observables"]
            c1_obs = conds["conditions"][1]["observables"]
            self.assertIsNone(c0_obs["angle_rms_deg"]["collapse_reason"])
            self.assertEqual(c0_obs["shift_rms"]["collapse_reason"], "no_reference_angle")
            self.assertEqual(c1_obs["angle_rms_deg"]["collapse_reason"], partial_reason)
            self.assertEqual(c1_obs["distance_sd"]["collapse_reason"], dist_reason)
            self.assertEqual(c1_obs["shift_rms"]["collapse_reason"], "no_reference_angle")
            self.assertIsNone(c1_obs["potential_per_site"]["collapse_reason"])

            legacy = study_conditions_data(root_fd, "legacy-lab", offset=0, limit=10)
            self.assertIsNone(legacy["conditions"][1]["observables"]["angle_rms_deg"]["collapse_reason"])

            # 2. seed_summary_data collapses partial-frame and all-missing metrics to None
            s73 = seed_summary_data(root_fd, "disordered-lab", 73, condition=1)
            self.assertEqual(s73["samples_count"], 4)
            self.assertEqual(s73["frames"]["total_frames"], 4)
            self.assertEqual(s73["frames"]["valid_frames"]["angle_rms_deg"], 3)
            self.assertIsNone(s73["metric_means"]["angle_rms_deg"])
            self.assertIsNone(s73["metric_means"]["distance_sd"])
            self.assertIsNone(s73["metric_means"]["shift_rms"])
            self.assertAlmostEqual(s73["metric_means"]["potential_per_site"], -1.7)

            # 3. paired_comparison_data with 1 collapsed seed computes stats on 2 complete pairs + caveats
            partial_cmp = paired_comparison_data(root_fd, "disordered-lab", 0, 1, "angle_rms_deg")
            by_seed = {p["seed"]: p for p in partial_cmp["pairs"]}
            self.assertAlmostEqual(by_seed[17]["delta"], -4.0)
            self.assertAlmostEqual(by_seed[42]["delta"], -4.0)
            self.assertIsNone(by_seed[73]["delta"])
            self.assertIs(by_seed[73]["collapsed"], True)
            self.assertEqual(partial_cmp["summary"]["n"], 2)
            self.assertEqual(partial_cmp["power"]["seed_count"], 2)
            self.assertEqual(partial_cmp["summary"]["t_df"], 1)
            self.assertAlmostEqual(partial_cmp["summary"]["mean_delta"], -4.0)
            self.assertEqual(partial_cmp["summary"]["sign_test_p"], 0.5)
            self.assertTrue(partial_cmp["caveats"]["has_caveats"])
            self.assertEqual(partial_cmp["caveats"]["excluded_seeds"], [73])
            self.assertEqual(partial_cmp["caveats"]["collapse_reason"], partial_reason)

            # 4. paired_comparison_data with <2 complete pairs (1 pair and 0 pairs) collapses cleanly
            one_pair = paired_comparison_data(root_fd, "disordered-lab", 0, 1, "distance_sd")
            self.assertEqual(one_pair["summary"]["n"], 1)
            for key in ("mean_delta", "median_delta", "sd_delta", "sem_delta", "sign_test_p"):
                self.assertIsNone(one_pair["summary"][key])
            self.assertEqual(one_pair["caveats"]["excluded_seeds"], [42, 73])
            self.assertEqual(one_pair["caveats"]["collapse_reason"], dist_reason)

            zero_pairs = paired_comparison_data(root_fd, "disordered-lab", 0, 1, "shift_rms")
            self.assertEqual(zero_pairs["summary"]["n"], 0)
            for case in (one_pair, zero_pairs):
                self.assertEqual(case["power"]["seed_count"], case["summary"]["n"])
                self.assertEqual(case["power"]["comparisons_tested"], 0)
                for key in ("mean_delta", "t_test_p", "t_stat", "t_df", "ci95"):
                    self.assertIsNone(case["summary"][key])
            self.assertEqual(zero_pairs["caveats"]["excluded_seeds"], [17, 42, 73])
            self.assertEqual(zero_pairs["caveats"]["collapse_reason"], "no_reference_angle")

            # 5. Batch paired_comparison_data propagates None p-values and aggregates caveats
            batch = paired_comparison_data(
                root_fd,
                "disordered-lab",
                0,
                candidates=[1],
                metrics=["angle_rms_deg", "distance_sd", "shift_rms", "potential_per_site"],
                p_adjust="holm",
            )
            by_metric = {c["metric"]: c for c in batch["comparisons"]}
            self.assertIsNone(by_metric["distance_sd"]["summary"]["sign_test_p_holm"])
            self.assertIsNone(by_metric["distance_sd"]["summary"]["t_test_p_adjusted"])
            self.assertEqual(by_metric["distance_sd"]["power"]["seed_count"], 1)
            self.assertIsNone(by_metric["shift_rms"]["summary"]["sign_test_p_adjusted"])
            self.assertAlmostEqual(by_metric["potential_per_site"]["summary"]["sign_test_p_holm"], 0.5)
            self.assertTrue(batch["caveats"]["has_caveats"])
            self.assertEqual(batch["caveats"]["excluded_seeds"], [17, 42, 73])
            self.assertIn(partial_reason, batch["caveats"]["collapse_reasons"])
            self.assertIn("no_reference_angle", batch["caveats"]["collapse_reasons"])

    def test_lab_no_imputation_legacy_and_fail_closed_validation(self) -> None:
        from research_mcp import (
            _directory,
            paired_comparison_data,
            seed_summary_data,
            study_conditions_data,
        )

        # Legacy minimal study.json with a blank samples.csv cell
        legacy_blank = make_lab_bundle(self.root, "legacy-blank-lab")
        samples_path = legacy_blank / "samples.csv"
        samples_path.write_text(
            samples_path.read_text(encoding="utf-8").replace(
                "1,65,73,20,0.2,10,10,2.0,-1.7", "1,65,73,20,0.2,10,10,,-1.7"
            ),
            encoding="utf-8",
        )
        # Malformed non-numeric cell must still fail closed
        bad_cell = make_lab_bundle(self.root, "bad-cell-lab")
        bad_samples = bad_cell / "samples.csv"
        bad_samples.write_text(
            bad_samples.read_text(encoding="utf-8").replace(
                "1,65,73,20,0.2,10,10,2.0,-1.7", "1,65,73,20,0.2,10,10,oops,-1.7"
            ),
            encoding="utf-8",
        )
        # Malformed collapse_reason (wrong type / empty / too long) must fail closed
        bad_reason = make_no_imputation_lab_bundle(self.root, "bad-reason-lab")
        bad_study = bad_reason / "study.json"

        with _directory(self.root) as root_fd:
            cmp_legacy = paired_comparison_data(root_fd, "legacy-blank-lab", 0, 1, "angle_rms_deg")
            self.assertEqual(cmp_legacy["summary"]["n"], 2)
            self.assertEqual(cmp_legacy["caveats"]["excluded_seeds"], [73])
            self.assertIsNone(cmp_legacy["caveats"]["collapse_reason"])
            s_legacy = seed_summary_data(root_fd, "legacy-blank-lab", 73, condition=1)
            self.assertIsNone(s_legacy["metric_means"]["angle_rms_deg"])

            with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                paired_comparison_data(root_fd, "bad-cell-lab", 0, 1, "angle_rms_deg")
            with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                seed_summary_data(root_fd, "bad-cell-lab", 73, condition=1)

            for invalid_reason in (123, "", "x" * 257):
                doc = json.loads(bad_study.read_text(encoding="utf-8"))
                doc["conditions"][1]["metrics"]["angle_rms_deg"]["collapse_reason"] = invalid_reason
                bad_study.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                    study_conditions_data(root_fd, "bad-reason-lab", offset=0, limit=10)
                with self.assertRaisesRegex(ValueError, "unavailable study, invalid bundle or unknown seed"):
                    paired_comparison_data(root_fd, "bad-reason-lab", 0, 1, "angle_rms_deg")


if __name__ == "__main__":
    unittest.main()
