"""Tests for native paired CIs, Student-t inference, and power diagnostics in research MCP."""

from __future__ import annotations

import json
import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from scipy import stats as scipy_stats

import _paths  # noqa: F401
from research_stats import (
    benjamini_hochberg_fdr,
    holm_bonferroni,
    paired_summary,
    paired_t_ci95,
    power_diagnostics,
    regularized_incomplete_beta,
    student_t_two_sided_p_value,
    t_critical_95,
)


def assert_close_or_none(case: unittest.TestCase, actual: Any, expected: Any, tol: float = 1e-12) -> None:
    if actual is None or expected is None:
        case.assertEqual(actual, expected)
    else:
        case.assertTrue(
            math.isclose(actual, expected, rel_tol=tol, abs_tol=tol),
            f"{actual!r} != {expected!r} within {tol}",
        )


def assert_paired_cli_parity(case: unittest.TestCase, mcp: dict[str, Any], cli: dict[str, Any]) -> None:
    """Assert full statistical parity between MCP paired_comparison and native paired-sweep CLI."""
    case.assertEqual(mcp["comparison_count"], cli["comparison_count"])
    case.assertEqual(mcp["caveats"], cli["caveats"])
    mp, cp = mcp["power"], cli["power"]
    for key in ("seed_count", "low_seed_power", "comparisons_tested", "multiple_testing", "warnings"):
        case.assertEqual(mp[key], cp[key], f"power.{key} mismatch")
    assert_close_or_none(case, mp["min_sign_test_p"], cp["min_sign_test_p"])

    float_keys = (
        "t_stat",
        "t_test_p",
        "t_test_p_adjusted",
        "t_test_p_holm",
        "t_test_p_bh",
        "sign_test_p",
        "sign_test_p_adjusted",
        "sign_test_p_holm",
        "sign_test_p_bh",
    )
    for mc, cc in zip(mcp["comparisons"], cli["comparisons"], strict=True):
        case.assertEqual(mc["caveats"], cc["caveats"])
        ms, cs = mc["summary"], cc["summary"]
        case.assertEqual(ms["t_df"], cs["t_df"])
        if ms["ci95"] is None or cs["ci95"] is None:
            case.assertEqual(ms["ci95"], cs["ci95"])
        else:
            case.assertEqual(len(ms["ci95"]), 2)
            assert_close_or_none(case, ms["ci95"][0], cs["ci95"][0])
            assert_close_or_none(case, ms["ci95"][1], cs["ci95"][1])
        for key in float_keys:
            assert_close_or_none(case, ms[key], cs[key])


def _make_sweep_bundle(
    root: Path,
    name: str,
    seeds: list[int],
    cond_values: dict[int, dict[str, list[float]]],
) -> Path:
    folder = root / name
    folder.mkdir()
    conditions = []
    runs = []
    for cidx, metrics_map in cond_values.items():
        conditions.append(
            dict(
                condition_index=cidx,
                params={"simulation.targetVelocity": 0.5 + 0.5 * cidx},
                n_seeds=len(seeds),
                observables={
                    "temperature": dict(
                        mean=sum(metrics_map["temperature"]) / len(seeds), std=0.1, sem=0.05, n=len(seeds)
                    )
                },
            )
        )
        for i, seed in enumerate(seeds):
            run_file = f"run_c{cidx:03}_s{seed}.json"
            runs.append(dict(condition_index=cidx, seed=seed, file=run_file))
            run_doc = dict(
                step=40,
                provenance=dict(
                    seed=seed,
                    overrides=dict(params={"simulation.targetVelocity": 0.5 + 0.5 * cidx}),
                ),
                statistics=dict(
                    thermo=dict(
                        temperature=dict(mean=metrics_map["temperature"][i]),
                        potential=dict(mean=metrics_map["potential"][i]),
                    )
                ),
            )
            (folder / run_file).write_text(json.dumps(run_doc), encoding="utf-8")
    summary_doc = dict(
        schema_version=2,
        seeds=seeds,
        steps=40,
        fixed_overrides={},
        conditions=conditions,
        runs=runs,
    )
    (folder / "sweep_summary.json").write_text(json.dumps(summary_doc), encoding="utf-8")
    (folder / "sweep_table.csv").write_text("condition_index\n0\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="sweep",
        name=name,
        preset="01_morse_liquids",
        backend="cpu",
        seeds=seeds,
        steps=40,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[dict(path="simulation.targetVelocity", values=[0.5 + 0.5 * c for c in cond_values])],
        conditions=[
            dict(
                condition_index=cidx,
                params={"simulation.targetVelocity": 0.5 + 0.5 * cidx},
                runs=[f"run_c{cidx:03}_s{s}.json" for s in seeds],
            )
            for cidx in cond_values
        ],
        artifacts=dict(
            sweep_summary="sweep_summary.json",
            sweep_table="sweep_table.csv",
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def _make_lab_bundle_with_power(
    root: Path,
    name: str,
    seeds: list[int],
    *,
    power_doc: Any = None,
    include_power: bool = True,
) -> Path:
    folder = root / name
    folder.mkdir()
    study_doc: dict[str, Any] = dict(version="1", name=name, conditions=[])
    if include_power:
        study_doc["power"] = power_doc
    (folder / "study.json").write_text(json.dumps(study_doc), encoding="utf-8")
    (folder / "summary.csv").write_text(
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"
        "baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,"
        "paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n"
        f"0,4,angle_rms_deg,{len(seeds)},6.0,0.2,,,0,{len(seeds)},{len(seeds)},6,6,,,,,true,\n"
        f"1,65,angle_rms_deg,{len(seeds)},2.0,0.1,-4.0,0.1,0,{len(seeds)},{len(seeds)},6,6,-4.43,-3.57,0.25,0.25,true,\n",
        encoding="utf-8",
    )
    sample_lines = ["condition,value,seed,step,time,centers,fitted,angle_rms_deg,potential_per_site"]
    for i, s in enumerate(seeds):
        sample_lines.append(f"0,4,{s},10,0.1,10,10,{6.0 + 0.1 * i},{-1.0 - 0.05 * i}")
        sample_lines.append(f"1,65,{s},10,0.1,10,10,{2.0 + 0.2 * i},{-1.5 - 0.05 * i}")
    (folder / "samples.csv").write_text("\n".join(sample_lines) + "\n", encoding="utf-8")
    (folder / "ro-crate-metadata.json").write_text(
        json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": []}), encoding="utf-8"
    )
    manifest = dict(
        schema="hive-study/2",
        study_kind="lab",
        name=name,
        preset="21_graphene",
        backend="cpu",
        seeds=seeds,
        steps=20,
        units="reduced",
        binary_version="0.12.1",
        parameter_axes=[dict(path="interactions.stillinger_weber.lambda", values=[4.0, 65.0])],
        conditions=[
            dict(condition_index=0, params={"interactions.stillinger_weber.lambda": 4.0}, config_file=None),
            dict(condition_index=1, params={"interactions.stillinger_weber.lambda": 65.0}, config_file=None),
        ],
        artifacts=dict(
            study_json="study.json",
            summary_csv="summary.csv",
            samples_csv="samples.csv",
            modes_csv=None,
            diagnostics=None,
            ro_crate="ro-crate-metadata.json",
        ),
        diagnostics=dict(status="unavailable", file=None),
        openmm_passed=None,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


class ResearchStatsUnitTests(unittest.TestCase):
    def test_t_critical_95_table_and_cornish_fisher(self) -> None:
        self.assertIsNone(t_critical_95(0))
        self.assertEqual(t_critical_95(1), 12.706_204_736_432_095)
        for df in (1, 2, 5, 10, 20, 30):
            val = t_critical_95(df)
            self.assertIsNotNone(val)
            assert val is not None
            expected = float(scipy_stats.t.ppf(0.975, df))
            self.assertAlmostEqual(val, expected, places=8)
        for df in (31, 45, 100, 500):
            val = t_critical_95(df)
            self.assertIsNotNone(val)
            assert val is not None
            expected = float(scipy_stats.t.ppf(0.975, df))
            self.assertAlmostEqual(val, expected, places=5)

    def test_incomplete_beta_and_student_t_p_value_against_scipy(self) -> None:
        self.assertTrue(math.isnan(regularized_incomplete_beta(0.5, 0.0, 1.0)))
        self.assertEqual(regularized_incomplete_beta(0.0, 2.0, 3.0), 0.0)
        self.assertEqual(regularized_incomplete_beta(1.0, 2.0, 3.0), 1.0)
        self.assertIsNone(student_t_two_sided_p_value(float("nan"), 5.0))
        self.assertIsNone(student_t_two_sided_p_value(1.5, 0.0))
        self.assertEqual(student_t_two_sided_p_value(1e200, 5.0), 0.0)
        for df in (1, 2, 5, 12, 30, 80):
            for t_val in (0.0, 0.5, 2.1, -4.3, 12.0):
                p = student_t_two_sided_p_value(t_val, float(df))
                self.assertIsNotNone(p)
                assert p is not None
                expected = float(scipy_stats.t.sf(abs(t_val), df) * 2.0)
                self.assertTrue(math.isclose(p, expected, rel_tol=1e-12, abs_tol=1e-12))

    def test_paired_summary_nonzero_and_zero_variance(self) -> None:
        pairs = [
            dict(seed=i, baseline=1.0, candidate=1.0 + d, delta=d) for i, d in enumerate([1.0, 2.0, 3.5])
        ]
        summary = paired_summary(pairs)
        self.assertEqual(summary["t_df"], 2)
        t_res = scipy_stats.ttest_1samp([1.0, 2.0, 3.5], 0.0)
        assert_close_or_none(self, summary["t_stat"], float(t_res.statistic))
        assert_close_or_none(self, summary["t_test_p"], float(t_res.pvalue))
        ci_ref = paired_t_ci95(summary["mean_delta"], summary["sem_delta"], 3)
        self.assertEqual(summary["ci95"], ci_ref)
        assert summary["ci95"] is not None
        self.assertLess(summary["ci95"][0], summary["mean_delta"])
        self.assertGreater(summary["ci95"][1], summary["mean_delta"])

        const_pairs = [dict(seed=i, baseline=6.0, candidate=2.0, delta=-4.0) for i in range(3)]
        const_summary = paired_summary(const_pairs)
        self.assertEqual(const_summary["t_df"], 2)
        self.assertIsNone(const_summary["t_stat"])
        self.assertIsNone(const_summary["t_test_p"])
        self.assertEqual(const_summary["ci95"], [-4.0, -4.0])
        self.assertEqual(const_summary["sign_test_p"], 0.25)

    def test_power_diagnostics_thresholds(self) -> None:
        low = power_diagnostics(3, 1)
        self.assertEqual(low["seed_count"], 3)
        self.assertEqual(low["min_sign_test_p"], 0.25)
        self.assertTrue(low["low_seed_power"])
        self.assertFalse(low["multiple_testing"])
        self.assertEqual(low["warnings"], ["low_seed_power"])

        adequate = power_diagnostics(6, 1)
        self.assertEqual(adequate["min_sign_test_p"], 0.03125)
        self.assertFalse(adequate["low_seed_power"])
        self.assertFalse(adequate["multiple_testing"])
        self.assertEqual(adequate["warnings"], [])

        multi = power_diagnostics(3, 4)
        self.assertTrue(multi["low_seed_power"])
        self.assertTrue(multi["multiple_testing"])
        self.assertEqual(multi["warnings"], ["low_seed_power", "multiple_testing"])

    def test_p_adjust_excludes_none_entries(self) -> None:
        raw: list[float | None] = [0.01, None, 0.04]
        self.assertEqual(holm_bonferroni(raw), [0.02, None, 0.04])
        self.assertEqual(benjamini_hochberg_fdr(raw), [0.02, None, 0.04])


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ResearchMCPPowerAndTTestIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "studies"
        self.root.mkdir()

    def test_paired_comparison_3_seed_and_6_seed_power_and_batch_t_adjust(self) -> None:
        from research_mcp import _directory, paired_comparison_data

        _make_sweep_bundle(
            self.root,
            "sw-3seed",
            [17, 42, 73],
            {
                0: dict(temperature=[1.0, 1.1, 1.2], potential=[-5.0, -5.0, -5.0]),
                1: dict(temperature=[1.5, 1.8, 2.3], potential=[-6.0, -6.0, -6.0]),
                2: dict(temperature=[2.0, 2.5, 3.4], potential=[-7.0, -7.2, -7.8]),
            },
        )
        _make_sweep_bundle(
            self.root,
            "sw-6seed",
            [1, 2, 3, 4, 5, 6],
            {
                0: dict(temperature=[1.0, 1.1, 1.2, 1.0, 1.1, 1.2], potential=[-5.0] * 6),
                1: dict(temperature=[1.4, 1.6, 1.9, 1.5, 1.7, 2.0], potential=[-6.0] * 6),
            },
        )
        with _directory(self.root) as root_fd:
            single3 = paired_comparison_data(root_fd, "sw-3seed", 0, 1, "statistics.thermo.temperature.mean")
            self.assertEqual(single3["summary"]["t_df"], 2)
            self.assertIsNotNone(single3["summary"]["t_stat"])
            self.assertIsNotNone(single3["summary"]["t_test_p"])
            self.assertIsNotNone(single3["summary"]["ci95"])
            self.assertTrue(single3["power"]["low_seed_power"])
            self.assertEqual(single3["power"]["comparisons_tested"], 1)
            self.assertEqual(single3["power"]["warnings"], ["low_seed_power"])

            single6 = paired_comparison_data(root_fd, "sw-6seed", 0, 1, "statistics.thermo.temperature.mean")
            self.assertEqual(single6["summary"]["t_df"], 5)
            self.assertFalse(single6["power"]["low_seed_power"])
            self.assertEqual(single6["power"]["min_sign_test_p"], 0.03125)
            self.assertEqual(single6["power"]["warnings"], [])

            metrics = ["statistics.thermo.temperature.mean", "statistics.thermo.potential.mean"]
            for method in ("holm", "bh"):
                batch = paired_comparison_data(
                    root_fd, "sw-3seed", 0, all_conditions=True, metrics=metrics, p_adjust=method
                )
                self.assertEqual(batch["power"]["seed_count"], 3)
                self.assertEqual(batch["power"]["comparisons_tested"], 4)
                self.assertEqual(batch["power"]["warnings"], ["low_seed_power", "multiple_testing"])
                by_key = {(c["candidate_condition"], c["metric"]): c["summary"] for c in batch["comparisons"]}
                zero_var = by_key[(1, metrics[1])]
                self.assertIsNone(zero_var["t_stat"])
                self.assertIsNone(zero_var["t_test_p"])
                self.assertIsNone(zero_var["t_test_p_holm"])
                self.assertIsNone(zero_var["t_test_p_bh"])
                self.assertIsNone(zero_var["t_test_p_adjusted"])
                self.assertEqual(zero_var["ci95"], [-1.0, -1.0])
                # Only 3 of 4 comparisons have non-None t_test_p, so family size m = 3
                non_null_ps = [
                    by_key[(1, metrics[0])]["t_test_p"],
                    by_key[(2, metrics[0])]["t_test_p"],
                    by_key[(2, metrics[1])]["t_test_p"],
                ]
                expected_holm = holm_bonferroni(non_null_ps)
                expected_bh = benjamini_hochberg_fdr(non_null_ps)
                for idx, key in enumerate([(1, metrics[0]), (2, metrics[0]), (2, metrics[1])]):
                    assert_close_or_none(self, by_key[key]["t_test_p_holm"], expected_holm[idx])
                    assert_close_or_none(self, by_key[key]["t_test_p_bh"], expected_bh[idx])
                    expected_sel = expected_holm[idx] if method == "holm" else expected_bh[idx]
                    assert_close_or_none(self, by_key[key]["t_test_p_adjusted"], expected_sel)

    def test_study_conditions_power_for_lab_sweep_and_malformed_rejection(self) -> None:
        from research_mcp import _directory, study_conditions_data

        _make_sweep_bundle(
            self.root,
            "sw-conds",
            [17, 42, 73],
            {0: dict(temperature=[1.0, 1.1, 1.2], potential=[-5.0, -5.1, -5.2])},
        )
        _make_lab_bundle_with_power(
            self.root,
            "lab-with-power",
            [17, 42, 73],
            power_doc=dict(
                seed_count=3,
                min_sign_test_p=0.25,
                low_seed_power=True,
                comparisons_tested=2,
                multiple_testing=True,
                warnings=["low_seed_power", "multiple_testing"],
                untrusted_extra="drop-me",
            ),
        )
        _make_lab_bundle_with_power(
            self.root,
            "lab-legacy-no-power",
            [1, 2, 3, 4, 5, 6],
            include_power=False,
        )
        with _directory(self.root) as root_fd:
            sw = study_conditions_data(root_fd, "sw-conds")
            self.assertEqual(sw["power"]["seed_count"], 3)
            self.assertTrue(sw["power"]["low_seed_power"])
            self.assertEqual(sw["power"]["warnings"], ["low_seed_power"])

            lab = study_conditions_data(root_fd, "lab-with-power")
            self.assertEqual(
                lab["power"],
                dict(
                    seed_count=3,
                    min_sign_test_p=0.25,
                    low_seed_power=True,
                    comparisons_tested=2,
                    multiple_testing=True,
                    warnings=["low_seed_power", "multiple_testing"],
                ),
            )
            self.assertNotIn("untrusted_extra", lab["power"])

            legacy = study_conditions_data(root_fd, "lab-legacy-no-power")
            self.assertEqual(legacy["power"]["seed_count"], 6)
            self.assertFalse(legacy["power"]["low_seed_power"])
            self.assertEqual(legacy["power"]["comparisons_tested"], 1)

            bad_cases = [
                None,
                "not-a-dict",
                dict(
                    seed_count=True,
                    min_sign_test_p=0.25,
                    low_seed_power=True,
                    comparisons_tested=1,
                    multiple_testing=False,
                    warnings=[],
                ),
                dict(
                    seed_count=3,
                    min_sign_test_p=1.5,
                    low_seed_power=True,
                    comparisons_tested=1,
                    multiple_testing=False,
                    warnings=[],
                ),
                dict(
                    seed_count=3,
                    min_sign_test_p=0.25,
                    low_seed_power=1,
                    comparisons_tested=1,
                    multiple_testing=False,
                    warnings=[],
                ),
                dict(
                    seed_count=3,
                    min_sign_test_p=0.25,
                    low_seed_power=True,
                    comparisons_tested=-1,
                    multiple_testing=False,
                    warnings=[],
                ),
                dict(
                    seed_count=3,
                    min_sign_test_p=0.25,
                    low_seed_power=True,
                    comparisons_tested=1,
                    multiple_testing=False,
                    warnings=["bad warning!"],
                ),
                dict(
                    seed_count=3,
                    min_sign_test_p=0.25,
                    low_seed_power=True,
                    comparisons_tested=1,
                    multiple_testing=False,
                ),
            ]
            for idx, bad_power in enumerate(bad_cases):
                bad_name = f"lab-bad-power-{idx}"
                _make_lab_bundle_with_power(self.root, bad_name, [17, 42, 73], power_doc=bad_power)
                with self.assertRaises(ValueError, msg=f"case {idx} should fail"):
                    study_conditions_data(root_fd, bad_name)


if __name__ == "__main__":
    unittest.main()
