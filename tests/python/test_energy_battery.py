"""Acceptance cases for battery cycling analysis using only synthetic capacities."""

from __future__ import annotations

import csv
import json
import math
import unittest
from collections.abc import Sequence

import _paths
from energy_lab.battery import analyze


def _trace(values: Sequence[float], cell: str = "1", condition: str = "A", *, start: int = 0):
    return [
        {"condition": condition, "cell_id": cell, "cycle": str(start + 10 * i), "discharge_ah": str(ah)}
        for i, ah in enumerate(values)
    ]


class BatteryTests(unittest.TestCase):
    def test_first_detection_and_later_recovery(self):
        data = _trace([2.0, 1.8, 1.5, 1.7], start=5)
        data[2]["cycle"] = "34"
        report = analyze(data, project=True)
        cell = report["cells"][0]
        self.assertEqual(cell["status"], "observed")
        self.assertEqual(cell["last_above_cycle"], 15)
        self.assertEqual(cell["eol_cycle"], 34)
        self.assertAlmostEqual(cell["interpolated_eol_cycle"], 15 + 19 * (90 - 80) / (90 - 75))
        self.assertEqual(cell["last_retention_pct"], 85.0)
        self.assertIsNone(cell["projected_eol_cycle"])
        self.assertTrue(any("rose above" in w for w in report["warnings"]))

    def test_custom_threshold_equality_and_zero_discharge(self):
        data = _trace([1, 0.95, 0])
        self.assertEqual(analyze(data, eol_pct=95)["cells"][0]["eol_cycle"], 10)
        self.assertEqual(analyze(data)["cells"][0]["eol_cycle"], 20)
        # 1.12 / 1.4 * 100 rounds just above 80.
        flat = analyze(_trace([1.4, 1.12, 1.12]))
        self.assertEqual(flat["cells"][0]["eol_cycle"], 10)
        self.assertFalse(any("rose above" in w for w in flat["warnings"]))
        near = analyze(_trace([2, 2]), eol_pct=math.nextafter(100.0, 0))
        self.assertIsNone(near["cells"][0]["eol_cycle"])

    def test_coulombic_efficiency_requires_paired_charge(self):
        data = _trace([2, 1.95, 1.9])
        for row, q in zip(data, ("2.1", "", "1.8")):
            row["charge_ah"] = q
        report = analyze(data)
        cell = report["cells"][0]
        self.assertEqual(cell["n_ce"], 2)
        self.assertIsNone(cell["series"][1]["ce_pct"])
        self.assertAlmostEqual(cell["mean_ce_pct"], 50 * (2 / 2.1 + 1.9 / 1.8))
        self.assertTrue(any("above 100" in w for w in report["warnings"]))
        self.assertIsNone(analyze(_trace([1, 0.9]))["cells"][0]["mean_ce_pct"])

    def test_observed_replicates_only_with_mixed_followup(self):
        a = _trace([1, 0.9, 0.8], "A1")
        b = _trace([2, 1.4], "A2")
        other = _trace([3, 2.7], "B1", "B")
        one, two = analyze([a[0], b[0], a[1], b[1], a[2], *other])["conditions"]
        self.assertEqual((one["n_cells"], two["n_cells"]), (2, 1))
        self.assertEqual((two["n_observed"], two["n_right_censored"]), (0, 1))
        self.assertEqual(two["km_status"], "single_cell")
        self.assertEqual(one["series"][1]["mean_retention_pct"], 80)
        self.assertAlmostEqual(one["series"][1]["sd_retention_pct"], math.sqrt(200))
        self.assertEqual(one["series"][2]["n_cells"], 1)
        self.assertIsNone(one["series"][2]["sd_retention_pct"])

    def test_kaplan_meier_tied_detection_and_censoring(self):
        data = _trace([1, 0.79, 0.91, 0.92], "X") + _trace([1, 0.91], "Y") + _trace([1, 0.97, 0.78], "Z")
        group = analyze(data)["conditions"][0]
        start, tied, last, after = group["series"]
        self.assertEqual(start["survival_pct"], 100)
        self.assertEqual((tied["at_risk"], tied["detected"], tied["censored"]), (3, 1, 1))
        self.assertAlmostEqual(tied["survival_pct"], 200 / 3)
        self.assertEqual((last["at_risk"], last["survival_pct"]), (1, 0))
        self.assertEqual(group["km_median_detection_cycle"], 20)
        self.assertIsNone(after["survival_pct"])

    def test_post_detection_only_visits_do_not_change_kaplan_meier(self):
        for first, second in (("X", "Y"), ("Y", "X")):
            with self.subTest(first=first):
                early = _trace([1, 0.79, 0.74], first)
                early[-1]["cycle"] = "15"
                data = early + _trace([1, 0.95, 0.79], second)
                group = analyze(data)["conditions"][0]
                self.assertEqual(group["km_status"], "estimated")
                self.assertEqual(group["km_median_detection_cycle"], 10)
                _, tied, post, last = group["series"]
                self.assertEqual(tied["survival_pct"], 50)
                self.assertEqual((post["cycle"], post["mean_retention_pct"]), (15, 74))
                self.assertIsNone(post["at_risk"])
                self.assertIsNone(post["survival_pct"])
                self.assertEqual((last["at_risk"], last["survival_pct"]), (1, 0))

    def test_kaplan_meier_omitted_for_unequal_visits(self):
        data = _trace([1, 0.9, 0.79], "X") + _trace([2, 1.8, 1.7], "Y")
        data[4]["cycle"] = "9"
        report = analyze(data)
        group = report["conditions"][0]
        self.assertEqual(group["km_status"], "unaligned_cycles")
        self.assertIsNone(group["km_median_detection_cycle"])
        self.assertTrue(all(p["survival_pct"] is None for p in group["series"]))
        self.assertTrue(any("different observation schedules" in w for w in report["warnings"]))

    def test_opt_in_projection_never_changes_observed_status(self):
        data = _trace([100 - 2 * i for i in range(8)], start=37)
        default = analyze(data)["cells"][0]
        self.assertEqual(default["projection_status"], "disabled")
        self.assertIsNone(default["projected_eol_cycle"])
        cell = analyze(data, project=True)["cells"][0]
        self.assertEqual(cell["status"], "right_censored")
        self.assertIsNone(cell["eol_cycle"])
        self.assertIsNone(cell["interpolated_eol_cycle"])
        self.assertEqual(cell["last_above_cycle"], 107)
        self.assertEqual(cell["backtest_train_n"], 6)
        self.assertAlmostEqual(cell["backtest_mae_pp"], 0)
        self.assertAlmostEqual(cell["projected_eol_cycle"], 137)

    def test_guardrails_for_extrapolation(self):
        for values, reason in [
            ([100, 99], "too_few_samples"),
            ([100] * 8, "non_declining"),
            ([100 - i for i in range(8)], "outside_horizon"),
            ([100, 99, 98, 97, 96, 95, 90, 82], "poor_fit_or_backtest"),
        ]:
            with self.subTest(values=values):
                cell = analyze(_trace(values), project=True)["cells"][0]
                self.assertIsNone(cell["projected_eol_cycle"])
                self.assertEqual(cell["projection_status"], reason)
                if reason == "poor_fit_or_backtest":
                    self.assertAlmostEqual(cell["backtest_mae_pp"], (4 + 11) / 2)

    def test_bad_inputs(self):
        for key, invalid in [
            ("condition", " "),
            ("cell_id", ""),
            ("cycle", "-1"),
            ("cycle", "0"),
            ("cycle", "2.2"),
            ("discharge_ah", "inf"),
            ("discharge_ah", "-1"),
            ("discharge_ah", "NaN"),
            ("discharge_ah", ""),
            ("charge_ah", "0"),
            ("charge_ah", "1e-320"),
            ("charge_ah", "-3"),
            ("charge_mah", "100"),
        ]:
            with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                data = _trace([1, 0.8])
                data[-1][key] = invalid
                analyze(data)
        for bad in (0, 100, math.nan, math.inf, True):
            with self.subTest(threshold=bad), self.assertRaises(ValueError):
                analyze(_trace([1, 0.9]), eol_pct=bad)
        for data in ([], _trace([1]), _trace([0, 1]), _trace([1, 2]) + _trace([1, 2], condition="B")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                analyze(data)

    def test_synthetic_example(self):
        path = _paths.TOOLS_DIR / "examples" / "energy" / "battery.csv"
        with path.open(encoding="utf-8", newline="") as f:
            report = analyze(list(csv.DictReader(f)), project=True)
        json.dumps(report, allow_nan=False)
        a, b = report["conditions"]
        self.assertEqual((a["n_right_censored"], b["n_observed"]), (2, 2))
        self.assertEqual(a["series"][-1]["survival_pct"], 100)
        self.assertIsNone(a["km_median_detection_cycle"])
        self.assertEqual(b["km_median_detection_cycle"], 350)
        self.assertEqual([c["eol_cycle"] for c in report["cells"]], [None, None, 400, 350])
