"""Unit conversions, stack bookkeeping and unavailable evidence for electrolysis."""

import csv
import json
import math
import unittest

import _paths
from energy_lab.hydrogen import analyze


def _trace(condition: str = "A", run_id: str = "r1", collected: str | None = None) -> list[dict[str, str]]:
    # One hour at 1 A and 2 V. The gas counter, when available, starts at 3 mmol.
    rows = [
        dict(condition=condition, run_id=run_id, time_s=t, current_a="1", stack_voltage_v="2")
        for t in ("60", "1860", "3660")
    ]
    if collected is not None:
        for row, gas in zip(rows, ("3", "", collected)):
            row["cumulative_h2_mmol"] = gas
    return rows


class HydrogenTests(unittest.TestCase):
    def test_single_cell_with_sparse_gas_and_nonzero_origin(self):
        result = analyze(_trace(collected="20"))
        self.assertEqual(result["warnings"], [])
        (run,) = result["runs"]
        self.assertEqual(run["duration_s"], 3600)
        self.assertEqual(run["max_gap_s"], 1800)
        self.assertEqual(run["charge_c"], 3600)
        self.assertEqual(run["energy_wh"], 2)
        self.assertEqual(run["measured_h2_mmol"], 17)
        self.assertEqual(run["measured_mmol_per_h"], 17)
        self.assertAlmostEqual(run["ideal_h2_mmol"], 3600e3 / (2 * 96485.33212))
        self.assertAlmostEqual(run["faradaic_efficiency_pct"], 100 * 17 * 2 * 96485.33212 / 3600e3)
        self.assertAlmostEqual(run["ideal_kwh_per_kg"], 53.18070747)
        self.assertAlmostEqual(run["measured_kwh_per_kg"], 0.002 / (0.017 * 0.00201588))
        self.assertEqual([p["elapsed_s"] for p in run["series"]], [0, 1800, 3600])
        self.assertEqual([p["measured_h2_mmol"] for p in run["series"]], [0, None, 17])
        self.assertIsNone(result["conditions"][0]["sd_measured_kwh_per_kg"])
        json.dumps(result, allow_nan=False)

    def test_whole_stack_voltage_and_shared_current(self):
        single = analyze(_trace(collected="20"))["runs"][0]
        rows = _trace(collected="71")
        for row in rows:
            row["stack_voltage_v"] = "8"
        stack = analyze(rows, cells=4)["runs"][0]
        self.assertEqual(stack["charge_c"], single["charge_c"])
        for key in ("ideal_h2_mmol", "measured_h2_mmol", "energy_wh"):
            self.assertAlmostEqual(stack[key], 4 * single[key])
        for key in ("faradaic_efficiency_pct", "ideal_kwh_per_kg", "measured_kwh_per_kg"):
            self.assertAlmostEqual(stack[key], single[key])

    def test_irregular_time_uses_sampled_power(self):
        rows = _trace()
        for row, (t, i, v) in zip(rows, [(10, 1, 1), (12, 3, 2), (16, 3, 1)]):
            row.update(time_s=str(t), current_a=str(i), stack_voltage_v=str(v))
        (run,) = analyze(rows)["runs"]
        self.assertEqual(run["charge_c"], 16)
        self.assertAlmostEqual(run["energy_wh"] * 3600, 25)
        self.assertAlmostEqual(run["power_model_delta_wh"] * 3600, 2 / 3)
        self.assertEqual(run["max_gap_s"], 4)
        self.assertAlmostEqual(run["series"][1]["energy_wh"] * 3600, 7)

    def test_missing_gas_distinct_from_zero_and_above_ideal(self):
        result = analyze(_trace() + _trace("A", "r2", "3") + _trace("A", "r3", "40"))
        absent, zero, over = result["runs"]
        for key in ("measured_h2_mmol", "faradaic_efficiency_pct", "measured_mmol_per_h"):
            self.assertIsNone(absent[key])
            self.assertEqual(zero[key], 0)
        self.assertIsNone(zero["measured_kwh_per_kg"])
        self.assertGreater(over["faradaic_efficiency_pct"], 100)
        self.assertEqual(len(result["warnings"]), 3)
        self.assertIn("100%", result["warnings"][-1])
        (summary,) = result["conditions"]
        self.assertEqual(summary["flagged_runs"], 3)
        self.assertEqual(summary["measured_runs"], 2)
        self.assertEqual(summary["positive_yield_runs"], 1)
        self.assertEqual(summary["mean_measured_kwh_per_kg"], over["measured_kwh_per_kg"])
        self.assertEqual(summary["mean_faradaic_efficiency_pct"], over["faradaic_efficiency_pct"] / 2)
        json.dumps(result, allow_nan=False)

    def test_interleaved_conditions_and_unequal_sample_counts(self):
        first, second = _trace("A", "r1", "20"), _trace("B", "r1", "14")
        other = _trace("A", "r2", "18")
        other.pop(1)
        result = analyze([row for pair in zip(first, second) for row in pair] + other)
        a, b = result["conditions"]
        self.assertEqual((a["condition"], a["runs"]), ("A", 2))
        self.assertEqual((b["condition"], b["runs"]), ("B", 1))
        self.assertEqual(a["mean_measured_mmol_per_h"], 16)
        self.assertAlmostEqual(a["sd_measured_mmol_per_h"], math.sqrt(2))
        self.assertEqual(b["mean_measured_mmol_per_h"], 11)

    def test_invalid_data_rejected(self):
        for key, bad in [
            ("time_s", "60"),
            ("time_s", "2"),
            ("current_a", "NaN"),
            ("current_a", "-1"),
            ("stack_voltage_v", "0"),
            ("stack_voltage_v", "1e309"),
            ("stack_voltage_v", "1e308"),
            ("stack_voltage_v", ""),
            ("cumulative_h2_mmol", "nan"),
            ("cumulative_h2_mmol", "2.9"),
            ("cumulative_h2_mmol", "22"),
            ("run_id", " "),
            ("condition", ""),
            ("voltage", "2"),
        ]:
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                rows = _trace(collected="20")
                rows[1][key] = bad
                analyze(rows)
        for endpoint in (0, -1):
            rows = _trace(collected="20")
            rows[endpoint]["cumulative_h2_mmol"] = ""
            with self.assertRaisesRegex(ValueError, "both endpoints"):
                analyze(rows)

    def test_run_validation(self):
        for cells in (True, -1, 0):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                analyze(_trace(), cells=cells)
        with self.assertRaisesRegex(ValueError, "at least one"):
            analyze([])
        with self.assertRaisesRegex(ValueError, "at least two"):
            analyze(_trace()[:1])
        with self.assertRaisesRegex(ValueError, "integrated charge"):
            analyze([{**r, "current_a": "0"} for r in _trace()])

    def test_synthetic_example(self):
        path = _paths.TOOLS_DIR / "examples" / "energy" / "hydrogen.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            result = analyze(list(csv.DictReader(stream)))
        self.assertEqual(result["warnings"], [])
        steady, variable = result["conditions"]
        self.assertEqual(steady["measured_runs"], 2)
        self.assertEqual(variable["measured_runs"], 2)
        for run in result["runs"]:
            self.assertAlmostEqual(run["charge_c"], 600)
        self.assertAlmostEqual(steady["mean_faradaic_efficiency_pct"], 96.45, places=3)
        self.assertAlmostEqual(variable["mean_faradaic_efficiency_pct"], 93.60, places=3)
        self.assertGreater(variable["mean_measured_kwh_per_kg"], steady["mean_measured_kwh_per_kg"])
