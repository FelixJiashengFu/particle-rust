"""Hydrogen adsorption descriptor and consistency of its sensitivity screen."""

import csv
import json
import unittest

import _paths
from energy_lab.her import REQUIRED, analyze


def _site(**changes: str) -> dict[str, str]:
    return {
        "condition": "A",
        "site_id": "top",
        "reference_id": "example",
        "slab_ev": "-100.00",
        "slab_h_ev": "-103.30",
        "h2_ev": "-6.00",
        "delta_zpe_ev": "0.04",
        "t_delta_s_ev": "-0.20",
        "other_ev": "0.01",
        "uncertainty_ev": "0.02",
        **changes,
    }


class AdsorptionTests(unittest.TestCase):
    def test_half_gas_reference_and_signed_entropy(self):
        result = analyze([_site()])
        (site,) = result["sites"]
        self.assertEqual(site["delta_e_ev"], -0.30)
        self.assertEqual(site["delta_g_ev"], -0.05)
        self.assertEqual(site["binding"], "favorable")
        self.assertEqual((site["lower_ev"], site["upper_ev"]), (-0.07, -0.03))
        self.assertEqual((site["min_abs_delta_g_ev"], site["max_abs_delta_g_ev"]), (0.03, 0.07))
        self.assertEqual(result["warnings"], [])
        json.dumps(result, allow_nan=False)

    def test_exact_cancellation_after_large_slab_subtraction(self):
        # The final energy is zero at the precision of the decimal source data.
        (site,) = analyze([_site(slab_ev="-12345678.9", slab_h_ev="-12345682.15")])["sites"]
        self.assertEqual(site["delta_g_ev"], 0.0)
        self.assertEqual(site["binding"], "spans_zero")
        self.assertEqual(site["min_abs_delta_g_ev"], 0)
        self.assertEqual(site["max_abs_delta_g_ev"], 0.02)

    def test_touching_bounds_count_both_sites(self):
        result = analyze(
            [
                _site(),
                _site(site_id="bridge", slab_h_ev="-103.16"),
                _site(site_id="edge", slab_h_ev="-103.15999"),
            ]
        )
        self.assertEqual([s["plausible_closest"] for s in result["sites"]], [True, True, False])
        self.assertEqual(result["sites"][1]["binding"], "unfavorable")
        self.assertEqual(result["conditions"][0]["plausible_sites"], 2)
        self.assertIn("multiple sites", result["warnings"][0])

    def test_exact_tie_and_zero_sensitivity(self):
        result = analyze(
            [_site(uncertainty_ev="0"), _site(site_id="other", slab_h_ev="-103.20", uncertainty_ev="0")]
        )
        (group,) = result["conditions"]
        self.assertIsNone(group["closest_site_id"])
        self.assertEqual(group["nominal_ties"], 2)
        self.assertEqual(group["plausible_sites"], 2)
        self.assertTrue(all(s["plausible_closest"] for s in result["sites"]))
        self.assertTrue(any("zero sensitivity" in w for w in result["warnings"]))

    def test_consistent_references_and_unique_ids(self):
        for change, message in [
            ({"site_id": " top "}, "duplicate"),
            ({"reference_id": "other", "condition": "B"}, "reference_id"),
            ({"h2_ev": "-6.001", "condition": "B"}, "h2_ev"),
            ({"slab_ev": "-101", "site_id": "bridge"}, "slab_ev"),
        ]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                analyze([_site(), _site(**change)])
        result = analyze([_site(), _site(condition="B", slab_ev="-200", slab_h_ev="-203.20", h2_ev="-6")])
        self.assertEqual(len(result["conditions"]), 2)

    def test_no_implicit_corrections(self):
        with self.assertRaises(ValueError):
            analyze([])
        for key in REQUIRED:
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze([_site(**{key: ""})])
            with self.subTest(omitted=key), self.assertRaises(ValueError):
                analyze([{k: v for k, v in _site().items() if k != key}])
        for change in (
            {"uncertainty_ev": "-0.01"},
            {"other_ev": "NaN"},
            {"slab_ev": "-Infinity"},
            {"slab_ev": "1e9999"},
            {"h2_ev": "1e-9999"},
            {"slab_ev": "-1e308", "slab_h_ev": "1e308"},
            {"potential_v": "0.20"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                analyze([_site(**change)])

    def test_synthetic_sites(self):
        path = _paths.TOOLS_DIR / "examples" / "energy" / "her.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            result = analyze(list(csv.DictReader(stream)))
        a, b = result["conditions"]
        self.assertEqual((a["closest_site_id"], a["plausible_sites"], a["spans_zero_sites"]), ("top", 2, 1))
        self.assertEqual(
            (b["closest_site_id"], b["plausible_sites"], b["spans_zero_sites"]), ("bridge", 1, 0)
        )
        self.assertEqual(result["sites"][0]["delta_g_ev"], -0.03)
        self.assertEqual(result["sites"][4]["delta_g_ev"], 0.04)
        json.dumps(result, allow_nan=False)
