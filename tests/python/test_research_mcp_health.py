"""Unstable, off-target, untested and unconverged runs in the research server."""

from __future__ import annotations

import unittest
from typing import Any

import _paths  # noqa: F401
from research_mcp_pkg.projections import _project_caveats_summary, _project_run_caveats
from research_mcp_pkg.stats import _aggregate_sweep_caveats

STEADY = dict.fromkeys(("temperature", "kinetic", "potential", "total", "pressure"), False)
INSTABILITY = dict(checked=800, capped=300, non_finite=1, first_step=40)


def run(seed: int, drift: dict[str, bool] | None = STEADY, **health: Any) -> dict[str, Any]:
    raw = dict(canonical_fluctuations=True, drift_significant=drift, **health)
    caveats = _project_run_caveats(raw)
    return dict(condition_index=0, seed=seed, file="run", caveats=caveats, analytics_params=None)


class RunHealthTests(unittest.TestCase):
    def test_healthy_runs_look_the_same_as_before(self) -> None:
        healthy = run(1)
        self.assertEqual(len(healthy["caveats"]), 5)
        report = _aggregate_sweep_caveats([healthy])
        self.assertFalse(report["has_caveats"])
        self.assertFalse({"unstable_runs", "drift_untested_runs", "unconverged_observables"} & set(report))

    def test_unreliable_runs_are_counted_and_flagged_like_in_the_native_report(self) -> None:
        exploded = run(2, instability={**INSTABILITY, "path": "/secret"}, temperature_off_target=True)
        self.assertEqual(exploded["caveats"]["instability"], INSTABILITY)
        report = _aggregate_sweep_caveats([run(1), exploded, run(3, drift=None)])
        self.assertEqual(report["unstable_runs"], 1)
        self.assertEqual(report["temperature_off_target_runs"], 1)
        self.assertEqual(report["drift_untested_runs"], 1)
        reasons = {flagged["seed"]: flagged["reasons"] for flagged in report["flagged_runs"]}
        self.assertEqual(reasons, {2: ["unstable", "temperature_off_target"], 3: ["drift_not_tested"]})

    def test_unconverged_replicas_are_a_caveat_without_a_flagged_run(self) -> None:
        report = _aggregate_sweep_caveats([run(1), run(2)], ["pressure", "potential", "pressure"])
        self.assertEqual(report["unconverged_observables"], ["potential", "pressure"])
        self.assertTrue(report["has_caveats"])
        self.assertEqual(report["flagged_runs"], [])

    def test_the_summary_of_a_condition_keeps_the_new_counts(self) -> None:
        old = _aggregate_sweep_caveats([run(1)])
        projected = _project_caveats_summary(old)
        assert projected is not None
        self.assertNotIn("unstable_runs", projected)
        new = _project_caveats_summary({**old, "unstable_runs": 2, "unconverged_observables": ["potential"]})
        self.assertEqual(new, {**projected, "unstable_runs": 2, "unconverged_observables": ["potential"]})
        for broken in ({"unstable_runs": -1}, {"unconverged_observables": "potential"}):
            with self.assertRaises(ValueError):
                _project_caveats_summary({**old, **broken})
        with self.assertRaises(ValueError):
            run(1, temperature_off_target="yes")


if __name__ == "__main__":
    unittest.main()
