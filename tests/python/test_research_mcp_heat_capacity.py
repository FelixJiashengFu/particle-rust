"""Heat capacities that a run could not determine, in the research server."""

from __future__ import annotations

import unittest

import _paths  # noqa: F401
from research_mcp_pkg.projections import _project_seed_summary
from test_research_mcp_sweep_parity import _make_run_doc


class OmittedHeatCapacityTests(unittest.TestCase):
    def test_a_missing_heat_capacity_keeps_its_reason(self) -> None:
        doc = _make_run_doc(seed=17, cond_idx=0, params={}, include_curves=False, trajectory_analyses=None)
        known = _project_seed_summary(doc, 17)["statistics"]["thermo"]
        self.assertEqual(known["cv_per_particle"], 1.5)
        self.assertNotIn("cv_omitted_reason", known)

        reason = "the energy still drifts"
        doc["statistics"]["thermo"].update(cv_per_particle=None, cv_omitted_reason=reason)
        missing = _project_seed_summary(doc, 17)["statistics"]["thermo"]
        self.assertIsNone(missing["cv_per_particle"])
        self.assertEqual(missing["cv_omitted_reason"], reason)


if __name__ == "__main__":
    unittest.main()
