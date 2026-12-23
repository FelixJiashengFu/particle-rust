"""Constant-pressure runs in the research server."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import _paths  # noqa: F401
from research_mcp_pkg.curves import _read_thermo_csv
from research_mcp_pkg.io import _directory
from research_mcp_pkg.projections import _project_run_caveats
from research_mcp_pkg.stats import _aggregate_sweep_caveats


class DensityDriftTests(unittest.TestCase):
    def test_a_drifting_density_is_counted_like_in_the_native_summary(self) -> None:
        def run(seed: int, **drifts: bool) -> dict[str, Any]:
            flags = dict.fromkeys(("temperature", "kinetic", "potential", "total", "pressure"), False)
            raw = dict(canonical_fluctuations=True, drift_significant={**flags, **drifts})
            projected = _project_run_caveats(raw)
            return dict(condition_index=0, seed=seed, file="run", caveats=projected, analytics_params=None)

        report = _aggregate_sweep_caveats([run(1), run(2, density=True), run(3, pressure=True, density=True)])
        self.assertEqual((report["runs_with_drift"], report["drift_significant_series_count"]), (2, 2))
        self.assertEqual(report["drift_significant_counts"]["density"], 2)
        self.assertEqual(report["drift_significant_by_observable"]["density"], [2, 3])
        self.assertIn("drift_significant: density", report["flagged_runs"][0]["reasons"])
        # Runs at fixed volume keep the five series they always had.
        self.assertEqual(len(_aggregate_sweep_caveats([run(1)])["drift_significant_counts"]), 5)


@unittest.skipUnless(os.name == "posix", "requires POSIX directory descriptors and O_NOFOLLOW")
class ConstantPressureCurveTests(unittest.TestCase):
    def test_thermodynamics_at_constant_pressure_keep_their_volume(self) -> None:
        header = "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure,volume"
        with TemporaryDirectory() as folder:
            Path(folder, "thermo.csv").write_text(
                f"{header}\n10,0.04,1,-2,-1,1,3,0.5,812.5\n", encoding="utf-8"
            )
            with _directory(folder) as opened:
                rows, *_ = _read_thermo_csv(opened, "thermo.csv", 0, 10)
        self.assertEqual((rows[0]["pressure"], rows[0]["volume"]), (0.5, 812.5))


if __name__ == "__main__":
    unittest.main()
