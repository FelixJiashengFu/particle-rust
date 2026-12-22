"""Independent checks for the radial Jacobian, pair force and matched-time sampler."""

import json
import math
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import quad

import _paths
import umbrella_dimer as dimer


class DimerTests(unittest.TestCase):
    def test_means_and_widths_include_radial_measure(self):
        def weight(r: float, center: float) -> float:
            beta_u = 8 * ((0.34 / r) ** 12 - (0.34 / r) ** 6) + 125 * (r - center) ** 2
            if r > 1.1:
                beta_u += 500 * (r - 1.1) ** 2
            return 4 * math.pi * r**2 * math.exp(-beta_u)

        def moment(center: float, n: int) -> float:
            def integrand(r: float) -> float:
                return weight(r, center) * r**n

            return quad(integrand, 0, 1.1)[0] + quad(integrand, 1.1, math.inf)[0]

        for center in (0.34, 0.46, 0.7, 1.06):
            average, sd = dimer._radial_moments(center)
            norm = moment(center, 0)
            self.assertAlmostEqual(average, moment(center, 1) / norm, places=9)
            self.assertAlmostEqual(sd**2 + average**2, moment(center, 2) / norm, places=9)

    @unittest.skipUnless(find_spec("openmm"), "install OpenMM to check confined pair forces")
    def test_openmm_energy_and_force_without_cutoff_or_box(self):
        import openmm as mm
        from openmm import unit

        center = 0.46
        system = dimer._system(center)
        self.assertFalse(system.usesPeriodicBoundaryConditions())
        self.assertEqual(system.getNumParticles(), 2)
        self.assertEqual(system.getNumConstraints(), 0)
        context = mm.Context(system, mm.VerletIntegrator(0.002), mm.Platform.getPlatformByName("Reference"))
        for r in (0.34, 0.38, 0.55, 1.099, 1.1, 1.101, 1.25):
            context.setPositions([[0, 0, 0], [0, r, 0]])
            state = context.getState(energy=True, forces=True)
            energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            force = state.getForces().value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
            t = (0.34 / r) ** 6
            rt = 2.494338785445972
            expected_energy = rt * (8 * t * (t - 1) + 125 * (r - center) ** 2)
            expected_force = rt * (48 * t * (2 * t - 1) / r - 250 * (r - center))
            if r > 1.1:
                expected_energy += rt * 500 * (r - 1.1) ** 2
                expected_force -= rt * 1000 * (r - 1.1)
            self.assertAlmostEqual(energy, expected_energy, places=9)
            self.assertAlmostEqual(force[1][1], expected_force, places=9)
            self.assertAlmostEqual(force[0][1], -expected_force, places=9)

    @unittest.skipUnless(find_spec("openmm"), "install OpenMM to run radial umbrellas")
    def test_cli_matched_timestep_observations(self):
        with TemporaryDirectory() as folder:
            for half_step in (False, True):
                path = Path(folder) / f"pair-{int(half_step)}.csv"
                args = [sys.executable, str(_paths.TOOLS_DIR / "umbrella_windows.py"), "dimer"]
                args.extend(["--samples", "100", "--output", str(path)])
                if half_step:
                    args.append("--half-step")
                subprocess.run(args, check=True, capture_output=True)
                report = json.loads(Path(f"{path}.json").read_text(encoding="utf-8"))
                self.assertEqual(report["model"], "confined-lj-dimer")
                self.assertEqual(report["wall_start_nm"], 1.1)
                self.assertEqual(report["wall_kappa_kbt_nm2"], 1000)
                self.assertFalse(report["periodic"])
                self.assertEqual(report["cv"], "r")
                self.assertEqual(report["dt"], 0.001 if half_step else 0.002)
                self.assertAlmostEqual(report["dt"] * report["equil_steps"], 10)
                data = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 2, 3, 4)).reshape(13, 100, 4)
                for i, w in enumerate(report["windows"]):
                    step, r, center, kappa = data[i].T
                    np.testing.assert_allclose(step * report["dt"], 10.5 + np.arange(100) * 0.5)
                    np.testing.assert_allclose(center, 0.34 + i * 0.06)
                    np.testing.assert_allclose(kappa, 250.0)
                    self.assertTrue(np.all(np.isfinite(r) & (r > 0)))
                    self.assertAlmostEqual(r.mean() - w["expected_mean"], w["mean_error"])
                    self.assertLess(abs(w["mean_error"]), 0.06)


if __name__ == "__main__":
    unittest.main()
