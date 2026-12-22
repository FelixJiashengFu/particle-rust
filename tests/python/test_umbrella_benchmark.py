"""Known bin masses from independent adaptive quadrature, including a radial Jacobian control."""

import hashlib
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import quad

import _paths as _paths
from umbrella_benchmark import benchmark, main


class UmbrellaBenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sidecar = Path(tmp.name) / "windows.csv.json"
        self.profile = Path(tmp.name) / "profile.json"
        self.result = Path(tmp.name) / "benchmark.json"

    def fixture(self, model="double-well", *, missing=False, tilt=0.0, shell=True):
        meta = dict(
            source="OpenMM",
            platform="Reference",
            model=model,
            cv_unit="nm",
            time_unit="ps",
            kappa_unit="kBT / cv_unit^2",
            temperature_k=300,
            rt_kj_mol=2.494338785445972,
            csv_sha256="a" * 64,
        )
        if model == "double-well":
            meta.update(
                cv="x",
                analytic_pmf_kbt="3*(x^2-1)^2",
                analytic_barrier_kbt=3,
                energy_expression_kj_mol="rt*(3*(x^2-1)^2 + 0.5*kappa*((x-center)^2+y^2+z^2))",
            )
            low, high, n = -2.0, 2.0, 80

            def density(x):
                return math.exp(-3 * (x * x - 1) ** 2 + tilt * x)
        else:
            meta.update(
                cv="r",
                dimensions=3,
                periodic=False,
                cutoff_nm=None,
                sigma_nm=0.34,
                epsilon_kbt=2,
                analytic_pmf_kbt="8*((0.34/r)^12-(0.34/r)^6)-2*ln(r)",
                energy_expression_kj_mol="rt*(4*epsilon*((sigma/r)^12-(sigma/r)^6) + 0.5*kappa*(r-center)^2)",
            )
            low, high, n = 0.34, 1.3, 96
            if model == "confined-lj-dimer":
                # Put the wall inside a bin to exercise split quadrature.
                low, high = 0.345, 1.305
                meta.update(
                    wall_start_nm=1.1,
                    wall_kappa_kbt_nm2=1000.0,
                    analytic_pmf_kbt="8*((0.34/r)^12-(0.34/r)^6)+500*max(0,r-1.1)^2-2*ln(r)",
                    energy_expression_kj_mol="rt*(4*epsilon*((sigma/r)^12-(sigma/r)^6) + 0.5*kappa*(r-center)^2 + 0.5*wall_kappa*max(0,r-wall_start)^2)",
                )

            def density(x):
                t = (0.34 / x) ** 6
                wall = 500 * (x - 1.1) ** 2 if model == "confined-lj-dimer" and x > 1.1 else 0
                return (x * x if shell else 1.0) * math.exp(-8 * t * (t - 1) - wall)

        width = (high - low) / n
        centers = low + (np.arange(n) + 0.5) * width
        mass = np.array(
            [quad(density, x - width / 2, x + width / 2, epsabs=1e-14, epsrel=1e-12)[0] for x in centers]
        )
        if missing:
            mass[n // 2] = 0
        mass /= mass.sum()
        bins = [
            dict(
                center=float(x),
                probability=float(p),
                count=2 if p else 0,
                free_energy_kbt=float(-math.log(p / mass.max())) if p else None,
            )
            for x, p in zip(centers, mass)
        ]
        count = int(np.count_nonzero(mass))
        windows = [dict(label=f"w{i}", center=c, kappa=10, count=count) for i, c in enumerate((low, high))]
        meta["windows"] = [dict(row, samples=count) for row in windows]
        self.sidecar.write_text(json.dumps(meta))
        profile = dict(
            schema="particle-umbrella/1",
            unit="nm",
            min=low,
            max=high,
            bin_width=width,
            source=dict(
                generator="OpenMM",
                temperature_k=300,
                metadata_sha256=hashlib.sha256(self.sidecar.read_bytes()).hexdigest(),
            ),
            windows=windows,
            sha256=meta["csv_sha256"],
            bins=bins,
        )
        self.profile.write_text(json.dumps(profile))
        return profile

    def test_integrates_double_well_over_actual_bins(self):
        self.fixture()
        result = benchmark(self.profile, self.sidecar)
        self.assertTrue(result["passed"])
        self.assertLess(result["rmse_kbt"], 1e-10)
        self.assertEqual(result["core_bins"], 48)
        self.assertLess(result["barrier"]["abs_error_kbt"], 1e-10)
        self.assertGreater(result["barrier"]["reference_kbt"], 2.95)
        self.assertLess(result["barrier"]["reference_kbt"], 3)

    def test_dimer_radial_measure_and_additive_offset(self):
        self.fixture("lj-dimer")
        result = benchmark(self.profile, self.sidecar)
        self.assertTrue(result["passed"])
        self.assertLess(result["rmse_kbt"], 1e-10)
        self.assertIsNone(result["barrier"])
        self.assertGreater(result["subtracted_offset_kbt"], 0.1)
        self.fixture("lj-dimer", shell=False)
        failed = benchmark(self.profile, self.sidecar)
        self.assertFalse(failed["passed"])
        self.assertEqual(failed["failures"], ["rmse"])

    def test_common_wall_integrated_inside_bin(self):
        self.fixture("confined-lj-dimer")
        result = benchmark(self.profile, self.sidecar)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["bins"][-1]["center_nm"], 1.1)
        self.assertLess(result["max_abs_kbt"], 1e-10)

    def test_unmeasured_barrier_cannot_pass(self):
        self.fixture(missing=True)
        with self.assertRaises(SystemExit) as exc:
            main([str(self.profile), str(self.sidecar), "--output", str(self.result)])
        self.assertEqual(exc.exception.code, 1)
        result = json.loads(self.result.read_text())
        self.assertFalse(result["passed"])
        self.assertIsNone(result["barrier"]["observed_kbt"])
        self.assertEqual(result["supported_bins"], 47)
        self.assertLess(result["rmse_kbt"], 1e-10)
        self.assertIn("unsupported_core_bins", result["failures"])

    def test_explicit_threshold_and_digest_checks(self):
        profile = self.fixture(tilt=0.5)
        self.assertFalse(benchmark(self.profile, self.sidecar)["passed"])
        self.assertTrue(benchmark(self.profile, self.sidecar, max_rmse=1)["passed"])
        profile["sha256"] = "b" * 64
        self.profile.write_text(json.dumps(profile))
        with self.assertRaisesRegex(ValueError, "sha256"):
            benchmark(self.profile, self.sidecar)
        self.fixture()
        self.sidecar.write_text(self.sidecar.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "metadata_sha256"):
            benchmark(self.profile, self.sidecar)

    def test_wrong_units_malformed_profile_and_invalid_threshold(self):
        profile = self.fixture()
        for name, value in [("unit", "angstrom"), ("bin_width", 0.025), ("min", -1)]:
            self.profile.write_text(json.dumps(dict(profile, **{name: value})))
            with self.subTest(field=name), self.assertRaises(ValueError):
                benchmark(self.profile, self.sidecar)
        with self.assertRaises(ValueError):
            benchmark(self.profile, self.sidecar, max_rmse=float("nan"))
        profile["bins"][0]["free_energy_kbt"] = 0
        self.profile.write_text(json.dumps(profile))
        with self.assertRaisesRegex(ValueError, "probability"):
            benchmark(self.profile, self.sidecar)


if __name__ == "__main__":
    unittest.main()
