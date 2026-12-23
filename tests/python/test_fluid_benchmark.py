"""Reference tables, comparison rules and an optional native replay of the fluid benchmark."""

import csv
import json
import math
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

import _paths as _paths
import fluid_benchmark as bench

BIN = os.environ.get("HIVE_BIN")


class FluidBenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "out"
        self.binary = Path(temp.name) / "native"
        self.binary.touch()

    def test_models_hold_the_requested_state(self):
        for temperature, density in bench.STATES:
            kappa = bench.compressibility(temperature, density)
            self.assertGreater(kappa, 0)
            config = yaml.safe_load(bench.model(1000, temperature, density, 2.5, kappa))
            simulation = config["simulation"]
            self.assertAlmostEqual(1000 / simulation["size"]["width"] ** 3, density, places=5)
            self.assertAlmostEqual(simulation["targetVelocity"], 3 * temperature)
            self.assertAlmostEqual(simulation["compressibility"], kappa, delta=1e-3 * kappa)
        # A dilute gas is close to ideal, and a dense liquid is almost incompressible.
        self.assertAlmostEqual(bench.compressibility(1.5, 0.1) * 0.1349, 1.0, delta=0.2)
        self.assertLess(bench.compressibility(0.75, 0.9), 0.06)

    def test_comparison_uses_errors_and_tolerance(self):
        near = bench.compare(1.01, 0.004, 1.0, 0.003, 1e-3)
        self.assertAlmostEqual(near["deviation"], 2.0)
        self.assertTrue(near["passed"])
        self.assertFalse(bench.compare(1.03, 0.004, 1.0, 0.003, 1e-3)["passed"])
        self.assertTrue(bench.compare(-1.001, 1e-6, -1.0, 0.0, 2e-3)["passed"])
        # Agreement within a large error proves nothing.
        vague = bench.compare(1.02, 0.05, 1.0, 0.0, 1e-3)
        self.assertFalse(vague["precise"] or vague["passed"])
        self.assertTrue(bench.compare(1.02, 0.05, 1.0, 0.0, 1e-3, precision=0.05)["passed"])
        self.assertFalse(bench.compare(1.0, 0.001, 1.0, 0.05, 1e-3)["precise"])
        for broken in [(math.nan, 0.1), (1.0, 0.0)]:
            with self.assertRaises(ValueError):
                bench.compare(*broken, 1.0, 0.1, 0.1)

    def test_mean_compressibility_agrees_for_an_ideal_gas(self):
        def gas(pressure, wrong=1.0):
            kappa = dict(value=wrong / pressure, sem=0.01 / pressure)
            return dict(density=dict(value=pressure / 1.3, sem=1e-4), compressibility=kappa)

        found, error, exact, exact_error = bench.mean_compressibility([gas(p) for p in (0.8, 1.0, 1.2)], 0.2)
        self.assertAlmostEqual(exact, math.log(1.5) / 0.4)
        self.assertAlmostEqual(found, exact, delta=5e-4 * exact)
        self.assertAlmostEqual(error, 0.0072, delta=1e-3)
        self.assertLess(exact_error, 1e-3)
        wrong = bench.mean_compressibility([gas(p, 1.1) for p in (0.8, 1.0, 1.2)], 0.2)
        self.assertFalse(bench.compare(*wrong, 0.0, 0.05)["passed"])

    def fake_study(self, protocol, kind, name, model, options):
        config = yaml.safe_load(model)["simulation"]
        density = config["count"] / config["size"]["width"] ** 3
        self.kinds.append((kind, tuple(options), len(protocol.seeds)))
        if name.startswith("response"):
            self.assertEqual((protocol.backend, protocol.threads, config["barostatTau"]), ("cpu", 1, 0.25))
            pressure = float(options[1])
            values = dict(density=pressure, compressibility=self.bias / pressure)
            return dict(response={k: dict(value=v, sem=1e-3 * v) for k, v in values.items()})
        if kind == "state":
            temperature = config["targetVelocity"] / 3
            row = min(bench.NIST[round(temperature, 6)], key=lambda r: abs(r[0] - density))
            values = dict(density=row[0], potential_per_particle=row[3])
            return dict(response={k: dict(value=v, sem=1e-4) for k, v in values.items()})
        state = next(s for s in bench.TRANSPORT if abs(s.density - density) < 1e-4)
        exact = dict(value=state.viscosity * self.bias, sem=0.02)
        diffusion = [dict(periodic=dict(value=state.diffusion, sem=1e-4))]
        return dict(viscosity=exact, diffusion=diffusion, pressure=dict(value=1.0))

    def run_parts(self, *parts):
        self.kinds = []
        with patch.object(bench, "study", self.fake_study), patch("builtins.print"):
            return bench.main([*parts, "--binary", str(self.binary), "--out", str(self.out)])

    def test_tables_and_exit_code_follow_the_comparisons(self):
        self.bias = 1.0
        self.assertEqual(self.run_parts("eos", "response", "transport"), 0)
        self.assertEqual(self.kinds[0], ("state", ("--pressure", "0.9281"), 4))
        self.assertEqual(sum(kind == "state" and seeds == 8 for kind, _, seeds in self.kinds), 6)
        self.assertEqual(self.kinds[-1], ("viscosity", ("--window", "2.5"), 8))
        with (self.out / "eos.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2 * len(bench.STATES))
        self.assertEqual({row["passed"] for row in rows}, {"True"})

        self.out = self.out.with_name("biased")
        self.bias = 1.3
        self.assertEqual(self.run_parts("transport"), 1)
        self.out = self.out.with_name("fluctuations")
        self.assertEqual(self.run_parts("response"), 1)

    def test_bad_arguments_are_refused(self):
        common = ["--binary", str(self.binary), "--out", str(self.out)]
        for extra in (["heat"], ["--seeds", "1"], ["--particles", "1001"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                bench.main([*common, *extra])
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(find_spec("openmm"), "requires OpenMM")
    def test_openmm_reaches_a_dilute_gas(self):
        density, energy = bench.openmm_averages(1.5, 0.1349, 0.1, 216, 4000, 1)
        self.assertAlmostEqual(density, 0.1, delta=0.02)
        self.assertAlmostEqual(energy, -0.524, delta=0.15)

    @unittest.skipUnless(BIN, "set HIVE_BIN to the built particle-hive-rs executable")
    def test_native_study_is_read_back(self):
        self.out.mkdir()
        protocol = bench.Protocol(
            binary=Path(BIN or ""),
            out=self.out,
            backend="cpu",
            seeds=[1, 2],
            particles=216,
            equilibrate=200,
            steps=2000,
            threads=1,
        )
        model = bench.model(216, 1.5, 0.3, 2.5, 1.0)
        summary = bench.study(protocol, "state", "gas", model, ["--pressure", "0.3834"])
        self.assertEqual(summary["particles"], 216)
        self.assertAlmostEqual(summary["response"]["density"]["value"], 0.3, delta=0.06)
        saved = json.loads((self.out / "gas" / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, summary)


if __name__ == "__main__":
    unittest.main()
