"""End-to-end cross-engine and provenance checks with the real HIVE binary."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openmm_check import audit
from research import _select_sk_start_step, sha256, study, verify


BIN = os.environ.get("HIVE_BIN")
EXAMPLE = Path(__file__).parent / "examples" / "shifted-lj.yml"
DEPS = all(find_spec(x) for x in ("pymbar", "freud", "gsd", "rocrate", "openmm"))


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "study"
        self.opts = dict(config=EXAMPLE, binary=Path(BIN or "hive"), out=self.out,
                         seeds=[17, 42], steps=40, backend="cpu", thermo_every=2, xyz_every=10,
                         cutoff=1.7, check_lj=(1, 1, 2.5))

    def test_reject_unsafe_reuse_and_incompatible_sampling(self):
        for override in (dict(seeds=[7, 7]), dict(seeds=[-1]), dict(cutoff=float("nan")),
                         dict(steps=41), dict(thermo_every=5, xyz_every=8), dict(out=self.root),
                         dict(start_step=-1), dict(start_step=41), dict(start_step=True)):
            with self.assertRaises(ValueError):
                study(**(self.opts | override))
        self.assertFalse(self.out.exists())

    def test_short_sk_window_fallback(self):
        diag = dict(
            observables=dict(
                potential_energy=dict(source="thermo", replicas=dict(common_start_step=50)),
                temperature=dict(source="thermo", replicas=dict(common_start_step=20)),
            )
        )
        step, mode, warnings = _select_sk_start_step(diag, [0, 10, 20, 30, 40])
        self.assertEqual((step, mode, warnings), (40, "auto", ["short_sk_window"]))
        step, mode, warnings = _select_sk_start_step(diag, [0, 10, 20, 30, 40], start_step=20)
        self.assertEqual((step, mode, warnings), (20, "manual", []))

    @unittest.skipUnless(DEPS and BIN, "requires HIVE_BIN and tools/requirements-research.txt")
    def test_native_multi_seed_reference_and_integrity(self):
        import csv
        from rocrate.rocrate import ROCrate
        import gsd.hoomd

        manifest = study(**self.opts)
        self.assertTrue(manifest["openmm_passed"])
        self.assertEqual(manifest["config_sha256"], sha256(EXAMPLE))
        self.assertEqual(manifest["sk_window_mode"], "auto")
        sk_start = manifest["sk_start_step"]
        self.assertIsInstance(sk_start, int)
        self.assertTrue(0 <= sk_start <= self.opts["steps"])
        sk_cmds = [cmd for cmd in manifest["commands"] if cmd[:2] == ["trajectory", "structure-factor"]]
        self.assertEqual(len(sk_cmds), len(self.opts["seeds"]))
        for cmd in sk_cmds:
            self.assertIn("--start-step", cmd)
            self.assertEqual(cmd[cmd.index("--start-step") + 1], str(sk_start))
        expected_frames = sum(1 for step in [0, 10, 20, 30, 40] if step >= sk_start)
        self.assertEqual(verify(self.out), 19)
        crate = ROCrate(self.out)
        self.assertEqual(crate.name, "Particle HIVE ensemble")
        self.assertEqual({f.id for f in crate.get("./")["hasPart"]},
                         {p.name for p in self.out.iterdir()} - {"ro-crate-metadata.json", "SHA256SUMS.txt"})
        for seed in self.opts["seeds"]:
            with gsd.hoomd.open(self.out / f"seed-{seed}.gsd", mode="r") as data:
                self.assertEqual([x.configuration.step for x in data], [0, 10, 20, 30, 40])
            with (self.out / f"seed-{seed}-sk.csv").open(encoding="utf-8", newline="") as f:
                sk_rows = list(csv.DictReader(f))
            self.assertEqual(int(sk_rows[0]["frames"]), expected_frames)
        result = json.loads((self.out / "diagnostics.json").read_text())
        self.assertEqual(result["replicas"]["count"], 2)
        self.assertEqual(result["sk_start_step"], sk_start)
        self.assertEqual(result["sk_window_mode"], "auto")
        for col in ("potential_energy", "temperature", "pressure", "kinetic_energy", "mean_q6", "global_q6"):
            self.assertIn(col, result["observables"])
        altered = audit(self.out / "seed-42.xyz.gz", self.out / "seed-42.csv",
                        sigma=1, epsilon=1.2, rc=2.5)
        self.assertFalse(altered["passed"])
        with self.assertRaisesRegex(ValueError, "already exists"):
            study(**self.opts)
        (self.out / "config.yml").write_text("modified", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify(self.out)

        # Verify manual --start-step override trims S(k) frames deterministically.
        manual_out = self.root / "study-manual"
        manual = study(**(self.opts | dict(out=manual_out, start_step=20, check_lj=None)))
        self.assertEqual(manual["sk_start_step"], 20)
        self.assertEqual(manual["sk_window_mode"], "manual")
        self.assertEqual(verify(manual_out), 17)
        for seed in self.opts["seeds"]:
            with (manual_out / f"seed-{seed}-sk.csv").open(encoding="utf-8", newline="") as f:
                sk_rows = list(csv.DictReader(f))
            # Frames at steps 20, 30, 40 -> 3 frames
            self.assertEqual(int(sk_rows[0]["frames"]), 3)

    @unittest.skipUnless(DEPS and BIN, "requires HIVE_BIN and tools/requirements-research.txt")
    def test_failed_study_does_not_publish_partial_output(self):
        with self.assertRaisesRegex(ValueError, "annealing"):
            study(**(self.opts | dict(config=EXAMPLE.parents[2] / "presets/14_argon_film.yml")))
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    @unittest.skipUnless(find_spec("openmm"), "requires OpenMM")
    def test_noninteracting_configuration_cannot_validate_a_force(self):
        trajectory = self.root / "gas.xyz"
        trajectory.write_text('2\nLattice="8 0 0 0 8 0 0 0 8" pbc="T T T" Step=1 Time=1 '
                              'Properties=species:S:1:pos:R:3:id:I:1:force:R:3\n'
                              'A 1 1 1 0 0 0 0\nA 5 5 5 1 0 0 0\n')
        thermo = self.root / "gas.csv"
        thermo.write_text("step,time,potential_energy\n1,1,0\n")
        result = audit(trajectory, thermo, sigma=1, epsilon=10000, rc=2.5)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "no_resolvable_interaction")

    @unittest.skipUnless(find_spec("openmm"), "requires OpenMM")
    def test_2d_minimum_image_sign_and_wrong_time(self):
        # At r = sigma across the face, V(1)=0 and the unshifted radial force is 24.
        trajectory = self.root / "film.xyz"
        trajectory.write_text('2\nLattice="8 0 0 0 8 0 0 0 1" pbc="T T F" Step=1 Time=1 '
                              'Properties=species:S:1:pos:R:3:id:I:1:force:R:3\n'
                              'A 7.75 0 0 3 -24.181640625 0 0\nA 0.75 0 0 2 24.181640625 0 0\n')
        thermo = self.root / "film.csv"
        thermo.write_text("step,time,potential_energy\n1,1,0.2431640625\n")
        self.assertTrue(audit(trajectory, thermo, sigma=1, epsilon=1, rc=2)["passed"])
        thermo.write_text("step,time,potential_energy\n1,2,0.2431640625\n")
        with self.assertRaisesRegex(ValueError, "time"):
            audit(trajectory, thermo, sigma=1, epsilon=1, rc=2)

    @unittest.skipUnless(BIN and find_spec("physical_validation"), "requires physical_validation and HIVE_BIN")
    def test_nve_step_halving(self):
        from timestep_check import check
        result = check(Path(BIN), self.out)
        self.assertEqual([r["steps"] for r in result["runs"]], [125, 250, 500])
        self.assertEqual(len(list(self.out.glob("*.yml"))), 3)
        self.assertEqual(len(result["measured_ratios"]), 2)
        error = max(abs(1 - v / 4) for v in result["measured_ratios"])
        self.assertAlmostEqual(result["max_relative_deviation"], error)
        # Regression tolerance for this short single-precision fixture only.
        self.assertLess(error, 0.2)
