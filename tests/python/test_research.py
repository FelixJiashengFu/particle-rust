"""End-to-end cross-engine and provenance checks with the real HIVE binary."""

import json
import os
import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import _paths
from openmm_check import audit
from research import _seal, _select_sk_start_step, diagnose_bundle, sha256, study, verify

BIN = os.environ.get("HIVE_BIN")
EXAMPLE = _paths.TOOLS_DIR / "examples" / "shifted-lj.yml"
DEPS = all(find_spec(x) for x in ("pymbar", "freud", "gsd", "rocrate", "openmm"))


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "study"
        self.opts = dict(
            config=EXAMPLE,
            binary=Path(BIN or "hive"),
            out=self.out,
            seeds=[17, 42],
            steps=40,
            backend="cpu",
            thermo_every=2,
            xyz_every=10,
            cutoff=1.7,
            check_lj=(1, 1, 2.5),
        )

    def test_diagnose_refuses_hardlinked_outputs_before_writing(self):
        self.out.mkdir()
        original = self.root / "unrelated"
        original.write_text("untouched")
        os.link(original, self.out / "diagnostics.json")
        (self.out / "SHA256SUMS.txt").write_text("")
        with self.assertRaisesRegex(ValueError, "no links"):
            diagnose_bundle(self.out)
        self.assertEqual(original.read_text(), "untouched")

    def test_reject_unsafe_reuse_and_incompatible_sampling(self):
        for override in (
            dict(seeds=[7, 7]),
            dict(seeds=[-1]),
            dict(cutoff=float("nan")),
            dict(steps=41),
            dict(thermo_every=5, xyz_every=8),
            dict(out=self.root),
            dict(start_step=-1),
            dict(start_step=41),
            dict(start_step=True),
        ):
            with self.assertRaises(ValueError):
                study(**(self.opts | override))
        self.assertFalse(self.out.exists())

    def test_zao_verify_checks_conformers_and_rejects_diagnose(self):
        zao_dir = self.root / "zao-bundle"
        zao_dir.mkdir()
        for idx, z in ((1, 0.74), (2, 0.80)):
            (zao_dir / f"conformer-{idx:02d}.xyz").write_text(
                f"2\nH2 conformer {idx}\nH 0.0 0.0 0.0\nH 0.0 0.0 {z}\n",
                encoding="utf-8",
            )
        (zao_dir / "energies.csv").write_text(
            "conformer,energy_kcal_mol,relative_kcal_mol,converged\n1,10.0,0.0,true\n2,11.0,1.0,true\n",
            encoding="utf-8",
        )
        (zao_dir / "ensemble.sdf").write_text("h2\n$$$$\nh2\n$$$$\n", encoding="utf-8")
        (zao_dir / "molecule.json").write_text(
            json.dumps(
                {
                    "schema": "particle-dance/zao-1",
                    "canonical": "[H][H]",
                    "atoms": 2,
                    "conformers": 2,
                    "coordinates": "angstrom",
                    "method": "MMFF94s",
                    "energy_unit": "kcal/mol",
                }
            ),
            encoding="utf-8",
        )
        (zao_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema": "hive-study/2",
                    "study_kind": "zao",
                    "name": "ZAO test",
                    "backend": "zao",
                    "seeds": [42],
                    "steps": 0,
                    "units": "physical",
                    "length_unit": "angstrom",
                    "energy_unit": "kcal/mol",
                    "binary_version": "0.12.1",
                    "parameter_axes": [],
                    "conditions": [],
                    "artifacts": {
                        "molecule_json": "molecule.json",
                        "energies_csv": "energies.csv",
                        "ensemble_sdf": "ensemble.sdf",
                        "diagnostics": None,
                        "ro_crate": "ro-crate-metadata.json",
                    },
                    "diagnostics": {"status": "unavailable", "file": None},
                    "openmm_passed": None,
                }
            ),
            encoding="utf-8",
        )
        _seal(zao_dir, name="ZAO test", description="ZAO conformer bundle")
        self.assertEqual(verify(zao_dir), 7)

        # diagnose_bundle rejects ZAO bundles with explicit PyMBAR/MD/lab message
        with patch.dict("sys.modules", {"sampling": object()}):
            with self.assertRaisesRegex(ValueError, "PyMBAR.*MD and lab.*zao"):
                diagnose_bundle(zao_dir)

        # Tampering with a conformer XYZ fails checksum verification
        (zao_dir / "conformer-01.xyz").write_text("tampered\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify(zao_dir)

        # Removing a required conformer XYZ and re-sealing fails completeness verification
        (zao_dir / "conformer-02.xyz").unlink()
        (zao_dir / "conformer-01.xyz").write_text(
            "2\nH2 conformer 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n",
            encoding="utf-8",
        )
        _seal(zao_dir, name="ZAO test", description="ZAO conformer bundle", overwrite=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(zao_dir)

        # Removing energies.csv also fails verification
        (zao_dir / "conformer-02.xyz").write_text(
            "2\nH2 conformer 2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.80\n",
            encoding="utf-8",
        )
        (zao_dir / "energies.csv").unlink()
        _seal(zao_dir, name="ZAO test", description="ZAO conformer bundle", overwrite=True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(zao_dir)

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

        import gsd.hoomd
        from rocrate.rocrate import ROCrate

        manifest = study(**self.opts)
        self.assertEqual(manifest["schema"], "hive-study/2")
        self.assertEqual(manifest["study_kind"], "research")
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
        self.assertEqual(crate.name, "Particle/Dance ensemble")
        self.assertEqual(
            {f.id for f in crate.get("./")["hasPart"]},
            {p.name for p in self.out.iterdir()} - {"ro-crate-metadata.json", "SHA256SUMS.txt"},
        )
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
        altered = audit(self.out / "seed-42.xyz.gz", self.out / "seed-42.csv", sigma=1, epsilon=1.2, rc=2.5)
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

        # Re-diagnosing a v2 research bundle and loading it via MCP must succeed.
        rediag = diagnose_bundle(manual_out)
        self.assertEqual(rediag["schema"], "hive-diagnostics/2")
        self.assertEqual(rediag["study_kind"], "research")
        self.assertEqual(len(rediag["conditions"]), 1)
        self.assertEqual(rediag["sk_start_step"], 20)
        self.assertEqual(rediag["sk_window_mode"], "manual")
        self.assertEqual(rediag["warnings"], [])
        for col in ("potential_energy", "temperature", "pressure", "kinetic_energy", "mean_q6", "global_q6"):
            self.assertIn(col, rediag["observables"])
        self.assertEqual(verify(manual_out), 17)
        if os.name == "posix":
            from research_mcp import _directory, list_studies_data, sampling_diagnostics_data

            with _directory(self.root) as root_fd:
                listed = list_studies_data(root_fd, limit=10)
                by_name = {s["study"]: s for s in listed["studies"]}
                self.assertIn("study-manual", by_name)
                self.assertEqual(by_name["study-manual"]["schema"], "hive-study/2")
                self.assertEqual(by_name["study-manual"]["study_kind"], "research")
                diag_mcp = sampling_diagnostics_data(root_fd, "study-manual")
                self.assertEqual(diag_mcp["status"], "available")
                self.assertEqual(len(diag_mcp["conditions"]), 1)
                self.assertEqual(diag_mcp["sk_start_step"], 20)
                self.assertEqual(diag_mcp["sk_window_mode"], "manual")
                self.assertIn("temperature", diag_mcp["observables"])
                self.assertIn("mean_q6", diag_mcp["observables"])
                temp_mcp = sampling_diagnostics_data(root_fd, "study-manual", column="temperature")
                self.assertEqual(temp_mcp["column"], "temperature")
                self.assertEqual(len(temp_mcp["runs"]), 2)
                q6_mcp = sampling_diagnostics_data(root_fd, "study-manual", column="mean_q6")
                self.assertEqual(q6_mcp["column"], "mean_q6")
                self.assertEqual(len(q6_mcp["runs"]), 2)

    @unittest.skipUnless(DEPS and BIN, "requires HIVE_BIN and tools/requirements-research.txt")
    def test_failed_study_does_not_publish_partial_output(self):
        with self.assertRaisesRegex(ValueError, "annealing"):
            study(**(self.opts | dict(config=_paths.REPO_ROOT / "presets/14_argon_film.yml")))
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    @unittest.skipUnless(find_spec("openmm"), "requires OpenMM")
    def test_noninteracting_configuration_cannot_validate_a_force(self):
        trajectory = self.root / "gas.xyz"
        trajectory.write_text(
            '2\nLattice="8 0 0 0 8 0 0 0 8" pbc="T T T" Step=1 Time=1 '
            "Properties=species:S:1:pos:R:3:id:I:1:force:R:3\n"
            "A 1 1 1 0 0 0 0\nA 5 5 5 1 0 0 0\n"
        )
        thermo = self.root / "gas.csv"
        thermo.write_text("step,time,potential_energy\n1,1,0\n")
        result = audit(trajectory, thermo, sigma=1, epsilon=10000, rc=2.5)
        self.assertFalse(result["passed"])
        self.assertEqual(result["reason"], "no_resolvable_interaction")

    @unittest.skipUnless(find_spec("openmm"), "requires OpenMM")
    def test_2d_minimum_image_sign_and_wrong_time(self):
        # At r = sigma across the face, V(1)=0 and the unshifted radial force is 24.
        trajectory = self.root / "film.xyz"
        trajectory.write_text(
            '2\nLattice="8 0 0 0 8 0 0 0 1" pbc="T T F" Step=1 Time=1 '
            "Properties=species:S:1:pos:R:3:id:I:1:force:R:3\n"
            "A 7.75 0 0 3 -24.181640625 0 0\nA 0.75 0 0 2 24.181640625 0 0\n"
        )
        thermo = self.root / "film.csv"
        thermo.write_text("step,time,potential_energy\n1,1,0.2431640625\n")
        self.assertTrue(audit(trajectory, thermo, sigma=1, epsilon=1, rc=2)["passed"])
        thermo.write_text("step,time,potential_energy\n1,2,0.2431640625\n")
        with self.assertRaisesRegex(ValueError, "time"):
            audit(trajectory, thermo, sigma=1, epsilon=1, rc=2)

    @unittest.skipUnless(
        BIN and find_spec("physical_validation"), "requires physical_validation and HIVE_BIN"
    )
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

    @unittest.skipUnless(BIN, "requires HIVE_BIN")
    def test_native_sweep_and_lab_verify_and_diagnose(self):
        sweep_dir = self.root / "native-sweep"
        subprocess.run(
            [
                BIN,
                "sweep",
                "--preset",
                "01_morse_liquids",
                "--param",
                "simulation.targetVelocity=1.0,4.0",
                "--set",
                "simulation.count=32",
                "--seeds",
                "17,42",
                "--steps",
                "40",
                "--thermo-every",
                "4",
                "--out-dir",
                str(sweep_dir),
            ],
            check=True,
            capture_output=True,
        )
        self.assertGreaterEqual(verify(sweep_dir), 13)
        manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "hive-study/2")
        self.assertEqual(manifest["study_kind"], "sweep")
        self.assertEqual(manifest["diagnostics"]["status"], "available")
        self.assertEqual(manifest["artifacts"]["diagnostics"], "diagnostics.json")
        native_sweep_diag = json.loads((sweep_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(native_sweep_diag["schema"], "hive-diagnostics/2")
        self.assertEqual(native_sweep_diag["engine"], "native")
        self.assertIsNone(native_sweep_diag["pymbar_version"])

        sweep_bundles_dir = self.root / "native-sweep-bundles"
        subprocess.run(
            [
                BIN,
                "sweep",
                "--preset",
                "01_morse_liquids",
                "--backend",
                "cpu",
                "--set",
                "simulation.count=32",
                "--seeds",
                "42",
                "--steps",
                "50",
                "--out-bundles",
                "--out-dir",
                str(sweep_bundles_dir),
            ],
            check=True,
            capture_output=True,
        )
        self.assertGreaterEqual(verify(sweep_bundles_dir), 10)
        bundles_sums = (sweep_bundles_dir / "SHA256SUMS.txt").read_text(encoding="ascii")
        self.assertIn("  run_c000_s42/", bundles_sums)

        lab_dir = self.root / "native-lab"
        subprocess.run(
            [
                BIN,
                "lab",
                "--preset",
                "21",
                "--values",
                "4,28",
                "--seeds",
                "17,42",
                "--steps",
                "24",
                "--discard",
                "8",
                "--order",
                "4",
                "--out",
                str(lab_dir),
            ],
            check=True,
            capture_output=True,
        )
        self.assertGreaterEqual(verify(lab_dir), 11)
        lab_manifest = json.loads((lab_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(lab_manifest["schema"], "hive-study/2")
        self.assertEqual(lab_manifest["study_kind"], "lab")
        self.assertEqual(lab_manifest["diagnostics"]["status"], "available")
        self.assertEqual(lab_manifest["artifacts"]["diagnostics"], "diagnostics.json")
        native_lab_diag = json.loads((lab_dir / "diagnostics.json").read_text(encoding="utf-8"))
        self.assertEqual(native_lab_diag["schema"], "hive-diagnostics/2")
        self.assertEqual(native_lab_diag["engine"], "native")
        self.assertIsNone(native_lab_diag["pymbar_version"])
        self.assertEqual(native_lab_diag["conditions"][0]["runs"][0]["n"], 8)

        if os.name == "posix":
            from research_mcp import _directory, sampling_diagnostics_data

            with _directory(self.root) as root_fd:
                for name, col in (
                    ("native-sweep", "potential_energy"),
                    ("native-sweep-bundles", "potential_energy"),
                    ("native-lab", "potential_per_site"),
                ):
                    mcp_diag = sampling_diagnostics_data(root_fd, name)
                    self.assertEqual(mcp_diag["status"], "available")
                    self.assertEqual(mcp_diag["engine"], "native")
                    self.assertEqual(mcp_diag["column"], col)

        # Diagnose both bundles (using real pymbar when available, or deterministic stub otherwise).
        def stub_diagnose(paths, column="potential_energy", *, start_step=0, stop_step=None, detect=True):
            return dict(
                column=column,
                detect=detect,
                pymbar_version="4.0.3",
                runs=[
                    dict(
                        file=Path(p).name,
                        n=10,
                        first_step=0,
                        last_step=40,
                        step_stride=4,
                        time_stride=0.01,
                        nskip=1,
                        t0_index=1,
                        t0_step=4,
                        retained=9,
                        mean=-1.0,
                        fast_g=False,
                        g=1.2,
                        n_eff=7.5,
                        sem=0.02,
                        naive_sem=0.018,
                        warnings=["low_effective_count"],
                    )
                    for p in paths
                ],
                replicas=dict(
                    count=len(paths),
                    common_start_step=4,
                    common_n=9,
                    rhat_bulk=1.005,
                    rhat_folded=1.004,
                    rhat=1.005,
                    warnings=[],
                ),
            )

        if DEPS:
            sweep_diag = diagnose_bundle(sweep_dir)
            lab_diag = diagnose_bundle(lab_dir)
        else:
            import sys as _sys
            from types import SimpleNamespace

            fake_sampling = SimpleNamespace(diagnose=stub_diagnose)
            with patch.dict(_sys.modules, {"sampling": fake_sampling}):
                sweep_diag = diagnose_bundle(sweep_dir)
                lab_diag = diagnose_bundle(lab_dir)

        self.assertEqual(len(sweep_diag["conditions"]), 2)
        self.assertEqual(len(lab_diag["conditions"]), 2)
        self.assertEqual(sweep_diag["engine"], "pymbar")
        self.assertEqual(lab_diag["engine"], "pymbar")
        self.assertGreaterEqual(verify(sweep_dir), 13)
        self.assertGreaterEqual(verify(lab_dir), 11)
        updated_manifest = json.loads((sweep_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(updated_manifest["diagnostics"]["status"], "available")
        self.assertEqual(updated_manifest["artifacts"]["diagnostics"], "diagnostics.json")

        # Tampering with a file must be caught by verify.
        (sweep_dir / "sweep_table.csv").write_text("tampered\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            verify(sweep_dir)

    def test_verify_legacy_v1_and_traversal_guardrails(self):
        from research import _seal

        legacy_dir = self.root / "legacy-v1"
        legacy_dir.mkdir()
        (legacy_dir / "config.yml").write_text("simulation:\n  count: 8\n", encoding="utf-8")
        (legacy_dir / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
        (legacy_dir / "diagnostics.json").write_text(
            json.dumps({"column": "potential_energy", "detect": True, "runs": [], "replicas": None}),
            encoding="utf-8",
        )
        (legacy_dir / "manifest.json").write_text(
            json.dumps({"schema": "hive-research/1", "seeds": [17], "steps": 40, "backend": "cpu"}),
            encoding="utf-8",
        )
        _seal(legacy_dir, name="Legacy v1", description="Archived hive-research/1 fixture.")
        self.assertEqual(verify(legacy_dir), 5)

        # Reject directories outside run_c*.
        bad_dir = legacy_dir / "extra_dir"
        bad_dir.mkdir()
        (bad_dir / "a.txt").write_text("x\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no links"):
            verify(legacy_dir)
        (bad_dir / "a.txt").unlink()
        bad_dir.rmdir()

        # Reject nested directories deeper than one run_c* level.
        run_dir = legacy_dir / "run_c000_s17"
        nested = run_dir / "deeper"
        nested.mkdir(parents=True)
        (nested / "a.txt").write_text("x\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "no links"):
            verify(legacy_dir)
        (nested / "a.txt").unlink()
        nested.rmdir()

        # Reject symlinks and hardlinks inside run_c*.
        outside = self.root / "outside.txt"
        outside.write_text("outside\n", encoding="utf-8")
        linked = run_dir / "linked.txt"
        for action in (linked.symlink_to, linked.hardlink_to):
            action(outside)
            with self.assertRaisesRegex(ValueError, "no links"):
                verify(legacy_dir)
            linked.unlink()
        run_dir.rmdir()

    def _make_v2_research_fixture(self, name="v2-research"):
        from research import _seal

        bundle = self.root / name
        bundle.mkdir()
        seeds = [17, 42]
        (bundle / "config.yml").write_text("simulation:\n  count: 8\n", encoding="utf-8")
        (bundle / "index.html").write_text("<!doctype html><html></html>\n", encoding="utf-8")
        for idx, seed in enumerate(seeds):
            thermo_lines = [
                "step,time,kinetic_energy,potential_energy,total_energy,temperature,msqv,pressure"
            ]
            for i in range(12):
                step = i * 2
                time_val = f"{step * 0.01:.8f}"
                ke = 1.2 + 0.01 * ((i + idx) % 3)
                pe = -2.5 - 0.02 * ((i + idx) % 4)
                te = ke + pe
                temp = 0.8 + 0.01 * ((i + idx) % 2)
                pressure = 0.5 + 0.005 * ((i + idx) % 3)
                thermo_lines.append(
                    f"{step},{time_val},{ke:.6f},{pe:.6f},{te:.6f},{temp:.6f},2.4,{pressure:.6f}"
                )
            (bundle / f"seed-{seed}.csv").write_text("\n".join(thermo_lines) + "\n", encoding="utf-8")
            order_lines = [
                "step,time,dimensions,particles,cutoff,min_neighbors,qualified_sites,"
                "qualified_fraction,mean_coordination,mean_q4,global_q4,mean_q6,global_q6"
            ]
            for i in range(10):
                step = i * 2
                time_val = f"{step * 0.01:.8f}"
                q6 = 0.40 + 0.01 * ((i + idx) % 3)
                gq6 = 0.08 + 0.005 * ((i + idx) % 2)
                order_lines.append(f"{step},{time_val},3,8,1.7,3,8,1.0,12.0,0.1,0.05,{q6:.6f},{gq6:.6f}")
            (bundle / f"seed-{seed}-order.csv").write_text("\n".join(order_lines) + "\n", encoding="utf-8")
            (bundle / f"seed-{seed}-sk.csv").write_text(
                "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k\n0.7,0.9,0.785,6,4,8,3,0.95\n",
                encoding="utf-8",
            )
            (bundle / f"seed-{seed}.json").write_text(json.dumps({"seed": seed}), encoding="utf-8")
        initial_diag = {
            "schema": "hive-diagnostics/2",
            "study_kind": "research",
            "column": "potential_energy",
            "detect": True,
            "sk_start_step": 16,
            "sk_window_mode": "manual",
            "warnings": ["short_sk_window"],
            "conditions": [],
        }
        (bundle / "diagnostics.json").write_text(json.dumps(initial_diag), encoding="utf-8")
        manifest = {
            "schema": "hive-study/2",
            "study_kind": "research",
            "name": name,
            "backend": "cpu",
            "seeds": seeds,
            "steps": 22,
            "units": "reduced",
            "binary_version": "0.12.0",
            "parameter_axes": [],
            "conditions": [
                {
                    "condition_index": 0,
                    "params": {},
                    "run_files": [f"seed-{seed}.json" for seed in seeds],
                    "thermo_files": [f"seed-{seed}.csv" for seed in seeds],
                    "config_file": "config.yml",
                }
            ],
            "artifacts": {
                "diagnostics": "diagnostics.json",
                "report_html": "index.html",
                "ro_crate": "ro-crate-metadata.json",
            },
            "diagnostics": {
                "status": "available",
                "file": "diagnostics.json",
                "column": "potential_energy",
            },
            "openmm_passed": None,
            "sk_start_step": 16,
            "sk_window_mode": "manual",
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        _seal(bundle, name=name, description="Multi-observable research fixture.")
        return bundle

    def _stub_diagnose_bundle(
        self,
        thermo_paths,
        order_paths=None,
        *,
        thermo_columns=("potential_energy", "temperature", "pressure", "kinetic_energy"),
        start_step=0,
        stop_step=None,
        detect=True,
    ):
        self.assertIn("potential_energy", thermo_columns)

        def _run(path, mean_val):
            return dict(
                file=Path(path).name,
                n=10,
                first_step=0,
                last_step=18,
                step_stride=2,
                time_stride=0.02,
                nskip=1,
                t0_index=0,
                t0_step=0,
                retained=10,
                mean=mean_val,
                fast_g=False,
                g=1.2,
                n_eff=8.3,
                sem=0.01,
                naive_sem=0.009,
                warnings=[],
            )

        def _rep(count):
            return dict(
                count=count,
                common_start_step=0,
                common_n=10,
                rhat_bulk=1.002,
                rhat_folded=1.001,
                rhat=1.002,
                warnings=[],
            )

        observables = {
            col: dict(
                column=col,
                source="thermo",
                detect=detect,
                runs=[_run(p, -1.5 if col == "potential_energy" else 0.8) for p in thermo_paths],
                replicas=_rep(len(thermo_paths)),
            )
            for col in thermo_columns
        }
        for col in ("mean_q6", "global_q6"):
            observables[col] = dict(
                column=col,
                source="order",
                dimensions=3,
                detect=detect,
                runs=[_run(p, 0.41) for p in order_paths],
                replicas=_rep(len(order_paths)),
                ensemble_mean=0.41,
                ensemble_sem=0.01,
                qualified_fraction_min=1.0,
                qualified_fraction_max=1.0,
            )
        primary = observables["potential_energy"]
        return dict(
            column=primary["column"],
            detect=primary["detect"],
            pymbar_version="4.0.3",
            runs=primary["runs"],
            replicas=primary["replicas"],
            observables=observables,
        )

    def test_diagnose_v2_research_preserves_multi_observable_and_custom_column(self):
        import sys as _sys
        from types import SimpleNamespace

        bundle = self._make_v2_research_fixture("v2-research")
        if find_spec("pymbar"):
            rediag = diagnose_bundle(bundle)
            custom = diagnose_bundle(bundle, column="total_energy")
        else:
            fake_sampling = SimpleNamespace(
                THERMO_COLUMNS=("potential_energy", "temperature", "pressure", "kinetic_energy"),
                ORDER_COLUMNS_2D=("mean_abs_psi6", "global_psi6"),
                ORDER_COLUMNS_3D=("mean_q6", "global_q6"),
                diagnose_bundle=self._stub_diagnose_bundle,
            )
            with patch.dict(_sys.modules, {"sampling": fake_sampling}):
                rediag = diagnose_bundle(bundle)
                custom = diagnose_bundle(bundle, column="total_energy")

        self.assertEqual(rediag["schema"], "hive-diagnostics/2")
        self.assertEqual(rediag["study_kind"], "research")
        self.assertEqual(rediag["column"], "potential_energy")
        self.assertEqual(rediag["sk_start_step"], 16)
        self.assertEqual(rediag["sk_window_mode"], "manual")
        self.assertEqual(rediag["warnings"], ["short_sk_window"])
        self.assertEqual(len(rediag["runs"]), 2)
        self.assertIsNotNone(rediag["replicas"])
        for col in ("potential_energy", "temperature", "pressure", "kinetic_energy", "mean_q6", "global_q6"):
            self.assertIn(col, rediag["observables"])

        self.assertEqual(custom["column"], "total_energy")
        self.assertIn("total_energy", custom["observables"])
        self.assertIn("potential_energy", custom["observables"])
        self.assertIn("mean_q6", custom["observables"])
        self.assertEqual(custom["sk_start_step"], 16)
        self.assertEqual(custom["sk_window_mode"], "manual")
        self.assertEqual(custom["warnings"], ["short_sk_window"])
        self.assertEqual(verify(bundle), 13)

        if os.name == "posix":
            from research_mcp import _directory, sampling_diagnostics_data

            with _directory(self.root) as root_fd:
                diag_mcp = sampling_diagnostics_data(root_fd, "v2-research")
                self.assertEqual(diag_mcp["status"], "available")
                self.assertEqual(diag_mcp["column"], "total_energy")
                self.assertEqual(diag_mcp["sk_start_step"], 16)
                self.assertEqual(diag_mcp["sk_window_mode"], "manual")
                self.assertEqual(diag_mcp["warnings"], ["short_sk_window"])
                self.assertIn("total_energy", diag_mcp["observables"])
                self.assertIn("temperature", diag_mcp["observables"])
                self.assertIn("mean_q6", diag_mcp["observables"])

                temp_mcp = sampling_diagnostics_data(root_fd, "v2-research", column="temperature")
                self.assertEqual(temp_mcp["column"], "temperature")
                self.assertEqual(len(temp_mcp["runs"]), 2)

                q6_mcp = sampling_diagnostics_data(root_fd, "v2-research", column="mean_q6")
                self.assertEqual(q6_mcp["column"], "mean_q6")
                self.assertEqual(len(q6_mcp["runs"]), 2)

                if find_spec("mcp"):
                    from research_mcp import server as make_server

                    mcp = make_server(root_fd)
                    order_summary_fn = mcp._tool_manager._tools["order_summary"].fn
                    os_res = order_summary_fn("v2-research")
                    self.assertEqual(os_res["dimensions"], 3)
                    self.assertIn("mean_q6", os_res["observables"])

    @unittest.skipUnless(BIN, "requires HIVE_BIN")
    def test_cross_language_contract_sweep_out_bundles_default_lab_and_zao(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread

        # 1. Native sweep with --out-bundles (one-level run_c* subdirectories)
        sweep_dir = self.root / "sweep-bundles"
        subprocess.run(
            [
                BIN,
                "sweep",
                "--preset",
                "01_morse_liquids",
                "--param",
                "simulation.targetVelocity=1.0,4.0",
                "--set",
                "simulation.count=32",
                "--seeds",
                "17,42",
                "--steps",
                "40",
                "--thermo-every",
                "4",
                "--out-bundles",
                "--out-dir",
                str(sweep_dir),
            ],
            check=True,
            capture_output=True,
        )
        run_subdirs = [p for p in sweep_dir.iterdir() if p.is_dir() and p.name.startswith("run_c")]
        self.assertGreaterEqual(len(run_subdirs), 4)
        count_before = verify(sweep_dir)
        self.assertGreater(count_before, 12)

        # 2. Default Lab run (no --samples flag -> defaults to 8 samples, sole SHA256SUMS.txt)
        default_lab = self.root / "default-lab"
        subprocess.run(
            [
                BIN,
                "lab",
                "--preset",
                "21",
                "--values",
                "4,28",
                "--seeds",
                "17,42",
                "--steps",
                "24",
                "--discard",
                "8",
                "--order",
                "4",
                "--out",
                str(default_lab),
            ],
            check=True,
            capture_output=True,
        )
        self.assertTrue((default_lab / "SHA256SUMS.txt").is_file())
        self.assertFalse((default_lab / "SHA256SUMS").exists())
        self.assertGreaterEqual(verify(default_lab), 10)

        # 3. Lab run with --samples < 8 gives a clear insufficient-samples error on diagnose
        short_lab = self.root / "short-lab"
        subprocess.run(
            [
                BIN,
                "lab",
                "--preset",
                "21",
                "--values",
                "4,28",
                "--seeds",
                "17,42",
                "--steps",
                "24",
                "--discard",
                "8",
                "--samples",
                "4",
                "--order",
                "4",
                "--out",
                str(short_lab),
            ],
            check=True,
            capture_output=True,
        )
        self.assertGreaterEqual(verify(short_lab), 10)

        # 4. Native ZAO export via loopback mock server
        aspirin_json = (_paths.REPO_ROOT / "crates/hive-app/src/zao/aspirin.json").read_bytes()

        class ZaoHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/api/health":
                    body = b'{"status":"ok","pid":31}'
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/api/studio/conformers":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(aspirin_json)))
                    self.end_headers()
                    self.wfile.write(aspirin_json)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        httpd = HTTPServer(("127.0.0.1", 0), ZaoHandler)
        port = httpd.server_address[1]
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        zao_dir = self.root / "native-zao"
        try:
            subprocess.run(
                [
                    BIN,
                    "zao",
                    "--smiles",
                    "CC(=O)Oc1ccccc1C(=O)O",
                    "--count",
                    "6",
                    "--port",
                    str(port),
                    "--out",
                    str(zao_dir),
                ],
                check=True,
                capture_output=True,
            )
        finally:
            httpd.shutdown()
            httpd.server_close()

        self.assertGreaterEqual(verify(zao_dir), 7)
        zao_manifest = json.loads((zao_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(zao_manifest["schema"], "hive-study/2")
        self.assertEqual(zao_manifest["study_kind"], "zao")

        # Diagnose sweep --out-bundles, default lab, short lab (error), and zao (error)
        if find_spec("pymbar"):
            sweep_diag = diagnose_bundle(sweep_dir)
            lab_diag = diagnose_bundle(default_lab)
            self.assertEqual(len(sweep_diag["conditions"]), 2)
            self.assertEqual(len(lab_diag["conditions"]), 2)
            self.assertEqual(verify(sweep_dir), count_before)
            self.assertGreaterEqual(verify(default_lab), 11)
            with self.assertRaisesRegex(ValueError, "insufficient samples.*--samples 8"):
                diagnose_bundle(short_lab)
            with self.assertRaisesRegex(ValueError, "zao"):
                diagnose_bundle(zao_dir)

        # Verify MCP lists and validates all three real Rust bundles cleanly.
        if os.name == "posix":
            from research_mcp import (
                _directory,
                list_studies_data,
                sampling_diagnostics_data,
                study_conditions_data,
            )

            with _directory(self.root) as root_fd:
                listed = list_studies_data(root_fd, limit=20)
                by_name = {s["study"]: s for s in listed["studies"]}
                self.assertEqual(by_name["sweep-bundles"]["study_kind"], "sweep")
                self.assertEqual(by_name["default-lab"]["study_kind"], "lab")
                self.assertEqual(by_name["native-zao"]["study_kind"], "zao")
                self.assertEqual(by_name["native-zao"]["units"], "physical")
                self.assertEqual(by_name["native-zao"]["length_unit"], "angstrom")
                self.assertEqual(by_name["native-zao"]["energy_unit"], "kcal/mol")
                zao_conds = study_conditions_data(root_fd, "native-zao")
                self.assertEqual(zao_conds["total_conditions"], 0)
                zao_diag = sampling_diagnostics_data(root_fd, "native-zao")
                self.assertEqual(zao_diag["status"], "unavailable")

    @unittest.skipUnless(BIN, "requires HIVE_BIN")
    def test_default_lab_args_use_uniform_stride_and_pass_diagnose(self):
        import csv

        from research import _lab_condition_series
        from sampling import _read as read_series

        default_args_lab = self.root / "default-args-lab"
        subprocess.run(
            [
                BIN,
                "lab",
                "--preset",
                "21",
                "--seeds",
                "17,42",
                "--order",
                "4",
                "--out",
                str(default_args_lab),
            ],
            check=True,
            capture_output=True,
        )
        count_before = verify(default_args_lab)
        self.assertGreaterEqual(count_before, 9)

        grouped = _lab_condition_series(default_args_lab / "samples.csv", "potential_per_site")
        expected_steps = [341, 378, 415, 452, 489, 526, 563, 600]
        for seed in (17, 42):
            rows = grouped[(0, seed)]
            series_csv = self.root / f"default-args-seed-{seed}.csv"
            with series_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["step", "time", "potential_per_site"])
                writer.writerows(rows)
            steps, _, _ = read_series(series_csv, "potential_per_site", 0, None)
            self.assertEqual(steps, expected_steps)

        if find_spec("pymbar"):
            diag = diagnose_bundle(default_args_lab)
            self.assertEqual(len(diag["conditions"]), 1)
            self.assertEqual(len(diag["conditions"][0]["runs"]), 2)
            for run in diag["conditions"][0]["runs"]:
                self.assertEqual((run["file"], run["step_stride"]), ("thermo_trace.csv", 16))
            self.assertEqual(verify(default_args_lab), count_before)
