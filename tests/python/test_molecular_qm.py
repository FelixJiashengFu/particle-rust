import errno
import os
import re
import shutil
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import _paths  # noqa: F401
import molecular_qm
import qm_aimd
import qm_neb
import qm_orbitals
import qm_raman
import qm_relax
import qm_ts
import qm_uvvis
from molecular_qm import calculate, geometry, parser, publish_file_exclusive, staged_outputs

FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"


class MoleculeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.xyz"

    def args(self, *flags):
        return parser().parse_args([str(self.path), "--basis", "sto-3g", *flags])

    def test_nuclear_gradient_helper(self):
        hf_grad = SimpleNamespace(grid_response=False)
        hf_mf = SimpleNamespace(nuc_grad_method=lambda: hf_grad)
        self.assertIs(molecular_qm.nuclear_gradient(hf_mf, "hf"), hf_grad)
        self.assertFalse(hf_grad.grid_response)

        dft_grad = SimpleNamespace(grid_response=False)
        dft_mf = SimpleNamespace(nuc_grad_method=lambda: dft_grad)
        self.assertIs(molecular_qm.nuclear_gradient(dft_mf, "pbe"), dft_grad)
        self.assertTrue(dft_grad.grid_response)

    def test_boundary_fragment(self):
        self.path.write_text(
            '2\nLattice="10 0 0 0 10 0 0 0 1" pbc="T T F" '
            "Properties=species:S:1:pos:R:3:id:I:1 Step=1 Time=1\n"
            "A 0.2 0 0 20\nA 9.8 0 0 7\n"
        )
        flags = ["--step", "1", "--ids", "7", "20", "--angstrom-per-unit", "2"]
        ids, symbols, xyz = geometry(self.args(*flags, "--element", "A=H"))
        self.assertEqual((ids, symbols), ([7, 20], ["H", "H"]))
        np.testing.assert_allclose(xyz[1], [0.8, 0, 0])
        with self.assertRaisesRegex(ValueError, "map"):
            geometry(self.args(*flags))
        with self.assertRaisesRegex(ValueError, "step"):
            geometry(self.args())

    def test_zao_bundle_conformer_loading(self):
        import json

        import qm_engine

        bundle = self.path.parent / "zao-bundle"
        bundle.mkdir()
        (bundle / "conformer-01.xyz").write_text(
            "2\nH2 conformer 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n", encoding="utf-8"
        )
        (bundle / "conformer-02.xyz").write_text(
            "2\nH2 conformer 2\nH 0.0 0.0 0.0\nH 0.0 0.0 0.82\n", encoding="utf-8"
        )
        (bundle / "molecule.json").write_text(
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
        (bundle / "manifest.json").write_text(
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
        parsed = qm_engine.command().parse_args([str(bundle), "--conformer", "2", "--basis", "sto-3g"])
        ids, symbols, xyz = geometry(parsed)
        self.assertEqual((ids, symbols), ([0, 1], ["H", "H"]))
        np.testing.assert_allclose(xyz[1], [0.0, 0.0, 0.82])

        # Missing --conformer, out-of-range --conformer, or invalid flag combos fail clearly
        with self.assertRaisesRegex(ValueError, "--conformer"):
            geometry(parser().parse_args([str(bundle)]))
        with self.assertRaisesRegex(ValueError, "out of range"):
            geometry(parser().parse_args([str(bundle), "--conformer", "3"]))
        with self.assertRaisesRegex(ValueError, "positive"):
            geometry(parser().parse_args([str(bundle), "--conformer", "0"]))
        with self.assertRaisesRegex(ValueError, "HIVE trajectory"):
            geometry(parser().parse_args([str(bundle), "--conformer", "1", "--step", "1"]))
        self.path.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "directory"):
            geometry(parser().parse_args([str(self.path), "--conformer", "1"]))

    @unittest.skipUnless(find_spec("pyscf"), "install PySCF for electronic structure")
    def test_rhf_reference_and_energy_derivative(self):
        def point(z):
            self.path.write_text(f"2\nH2\nH 0 0 0\nH 0 0 {z}\n")
            return calculate(self.args())

        result = point(0.74)
        self.assertAlmostEqual(result["total_energy_eh"], -1.1167593074, places=8)
        h = 1e-4
        slope = (point(0.74 + h)["total_energy_eh"] - point(0.74 - h)["total_energy_eh"]) / (2 * h)
        self.assertAlmostEqual(result["atoms"][1]["force_eh_per_bohr"][2], -0.5291772109 * slope, places=7)
        with self.assertRaisesRegex(ValueError, "stationary"):
            calculate(self.args("--modes"))

    @unittest.skipUnless(find_spec("pyscf"), "install PySCF for normal modes")
    def test_diatomic_stretch(self):
        self.path.write_text("2\nH2\nH 0 0 0\nH 0 0 0.712229854\n")
        (mode,) = calculate(self.args("--modes"))["modes"]
        self.assertAlmostEqual(mode["wavenumber_cm_inverse"], 5480.77, delta=1.0)

    @unittest.skipUnless(find_spec("pyscf"), "install PySCF for electronic structure")
    def test_spin_and_pbe(self):
        self.path.write_text("1\nHydrogen\nH 0 0 0\n")
        with self.assertRaisesRegex(ValueError, "multiplicity"):
            calculate(self.args())
        result = calculate(self.args("--multiplicity", "2", "--method", "pbe"))
        self.assertAlmostEqual(result["spin_squared"], 0.75)
        self.assertIsNone(result["frontier"]["beta"]["homo_eh"])

    @unittest.skipUnless(find_spec("pyscf"), "install PySCF for electronic structure")
    def test_gallery_fragment_pbe(self):
        self.path = Path(__file__).resolve().parents[2] / "docs/phase-gallery/frames/ionic-film.xyz.gz"
        result = calculate(
            self.args(
                "--step",
                "50000",
                "--ids",
                "0",
                "227",
                "--element",
                "Cl=Cl",
                "--element",
                "Na=Na",
                "--angstrom-per-unit",
                "1",
                "--method",
                "pbe",
            )
        )
        self.assertEqual(result["electrons"], 28)
        self.assertAlmostEqual(sum(a["mulliken_charge_e"] for a in result["atoms"]), 0)
        net = np.sum([a["force_eh_per_bohr"] for a in result["atoms"]], axis=0)
        np.testing.assert_allclose(net, 0, atol=1e-6)


class StagedOutputsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _make_readonly_dir(self, name="readonly"):
        folder = self.root / name
        folder.mkdir()
        folder.chmod(0o500)
        self.addCleanup(lambda: folder.chmod(0o700) if folder.exists() else None)
        return folder

    def test_preflight_rejects_existing_broken_symlink_duplicates_and_unwritable(self):
        existing = self.root / "exists.xyz"
        existing.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fresh"):
            with staged_outputs(out=existing):
                self.fail("must not enter staging for existing file")
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

        existing_dir = self.root / "exists_dir"
        existing_dir.mkdir()
        with self.assertRaises(ValueError):
            with staged_outputs(out=(existing_dir, "dir")):
                self.fail("must not enter staging for existing directory")

        broken = self.root / "broken.xyz"
        broken.symlink_to(self.root / "missing-target.xyz")
        self.assertFalse(broken.exists())
        self.assertTrue(broken.is_symlink())
        with self.assertRaises(ValueError):
            with staged_outputs(out=broken):
                self.fail("must not enter staging for broken symlink")

        link_parent = self.root / "parent_link"
        real_parent = self.root / "real_parent"
        real_parent.mkdir()
        link_parent.symlink_to(real_parent)
        with self.assertRaisesRegex(ValueError, "distinct"):
            with staged_outputs(a=real_parent / "same.csv", b=link_parent / "same.csv"):
                self.fail("must reject duplicate resolved paths")
        with self.assertRaisesRegex(ValueError, "distinct"):
            with staged_outputs(a=self.root / "nested/out.csv", b=self.root / "nested/./out.csv"):
                self.fail("must reject normalized duplicate paths")

        if os.name != "nt" and os.geteuid() != 0:
            readonly = self._make_readonly_dir()
            writable = self.root / "writable"
            writable.mkdir()
            with self.assertRaises(PermissionError):
                with staged_outputs(first=writable / "a.txt", second=readonly / "b.txt"):
                    self.fail("must not enter staging for unwritable parent")
            # Earlier staging directory in writable parent must be cleaned up on preflight failure.
            self.assertEqual(list(writable.iterdir()), [])

    def test_output_cannot_be_another_outputs_parent(self):
        outer = self.root / "plot.svg"
        inner = outer / "spectrum.csv"
        for a, b in [(outer, inner), (inner, outer)]:
            with self.assertRaisesRegex(ValueError, "distinct"):
                with staged_outputs(first=a, second=b):
                    self.fail("overlapping output paths must fail before compute")
            self.assertFalse(outer.exists())

    def test_rollback_preserves_another_writers_replacement(self):
        publish = molecular_qm.publish_file_exclusive
        for fallback in [False, True]:
            with self.subTest(fallback=fallback):
                first = self.root / f"plot-{fallback}.svg"
                second = self.root / f"result-{fallback}.csv"

                def race(src, dst, *, first=first, second=second, fallback=fallback):
                    if dst == second:
                        replacement = self.root / "replacement"
                        replacement.write_text("other writer")
                        replacement.replace(first)
                        raise FileExistsError("second output taken")
                    if fallback:
                        with patch("molecular_qm.os.link", side_effect=OSError(errno.EXDEV, "copy")):
                            return publish(src, dst)
                    return publish(src, dst)

                with patch("molecular_qm.publish_file_exclusive", side_effect=race):
                    with self.assertRaises(FileExistsError):
                        with staged_outputs(a=first, b=second) as stage:
                            stage["a"].write_text("plot")
                            stage["b"].write_text("spectrum")
                            stage.publish()
                self.assertEqual(first.read_text(), "other writer")
                self.assertEqual(stage["a"].read_text(), "plot")
                self.assertEqual(stage["b"].read_text(), "spectrum")

    def test_nested_parent_creation_and_cleanup_on_success_and_compute_error(self):
        file_target = self.root / "nested/sub/out.xyz"
        with staged_outputs(out=file_target) as stage:
            self.assertTrue(file_target.parent.is_dir())
            self.assertFalse(file_target.exists())
            stage["out"].write_text("payload\n", encoding="utf-8")
            stage.publish()
        self.assertEqual(file_target.read_text(encoding="utf-8"), "payload\n")
        self.assertEqual([p.name for p in file_target.parent.iterdir()], ["out.xyz"])

        dir_target = self.root / "nested2/deep/fields"
        with staged_outputs(out=(dir_target, "dir")) as stage:
            self.assertTrue(stage["out"].is_dir())
            (stage["out"] / "density.cube").write_text("cube", encoding="utf-8")
            stage.publish()
        self.assertEqual((dir_target / "density.cube").read_text(encoding="utf-8"), "cube")
        self.assertEqual([p.name for p in dir_target.parent.iterdir()], ["fields"])

        fail_target = self.root / "aborted/run.xyz"
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with staged_outputs(out=fail_target) as stage:
                stage["out"].write_text("partial", encoding="utf-8")
                raise RuntimeError("boom")
        self.assertFalse(fail_target.exists())
        self.assertEqual(list(fail_target.parent.iterdir()), [])

    def test_hardlink_fallback_and_exclusive_guard(self):
        for code in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK):
            with self.subTest(errno=code):
                src = self.root / f"src-{code}.xyz"
                dst = self.root / f"dst-{code}.xyz"
                src.write_bytes(b"frame data\n")
                with patch("molecular_qm.os.link", side_effect=OSError(code, "unsupported")):
                    publish_file_exclusive(src, dst)
                self.assertEqual(dst.read_bytes(), b"frame data\n")

        # Non-fallback errno must propagate directly.
        src = self.root / "src-eacces.xyz"
        dst = self.root / "dst-eacces.xyz"
        src.write_bytes(b"data")
        with patch("molecular_qm.os.link", side_effect=PermissionError(errno.EACCES, "denied")):
            with self.assertRaises(PermissionError):
                publish_file_exclusive(src, dst)
        self.assertFalse(dst.exists())

        # Destination existing or broken symlink must fail even when os.link falls back.
        existing = self.root / "existing-dst.xyz"
        existing.write_bytes(b"original")
        with patch("molecular_qm.os.link", side_effect=OSError(errno.EPERM, "no hard links")):
            with self.assertRaises(FileExistsError):
                publish_file_exclusive(src, existing)
        self.assertEqual(existing.read_bytes(), b"original")

        broken = self.root / "broken-dst.xyz"
        broken.symlink_to(self.root / "nowhere.xyz")
        with patch("molecular_qm.os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hard links")):
            with self.assertRaises(FileExistsError):
                publish_file_exclusive(src, broken)
        self.assertTrue(broken.is_symlink())

    def test_post_compute_publish_failure_retains_staged_file_and_dir_with_recovery_path(self):
        file_target = self.root / "race.xyz"
        with self.assertRaises(FileExistsError) as ctx:
            with staged_outputs(out=file_target) as stage:
                stage["out"].write_text("expensive result\n", encoding="utf-8")
                # Concurrent creation after compute finishes.
                file_target.write_text("concurrent\n", encoding="utf-8")
                stage.publish()
        self.assertEqual(file_target.read_text(encoding="utf-8"), "concurrent\n")
        match = re.search(r"preserved in (.+)$", str(ctx.exception))
        self.assertIsNotNone(match)
        recovery = Path(match.group(1))
        self.assertTrue(recovery.is_dir())
        self.assertEqual((recovery / "race.xyz").read_text(encoding="utf-8"), "expensive result\n")
        shutil.rmtree(recovery)

        dir_target = self.root / "race_fields"
        with self.assertRaises(FileExistsError) as ctx:
            with staged_outputs(out=(dir_target, "dir")) as stage:
                (stage["out"] / "homo.cube").write_text("orbital", encoding="utf-8")
                # Even an empty directory or broken symlink at target must not be overwritten.
                dir_target.mkdir()
                stage.publish()
        self.assertEqual(list(dir_target.iterdir()), [])
        match = re.search(r"preserved in (.+)$", str(ctx.exception))
        self.assertIsNotNone(match)
        recovery = Path(match.group(1))
        self.assertEqual((recovery / "race_fields" / "homo.cube").read_text(encoding="utf-8"), "orbital")
        shutil.rmtree(recovery)

    def test_dual_file_rollback_same_and_different_parents(self):
        for name, svg, csv_path in [
            ("same_parent", self.root / "same/plot.svg", self.root / "same/spec.csv"),
            ("diff_parent", self.root / "p1/plot.svg", self.root / "p2/spec.csv"),
        ]:
            with self.subTest(case=name):
                with self.assertRaises(FileExistsError) as ctx:
                    with staged_outputs(plot_svg=svg, spectrum_csv=csv_path) as stage:
                        stage["plot_svg"].write_text("<svg/>", encoding="utf-8")
                        stage["spectrum_csv"].write_text("e,w,s\n", encoding="utf-8")
                        # Simulate collision on second publish target.
                        csv_path.write_text("occupied", encoding="utf-8")
                        stage.publish()
                # First file must be rolled back; second must not be overwritten.
                self.assertFalse(svg.exists())
                self.assertEqual(csv_path.read_text(encoding="utf-8"), "occupied")
                match = re.search(r"preserved in (.+)$", str(ctx.exception))
                self.assertIsNotNone(match)
                recovery_dirs = [Path(p.strip()) for p in match.group(1).split(",")]
                preserved_names = {p.name for d in recovery_dirs for p in d.iterdir()}
                self.assertIn("plot.svg", preserved_names)
                self.assertIn("spec.csv", preserved_names)
                for d in recovery_dirs:
                    shutil.rmtree(d)

    def test_all_seven_scripts_reject_bad_outputs_before_compute(self):
        water = str(FIXTURES / "qm-water.xyz")
        nh3_a = str(FIXTURES / "qm-nh3-a.xyz")
        nh3_b = str(FIXTURES / "qm-nh3-b.xyz")
        h2 = str(FIXTURES / "qm-h2-stretched.xyz")

        existing = self.root / "taken.out"
        existing.write_text("existing", encoding="utf-8")
        broken = self.root / "dangling.out"
        broken.symlink_to(self.root / "does-not-exist")
        readonly = self._make_readonly_dir("ro_scripts") if (os.name != "nt" and os.geteuid() != 0) else None

        scripts = [
            (
                "qm_relax",
                qm_relax,
                lambda p: qm_relax.command().parse_args([water, "--out", str(p)]),
                "qm_relax.geometry",
            ),
            (
                "qm_ts",
                qm_ts,
                lambda p: qm_ts.command().parse_args([water, "--out", str(p)]),
                "qm_ts.geometry",
            ),
            (
                "qm_neb",
                qm_neb,
                lambda p: qm_neb.command().parse_args([nh3_a, nh3_b, "--peak", str(p)]),
                "qm_neb.endpoints",
            ),
            (
                "qm_raman",
                qm_raman,
                lambda p: qm_raman.command().parse_args([water, "--csv", str(p)]),
                "qm_raman.normal_modes",
            ),
            (
                "qm_orbitals",
                qm_orbitals,
                lambda p: qm_orbitals.command().parse_args([h2, "--out", str(p)]),
                "qm_orbitals.geometry",
            ),
            (
                "qm_aimd",
                qm_aimd,
                lambda p: qm_aimd.command().parse_args([h2, "--steps", "1", "--out", str(p)]),
                "qm_aimd.geometry",
            ),
            (
                "qm_uvvis",
                qm_uvvis,
                lambda p: qm_uvvis.command().parse_args([water, "--plot-svg", str(p)]),
                "qm_uvvis.geometry",
            ),
        ]

        for name, mod, make_args, guard_target in scripts:
            for kind, path, exc_type in [
                ("existing", existing, ValueError),
                ("broken_symlink", broken, ValueError),
                *([] if readonly is None else [("unwritable", readonly / "out.dat", PermissionError)]),
            ]:
                with self.subTest(script=name, case=kind):
                    with patch(guard_target, side_effect=AssertionError("compute should not start")):
                        with self.assertRaises(exc_type):
                            mod.calculate(make_args(path))

    def test_qm_aimd_nested_parent_and_hardlink_fallback(self):
        fake_nist = SimpleNamespace(
            AMU2AU=1822.888,
            HBAR=1.054571817e-34,
            HARTREE2J=4.3597447222071e-18,
            BOLTZMANN=1.380649e-23,
            BOHR=0.529177210903,
            HARTREE2EV=27.211386245988,
        )
        fake_pyscf = ModuleType("pyscf")
        fake_pyscf_data = ModuleType("pyscf.data")
        fake_pyscf_data.nist = fake_nist
        fake_pyscf.data = fake_pyscf_data

        class FakeEngine:
            def __init__(self, args):
                self.calls = 0
                self.info = {"name": "fake"}

            def evaluate(self, symbols, xyz):
                self.calls += 1
                mol = MagicMock()
                mol.atom_mass_list.return_value = np.array([1.0, 1.0])
                mf = SimpleNamespace(e_tot=-1.0, mol=mol)
                return mf, np.zeros_like(xyz)

            def point(self, symbols, xyz):
                self.calls += 1
                return -1.0, np.zeros_like(xyz)

        for code in (errno.EPERM, errno.EOPNOTSUPP):
            with self.subTest(errno=code):
                out = self.root / f"aimd_{code}/nested/traj.xyz"
                args = qm_aimd.command().parse_args(
                    [
                        str(FIXTURES / "qm-h2-stretched.xyz"),
                        "--steps",
                        "1",
                        "--temperature",
                        "0",
                        "--out",
                        str(out),
                    ]
                )
                with (
                    patch.dict(sys.modules, {"pyscf": fake_pyscf, "pyscf.data": fake_pyscf_data}),
                    patch("qm_aimd.Engine", FakeEngine),
                    patch("qm_aimd.metadata", return_value={"total_energy_eh": -1.0}),
                    patch("molecular_qm.os.link", side_effect=OSError(code, "no hard links")),
                ):
                    report = qm_aimd.calculate(args)
                self.assertEqual(report["trajectory"], "traj.xyz")
                self.assertTrue(out.is_file())
                self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), 8)
                self.assertEqual([p.name for p in out.parent.iterdir()], ["traj.xyz"])

                # Still rejects existing destination without overwriting.
                with self.assertRaisesRegex(ValueError, "fresh"):
                    qm_aimd.calculate(args)

    def test_qm_uvvis_dual_file_rollback_and_nested_success(self):
        rows = [
            dict(
                state=1,
                energy_ev=5.0,
                wavelength_nm=247.97,
                oscillator_strength=0.25,
                transition_dipole_au=[0.0, 0.0, 1.0],
            )
        ]

        def fake_plot(path, report, energy, density):
            with path.open("xb") as stream:
                stream.write(b"<svg>uvvis</svg>")

        svg = self.root / "uvvis/nested/spec.svg"
        csv_path = self.root / "uvvis/nested/spec.csv"
        args = qm_uvvis.command().parse_args(
            [
                str(FIXTURES / "qm-water.xyz"),
                "--plot-svg",
                str(svg),
                "--spectrum-csv",
                str(csv_path),
            ]
        )
        with (
            patch("qm_uvvis.reference", return_value=object()),
            patch("qm_uvvis.solve", return_value=object()),
            patch("qm_uvvis.transitions", return_value=rows),
            patch("qm_uvvis.metadata", return_value={"method": "hf", "basis": "def2-svp"}),
            patch("qm_uvvis.plot", side_effect=fake_plot),
        ):
            report = qm_uvvis.calculate(args)
        self.assertEqual(report["response"], "TDHF")
        self.assertEqual(svg.read_bytes(), b"<svg>uvvis</svg>")
        self.assertTrue(
            csv_path.read_text(encoding="utf-8").startswith("energy_ev,wavelength_nm,strength_per_ev")
        )

        # Rollback when publishing second file fails.
        svg2 = self.root / "uvvis_rb/plot.svg"
        csv2 = self.root / "uvvis_rb/spec.csv"
        args2 = qm_uvvis.command().parse_args(
            [
                str(FIXTURES / "qm-water.xyz"),
                "--plot-svg",
                str(svg2),
                "--spectrum-csv",
                str(csv2),
            ]
        )
        real_publish = molecular_qm.publish_file_exclusive
        calls = 0

        def fail_second(src, dst):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError(errno.ENOSPC, "no space left on device")
            return real_publish(src, dst)

        with (
            patch("qm_uvvis.reference", return_value=object()),
            patch("qm_uvvis.solve", return_value=object()),
            patch("qm_uvvis.transitions", return_value=rows),
            patch("qm_uvvis.metadata", return_value={"method": "hf", "basis": "def2-svp"}),
            patch("qm_uvvis.plot", side_effect=fake_plot),
            patch("molecular_qm.publish_file_exclusive", side_effect=fail_second),
        ):
            with self.assertRaises(OSError) as ctx:
                qm_uvvis.calculate(args2)
        self.assertFalse(svg2.exists())
        self.assertFalse(csv2.exists())
        match = re.search(r"preserved in (.+)$", str(ctx.exception))
        self.assertIsNotNone(match)
        recovery = Path(match.group(1))
        self.assertTrue((recovery / "plot.svg").is_file())
        self.assertTrue((recovery / "spec.csv").is_file())
        shutil.rmtree(recovery)

    def test_qm_orbitals_nested_parent_and_dir_publish_recovery(self):
        class FakeCube:
            box = np.eye(3) * 4.0
            boxorig = np.zeros(3)

            def write(self, value, path, comment):
                Path(path).write_text(comment, encoding="utf-8")

        fake_mf = SimpleNamespace(mol=SimpleNamespace(nelectron=2))
        fake_data = {name: np.ones((21, 21, 21)) * 0.01 for name in ("density", "homo", "lumo")}
        fake_orbital = {
            "homo": {"index_zero_based": 0, "energy_eh": -0.5},
            "lumo": {"index_zero_based": 1, "energy_eh": 0.5},
        }

        out = self.root / "orb/nested/fields"
        args = qm_orbitals.command().parse_args(
            [
                str(FIXTURES / "qm-h2-stretched.xyz"),
                "--grid",
                "21",
                "--out",
                str(out),
            ]
        )
        with (
            patch("qm_orbitals.reference", return_value=fake_mf),
            patch("qm_orbitals.solve", return_value=fake_mf),
            patch("qm_orbitals.fields", return_value=(FakeCube(), fake_data, fake_orbital)),
            patch("qm_orbitals.metadata", return_value={"method": "hf", "basis": "def2-svp"}),
        ):
            qm_orbitals.calculate(args)
        self.assertTrue((out / "density.cube").is_file())
        self.assertTrue((out / "homo.cube").is_file())
        self.assertTrue((out / "lumo.cube").is_file())

    def test_relax_ts_neb_and_raman_publish_into_nested_nonexistent_parents(self):
        # qm_relax
        relax_out = self.root / "relax/nested/out.xyz"
        relax_args = qm_relax.command().parse_args(
            [
                str(FIXTURES / "qm-h2-stretched.xyz"),
                "--out",
                str(relax_out),
            ]
        )
        opt_mol = MagicMock()
        opt_mol.atom_coords.return_value = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        fake_mf = SimpleNamespace(e_tot=-1.1, mol=opt_mol)
        fake_grad = MagicMock()
        fake_grad.kernel.return_value = np.zeros((2, 3))
        fake_geomopt = ModuleType("pyscf.geomopt")
        fake_geomopt.geometric_solver = SimpleNamespace(kernel=lambda *a, **k: (True, opt_mol))
        fake_pyscf = ModuleType("pyscf")
        fake_pyscf.geomopt = fake_geomopt
        with (
            patch.dict(sys.modules, {"pyscf": fake_pyscf, "pyscf.geomopt": fake_geomopt}),
            patch("qm_relax.reference", return_value=fake_mf),
            patch("qm_relax.solve", return_value=fake_mf),
            patch("qm_relax.nuclear_gradient", return_value=fake_grad),
            patch("qm_relax.metadata", return_value={"total_energy_eh": -1.1}),
            patch("qm_relax.version", return_value="1.0"),
        ):
            qm_relax.calculate(relax_args)
        self.assertTrue(relax_out.is_file())
        self.assertEqual([p.name for p in relax_out.parent.iterdir()], ["out.xyz"])

        # qm_ts (--verify-only)
        ts_out = self.root / "ts/nested/saddle.xyz"
        ts_args = qm_ts.command().parse_args(
            [
                str(FIXTURES / "qm-h2-stretched.xyz"),
                "--verify-only",
                "--out",
                str(ts_out),
            ]
        )
        saddle_mol = MagicMock()
        saddle_mol.atom_mass_list.return_value = np.array([1.0, 1.0])
        saddle_mf = SimpleNamespace(e_tot=-1.0, mol=saddle_mol)
        with (
            patch("qm_ts.evaluate", return_value=(saddle_mf, np.zeros((2, 3)), 0.0)),
            patch("qm_ts.modes", return_value=(np.array([-100.0]), np.zeros((1, 2, 3)))),
            patch("qm_ts.metadata", return_value={"total_energy_eh": -1.0}),
        ):
            qm_ts.calculate(ts_args)
        self.assertTrue(ts_out.is_file())
        self.assertEqual([p.name for p in ts_out.parent.iterdir()], ["saddle.xyz"])

        # qm_neb
        neb_out = self.root / "neb/nested/peak.xyz"
        neb_args = qm_neb.command().parse_args(
            [
                str(FIXTURES / "qm-nh3-a.xyz"),
                str(FIXTURES / "qm-nh3-b.xyz"),
                "--images",
                "3",
                "--peak",
                str(neb_out),
            ]
        )

        class FakeAtoms:
            def __init__(self, symbols, positions):
                self.positions = np.array(positions, dtype=float)
                self.calc = None
                self._energy = 0.0

            def get_all_distances(self):
                return np.ones((len(self.positions), len(self.positions)))

            def get_forces(self):
                return np.zeros_like(self.positions)

            def get_potential_energy(self):
                return self._energy

        class FakeNEB:
            def __init__(self, images, **kwargs):
                self.images = images
                images[1]._energy = 0.5

            def get_forces(self):
                return np.zeros((1, 3))

        class FakeFIRE:
            def __init__(self, neb, **kwargs):
                self.nsteps = 1

            def run(self, **kwargs):
                pass

        fake_ase = ModuleType("ase")
        fake_ase.__version__ = "3.0"
        fake_ase.Atoms = FakeAtoms
        fake_ase_mep = ModuleType("ase.mep")
        fake_ase_mep.NEB = FakeNEB
        fake_ase_opt = ModuleType("ase.optimize")
        fake_ase_opt.FIRE = FakeFIRE
        fake_pyscf_mod = ModuleType("pyscf")
        fake_pyscf_mod.__version__ = "2.0"
        with (
            patch.dict(
                sys.modules,
                {
                    "ase": fake_ase,
                    "ase.mep": fake_ase_mep,
                    "ase.optimize": fake_ase_opt,
                    "pyscf": fake_pyscf_mod,
                },
            ),
            patch("qm_neb.Engine", return_value=SimpleNamespace(info={}, calls=0)),
            patch("qm_neb.calculator", return_value=object()),
        ):
            qm_neb.calculate(neb_args)
        self.assertTrue(neb_out.is_file())
        self.assertEqual([p.name for p in neb_out.parent.iterdir()], ["peak.xyz"])

        # qm_raman
        raman_out = self.root / "raman/nested/spec.csv"
        raman_args = qm_raman.command().parse_args(
            [
                str(FIXTURES / "qm-h2-stretched.xyz"),
                "--csv",
                str(raman_out),
            ]
        )
        fake_modes = {
            "freq_wavenumber": np.array([1000.0]),
            "norm_mode": np.zeros((1, 2, 3)),
        }
        with (
            patch(
                "qm_raman.normal_modes",
                return_value=(
                    [0, 1],
                    ["H", "H"],
                    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
                    object(),
                    np.array([1.0, 1.0]),
                    0.0,
                    fake_modes,
                ),
            ),
            patch("qm_raman.polarizability", return_value=np.eye(3)),
            patch("qm_raman.stokes", return_value=1.0),
            patch("qm_raman.metadata", return_value={"total_energy_eh": -1.0}),
        ):
            qm_raman.calculate(raman_args)
        self.assertTrue(raman_out.is_file())
        self.assertEqual([p.name for p in raman_out.parent.iterdir()], ["spec.csv"])


if __name__ == "__main__":
    unittest.main()
