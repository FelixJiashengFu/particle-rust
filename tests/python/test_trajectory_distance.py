import gzip
import hashlib
import io
import json
import math
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import _paths
from trajectory_distance import export_distance, main
from umbrella_windows import plumed_windows


def _frame(step, *, x=9.75, time=None, bulk=False):
    if time is None:
        time = step / 5
    z, pbc = (5.8, "T") if bulk else (0.0, "F")
    rows = ["A 0.25 0.25 0 41", f"B {x} 7.75 {z} 7", "C 1 2 0 50"]
    if step % 2:
        rows.reverse()
    return (
        f'3\nLattice="10 0 0 0 8 0 0 0 6" pbc="T T {pbc}" '
        f"Step={step} Time={time} Properties=species:S:1:pos:R:3:id:I:1\n" + "\n".join(rows) + "\n"
    )


@unittest.skipUnless(find_spec("MDAnalysis"), "requires MDAnalysis")
class TrajectoryDistanceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src = self.root / "film.xyz"
        self.out = self.root / "COLVAR"
        self.sidecar = self.root / "COLVAR.json"
        self.src.write_text(_frame(0) + _frame(1, x=20.25))

    def export(self, *, ids=None, nm_per_unit=0.1, ps_per_unit=3.0, output=None, **grid):
        return export_distance(
            self.src,
            ids=[41, 7] if ids is None else ids,
            nm_per_unit=nm_per_unit,
            ps_per_unit=ps_per_unit,
            output=output or self.out,
            **grid,
        )

    def test_cli_reordered_ids_and_multiple_image_crossings(self):
        with redirect_stdout(io.StringIO()):
            main(
                [
                    str(self.src),
                    "--ids",
                    "41",
                    "7",
                    "--nm-per-unit",
                    "0.1",
                    "--ps-per-unit",
                    "3",
                    "--output",
                    str(self.out),
                ]
            )
        self.assertEqual(self.out.read_text().splitlines()[0], "#! FIELDS time d")
        np.testing.assert_allclose(np.loadtxt(self.out), [[0.0, math.sqrt(0.5) * 0.1], [0.6, 0.05]])
        report = json.loads(self.sidecar.read_text())
        self.assertEqual(report["source_sha256"], hashlib.sha256(self.src.read_bytes()).hexdigest())
        self.assertEqual(report["colvar_sha256"], hashlib.sha256(self.out.read_bytes()).hexdigest())
        self.assertEqual(report["species"], ["A", "B"])
        self.assertEqual(report["ids"], [41, 7])
        self.assertEqual(report["box_nm"], [1.0, 0.8])
        self.assertEqual(report["dimensions"], 2)
        self.assertAlmostEqual(report["dt"], 0.6)
        self.assertLessEqual(report["mdanalysis_max_abs_error_nm"], report["check_tolerance_nm"])
        self.assertNotIn("bias", report)

    def test_bulk_gzip_and_step_window(self):
        self.src = self.src.with_suffix(".xyz.gz")
        text = _frame(0, bulk=True) + _frame(3, bulk=True) + _frame(6, bulk=True) + _frame(7, bulk=True)
        self.src.write_bytes(gzip.compress(text.encode()))
        report = self.export(start_step=3, stop_step=6)
        self.assertEqual((report["dimensions"], report["stride"], report["frames"]), (3, 3, 2))
        self.assertEqual(report["source_sha256"], hashlib.sha256(self.src.read_bytes()).hexdigest())
        times, distances = np.loadtxt(self.out).T
        np.testing.assert_allclose(times, [1.8, 3.6])
        np.testing.assert_allclose(distances, math.sqrt(0.5 + 0.2**2) * 0.1)

    def test_archived_silicon_trajectory(self):
        self.src = _paths.REPO_ROOT / "docs/phase-gallery/frames/silicon-cycle.xyz.gz"
        report = self.export(ids=[1, 2], ps_per_unit=1.0)
        self.assertEqual(report["frames"], 3)
        self.assertEqual(report["species"], ["Si", "Si"])
        self.assertLess(report["mdanalysis_max_abs_error_nm"], 1e-6)

    def test_plumed_reader_recovers_steps_and_units(self):
        first = self.export()
        self.src.write_text(_frame(0, x=9.5) + _frame(1, x=0.75))
        self.export(output=self.root / "COLVAR2")
        spec = {k: first[k] for k in ("dt", "cv", "cv_unit", "time_unit")}
        # Test only the file contract with mock window metadata.
        spec.update(
            temperature_k=300.0,
            energy_unit="kBT",
            windows=[
                dict(file="COLVAR", label="a", center=0.05, kappa=10),
                dict(file="COLVAR2", label="b", center=0.07, kappa=10),
            ],
        )
        manifest = self.root / "test.json"
        manifest.write_text(json.dumps(spec))
        windows, info = plumed_windows(manifest)
        self.assertFalse(info["bias_checked"])
        self.assertEqual((windows[0].first_step, windows[0].stride), (0, 1))
        np.testing.assert_allclose(windows[0].values, np.loadtxt(self.out)[:, 1])

    def test_rejects_bad_ids_scales_and_short_windows(self):
        for options in (
            {"ids": [1, 7]},
            {"ids": [7, 7]},
            {"ids": [-5, 41]},
            {"nm_per_unit": 0.0},
            {"nm_per_unit": math.inf},
            {"ps_per_unit": math.nan},
            {"ps_per_unit": -1.0},
            {"start_step": 1},
            {"start_step": 2},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.export(**options)
            self.assertFalse(self.out.exists() or self.sidecar.exists())

    def test_bad_grids_and_changing_identities_leave_no_output(self):
        for text in (
            _frame(0) + _frame(1, time=0.0),
            _frame(0, time=-0.1) + _frame(1),
            _frame(0, time=0.1) + _frame(1),
            _frame(0) + _frame(2) + _frame(3),
            _frame(0) + _frame(1, time=0.15) + _frame(2),
            _frame(0) + _frame(1).replace(" 41\n", " 42\n"),
            _frame(0) + _frame(1).replace("B ", "D "),
            _frame(0) + _frame(1).replace("10 0 0", "11 0 0"),
        ):
            self.src.write_text(text)
            with self.assertRaises(ValueError):
                self.export()
            self.assertFalse(self.out.exists() or self.sidecar.exists())

    def test_refuses_reference_disagreement_and_existing_files(self):
        with patch("MDAnalysis.lib.distances.calc_bonds", return_value=1.0):
            with self.assertRaisesRegex(ValueError, "MDAnalysis disagrees"):
                self.export()
        self.assertFalse(self.out.exists() or self.sidecar.exists())
        self.sidecar.write_text("preserve")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertFalse(self.out.exists())
        self.assertEqual(self.sidecar.read_text(), "preserve")
        self.out.write_text("preserve")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(self.out.read_text(), "preserve")
