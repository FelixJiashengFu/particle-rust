import csv
import json
import unittest
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from local_order import iter_order

GALLERY = Path(__file__).resolve().parents[2] / "docs/phase-gallery"


def xyz(lines, step=1, *, bulk=False, length=10):
    z, pbc = (length, "T") if bulk else (1, "F")
    return (
        f'{len(lines)}\nLattice="{length} 0 0 0 {length} 0 0 0 {z}" pbc="T T {pbc}" '
        f"Step={step} Time={step / 10} Properties=species:S:1:pos:R:3:id:I:1\n" + "\n".join(lines) + "\n"
    )


@unittest.skipUnless(find_spec("freud"), "requires freud-analysis")
class LocalOrderTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src = Path(folder.name) / "input.xyz"
        self.out = self.src.with_suffix(".gsd")

    def test_archived_colloid_matches_independent_measurements(self):
        rows = list(iter_order(GALLERY / "frames/colloid-demixing.xyz.gz", 3.6))
        with (GALLERY / "measurements.csv").open(encoding="utf-8") as file:
            refs = [r for r in csv.DictReader(file) if r["model"] == "colloid-demixing"]
        self.assertEqual(len(rows), 3)
        for row, ref in zip(rows, refs, strict=True):
            self.assertEqual(row["step"], int(ref["step"]))
            self.assertEqual(row["qualified_fraction"], float(ref["order_qualified_fraction"]))
            self.assertEqual(row["mean_coordination"], float(ref["mean_coordination"]))
            self.assertAlmostEqual(row["mean_abs_psi6"], float(ref["local_psi6"]), delta=2e-6)
            self.assertAlmostEqual(row["global_psi6"], float(ref["global_psi6"]), delta=2e-6)

    def test_cross_face_contacts_species_and_disconnected_domains(self):
        # Horizontal and vertical dimers have opposite exp(6 i theta). B lies
        # within the first dimer's cutoff and must be excluded on both ends.
        self.src.write_text(
            xyz(["A 0.25 1 0 1", "A 9.75 1 0 2", "B 0 1 0 3", "A 5 5 0 4", "A 5 5.5 0 5", "A 7 7 0 6"])
        )
        (row,) = iter_order(self.src, 0.6, species="A", min_neighbors=1)
        self.assertEqual((row["particles"], row["qualified_sites"]), (5, 4))
        self.assertAlmostEqual(row["mean_coordination"], 0.8)
        self.assertAlmostEqual(row["mean_abs_psi6"], 1, places=6)
        self.assertAlmostEqual(row["global_psi6"], 0, places=6)
        (empty,) = iter_order(self.src, 0.5, species="A", min_neighbors=1)
        self.assertEqual(empty["mean_coordination"], 0)
        self.assertIsNone(empty["global_psi6"])
        self.assertIsNone(empty["mean_abs_psi6"])
        json.dumps(empty, allow_nan=False)

    def test_simple_cubic_analytic_steinhardt(self):
        lattice = [f"X {x} {y} {z} {i}" for i, (x, y, z) in enumerate(product(range(3), repeat=3))]
        self.src.write_text(xyz(lattice, bulk=True, length=3))
        (row,) = iter_order(self.src, 1.2)
        self.assertEqual(row["mean_coordination"], 6)
        # Addition theorem for six axial bonds gives q_l^2=(2+4 P_l(0))/6.
        for kind in ("mean", "global"):
            self.assertAlmostEqual(row[kind + "_q4"], np.sqrt(7 / 12), places=6)
            self.assertAlmostEqual(row[kind + "_q6"], np.sqrt(1 / 8), places=6)

    def test_invalid_selection_geometry_and_radius(self):
        self.src.write_text(xyz(["X 0 0 0 4", "Y 10 0 0 8"]))
        for cutoff in (float("nan"), float("inf"), 0, 5, -1):
            with self.assertRaisesRegex(ValueError, "cutoff"):
                list(iter_order(self.src, cutoff))
        for options, message in [
            ({}, "coincident"),
            ({"species": "Q"}, "unknown species"),
            ({"min_neighbors": 0}, "min_neighbors"),
            ({"start_step": 2}, "no frames"),
        ]:
            with self.assertRaisesRegex(ValueError, message):
                list(iter_order(self.src, 2, **options))

    @unittest.skipUnless(find_spec("gsd"), "requires gsd")
    def test_gsd_particle_mapping_and_window(self):
        import gsd.hoomd

        lines = ["Z 1 1 0 37", "A 2 1 0 5", "A 8 8 0 99"]
        self.src.write_text(xyz(lines) + xyz(lines[::-1], 2) + xyz(lines, 3))
        rows = list(iter_order(self.src, 1.1, start_step=2, stop_step=3, min_neighbors=1, gsd=self.out))
        self.assertEqual([r["step"] for r in rows], [2, 3])
        with gsd.hoomd.open(self.out) as file:
            self.assertEqual(len(file), 2)
            for step, snap in enumerate(file, start=2):
                self.assertEqual(snap.configuration.dimensions, 2)
                self.assertEqual(snap.configuration.step, step)
                self.assertAlmostEqual(snap.log["time"][0], step / 10)
                np.testing.assert_equal(snap.configuration.box, [10, 10, 0, 0, 0, 0])
                np.testing.assert_equal(snap.particles.position, [[-3, -4, 0], [-4, -4, 0], [3, 3, 0]])
                self.assertEqual(snap.particles.types, ["A", "Z"])
                np.testing.assert_equal(snap.particles.typeid, [0, 1, 0])
                np.testing.assert_equal(snap.log["particles/hive_id"], [5, 37, 99])
                np.testing.assert_equal(snap.log["particles/coordination"], [1, 1, 0])
                np.testing.assert_equal(snap.log["particles/order_qualified"], [1, 1, 0])
                np.testing.assert_allclose(snap.log["particles/abs_psi6"], [1, 1, np.nan])

    @unittest.skipUnless(find_spec("gsd"), "requires gsd")
    def test_bulk_gsd_excludes_unqualified_sites_from_both_means(self):
        import gsd.hoomd

        rows = list(iter_order(GALLERY / "frames/silicon-cycle.xyz.gz", 2.8, gsd=self.out))
        with gsd.hoomd.open(self.out) as file:
            for row, snap in zip(rows, file, strict=True):
                self.assertEqual(snap.configuration.dimensions, 3)
                qualified = snap.log["particles/coordination"] >= 3
                self.assertLess(qualified.sum(), len(qualified))
                for key in ("q4", "q6"):
                    values = snap.log["particles/" + key]
                    np.testing.assert_equal(np.isfinite(values), qualified)
                    self.assertAlmostEqual(values[qualified].mean(dtype=float), row["mean_" + key])
                    self.assertLess(row["global_" + key], row["mean_" + key])

    @unittest.skipUnless(find_spec("gsd"), "requires gsd")
    def test_no_partial_file_or_overwrite(self):
        self.src.write_text(xyz(["X 0 0 0 1"]) + xyz(["X 0 0 0 2"], 2))
        with self.assertRaisesRegex(ValueError, "ids or species"):
            list(iter_order(self.src, 1, gsd=self.out))
        self.assertFalse(self.out.exists())
        self.out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            list(iter_order(self.src, 1, gsd=self.out))
        self.assertEqual(self.out.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
