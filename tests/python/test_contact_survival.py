import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from contact_survival import contacts, survival
from hive_xyz import frames, lag_grid

GALLERY = Path(__file__).resolve().parents[2] / "docs/phase-gallery"
SAMPLE = """2
Lattice="10 0 0 0 10 0 0 0 1" pbc="T T F" Properties=id:I:1:other:R:1:pos:R:3:species:S:1 Step=0 Time=0
95 0 9.5 0 0 Site
3 0 0.5 0 0 Li
2
Lattice="10 0 0 0 10 0 0 0 1" pbc="T T F" Properties=species:S:1:id:I:1:pos:R:3 Step=5 Time=0.5
Li 3 0.5 0 0
Site 95 9.5 0 0
"""


class ReaderTests(unittest.TestCase):
    def read(self, data=SAMPLE, required=("pos",), **kwargs):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "frames.xyz"
            path.write_text(data, encoding="utf-8")
            return list(frames(path, required, **kwargs))

    def test_reordered_rows_columns_and_exact_periodic_cutoff(self):
        for frame in self.read():
            self.assertEqual(frame.ids.tolist(), [3, 95])
            self.assertEqual(contacts(frame, "Li", "Site", 1), {0})
            self.assertFalse(contacts(frame, "Li", "Site", 0.99))
        self.assertEqual([f.step for f in self.read(start=5, stop=5)], [5])

    def test_invalid_inputs(self):
        for before, after in [
            ("Site 95", "Site 3"),
            ("Site 95", "Site 94"),
            ("Site 95", "X 95"),
            ("Time=0.5", "Time=0"),
            ("0.5 0 0 Li", "nan 0 0 Li"),
            ("10 0 0", "10 1 0"),
            ("T T F", "F F F"),
            ("id:I:1", "a:I:1"),
            ("Site 95 9.5 0 0", ""),
            ("Step=5", "Step=-1"),
        ]:
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                self.read(SAMPLE.replace(before, after))
        for field in ["velo", "unwrapped_pos"]:
            with self.assertRaisesRegex(ValueError, field):
                self.read(required=(field,))

    def test_irregular_sampling_or_invalid_lag(self):
        for steps, times, lag in [
            ([0, 5, 6], [0, 1, 2], 1),
            ([0, 5, 10], [0, 1, 1.7], 1),
            ([0, 5], [0, 1], 2),
            ([0], [0], 0),
        ]:
            with self.assertRaises(ValueError):
                lag_grid(steps, times, lag)
        np.testing.assert_allclose(lag_grid([0, 2, 4], [0, 0.2, 0.4], None), [0, 0.2])


class ContactTests(unittest.TestCase):
    def test_break_return_and_partner_exchange(self):
        rows = list(survival([{1, 2}, {2, 3}, {1, 2}], [0, 1, 2]))
        self.assertEqual([r["pair_origins"] for r in rows], [6, 4, 2])
        self.assertEqual([r["survival"] for r in rows], [1, 0.5, 0.5])
        self.assertEqual([r["endpoint_probability"] for r in rows], [1, 0.5, 1])

    def test_no_origins_is_undefined(self):
        rows = list(survival([set(), {3}], [0, 1]))
        self.assertEqual(rows[0]["survival"], 1)
        self.assertIsNone(rows[1]["survival"])
        self.assertIsNone(rows[1]["endpoint_probability"])

    def test_ionic_gallery_contact_counts(self):
        with (GALLERY / "measurements.csv").open(encoding="utf-8") as source:
            expected = {
                int(r["step"]): int(r["unlike_contacts"])
                for r in csv.DictReader(source)
                if r["model"] == "ionic-film"
            }
        actual = {
            f.step: len(contacts(f, "Na", "Cl", 2.7))
            for f in frames(GALLERY / "frames/ionic-film.xyz.gz", ("pos",))
        }
        self.assertEqual(len(actual), 3)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
