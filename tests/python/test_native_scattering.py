"""Compare the native reciprocal-space calculation with independent estimators."""

import csv
import importlib.util
import io
import itertools
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from hive_xyz import frames

ROOT = Path(__file__).resolve().parents[2]
BIN = os.environ.get("HIVE_BIN")


def spectrum(path, *args):
    csv_text = subprocess.check_output([BIN, "trajectory", "structure-factor", path, *args], text=True)
    return list(csv.DictReader(io.StringIO(csv_text)))


@unittest.skipUnless(BIN, "set HIVE_BIN to the built particle-hive-rs executable")
class NativeScatteringTests(unittest.TestCase):
    def test_rectangular_film_matches_full_pair_sum(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "film.xyz"
            with path.open("w") as stream:
                for n in range(4):
                    print("4", file=stream)
                    print(
                        'Lattice="4 0 0 0 7 0 0 0 1" pbc="T T F"',
                        "Properties=id:I:1:species:S:1:pos:R:3",
                        f"Step={n * 10} Time={n / 2}",
                        file=stream,
                    )
                    rows = [f"5 A {n * 0.25} 0 0", "7 A 1 5 0", "9 A 3 2 0", "1 B 0 3 0"]
                    print(*(rows[::-1] if n % 2 else rows), sep="\n", file=stream)
            actual = spectrum(
                path,
                "--species",
                "A",
                "--start-step",
                "10",
                "--stop-step",
                "20",
                "--k-max",
                "4",
                "--bins",
                "8",
            )
            # All signed reciprocal vectors, including both ±k, and every pair i,j.
            pos = np.array([[[0.25, 0], [1, 5], [3, 2]], [[0.5, 0], [1, 5], [3, 2]]])
            dr = pos[:, :, None, :] - pos[:, None, :, :]
            vectors = 2 * np.pi * np.array(list(itertools.product(range(-5, 6), repeat=2))) / [4, 7]
            radius = np.linalg.norm(vectors, axis=1)
            values = np.cos(dr @ vectors.T).sum(axis=(1, 2)).mean(axis=0) / 3
            selected = (radius > 0) & (radius <= 4)
            self.assertEqual(sum(int(r["modes"]) for r in actual) * 2, selected.sum())
            for row in actual:
                self.assertEqual((row["dimensions"], row["particles"], row["frames"]), ("2", "3", "2"))
                shell = selected & (radius >= float(row["k_min"])) & (radius < float(row["k_max"]))
                self.assertEqual(2 * int(row["modes"]), shell.sum())
                self.assertAlmostEqual(float(row["s_k"]), values[shell].mean(), places=12)
                self.assertAlmostEqual(float(row["k_mean"]), radius[shell].mean(), places=12)

    @unittest.skipUnless(importlib.util.find_spec("freud"), "requires freud-analysis")
    def test_silicon_modes_against_freud(self):
        import freud

        path = ROOT / "docs/phase-gallery/frames/silicon-cycle.xyz.gz"
        rows = spectrum(path, "--k-max", "1.63", "--per-mode")
        powers = {tuple(int(row[q]) for q in "hkl"): float(row["s_k"]) for row in rows}
        sf = freud.diffraction.StaticStructureFactorDirect(bins=10, k_min=0.02, k_max=1.63)
        for i, frame in enumerate(frames(path, ["pos"])):
            box = freud.box.Box(*frame.box)
            sf.compute((box, box.wrap(frame.vectors["pos"])), reset=(i == 0))

        # Match freud's actual k grid, which may sample a different set of directions.
        indices = np.rint(sf.k_points * frame.box / (2 * np.pi)).astype(int)
        weights = [powers[max(tuple(n), tuple(-n))] for n in indices]
        k = np.linalg.norm(sf.k_points, axis=1)
        count = np.histogram(k, bins=sf.bin_edges)[0]
        summed = np.histogram(k, bins=sf.bin_edges, weights=weights)[0]
        occupied = count > 0
        self.assertGreater(occupied.sum(), 1)
        np.testing.assert_allclose(summed[occupied] / count[occupied], sf.S_k[occupied], rtol=3e-5, atol=5e-6)
