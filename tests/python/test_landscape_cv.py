"""File-format, periodic geometry and frame indexing checks on synthetic five-site rotors."""

import hashlib
import json
import math
import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import _paths
import landscape_cv as cv


class InputValidation(unittest.TestCase):
    def test_explicit_one_based_atoms(self):
        for text in ("", "0,1", "-1,2", "1,2,2", "1", "1,2,3,4,5", "1,,3", "1, 3", "1.5,2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                cv.Axis.parse(text)
        self.assertEqual(cv.Axis.parse("5,3,4,2").atoms, (5, 3, 4, 2))

    def test_bounds_and_sampling_interval(self):
        for args in (
            (10, -1, None, 1, 1),
            (10, 2, 11, 2, 1),
            (10, 2, 2, 1, 1),
            (10, 2, 3, 1, 1),
            (10, 2, None, 0, 1),
            (10, 2, None, 1, 0),
            (10, 2, None, 1, -1),
            (10, 2, None, 1, math.nan),
            (10, 2, None, 1, math.inf),
            (10, 2, None, 1, 1e308),
            (1_000_001, 0, None, 1, 1),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cv._frames(*args)


@unittest.skipUnless(find_spec("MDAnalysis") and find_spec("mdtraj"), "requires MDAnalysis and MDTraj")
class ExportTests(unittest.TestCase):
    def setUp(self):
        import mdtraj as md

        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.pdb = self.root / "sites.pdb"
        self.output = self.root / "output.csv"
        self.sidecar = self.root / "output.csv.json"
        self.topology = md.Topology()
        residue = self.topology.add_residue("ROT", self.topology.add_chain())
        for i in range(5):
            # Intentionally distinct from atom indices.
            self.topology.add_atom(f"C{i + 1}", md.element.carbon, residue, serial=101 + i)
        self.xyz = np.tile(
            [[0, 0.15, 0], [0, 0, 0], [0.15, 0, 0], [0.15, 0, 0.15], [0.30, 0, 0.15]], (6, 1, 1)
        )
        self.xyz[1::2, :, 2] *= -1
        md.Trajectory(self.xyz[:1], self.topology).save_pdb(self.pdb)

    def write(self, suffix=".xtc", *, pbc=False, angle=90.0):
        import mdtraj as md

        self.source = self.root / f"run{suffix}"
        xyz = self.xyz
        dims = angles = None
        if pbc:
            dims = np.tile([1.0, 1.2, 1.1], (6, 1))
            dims[1::2] += 0.5
            angles = np.full((6, 3), angle)
            xyz = (xyz - 0.05) % dims[:, None, :]
        md.Trajectory(
            xyz, self.topology, time=12 + 2 * np.arange(6), unitcell_lengths=dims, unitcell_angles=angles
        ).save(self.source)

    def run_tool(self, **kwargs):
        defaults = dict(
            topology=self.pdb, trajectory=self.source, output=self.output, x="1,2", y="1,2,3", frame_ps=0.05
        )
        return cv.export_cv(**{**defaults, **kwargs})

    def test_cli_units_explicit_time_and_provenance(self):
        self.write()
        subprocess.run(
            [
                sys.executable,
                str(_paths.TOOLS_DIR / "landscape_cv.py"),
                "--topology",
                str(self.pdb),
                "--trajectory",
                str(self.source),
                "--x",
                "1,2",
                "--y",
                "1,2,3",
                "--start",
                "1",
                "--stop",
                "5",
                "--stride",
                "2",
                "--frame-ps",
                "0.05",
                "--output",
                str(self.output),
            ],
            check=True,
            capture_output=True,
        )
        report = json.loads(self.sidecar.read_bytes())
        self.assertEqual(report["schema"], "particle-landscape-input/1")
        self.assertEqual(report["frames"], 2)
        self.assertEqual(report["time_kind"], "ps")
        self.assertEqual(report["stop"], 5)
        self.assertEqual(report["x"]["atoms"], [1, 2])
        self.assertEqual(report["x"]["unit"], "nm")
        self.assertEqual(report["y"]["unit"], "deg")
        self.assertFalse(report["y"]["periodic"])
        self.assertEqual(self.output.read_bytes().splitlines()[0], b"frame,time_ps,x,y,weight")
        for field, path in (("csv", self.output), ("topology", self.pdb), ("trajectory", self.source)):
            self.assertEqual(report[f"{field}_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        rows = np.loadtxt(self.output, skiprows=1, delimiter=",")
        np.testing.assert_allclose(rows, [[1, 0.05, 0.15, 90, 1], [3, 0.15, 0.15, 90, 1]], atol=1e-6)
        self.assertFalse(any("offsets" in p.name for p in self.root.iterdir()))

    def test_frame_dependent_cells_and_wrap(self):
        for suffix in (".xtc", ".trr", ".dcd"):
            with self.subTest(suffix=suffix):
                self.write(suffix, pbc=True)
                out = self.root / f"{suffix}.csv"
                with patch.object(cv, "CHUNK", 2):
                    report = self.run_tool(output=out, x="1,2,3,4", y="2,3,4,5", pbc=True)
                self.assertTrue(report["x"]["periodic"])
                self.assertLess(report["x"]["max_abs_error"], 0.001)
                rows = np.loadtxt(out, skiprows=1, delimiter=",")
                np.testing.assert_allclose(rows[:, 2], [90, -90] * 3, atol=1e-4)
                self.assertTrue(np.all((rows[:, 3] >= -180) & (rows[:, 3] < 180)))
                np.testing.assert_allclose(np.abs(rows[:, 3]), 180, atol=1e-4)
                other = self.root / f"{suffix}-distances.csv"
                self.run_tool(output=other, pbc=True)
                rows = np.loadtxt(other, skiprows=1, delimiter=",")
                np.testing.assert_allclose(rows[:, 2], 0.15, atol=1e-5)
                np.testing.assert_allclose(rows[:, 3], 90, atol=1e-4)

    def test_bad_boxes_and_indices(self):
        self.write()
        with self.assertRaisesRegex(ValueError, "box lengths"):
            self.run_tool(pbc=True)
        self.write(".trr", pbc=True, angle=80.0)
        with self.assertRaisesRegex(ValueError, "orthorhombic"):
            self.run_tool(pbc=True)
        with self.assertRaisesRegex(ValueError, "atom index"):
            self.run_tool(x="1,6")
        self.pdb.write_text("\n".join(line for line in self.pdb.read_text().splitlines() if "C5" not in line))
        with self.assertRaisesRegex(ValueError, "counts differ"):
            self.run_tool()
        self.assertFalse(self.output.exists() or self.sidecar.exists())

    def test_undefined_geometry_cannot_be_zero(self):
        self.xyz[:, 0] = [-0.15, 0, 0]
        self.write()
        with self.assertRaisesRegex(ValueError, "degenerate dihedral"):
            self.run_tool(x="1,2,3,4")
        self.xyz[:, 0] = self.xyz[:, 1]
        self.write(".dcd")
        with self.assertRaisesRegex(ValueError, "coincident"):
            self.run_tool()
        self.xyz[:, 0] = [0.5, 0, 0]
        self.write(".trr", pbc=True)
        with self.assertRaisesRegex(ValueError, "half-box"):
            self.run_tool(pbc=True)
        self.assertFalse(self.output.exists() or self.sidecar.exists())

    def test_disagreement_and_exclusive_publication(self):
        self.write()
        with (
            patch("mdtraj.compute_distances", return_value=np.ones((6, 1))),
            self.assertRaisesRegex(ValueError, "distance disagreement"),
        ):
            self.run_tool()
        self.assertFalse(self.output.exists() or self.sidecar.exists())
        self.sidecar.write_bytes(b"record")
        with self.assertRaises(FileExistsError):
            self.run_tool()
        self.assertEqual(self.sidecar.read_bytes(), b"record")
        self.assertFalse(self.output.exists())

    def test_single_model_and_alternate_locations(self):
        self.write()
        records = self.pdb.read_bytes()
        self.pdb.write_bytes(b"MODEL 1\n" + records + b"MODEL 2\n" + records)
        with self.assertRaisesRegex(ValueError, "single model"):
            self.run_tool()
        lines = records.splitlines()
        for i, line in enumerate(lines):
            if line.startswith((b"ATOM  ", b"HETATM")):
                lines[i] = line[:16] + b"A" + line[17:]
                break
        self.pdb.write_bytes(b"\n".join(lines))
        with self.assertRaisesRegex(ValueError, "alternate locations"):
            self.run_tool()

    def test_rotor_subset_has_no_physical_time_or_default_regions(self):
        sample = _paths.REPO_ROOT / "tools/examples/landscape"
        report = cv.export_cv(
            topology=sample / "rotors.pdb",
            trajectory=sample / "rotors.xtc",
            x="1,2",
            y="2,3,4",
            frame_ps=1.0,
            start=7,
            stop=18,
            stride=3,
            output=self.output,
        )
        self.assertEqual(report["time_kind"], "index")
        self.assertNotEqual(report["source"], "coupled-rotor benchmark")
        self.assertEqual(report["last_frame"], 16)
        np.testing.assert_array_equal(
            np.loadtxt(self.output, skiprows=1, delimiter=",")[:, 0], [7, 10, 13, 16]
        )


if __name__ == "__main__":
    unittest.main()
