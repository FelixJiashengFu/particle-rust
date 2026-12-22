"""Known equilibrium joint distribution and signed torsions for a five-site chain."""

import gzip
import hashlib
import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths
import landscape_demo as demo

SAMPLE = _paths.TOOLS_DIR / "examples" / "landscape"
HAVE_READERS = bool(find_spec("MDAnalysis") and find_spec("mdtraj"))


def _profile(meta, angles, bins=36):
    axis = dict(min=-180, max=180, bins=bins, periodic=True)
    counts = np.histogram2d(angles[:, 1], angles[:, 0], bins=np.linspace(-180, 180, bins + 1))[0]
    cells = [dict(count=int(c), probability=float(c / len(angles))) for c in counts.ravel()]
    return dict(
        schema="particle-landscape/1",
        sha256=meta["csv_sha256"],
        metadata=meta,
        surface=dict(x=axis, y=axis, count=len(angles), cells=cells),
    )


class LandscapeDemoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root / "landscape.json"
        self.meta = json.loads((SAMPLE / "rotors.csv.json").read_bytes())

    def test_signed_geometry_and_periodic_seams(self):
        angles = np.array([[0, -90], [90, 0], [180, -180], [-179.75, 179.75], [-45, 135], [360, -270]])
        xyz = demo._coordinates(angles)
        self.assertLess(demo._geometry(xyz, angles), 1e-10)
        with self.assertRaisesRegex(ValueError, "signed"):
            demo._geometry(xyz, -angles)
        xyz[0, 3, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "bond lengths"):
            demo._geometry(xyz, angles)

    def test_bundled_provenance_and_conditional_mass(self):
        csv = SAMPLE / "rotors.csv.gz"
        self.assertEqual(csv.read_bytes()[4:8], bytes(4))
        self.assertEqual(
            hashlib.sha256(gzip.decompress(csv.read_bytes())).hexdigest(), self.meta["csv_sha256"]
        )
        pdb = demo._sha(SAMPLE / "rotors.pdb")
        xtc = demo._sha(SAMPLE / "rotors.xtc")
        self.assertTrue(demo.is_bundled_pair(pdb, xtc))
        self.assertEqual((pdb, xtc), (self.meta["topology_sha256"], self.meta["trajectory_sha256"]))
        samples = np.loadtxt(csv, skiprows=1, delimiter=",")
        self.assertEqual(samples.shape, (36_000, 5))
        self.assertEqual(self.meta["time_kind"], "index")
        np.testing.assert_array_equal(samples[:, 0], samples[:, 1])
        np.testing.assert_array_equal(samples[:, 4], np.ones(len(samples)))
        doc = _profile(self.meta, samples[:, 2:4])
        doc["regions"] = dict(
            a=dict(x_start=33, x_end=2, y_start=33, y_end=2),
            b=dict(x_start=21, x_end=26, y_start=21, y_end=26),
        )
        self.profile.write_text(json.dumps(doc))
        result = demo.check(self.profile)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["total_variation"], 0.0607523381056184)
        p = np.array(result["expected_probability"]).reshape(36, 36)
        self.assertAlmostEqual(p.sum(), 1.0)
        # Direct summation of two joint equilibrium regions, one wrapping both seams.
        seam = [33, 34, 35, 0, 1, 2]
        self.assertAlmostEqual(p[np.ix_(seam, seam)].sum(), 0.1769648049612443)
        self.assertAlmostEqual(p[21:27, 21:27].sum(), 0.1327196764642596)
        self.assertAlmostEqual(result["regions"]["expected_a"], 0.1769648049612443)
        self.assertAlmostEqual(result["regions"]["expected_b"], 0.1327196764642596)
        self.assertAlmostEqual(result["regions"]["measured_delta_f_kbt"], np.log(6465 / 4641))
        out = self.root / "check.json"
        with self.assertRaises(SystemExit) as exc:
            demo.main(["check", "--profile", str(self.profile), "--output", str(out), "--max-tv", "0.02"])
        self.assertEqual(exc.exception.code, 1)
        self.assertFalse(json.loads(out.read_bytes())["passed"])

    def test_invalid_identity_grid_or_replay(self):
        samples = demo._draw(1729, 36_000)
        doc = _profile(self.meta, samples[:, ::-1])
        self.profile.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "replay"):
            demo.check(self.profile)
        doc["surface"]["x"]["min"] = 0
        self.profile.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "period"):
            demo.check(self.profile)
        doc["metadata"]["x"]["atoms"] = [5, 4, 3, 2]
        self.profile.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "dihedral"):
            demo.check(self.profile)
        with self.assertRaisesRegex(ValueError, "seed"):
            demo._draw(-1, 1000)
        with self.assertRaisesRegex(ValueError, "independent"):
            demo._draw(42, 999)

    @unittest.skipUnless(HAVE_READERS, "install MDAnalysis and MDTraj")
    def test_new_ensemble_roundtrip_and_non_overwrite(self):
        bundle = self.root / "other"
        meta = demo.generate(bundle, seed=233, frames=2000)
        self.assertEqual(meta["benchmark"]["seed"], 233)
        self.assertLess(meta["benchmark"]["max_csv_error_deg"], 0.001)
        samples = np.loadtxt(bundle / "rotors.csv", skiprows=1, delimiter=",")
        self.profile.write_text(json.dumps(_profile(meta, samples[:, 2:4], bins=9)))
        self.assertTrue(demo.check(self.profile, max_tv=0.20)["passed"])
        with self.assertRaises(FileExistsError):
            demo.generate(bundle)
