import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import _paths  # noqa: F401
from qm_orbitals import calculate, command, fields, geometry, reference, solve, viewer


class OrbitalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        xyz = root / "hydrogen.xyz"
        xyz.write_text("2\nH2\nH 0 0 -0.37\nH 0 0 0.37\n")
        self.args = command().parse_args(
            [str(xyz), "--basis", "sto-3g", "--grid", "51", "--out", str(root / "fields")]
        )

    def test_reject_spin_bad_grid_and_existing_path(self):
        for key, value in [
            ("multiplicity", 3),
            ("grid", 1),
            ("density_iso", float("nan")),
            ("out", self.args.input),
        ]:
            old = getattr(self.args, key)
            setattr(self.args, key, value)
            with self.assertRaises(ValueError):
                calculate(self.args)
            setattr(self.args, key, old)

    @unittest.skipUnless(find_spec("pyscf"), "install PySCF")
    def test_cube_round_trip_density_and_phase(self):
        from pyscf.tools.cubegen import Cube

        report = calculate(self.args)
        self.assertAlmostEqual(report["grid_electron_sum"], 2, delta=5e-4)
        for value in report["integrated_orbital_norms"].values():
            self.assertAlmostEqual(value, 1, delta=0.001)
        ids, syms, xyz = geometry(self.args)
        cube = Cube(reference(self.args, syms, xyz).mol)
        d, h, lumo = [cube.read(str(self.args.out / f"{name}.cube")) for name in ("density", "homo", "lumo")]
        self.assertEqual(d.shape, (51, 51, 51))
        np.testing.assert_allclose(d, 2 * h * h, rtol=3e-5)
        np.testing.assert_allclose(lumo, -lumo[:, :, ::-1], atol=1e-8)
        self.assertEqual(report["ids"], ids)

    @unittest.skipUnless(
        all(find_spec(k) for k in ["pyscf", "plotly", "skimage"]), "install the optional viewer dependencies"
    )
    def test_surface_selection_and_offline_html(self):
        self.args.html = True
        report = calculate(self.args)
        html = (self.args.out / "viewer.html").read_text(encoding="utf-8")
        self.assertIn("Plotly.newPlot", html)
        self.assertNotIn('<script src="https://cdn.plot.ly', html)
        _, syms, xyz = geometry(self.args)
        cube, data, _ = fields(solve(reference(self.args, syms, xyz)), 51, 5)
        fig = viewer(cube, data, report)
        buttons = fig.layout.updatemenus[0].buttons
        self.assertEqual([b.label for b in buttons], ["Density", "HOMO", "LUMO"])
        # Nuclei stay visible. Both signs of the antibonding orbital are present.
        self.assertEqual([sum(b.args[0]["visible"]) for b in buttons], [2, 2, 3])
        report["orbital_iso"] = 1e6
        with self.assertRaisesRegex(ValueError, "absent"):
            viewer(cube, data, report)


if __name__ == "__main__":
    unittest.main()
