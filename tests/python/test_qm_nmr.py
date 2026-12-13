import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

import _paths  # noqa: F401
from qm_nmr import calculate, command, reference_values, summarize

WATER = Path(__file__).resolve().parents[2] / "tests/fixtures/qm-water.xyz"
HAS_NMR = find_spec("pyscf") and find_spec("pyscf.prop")


class ShieldingTests(unittest.TestCase):
    def test_tensor_and_shift(self):
        tensor = np.array([[10.0, 2, 0], [-2, 20, 0], [0, 0, 30]])
        site = summarize(8, "H", tensor, {"H": 30})
        self.assertEqual(site["principal_ppm"], [10, 20, 30])
        self.assertEqual(site["isotropic_ppm"], 20)
        self.assertEqual(site["span_ppm"], 20)
        self.assertAlmostEqual(site["shift_ppm"], 10 / (1 - 30e-6))
        self.assertIsNone(summarize(8, "H", tensor, {"C": 30})["shift_ppm"])

    def test_reference_by_element_and_id(self):
        ref = dict(
            method="hf",
            basis="sto-3g",
            gauge="GIAO",
            sites=[
                dict(id=i, element=s, isotropic_ppm=v)
                for i, s, v in [(7, "H", 31), (4, "C", 190), (9, "H", 33)]
            ],
        )
        self.assertEqual(reference_values(ref, [9, 4, 7], "hf", "sto-3g"), {"H": 32, "C": 190})
        for ids in [[7, 7], [2], []]:
            with self.assertRaises(ValueError):
                reference_values(ref, ids, "hf", "sto-3g")
        with self.assertRaises(ValueError):
            reference_values(ref, [7], "pbe", "sto-3g")

    @unittest.skipUnless(HAS_NMR, "install PySCF properties as in docs/QM-NMR.md")
    def test_water_equivalent_protons(self):
        for method in ("hf", "pbe"):
            args = command().parse_args([str(WATER), "--method", method, "--basis", "sto-3g"])
            _, h1, h2 = calculate(args)["sites"]
            self.assertAlmostEqual(h1["isotropic_ppm"], h2["isotropic_ppm"], places=5)
            if method == "hf":
                self.assertAlmostEqual(h1["isotropic_ppm"], 33.6789, delta=0.003)

    @unittest.skipUnless(HAS_NMR, "install PySCF properties as in docs/QM-NMR.md")
    def test_tms_self_reference(self):
        args = command().parse_args([str(WATER.with_name("qm-tms.xyz")), "--basis", "sto-3g"])
        tms = calculate(args)
        refs = reference_values(tms, list(range(1, 17)), "hf", "sto-3g")
        self.assertAlmostEqual(refs["C"], 244.65, delta=0.03)
        self.assertAlmostEqual(refs["H"], 33.39, delta=0.03)
        for element in refs:
            shifts = [
                summarize(s["id"], element, np.array(s["shielding_ppm"]), refs)["shift_ppm"]
                for s in tms["sites"]
                if s["element"] == element
            ]
            self.assertAlmostEqual(np.mean(shifts), 0, places=9)


if __name__ == "__main__":
    unittest.main()
