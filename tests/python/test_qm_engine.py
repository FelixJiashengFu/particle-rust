import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _paths  # noqa: F401
from molecular_qm import geometry
from qm_engine import Engine, calculate, check_cuda_dft, command, compare

ROOT = Path(__file__).resolve().parents[2]


def args(*flags):
    return command().parse_args([str(ROOT / "tests/fixtures/qm-water.xyz"), "--basis", "sto-3g", *flags])


class EngineTests(unittest.TestCase):
    @patch("qm_engine.version", return_value="0.9.0")
    def test_guard_cuda_dft_libxc_crash(self, libxc):
        check_cuda_dft("hf", "1.9.3")
        with self.assertRaisesRegex(RuntimeError, "0.8.1"):
            check_cuda_dft("pbe", "1.9.3")
        libxc.return_value = "0.8.1"
        check_cuda_dft("pbe", "1.9.3")

    def test_cuda_never_falls_back(self):
        with patch.dict(sys.modules, {"cupy": None}):
            with self.assertRaises(ImportError):
                Engine(args("--device", "cuda"))

    def test_parity_thresholds(self):
        z = np.zeros((2, 3))
        compare(0.0, z, 1e-8, z)
        for de, df in [(1e-4, 0), (0, 1e-3), (0, np.nan)]:
            with self.assertRaises(RuntimeError):
                compare(0.0, z, de, z + df)

    @unittest.skipUnless(find_spec("pyscf"), "needs PySCF")
    def test_force_matches_energy_gradient(self):
        from pyscf.lib import param

        for flags in [[], ["--density-fit"]]:
            opts = args(*flags)
            engine = Engine(opts)
            _, symbols, x = geometry(opts)
            _, f = engine.point(symbols, x)
            dx = np.zeros_like(x)
            dx[1] = x[1] - x[0]
            dx *= 0.0001 / np.linalg.norm(dx)
            delta = engine.point(symbols, x + dx)[0] - engine.point(symbols, x - dx)[0]
            self.assertAlmostEqual(delta / 0.0002, -np.sum(f * dx) / 0.0001 / param.BOHR, places=5)

    @unittest.skipUnless(os.getenv("HIVE_TEST_CUDA") == "1", "opt in on NVIDIA hardware")
    def test_cuda(self):
        for flags in [[], ["--density-fit"], ["--density-fit", "--method", "pbe"]]:
            self.assertIn("parity", calculate(args("--device", "cuda", "--check-cpu", *flags)))


if __name__ == "__main__":
    unittest.main()
