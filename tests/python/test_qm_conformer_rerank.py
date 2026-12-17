"""Unit tests for batch QM conformer re-ranking of verified ZAO bundles."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import _paths  # noqa: F401
import qm_conformer_rerank
from research import _seal


def _make_verified_zao_bundle(root: Path, name: str = "zao-aspirin") -> Path:
    bundle = root / name
    bundle.mkdir()
    geometries = [
        (1, 0.74, 10.0, 0.0),
        (2, 0.82, 10.6, 0.6),
        (3, 0.90, 12.1, 2.1),
    ]
    energies_lines = ["conformer,energy_kcal_mol,relative_kcal_mol,converged"]
    sdf_parts = []
    for idx, dist, energy, rel in geometries:
        (bundle / f"conformer-{idx:02d}.xyz").write_text(
            f"2\nH2 conformer {idx}\nH 0.0 0.0 0.0\nH 0.0 0.0 {dist}\n",
            encoding="utf-8",
        )
        energies_lines.append(f"{idx},{energy},{rel},true")
        sdf_parts.append(f"h2-{idx}\n$$$$\n")
    (bundle / "energies.csv").write_text("\n".join(energies_lines) + "\n", encoding="utf-8")
    (bundle / "ensemble.sdf").write_text("".join(sdf_parts), encoding="utf-8")
    (bundle / "molecule.json").write_text(
        json.dumps(
            {
                "schema": "particle-dance/zao-1",
                "version": "0.12.1",
                "source": "ZAO Workbench",
                "smiles": "[H][H]",
                "canonical": "[H][H]",
                "atoms": 2,
                "requested": 6,
                "conformers": 3,
                "coordinates": "angstrom",
                "method": "MMFF94s",
                "energy_unit": "kcal/mol",
                "seed": 42,
                "unspecified_stereo": 0,
                "embedding_dimensions": None,
                "embedding_input": None,
            }
        ),
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "hive-study/2",
                "study_kind": "zao",
                "name": "Particle/Dance · ZAO Workbench",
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
    _seal(bundle, name="ZAO test", description="Verified ZAO bundle")
    return bundle


class FakeEngine:
    def __init__(self, args):
        self.args = args
        self.info = {"device": args.device, "density_fit": args.density_fit}
        self.calls = 0

    def point(self, symbols, xyz):
        self.calls += 1
        dist = float(np.linalg.norm(xyz[1] - xyz[0]))
        # Deliberately invert FF rank: conformer 2 (0.82 A) is lowest in QM, then 1 (0.74 A), then 3 (0.90 A).
        energies = {
            0.74: -1.1160,
            0.82: -1.1180,
            0.90: -1.1120,
        }
        key = min(energies, key=lambda k: abs(k - dist))
        forces = np.zeros_like(xyz)
        forces[1, 2] = 0.01 * self.calls
        return energies[key], forces


class QmConformerRerankTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bundle = _make_verified_zao_bundle(self.root)

    def test_rerank_writes_json_csv_rank_deltas_and_boltzmann_weights(self):
        out_dir = self.root / "rerank-out"
        args = qm_conformer_rerank.command().parse_args(
            [str(self.bundle), "--out", str(out_dir), "--method", "hf", "--basis", "sto-3g"]
        )
        with patch.object(qm_conformer_rerank, "Engine", FakeEngine):
            report = qm_conformer_rerank.calculate(args)

        self.assertEqual(report["schema"], "hive-qm-rerank/1")
        self.assertEqual(report["conformer_count"], 3)
        self.assertEqual(report["lowest_ff_conformer"], 1)
        self.assertEqual(report["lowest_qm_conformer"], 2)
        self.assertEqual([r["conformer"] for r in report["conformers"]], [2, 1, 3])
        self.assertEqual([r["qm_rank"] for r in report["conformers"]], [1, 2, 3])
        self.assertEqual([r["ff_rank"] for r in report["conformers"]], [2, 1, 3])
        self.assertEqual([r["rank_delta"] for r in report["conformers"]], [-1, 1, 0])

        weights = [r["boltzmann_weight"] for r in report["conformers"]]
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])
        self.assertAlmostEqual(report["conformers"][0]["qm_relative_kcal_mol"], 0.0, places=12)
        self.assertAlmostEqual(
            report["conformers"][1]["qm_relative_kcal_mol"],
            0.002 * qm_conformer_rerank.HARTREE_TO_KCAL_MOL,
            places=8,
        )

        # Verify published files on disk
        json_doc = json.loads((out_dir / "qm_rerank.json").read_text(encoding="utf-8"))
        self.assertEqual(json_doc["lowest_qm_conformer"], 2)
        with (out_dir / "qm_energies.csv").open("r", encoding="utf-8", newline="") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), 3)
        self.assertEqual([int(r["conformer"]) for r in rows], [2, 1, 3])
        self.assertEqual([int(r["rank_delta"]) for r in rows], [-1, 1, 0])

        # Refuses to overwrite existing output directory
        with patch.object(qm_conformer_rerank, "Engine", FakeEngine):
            with self.assertRaisesRegex(ValueError, "fresh"):
                qm_conformer_rerank.calculate(args)

    def test_rejects_tampered_bundle_and_invalid_temperature(self):
        out_dir = self.root / "bad-temp"
        bad_temp = qm_conformer_rerank.command().parse_args(
            [str(self.bundle), "--out", str(out_dir), "--temperature", "0"]
        )
        with self.assertRaisesRegex(ValueError, "temperature"):
            qm_conformer_rerank.calculate(bad_temp)
        self.assertFalse(out_dir.exists())

        (self.bundle / "conformer-01.xyz").write_text("tampered\n", encoding="utf-8")
        args = qm_conformer_rerank.command().parse_args([str(self.bundle), "--out", str(out_dir)])
        with patch.object(qm_conformer_rerank, "Engine", FakeEngine):
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                qm_conformer_rerank.calculate(args)
        self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
