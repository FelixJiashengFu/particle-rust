"""Batch PySCF single-point re-ranking of conformers in a verified ZAO bundle."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.constants import N_A, R, physical_constants

from molecular_qm import StagedOutputs, load_zao_conformer, run_cli
from qm_engine import Engine, backend_options
from research import verify

HARTREE_TO_KCAL_MOL = float(physical_constants["Hartree energy"][0] * N_A / 4184.0)
R_KCAL_MOL_K = float(R / 4184.0)
CSV_FIELDS = (
    "conformer",
    "ff_rank",
    "qm_rank",
    "rank_delta",
    "ff_energy_kcal_mol",
    "ff_relative_kcal_mol",
    "ff_converged",
    "qm_energy_eh",
    "qm_energy_kcal_mol",
    "qm_relative_kcal_mol",
    "boltzmann_weight",
    "max_force_eh_per_bohr",
)


def _parse_bool(raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError(f"invalid boolean value in energies.csv: {raw!r}")


def _load_ff_energies(bundle_dir: Path, expected_count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with (bundle_dir / "energies.csv").open("r", encoding="utf-8", newline="") as src:
        reader = csv.reader(src, strict=True)
        header = tuple(next(reader, ()))
        if header != ("conformer", "energy_kcal_mol", "relative_kcal_mol", "converged"):
            raise ValueError("unexpected header in energies.csv")
        for expected_idx, record in enumerate(reader, start=1):
            if len(record) != 4 or not record[0].isascii() or not record[0].isdigit():
                raise ValueError("malformed row in energies.csv")
            conf_id = int(record[0])
            if conf_id != expected_idx:
                raise ValueError(f"expected conformer {expected_idx} in energies.csv, got {conf_id}")
            energy = float(record[1])
            rel = float(record[2])
            if not (math.isfinite(energy) and math.isfinite(rel) and rel >= 0.0):
                raise ValueError("non-finite or negative relative energy in energies.csv")
            rows.append(
                {
                    "conformer": conf_id,
                    "ff_energy_kcal_mol": energy,
                    "ff_relative_kcal_mol": rel,
                    "ff_converged": _parse_bool(record[3]),
                }
            )
    if len(rows) != expected_count:
        raise ValueError(f"energies.csv has {len(rows)} row(s), expected {expected_count}")
    return rows


def _boltzmann_weights(relative_kcal_mol: list[float], temperature_k: float) -> list[float]:
    rt = R_KCAL_MOL_K * temperature_k
    exps = np.exp(-np.asarray(relative_kcal_mol, dtype=float) / rt)
    total = float(np.sum(exps))
    if not math.isfinite(total) or total <= 0.0:
        raise RuntimeError("failed to normalize Boltzmann weights")
    return [float(val / total) for val in exps]


def _rank_rows(ff_rows: list[dict[str, Any]], qm_results: list[tuple[float, float]], temperature_k: float):
    ff_order = sorted(ff_rows, key=lambda r: (r["ff_energy_kcal_mol"], r["conformer"]))
    ff_ranks = {row["conformer"]: rank for rank, row in enumerate(ff_order, start=1)}

    combined: list[dict[str, Any]] = []
    for row, (qm_eh, max_force) in zip(ff_rows, qm_results, strict=True):
        qm_kcal = qm_eh * HARTREE_TO_KCAL_MOL
        combined.append(
            {
                **row,
                "ff_rank": ff_ranks[row["conformer"]],
                "qm_energy_eh": qm_eh,
                "qm_energy_kcal_mol": qm_kcal,
                "max_force_eh_per_bohr": max_force,
            }
        )

    min_qm_kcal = min(r["qm_energy_kcal_mol"] for r in combined)
    for row in combined:
        row["qm_relative_kcal_mol"] = row["qm_energy_kcal_mol"] - min_qm_kcal

    combined.sort(key=lambda r: (r["qm_energy_eh"], r["conformer"]))
    weights = _boltzmann_weights([r["qm_relative_kcal_mol"] for r in combined], temperature_k)
    for rank, (row, weight) in enumerate(zip(combined, weights, strict=True), start=1):
        row["qm_rank"] = rank
        row["rank_delta"] = rank - row["ff_rank"]
        row["boltzmann_weight"] = weight
    return combined


def _write_outputs(stage_dir: Path, report: dict[str, Any]) -> None:
    with (stage_dir / "qm_rerank.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (stage_dir / "qm_energies.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in report["conformers"]:
            writer.writerow({key: row[key] for key in CSV_FIELDS})


def calculate(args: argparse.Namespace) -> dict[str, Any]:
    if not math.isfinite(args.temperature) or args.temperature <= 0.0:
        raise ValueError("--temperature must be finite and positive (in Kelvin)")
    bundle_dir = Path(args.bundle)
    verify(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "hive-study/2" or manifest.get("study_kind") != "zao":
        raise ValueError("qm_conformer_rerank requires a verified ZAO hive-study/2 bundle")
    molecule = json.loads((bundle_dir / "molecule.json").read_text(encoding="utf-8"))
    count = molecule.get("conformers")
    if type(count) is not int or count < 1:
        raise ValueError("invalid conformers count in molecule.json")
    ff_rows = _load_ff_energies(bundle_dir, count)

    with StagedOutputs({"out": (args.out, "dir")}, message="choose a fresh output directory") as stage:
        engine = Engine(args)
        qm_results: list[tuple[float, float]] = []
        for conf_id in range(1, count + 1):
            _, symbols, xyz = load_zao_conformer(bundle_dir, conf_id)
            energy_eh, forces = engine.point(symbols, xyz)
            max_force = float(np.linalg.norm(forces, axis=1).max())
            qm_results.append((float(energy_eh), max_force))

        ranked = _rank_rows(ff_rows, qm_results, args.temperature)
        lowest_ff = min(ranked, key=lambda r: r["ff_rank"])["conformer"]
        report: dict[str, Any] = {
            "schema": "hive-qm-rerank/1",
            "bundle_name": bundle_dir.name,
            "canonical": molecule.get("canonical"),
            "ff_method": molecule.get("method"),
            "method": args.method,
            "basis": args.basis,
            "charge": args.charge,
            "multiplicity": args.multiplicity,
            "temperature_k": float(args.temperature),
            "backend": engine.info,
            "units": {
                "length": "angstrom",
                "qm_energy": "Eh",
                "relative_energy": "kcal/mol",
            },
            "hartree_to_kcal_mol": HARTREE_TO_KCAL_MOL,
            "conformer_count": len(ranked),
            "lowest_ff_conformer": lowest_ff,
            "lowest_qm_conformer": ranked[0]["conformer"],
            "conformers": ranked,
        }
        stage_out = stage["out"]
        assert stage_out is not None
        _write_outputs(stage_out, report)
        stage.publish()
    return report


def command() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path, help="verified ZAO conformer bundle directory")
    cli.add_argument("--out", type=Path, required=True, help="fresh output directory for QM re-ranking")
    cli.add_argument("--method", choices=("hf", "pbe", "pbe0", "b3lyp"), default="hf")
    cli.add_argument("--basis", choices=("sto-3g", "6-31g*", "def2-svp", "cc-pvdz"), default="def2-svp")
    cli.add_argument("--charge", type=int, default=0)
    cli.add_argument("--multiplicity", type=int, default=1)
    cli.add_argument("--temperature", type=float, default=298.15, help="Boltzmann temperature in Kelvin")
    return backend_options(cli)


if __name__ == "__main__":
    run_cli(command(), calculate)
