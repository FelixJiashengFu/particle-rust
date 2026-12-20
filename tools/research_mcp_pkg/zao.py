"""ZAO conformer bundle adapter and energy/embedding parsers."""

from __future__ import annotations

import csv
import math
import os
from typing import Any

from research_mcp_pkg.io import (
    COLUMN_RE,
    MAX_CSV,
    MAX_JSON,
    _bundle,
    _json,
    _opt_str,
    _read,
    _require,
    _unavailable,
)


def _zao_opt_int(raw: dict[str, Any], key: str, *, minimum: int = 0, maximum: int = 2**64 - 1) -> int | None:
    val = raw.get(key)
    if val is None:
        return None
    _require(type(val) is int and minimum <= val <= maximum)
    return val


def _project_zao_molecule(raw: Any) -> dict[str, Any]:
    _require(isinstance(raw, dict) and raw.get("schema") == "particle-dance/zao-1")
    canonical = raw.get("canonical")
    _require(isinstance(canonical, str) and 1 <= len(canonical) <= 4096)
    method = raw.get("method")
    _require(method is None or method in ("MMFF94s", "UFF"))
    coords = raw.get("coordinates")
    _require(coords is None or coords == "angstrom")
    energy_unit = raw.get("energy_unit")
    _require(energy_unit is None or energy_unit == "kcal/mol")
    return dict(
        schema="particle-dance/zao-1",
        version=_opt_str(raw.get("version"), 64),
        source=_opt_str(raw.get("source"), 64),
        smiles=_opt_str(raw.get("smiles"), 2048),
        canonical=canonical,
        atoms=_zao_opt_int(raw, "atoms", minimum=1, maximum=100_000),
        requested=_zao_opt_int(raw, "requested", minimum=1, maximum=100),
        conformers=_zao_opt_int(raw, "conformers", minimum=1, maximum=99),
        coordinates=coords,
        method=method,
        energy_unit=energy_unit,
        seed=_zao_opt_int(raw, "seed", minimum=0),
        unspecified_stereo=_zao_opt_int(raw, "unspecified_stereo", minimum=0, maximum=100_000),
        embedding_dimensions=_zao_opt_int(raw, "embedding_dimensions", minimum=1, maximum=65_536),
        embedding_input=_opt_str(raw.get("embedding_input"), 128),
    )


def _parse_zao_bool(raw_val: str) -> bool:
    lowered = raw_val.strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    raise ValueError("invalid boolean value in energies.csv")


def _parse_zao_energies(directory: int, expected_count: int | None) -> list[dict[str, Any]]:
    rows = []
    with _read(directory, "energies.csv", MAX_CSV) as src:
        reader = csv.reader(src, strict=True)
        header = tuple(next(reader, ()))
        _require(header == ("conformer", "energy_kcal_mol", "relative_kcal_mol", "converged"))
        for expected_idx, record in enumerate(reader, start=1):
            _require(len(record) == 4 and all(len(v) <= 64 for v in record))
            _require(record[0].isascii() and record[0].isdigit())
            conf_id = int(record[0])
            _require(conf_id == expected_idx)
            energy = float(record[1])
            rel = float(record[2])
            _require(math.isfinite(energy) and math.isfinite(rel) and rel >= 0.0)
            rows.append(
                dict(
                    conformer=conf_id,
                    energy_kcal_mol=energy,
                    relative_kcal_mol=rel,
                    converged=_parse_zao_bool(record[3]),
                )
            )
    _require(len(rows) >= 1)
    if expected_count is not None:
        _require(len(rows) == expected_count)
    return rows


def _parse_zao_embedding_meta(directory: int) -> dict[str, Any]:
    try:
        os.stat("embedding.csv", dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return dict(available=False, dimensions=None)
    count = 0
    with _read(directory, "embedding.csv", MAX_CSV) as src:
        reader = csv.reader(src, strict=True)
        header = tuple(next(reader, ()))
        _require(header == ("dimension", "value"))
        for record in reader:
            _require(len(record) == 2 and all(len(v) <= 64 for v in record))
            _require(COLUMN_RE.fullmatch(record[0]))
            val = float(record[1])
            _require(math.isfinite(val))
            count += 1
    _require(count >= 1)
    return dict(available=True, dimensions=count)


def zao_conformer_summary_data(root: int, study: str) -> dict[str, Any]:
    with _bundle(root, study) as (directory, meta):
        kind = meta["study_kind"]
        if kind != "zao":
            return _unavailable(
                study,
                kind,
                "not_applicable",
                "zao_conformer_summary is only available for zao conformer bundles.",
                molecule=None,
                conformers=[],
                embedding=None,
            )
        molecule = _project_zao_molecule(_json(directory, "molecule.json", MAX_JSON))
        conformers = _parse_zao_energies(directory, molecule.get("conformers"))
        embedding = _parse_zao_embedding_meta(directory)
        if molecule.get("embedding_dimensions") is not None:
            _require(embedding["available"] and embedding["dimensions"] == molecule["embedding_dimensions"])
        return dict(
            study=study,
            study_kind="zao",
            units=meta.get("units"),
            length_unit=meta.get("length_unit"),
            energy_unit=meta.get("energy_unit"),
            molecule=molecule,
            conformers=conformers,
            embedding=embedding,
        )
