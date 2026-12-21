"""Reproducible energy studies from local files. Python 3.12+, no optional dependencies."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from energy_lab import battery, her, hydrogen, transport

MODES = {
    "hydrogen": (hydrogen, "runs", "water electrolysis and gas recovery"),
    "her": (her, "sites", "hydrogen adsorption energies from supplied electronic energies"),
    "battery": (battery, "cells", "capacity retention and first threshold detection"),
    "transport": (transport, "fits", "reduced charge transport from native lag data"),
}
# Recognize copied examples independently of filename, BOM or line endings.
EXAMPLE_SHA256 = {
    "battery": "007ab1ae0465e71ef4cc6fbbfd4eaa6d4f050bf31c01555596fd5e007bba2626",
    "her": "525474c9a1dd790d75d72320a215cb7ae38388bf2c11a17ed800ea9b8cb585bc",
    "hydrogen": "3d0626215b1821e8e2431a75d7705737f427e50bd47fc45231fa12b46a1d9155",
    "transport": "8d99bd4a7d68a7a46a0d0a1bfaf20057f134279c4dcbe4ce58b1ed2e3a4b9265",
}
MAX_BYTES = 32 * 1024 * 1024
MAX_ROWS = 200_000
OUTPUT_FILES = ("index.html", "summary.csv", "conditions.csv", "results.json")


def _read_csv(source: Path, mode: str) -> tuple[list[dict[str, str]], str, bool]:
    with source.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or b"\0" in data:
        raise ValueError("Expected UTF-8 CSV up to 32 MiB")
    text = io.StringIO(data.decode("utf-8-sig"), newline="")
    if mode == "transport":
        while True:
            pos = text.tell()
            if not text.readline().startswith("# "):
                text.seek(pos)
                break
    reader = csv.reader(text, strict=True)
    header = next(reader, [])
    module = MODES[mode][0]
    required = set(module.REQUIRED)
    if len(header) != len(set(header)) or not required <= set(header) <= required.union(module.OPTIONAL):
        raise ValueError(f"Expected unique columns {module.REQUIRED}, optional {module.OPTIONAL}")
    rows: list[dict[str, str]] = []
    for fields in reader:
        if len(fields) != len(header):
            raise ValueError(f"CSV line {reader.line_num}: expected {len(header)} fields, got {len(fields)}")
        if len(rows) >= MAX_ROWS:
            raise ValueError(f"CSV exceeds {MAX_ROWS} observations")
        rows.append(dict(zip(header, fields, strict=True)))
    normalized = text.getvalue().replace("\r\n", "\n").replace("\r", "\n").strip().encode()
    example = hashlib.sha256(normalized).hexdigest() == EXAMPLE_SHA256[mode]
    return rows, hashlib.sha256(data).hexdigest(), example


def _cell(value: Any) -> Any:
    """Keep spreadsheet formulas inert. Unmodified values are available in results.json."""
    if isinstance(value, list):
        value = " | ".join(map(str, value))
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _table(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(k for row in rows for k in row if k != "series"))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(keys)
        writer.writerows([_cell(row.get(k)) for k in keys] for row in rows)


def _report(payload: str) -> str:
    template = files("energy_lab").joinpath("report.html").read_text(encoding="utf-8")
    # Insert data last. Only static code is executable, even for HTML-like site names.
    return template.replace("__ENERGY_DATA__", payload.replace("<", "\\u003c"))


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory: Path, source: Path | None = None) -> None:
    """Verify against local checksums. A checksum file is not a digital signature."""
    check = directory / "SHA256SUMS.txt"
    for path in (check, *(directory / name for name in OUTPUT_FILES)):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe study file: {path.name}")
    expected = [f"{_digest(directory / name)}  {name}" for name in OUTPUT_FILES]
    if check.read_text(encoding="utf-8").splitlines() != expected:
        raise ValueError("Study checksum mismatch")
    if source is not None:
        result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        if _digest(source) != result["source_sha256"]:
            raise ValueError("Input checksum mismatch")


def study(
    mode: str,
    source: Path,
    out: Path,
    *,
    lang: str = "en",
    synthetic: bool = False,
    **options: Any,
) -> dict[str, Any]:
    if out.exists() or out.is_symlink():
        raise ValueError(f"Choose a new output directory: {out}")
    rows, digest, example = _read_csv(source, mode)
    module, key, _ = MODES[mode]
    result = module.analyze(rows, **options)
    result.update(
        schema="particle-energy/1",
        mode=mode,
        source_name=source.name,
        source_sha256=digest,
        input_rows=len(rows),
        options=options,
        lang=lang,
        synthetic=synthetic or example,
    )
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "study"
        stage.mkdir()
        (stage / "results.json").write_text(payload + "\n", encoding="utf-8")
        _table(stage / "summary.csv", result[key])
        groups = result["conditions"]
        if mode == "transport":
            fields = (
                "dimensions",
                "cell_measure",
                "kbt",
                "charged_particles",
                "start",
                "stop",
                "haven_ratio",
            )
            groups = [{k: result[k] for k in fields}]
        _table(stage / "conditions.csv", groups)
        (stage / "index.html").write_text(_report(payload), encoding="utf-8")
        (stage / "SHA256SUMS.txt").write_text(
            "".join(f"{_digest(stage / name)}  {name}\n" for name in OUTPUT_FILES), encoding="utf-8"
        )
        if out.exists() or out.is_symlink():
            raise ValueError(f"Output already exists: {out}")
        stage.rename(out)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="mode")
    for name, (_, _, description) in MODES.items():
        sub = commands.add_parser(name, help=description)
        sub.add_argument("source", type=Path, help="UTF-8 CSV")
        sub.add_argument("--out", required=True, type=Path, help="new report directory")
        sub.add_argument("--lang", choices=["en", "zh"], default="en")
        sub.add_argument("--synthetic", action="store_true", help="mark this as a synthetic dataset")
        if name == "hydrogen":
            sub.add_argument("--cells", type=int, default=1, help="cells in series sharing stack current")
        elif name == "battery":
            sub.add_argument("--eol-pct", type=float, default=80, help="percent of first recorded capacity")
            sub.add_argument("--project", action="store_true", help="include guarded linear scenarios")
        elif name == "transport":
            sub.add_argument("--start", type=float, required=True, help="first included lag time")
            sub.add_argument("--stop", type=float, required=True, help="last included lag time")
    check = commands.add_parser("verify", help="check report integrity and optionally the supplied CSV")
    check.add_argument("directory", type=Path)
    check.add_argument("--source", type=Path)
    commands.add_parser("gui", help="choose files and parameters in a local desktop window")
    options = vars(parser.parse_args())
    try:
        mode = options.pop("mode")
        if mode == "verify":
            verify(**options)
            print("Checksums verified")
        elif mode == "gui":
            from energy_lab.desktop import launch

            launch()
        else:
            study(mode, **options)
            print(options["out"] / "index.html")
    except (OSError, ValueError, KeyError, ArithmeticError, ImportError, csv.Error) as exc:
        parser.error(str(exc))
