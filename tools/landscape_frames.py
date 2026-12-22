"""Recover A/B representative PDB snapshots from the original, hash-matched trajectory.

Coordinates are stored as observed, without unwrapping or alignment. PDB atom
and connectivity records are retained. Cell records are supplied only for a
checked orthorhombic PBC analysis. Exact CV values refer to the source frame,
before rounding Cartesian coordinates to 0.001 angstrom for PDB.
"""

import argparse
import hashlib
import json
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from landscape_cv import Axis, measure, open_trajectory, read_chunk

MAX_BYTES = 128 * 1024**2


def _read(path):
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("expected a regular PDB or landscape file up to 128 MiB")
    return path.read_bytes()


def _topology(topology, meta):
    from MDAnalysis.topology.PDBParser import PDBParser

    if topology.suffix.lower() != ".pdb":
        raise ValueError("expected the original PDB topology")
    raw = _read(topology)
    if hashlib.sha256(raw).hexdigest() != meta["topology_sha256"]:
        raise ValueError("topology hash mismatch")
    lines = raw.decode("ascii").splitlines()
    if sum(line[:6].strip() == "MODEL" for line in lines) > 1:
        raise ValueError("expected a single-model PDB topology")
    atom_lines = [line for line in lines if line[:6] in ("ATOM  ", "HETATM")]
    if len(atom_lines) != meta["atoms"] or not 1 <= len(atom_lines) <= 99_999:
        raise ValueError("expected 1..99999 atoms matching the original PDB order")
    if any(len(row) < 54 or row[16] != " " for row in atom_lines):
        raise ValueError("incomplete or alternate atom records")
    with PDBParser(str(topology)) as parser:
        if parser.parse().n_atoms != len(atom_lines):
            raise ValueError("ambiguous PDB topology")
    return lines


def _selection(doc):
    meta = doc["metadata"]
    selected = doc["selection"]
    if doc["schema"] != "particle-landscape/1" or meta["schema"] != "particle-landscape-input/1":
        raise ValueError("expected native landscape and CSV provenance")
    if doc["sha256"] != meta["csv_sha256"] or meta["weights"] != "uniform" or type(meta["pbc"]) is not bool:
        raise ValueError("expected matching particle-cv metadata")
    grid = (meta["start"], meta["stop"], meta["stride"])
    if not all(type(i) is int for i in grid) or not (
        0 <= grid[0] < grid[1] <= meta["trajectory_frames"] and grid[2] > 0
    ):
        raise ValueError("invalid trajectory frame range")
    frames = range(*grid)
    i, j = selected["first_row"], selected["last_row"]
    if not (type(i) is int and type(j) is int and 0 <= i < j < len(frames)):
        raise ValueError("selection rows outside trajectory frame range")
    if (selected["first_frame"], selected["last_frame"], selected["stride"]) != (
        frames[i],
        frames[j],
        frames.step,
    ):
        raise ValueError("analysis frame grid mismatch")
    if len(frames) != meta["frames"] or j - i + 1 != doc["surface"]["count"]:
        raise ValueError("analysis frame count mismatch")
    return frames[i : j + 1]


def _representative(regions, name, selection):
    if not regions:
        raise ValueError("compare regions A and B before exporting frames")
    frame = regions["frames"][name]
    row = regions["comparison"][name]["representative"]
    if type(row) is not int or type(frame) is not int or not 0 <= row < len(selection):
        raise ValueError(f"region {name.upper()} lacks a valid representative")
    if selection[row] != frame:
        raise ValueError("representative row does not map to the recorded trajectory frame")
    return frame


def _bin(value, grid):
    lo, hi, n = grid["min"], grid["max"], grid["bins"]
    if type(n) is not int or not 2 <= n <= 512 or not math.isfinite(hi - lo) or hi <= lo:
        raise ValueError("invalid landscape grid")
    if grid["periodic"]:
        if not math.isclose(hi - lo, 360.0, rel_tol=0, abs_tol=1e-10):
            raise ValueError("expected a full angular period")
        if not lo <= value < hi:
            value = lo + (value - lo) % (hi - lo)
    elif not lo <= value <= hi:
        raise ValueError("frame coordinate outside the landscape grid")
    return int(np.searchsorted(lo + np.arange(1, n) * ((hi - lo) / n), value, side="right"))


def _coordinate(doc, region, key, xyz, box):
    spec = doc["metadata"][key]
    axis = Axis.parse(",".join(map(str, spec["atoms"])))
    if max(axis.atoms) > xyz.shape[1]:
        raise ValueError("atom index exceeds topology")
    info = axis.metadata()
    if any(spec[k] != info[k] for k in ("kind", "unit", "periodic")):
        raise ValueError("inconsistent coordinate metadata")
    grid = doc["surface"][key]
    if grid["periodic"] is not info["periodic"]:
        raise ValueError("periodicity mismatch")
    value = float(measure(axis.kind, xyz[:, np.array(axis.atoms) - 1, :], box)[0])
    if not math.isfinite(value):
        raise ValueError("undefined frame coordinate")
    if axis.kind == "dihedral":
        value = (value + 180) % 360 - 180
    i = _bin(value, grid)
    a, b = region[key + "_start"], region[key + "_end"]
    if not (type(a) is int and type(b) is int and 0 <= a < grid["bins"] and 0 <= b < grid["bins"]):
        raise ValueError("invalid region extent")
    inside = a <= i <= b if a <= b else grid["periodic"] and (i >= a or i <= b)
    if not inside:
        raise ValueError("recomputed coordinate outside recorded region")
    return value


def _pdb(lines, xyz, box, frame):
    records = [f"REMARK   1 PARTICLE/DANCE REPRESENTATIVE FRAME {frame} (ZERO BASED)"]
    if box is not None:
        lengths = "".join(f"{n:9.3f}" for n in 10 * box[0])
        if len(lengths) != 27:
            raise ValueError("periodic cell exceeds PDB field width")
        records.append(f"CRYST1{lengths}  90.00  90.00  90.00 P 1           1")
    index = 0
    for line in lines:
        if line[:6] in ("ATOM  ", "HETATM"):
            pos = "".join(f"{v:8.3f}" for v in 10 * xyz[0, index])
            if len(pos) != 24:
                raise ValueError("coordinate exceeds PDB field width")
            records.append(line[:30] + pos + line[54:])
            index += 1
        elif line[:6].strip() in ("TER", "CONECT"):
            records.append(line)
    return ("\n".join(records) + "\nEND\n").encode("ascii")


def _snapshot(doc, lines, name, selection, reader, dcd, stage):
    meta = doc["metadata"]
    frame = _representative(doc["regions"], name, selection)
    frames = range(frame, frame + 1)
    atoms = list(range(reader.n_atoms))
    raw, _ = read_chunk(reader, dcd, frames, atoms, False)
    xyz, box = read_chunk(reader, dcd, frames, atoms, True) if meta["pbc"] else (raw, None)
    xy = {key: _coordinate(doc, doc["regions"][name], key, xyz, box) for key in ("x", "y")}
    payload = _pdb(lines, raw, box, frame)
    filename = f"{name.upper()}.pdb"
    (stage / filename).write_bytes(payload)
    return dict(frame=frame, **xy, pdb=filename, sha256=hashlib.sha256(payload).hexdigest())


def export_frames(topology: Path, trajectory: Path, profile: Path, out: Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError("choose a new output directory")
    raw = _read(profile)
    doc = json.loads(raw)
    selection = _selection(doc)
    meta = doc["metadata"]
    lines = _topology(topology, meta)
    if not trajectory.is_file():
        raise ValueError("expected the original trajectory file")
    original = trajectory.stat()
    with trajectory.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["trajectory_sha256"]:
            raise ValueError("trajectory hash mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "frames"
        stage.mkdir()
        with open_trajectory(trajectory) as (reader, dcd):
            if reader.n_atoms != meta["atoms"] or len(reader) != meta["trajectory_frames"]:
                raise ValueError("trajectory size mismatch")
            frames = {name: _snapshot(doc, lines, name, selection, reader, dcd, stage) for name in ("a", "b")}
        current = trajectory.stat()
        if (current.st_ino, current.st_size, current.st_mtime_ns) != (
            original.st_ino,
            original.st_size,
            original.st_mtime_ns,
        ):
            raise ValueError("trajectory changed during extraction")
        report = dict(
            schema="particle-landscape-frames/1",
            profile_sha256=hashlib.sha256(raw).hexdigest(),
            topology_sha256=meta["topology_sha256"],
            trajectory_sha256=meta["trajectory_sha256"],
            csv_sha256=doc["sha256"],
            mdanalysis_version=version("MDAnalysis"),
            pbc=meta["pbc"],
            time_kind=meta.get("time_kind", "user-specified spacing"),
            frame_ps=meta["frame_ps"],
            x=meta["x"],
            y=meta["y"],
            frames=frames,
            note="Original zero-based frames. Raw PDB coordinates rounded to 0.001 angstrom. CV values use original precision. No unwrapping or alignment.",
        )
        (stage / "frames.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
        stage.rename(out)
    return report


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("topology", "trajectory", "profile", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    try:
        export_frames(**vars(cli.parse_args(argv)))
    except (
        OSError,
        ValueError,
        ImportError,
        ArithmeticError,
        EOFError,
        RuntimeError,
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
