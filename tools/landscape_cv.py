"""Export two checked coordinates from a PDB topology and DCD, XTC or TRR trajectory.

Use 1-based atom positions in PDB file order, independent of PDB serial numbers.
Two indices specify distance (nm), three an angle (degrees), four a signed
dihedral (degrees in [-180,180)). Time is the input frame index times --frame-ps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from umbrella_windows import new_file

CHUNK = 1024
MAX_FRAMES = 1_000_000
MAX_BYTES = 128 * 1024**2
TOLERANCES = {"distance": 1e-5, "angle": 0.03, "dihedral": 0.03}


@dataclass
class Axis:
    atoms: tuple[int, ...]
    kind: str
    error: float = 0.0

    @classmethod
    def parse(cls, text: str) -> Axis:
        if not re.fullmatch(r"[1-9][0-9]*(,[1-9][0-9]*){1,3}", text):
            raise ValueError("use 2, 3 or 4 comma-separated positive atom indices, e.g. 1,2,3")
        atoms = tuple(map(int, text.split(",")))
        if len(set(atoms)) != len(atoms):
            raise ValueError("each coordinate requires distinct atom indices")
        return cls(atoms, {2: "distance", 3: "angle", 4: "dihedral"}[len(atoms)])

    def metadata(self) -> dict:
        return dict(
            label=f"{self.kind.title()} {'-'.join(map(str, self.atoms))}",
            kind=self.kind,
            atoms=list(self.atoms),
            unit="nm" if self.kind == "distance" else "deg",
            periodic=self.kind == "dihedral",
            max_abs_error=self.error,
            tolerance=TOLERANCES[self.kind],
        )


def _fingerprint(path: Path) -> os.stat_result:
    if not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    return path.stat()


def _digest(path: Path, before: os.stat_result) -> str:
    with path.open("rb") as data:
        digest = hashlib.file_digest(data, "sha256").hexdigest()
    after = path.stat()
    if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"source file changed during analysis: {path}")
    return digest


def _topology(path: Path) -> Any:
    from MDAnalysis.topology.PDBParser import PDBParser

    if path.suffix.lower() != ".pdb" or path.stat().st_size > MAX_BYTES:
        raise ValueError("expected a PDB topology up to 128 MiB")
    atoms = models = 0
    with path.open("rb") as records:
        for line in records:
            if line[:6].strip() == b"MODEL":
                models += 1
            if line[:6] in (b"ATOM  ", b"HETATM"):
                atoms += 1
    if not atoms or models > 1:
        raise ValueError("expected a PDB topology with a single model")
    with PDBParser(str(path)) as parser:
        topology = parser.parse()
    if topology.n_atoms != atoms:
        raise ValueError("ambiguous PDB atom order")
    if any(topology.altLocs.values):
        raise ValueError("resolve alternate locations before assigning atom indices")
    return topology


@contextmanager
def open_trajectory(path: Path) -> Iterator[tuple[Any, bool]]:
    """Yield a context-managed MDAnalysis reader and whether it uses DCD coordinates."""
    from MDAnalysis.coordinates.DCD import DCDReader
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    ext = path.suffix.lower()
    if ext == ".dcd":
        with DCDReader(str(path)) as dcd:
            yield dcd, True
    elif ext in (".trr", ".xtc"):
        # Keep offsets in memory. The standard XDR readers cache next to the user's source files.
        reader = TRRFile if ext == ".trr" else XTCFile
        with reader(str(path)) as xdr:
            yield xdr, False
    else:
        raise ValueError("expected a .dcd, .xtc or .trr trajectory")


def _box(frame: Any, dcd: bool) -> np.ndarray:
    if dcd:
        dims = frame.dimensions
        if dims is None or not np.allclose(dims[3:], 90.0, rtol=0, atol=1e-5):
            raise ValueError("PBC requires orthorhombic cells in every selected DCD frame")
        lengths = np.asarray(dims[:3], dtype=float) / 10
    else:
        matrix = np.asarray(frame.box, dtype=float)
        lengths = matrix.diagonal()
        if not np.allclose(matrix, np.diag(lengths), rtol=0, atol=1e-7):
            raise ValueError("PBC requires axis-aligned orthorhombic XDR cells")
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= 0):
        raise ValueError("PBC requires finite positive box lengths")
    return lengths


def read_chunk(reader, dcd: bool, frames: range, selected: list[int], pbc: bool):
    """Return positions for zero-based atom indices and optional wrapped orthorhombic lengths in nm."""
    xyz = np.empty((len(frames), len(selected), 3))
    box = np.empty((len(frames), 3)) if pbc else None
    for i, index in enumerate(frames):
        if dcd:
            frame = reader[index]
            xyz[i] = np.asarray(frame.positions[selected], dtype=float) / 10
        else:
            if not i or frames.step != 1:
                reader.seek(index)
            frame = reader.read()
            if not getattr(frame, "hasx", True):
                raise ValueError(f"missing TRR positions in frame {index}")
            xyz[i] = frame.x[selected]
        if box is not None:
            box[i] = _box(frame, dcd)
    if not np.all(np.isfinite(xyz)):
        raise ValueError("non-finite selected coordinates")
    if box is not None:
        xyz %= box[:, None, :]
    return xyz, box


def _check_geometry(kind, xyz, box, frames):
    if kind == "distance":
        return
    bonds = np.diff(xyz, axis=1)
    if box is not None:
        lengths = box[:, None, :]
        bonds -= lengths * np.rint(bonds / lengths)
        if np.any(np.abs(np.abs(bonds / lengths) - 0.5) < 1e-6):
            raise ValueError("ambiguous half-box image in angular coordinate")
    norm = np.linalg.norm(bonds, axis=-1)
    bad = np.flatnonzero((norm <= 1e-7).any(axis=1))
    if len(bad):
        raise ValueError(f"undefined {kind} with coincident atoms in frame {frames[bad[0]]}")
    if kind == "dihedral":
        edges = bonds / norm[:, :, None]
        planes = np.cross(edges[:, :-1], edges[:, 1:])
        bad = np.flatnonzero((np.linalg.norm(planes, axis=2) < 1e-6).any(axis=1))
        if len(bad):
            raise ValueError(f"degenerate dihedral in frame {frames[bad[0]]}")


def measure(kind, xyz, box):
    """Measure a single CV from (frames, sites, 3) nm coordinates and optional (frames, 3) cells."""
    from MDAnalysis.lib.distances import calc_angles, calc_bonds, calc_dihedrals

    calc = {"distance": calc_bonds, "angle": calc_angles, "dihedral": calc_dihedrals}[kind]
    # These functions take a single orthorhombic cell, and lengths in this call are angstroms.
    arrays = np.moveaxis(10 * xyz, 1, 0)
    if box is None:
        result = calc(*arrays)
    elif np.all(box == box[0]):
        result = calc(*arrays, box=np.r_[10 * box[0], 90.0, 90.0, 90.0])
    else:
        cells = np.column_stack((10 * box, np.full_like(box, 90.0)))
        result = np.array([calc(*arrays[:, i], box=cell) for i, cell in enumerate(cells)])
    return result / 10 if kind == "distance" else np.rad2deg(result)


def _values(axis: Axis, frames: range, selected: list[int], xyz, box, trajectory):
    import mdtraj as md

    cols = [selected.index(a - 1) for a in axis.atoms]
    sites = xyz[:, cols, :]
    kind = axis.kind
    _check_geometry(kind, sites, box, frames)
    data = measure(kind, sites, box)
    calc = {"distance": md.compute_distances, "angle": md.compute_angles, "dihedral": md.compute_dihedrals}[
        kind
    ]
    reference = calc(trajectory, [cols], periodic=box is not None)[:, 0].astype(float)
    if kind != "distance":
        reference = np.rad2deg(reference)
    diff = data - reference
    if kind == "dihedral":
        data = (data + 180) % 360 - 180
        diff = (diff + 180) % 360 - 180
    error = np.abs(diff)
    bad = np.flatnonzero(~np.isfinite(error) | (error > TOLERANCES[kind]))
    if len(bad):
        i = bad[0]
        raise ValueError(
            f"{kind} disagreement in frame {frames[i]}: MDAnalysis {data[i]}, MDTraj {reference[i]}"
        )
    axis.error = max(axis.error, float(error.max()))
    return data


def _write(
    stream: BinaryIO, reader, dcd: bool, axes: tuple[Axis, Axis], indices: range, pbc: bool, frame_ps: float
) -> str:
    import mdtraj as md

    digest = hashlib.sha256()
    header = b"frame,time_ps,x,y,weight\n"
    stream.write(header)
    digest.update(header)
    selected = sorted({atom - 1 for axis in axes for atom in axis.atoms})
    if selected[-1] >= reader.n_atoms:
        raise ValueError("atom index exceeds topology size")
    for first in range(0, len(indices), CHUNK):
        frames = indices[first : first + CHUNK]
        xyz, box = read_chunk(reader, dcd, frames, selected, pbc)
        angles = None if box is None else np.full_like(box, 90.0)
        trajectory = md.Trajectory(xyz, topology=None, unitcell_lengths=box, unitcell_angles=angles)
        x, y = (_values(axis, frames, selected, xyz, box, trajectory) for axis in axes)
        for i, a, b in zip(frames, x, y, strict=True):
            row = f"{i},{i * frame_ps:.17g},{a:.17g},{b:.17g},1\n".encode("ascii")
            stream.write(row)
            digest.update(row)
        if stream.tell() > MAX_BYTES:
            raise ValueError("CSV exceeds 128 MiB")
    return digest.hexdigest()


def _frames(n: int, start: int, stop: int | None, stride: int, frame_ps: float) -> range:
    stop = n if stop is None else stop
    if not 0 <= start < stop <= n or stride < 1:
        raise ValueError(f"need 0 <= start < stop <= {n} and positive stride")
    indices = range(start, stop, stride)
    if not 2 <= len(indices) <= MAX_FRAMES:
        raise ValueError("select 2 to 1,000,000 frames")
    if frame_ps <= 0 or not math.isfinite(indices[-1] * frame_ps):
        raise ValueError("--frame-ps must be positive and yield finite times")
    return indices


def export_cv(
    *,
    topology: Path,
    trajectory: Path,
    x: str,
    y: str,
    frame_ps: float,
    output: Path,
    pbc: bool = False,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
) -> dict:
    """Use the same selected positions in both engines. All samples have unit weight."""
    from landscape_demo import SOURCE, X, Y, is_bundled_pair

    axes = (Axis.parse(x), Axis.parse(y))
    pdb, source = _fingerprint(topology), _fingerprint(trajectory)
    top = _topology(topology)
    with new_file(output) as stream, new_file(Path(f"{output}.json")) as sidecar:
        with open_trajectory(trajectory) as (reader, dcd):
            if reader.n_atoms != top.n_atoms:
                raise ValueError("topology and trajectory atom counts differ")
            n = len(reader)
            indices = _frames(n, start, stop, stride, frame_ps)
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                csv_sha256 = _write(stream, reader, dcd, axes, indices, pbc, frame_ps)
        stream.flush()
        report = dict(
            schema="particle-landscape-input/1",
            csv_sha256=csv_sha256,
            source=trajectory.name,
            topology=topology.name,
            topology_sha256=_digest(topology, pdb),
            trajectory_sha256=_digest(trajectory, source),
            atoms=top.n_atoms,
            atom_order="1-based PDB atom order. Verify correspondence with the trajectory.",
            x=axes[0].metadata(),
            y=axes[1].metadata(),
            frames=len(indices),
            trajectory_frames=n,
            start=indices.start,
            stop=indices.stop,
            stride=indices.step,
            first_frame=indices[0],
            last_frame=indices[-1],
            frame_ps=frame_ps,
            time_kind="ps",
            time_origin="trajectory frame 0",
            time_method="original frame index times user-provided frame_ps",
            pbc=pbc,
            weights="uniform",
            mdanalysis_version=version("MDAnalysis"),
            mdtraj_version=version("mdtraj"),
            numpy_version=np.__version__,
        )
        if is_bundled_pair(report["topology_sha256"], report["trajectory_sha256"]):
            report.update(
                time_kind="index",
                time_origin="first independent draw",
                time_method="Frame index scaled by the supplied interval. No physical clock or kinetics.",
            )
            if (x, y) == (X, Y) and indices == range(n):
                report["source"] = SOURCE
        sidecar.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return report


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--topology", required=True, type=Path, help="PDB in trajectory atom order")
    cli.add_argument("--trajectory", required=True, type=Path, help="DCD (angstrom), XTC or TRR (nm)")
    for axis in ("--x", "--y"):
        cli.add_argument(axis, required=True, help="comma-separated indices, e.g. 1,2,3,4")
    cli.add_argument("--frame-ps", required=True, type=float, help="ps per input frame, before stride")
    cli.add_argument("--pbc", action="store_true", help="minimum images in each orthorhombic cell")
    cli.add_argument("--start", type=int, default=0, help="first frame, zero-based (default 0)")
    cli.add_argument("--stop", type=int, help="exclusive end frame (default trajectory length)")
    cli.add_argument("--stride", type=int, default=1, help="input frames per row (default 1)")
    cli.add_argument("--output", type=Path, required=True, help="new CSV path, also writes <path>.json")
    args = cli.parse_args(argv)
    try:
        report = export_cv(**vars(args))
    except (ValueError, OSError, ImportError, EOFError, ArithmeticError, RuntimeError, IndexError) as exc:
        cli.error(str(exc))
    print(f"Wrote {report['frames']} frames to {args.output} and {args.output}.json")


if __name__ == "__main__":
    main()
