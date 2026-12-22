"""Export an offline HIVE pair distance as PLUMED COLVAR (time in ps, d in nm).

Use stable particle IDs, not row numbers. No bias energy is inferred or applied.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from array import array
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib.metadata import version
from itertools import chain
from pathlib import Path
from typing import BinaryIO

import numpy as np

from hive_xyz import Frame, frames, parser
from umbrella_windows import MAX_SAMPLES, new_file, time_to_step


@dataclass
class _Grid:
    first: int
    stride: int = 0
    times: array[float] = field(default_factory=lambda: array("d"))

    def add(self, step: int, time_ps: float) -> None:
        count = len(self.times)
        if count >= MAX_SAMPLES:
            raise ValueError(f"more than {MAX_SAMPLES} selected frames")
        if not math.isfinite(time_ps) or time_ps < 0 or step >= 2**53:
            raise ValueError("time and step must be nonnegative and resolvable")
        if count == 1:
            self.stride = step - self.first
        if step != self.first + self.stride * count or (count and time_ps <= self.times[-1]):
            raise ValueError("need uniform increasing steps and times, try --stop-step")
        self.times.append(time_ps)

    def summary(self, ps_per_unit: float) -> dict:
        if len(self.times) < 2:
            raise ValueError("need at least two selected frames")
        last = self.first + (len(self.times) - 1) * self.stride
        # HIVE Time is printed to 8 decimals. Use the longest baseline from
        # step zero and retain the recorded timestamps in the output.
        dt = self.times[-1] / last
        if dt <= 0:
            raise ValueError("unresolvable integrator time step")
        for i, time in enumerate(self.times):
            step = self.first + i * self.stride
            tolerance = 1.01e-8 * ps_per_unit + 4 * math.ulp(time)
            if abs(time - step * dt) > tolerance or time_to_step(time, dt) != step:
                raise ValueError(f"Time must match Step * dt at step {step}, with zero time at step 0")
        return dict(
            first_step=self.first,
            last_step=last,
            stride=self.stride,
            frames=len(self.times),
            first_time_ps=self.times[0],
            last_time_ps=self.times[-1],
            dt=dt,
        )


def _indices(frame: Frame, ids: list[int]) -> list[int]:
    if len(ids) != 2 or ids[0] == ids[1] or any(not 0 <= i < 2**63 for i in ids):
        raise ValueError("need two distinct nonnegative particle IDs within i64 range")
    result = []
    for particle_id in ids:
        index = int(frame.ids.searchsorted(particle_id))
        if index == len(frame.ids) or frame.ids[index] != particle_id:
            raise ValueError(f"particle ID {particle_id} is missing from the trajectory")
        result.append(index)
    return result


def _cell(frame: Frame, scale: float) -> np.ndarray:
    lengths = frame.box * scale
    # calc_bonds casts coordinates and cell dimensions to float32 internally.
    if np.any(lengths < np.finfo(np.float32).tiny) or np.any(lengths > np.finfo(np.float32).max):
        raise ValueError("scaled box lengths outside MDAnalysis numeric range")
    # Embed a film in z=0. No displacement has a z component in this case.
    cell = np.full(6, 90.0)
    cell[:3] = lengths.max()
    cell[: len(lengths)] = lengths
    return cell


def _distance(frame: Frame, indices: list[int], cell: np.ndarray, scale: float) -> tuple[float, float]:
    from MDAnalysis.lib.distances import calc_bonds

    positions = frame.vectors["pos"][indices]
    delta = positions[1] - positions[0]
    delta -= frame.box * np.rint(delta / frame.box)
    distance = math.hypot(*delta) * scale
    xyz = np.zeros((2, 3))
    xyz[:, : len(frame.box)] = np.remainder(positions, frame.box) * scale
    reference = float(calc_bonds(xyz[0], xyz[1], box=cell, backend="serial"))
    error = abs(distance - reference)
    if not math.isfinite(error):
        raise ValueError(f"non-finite distance at step {frame.step}")
    return distance, error


def _write_colvar(
    stream: BinaryIO, selected: Iterator[Frame], ids: list[int], nm_per_unit: float, ps_per_unit: float
) -> dict:
    first = next(selected, None)
    if first is None:
        raise ValueError("no frames in selected step range")
    indices = _indices(first, ids)
    cell = _cell(first, nm_per_unit)
    # Bound the absolute error from subtracting wrapped float32 coordinates.
    tolerance = 8.0 * float(np.finfo(np.float32).eps) * float(cell[:3].max())
    grid = _Grid(first.step)
    max_error = 0.0
    header = b"#! FIELDS time d\n"
    stream.write(header)
    digest = hashlib.sha256(header)
    for frame in chain([first], selected):
        time = frame.time * ps_per_unit
        grid.add(frame.step, time)
        distance, error = _distance(frame, indices, cell, nm_per_unit)
        if error > tolerance:
            raise ValueError(f"MDAnalysis disagrees at step {frame.step} by {error:g} nm")
        max_error = max(max_error, error)
        row = f"{time:.17g} {distance:.17g}\n".encode("ascii")
        stream.write(row)
        digest.update(row)
    return dict(
        **grid.summary(ps_per_unit),
        ids=ids,
        species=first.species[indices].tolist(),
        dimensions=len(first.box),
        box_nm=cell[: len(first.box)].tolist(),
        mdanalysis_max_abs_error_nm=max_error,
        check_tolerance_nm=tolerance,
        colvar_sha256=digest.hexdigest(),
    )


def export_distance(
    trajectory: Path,
    *,
    ids: list[int],
    nm_per_unit: float,
    ps_per_unit: float,
    output: Path,
    start_step: int = 0,
    stop_step: int | None = None,
) -> dict:
    """Write a new COLVAR and .json provenance file after validating every selected frame."""
    if not all(math.isfinite(x) and x > 0 for x in (nm_per_unit, ps_per_unit)):
        raise ValueError("nm-per-unit and ps-per-unit must be finite and positive")
    if not trajectory.is_file():
        raise ValueError("expected a regular HIVE trajectory file")
    before = trajectory.stat()
    selected = frames(trajectory, ("pos",), start=start_step, stop=stop_step)
    with new_file(output) as stream, new_file(Path(f"{output}.json")) as sidecar:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            measurements = _write_colvar(stream, selected, ids, nm_per_unit, ps_per_unit)
        with trajectory.open("rb") as source:
            source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        after = trajectory.stat()
        if before.st_ino != after.st_ino or (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError("trajectory changed during analysis")
        report = dict(
            source=trajectory.name,
            source_sha256=source_sha256,
            cv="d",
            cv_unit="nm",
            time_unit="ps",
            nm_per_unit=nm_per_unit,
            ps_per_unit=ps_per_unit,
            dt_method="Last selected time in ps divided by last Step. Each timestamp checked against Step * dt.",
            numpy_version=np.__version__,
            mdanalysis_version=version("MDAnalysis"),
            method="Orthorhombic minimum image, checked with MDAnalysis calc_bonds (serial)",
            note="Offline distances only. No bias applied or inferred. Only use genuine restrained runs for WHAM.",
            **measurements,
        )
        sidecar.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return report


def main(argv: list[str] | None = None) -> None:
    cli = parser(__doc__, dynamic=False)
    cli.add_argument("--ids", nargs=2, type=int, required=True, help="two HIVE particle IDs")
    cli.add_argument("--nm-per-unit", type=float, required=True, help="nm per HIVE length unit")
    cli.add_argument("--ps-per-unit", type=float, required=True, help="ps per HIVE time unit")
    cli.add_argument("--output", type=Path, required=True, help="new COLVAR path, also writes <path>.json")
    args = cli.parse_args(argv)
    try:
        report = export_distance(**vars(args))
    except (OSError, ValueError, EOFError, ArithmeticError, ImportError, zlib.error) as exc:
        cli.error(str(exc))
    print(f"Wrote {report['frames']} distances to {args.output} and {args.output}.json")


if __name__ == "__main__":
    main()
