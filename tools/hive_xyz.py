"""Strict reader for Particle HIVE periodic, fixed-composition trajectory analysis."""

import argparse
import csv
import gzip
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Frame:
    step: int
    time: float
    box: np.ndarray
    ids: np.ndarray
    species: np.ndarray
    vectors: dict[str, np.ndarray]

    def select(self, name):
        mask = self.species == name
        if not mask.any():
            raise ValueError(f"unknown species {name!r}, found {np.unique(self.species)}")
        return mask


def _columns(descriptor, required):
    fields = descriptor.split(":")
    if len(fields) % 3:
        raise ValueError("incomplete Properties descriptor")
    columns = {}
    width = 0
    for key, kind, size in zip(fields[::3], fields[1::3], fields[2::3]):
        size = int(size)
        if key in columns or size <= 0:
            raise ValueError(f"invalid or duplicate property {key}")
        columns[key] = (kind, size, width)
        width += size
    schema = {"id": ("I", 1), "species": ("S", 1)}
    schema.update({key: ("R", 3) for key in required})
    for key, spec in schema.items():
        if key not in columns or columns[key][:2] != spec:
            raise ValueError(f"missing or invalid property {key}")
    return width, {key: columns[key][2] for key in schema}


def _read_frame(stream, count, required):
    if count < 1:
        raise ValueError("empty frame")
    header = {}
    for token in shlex.split(stream.readline()):
        key, sep, value = token.partition("=")
        if sep:
            if key in header:
                raise ValueError(f"duplicate header field {key}")
            header[key] = value
    for key in ("Lattice", "pbc", "Step", "Time", "Properties"):
        if key not in header:
            raise ValueError(f"missing {key}")
    step, time = int(header["Step"]), float(header["Time"])
    if step < 0 or not np.isfinite(time):
        raise ValueError("invalid step or time")
    flags = header["pbc"].split()
    if flags not in (["T", "T", "F"], ["T", "T", "T"]):
        raise ValueError("expected a periodic HIVE film or bulk cell")
    dim = flags.count("T")
    lattice = np.array(header["Lattice"].split(), dtype=float).reshape(3, 3)
    box = lattice.diagonal()[:dim]
    if not np.isfinite(lattice).all() or np.any(box <= 0) or np.any(lattice != np.diag(lattice.diagonal())):
        raise ValueError("expected a positive orthorhombic cell")
    width, at = _columns(header["Properties"], required)
    rows = []
    for _ in range(count):
        row = stream.readline().split()
        if len(row) != width:
            raise ValueError(f"expected {width} columns, got {len(row)}")
        rows.append(row)
    ids = np.array([r[at["id"]] for r in rows], dtype=np.int64)
    order = ids.argsort()
    ids = ids[order]
    if ids[0] < 0 or np.any(ids[1:] == ids[:-1]):
        raise ValueError("negative or duplicate particle id")
    species = np.array([r[at["species"]] for r in rows])[order]
    vectors = {}
    for key in required:
        start = at[key]
        data = np.array([r[start : start + 3] for r in rows], dtype=float)
        if not np.isfinite(data).all() or (dim == 2 and np.any(data[:, 2] != 0)):
            raise ValueError(f"invalid {key} for {dim}D frame")
        vectors[key] = data[order, :dim]
    return Frame(step, time, box, ids, species, vectors)


def frames(path, required, start=0, stop=None):
    """Yield the inclusive Step window, aligned by explicit particle id."""
    if start < 0 or (stop is not None and stop < start):
        raise ValueError("invalid Step window")
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    previous = None
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                frame = _read_frame(stream, int(line), required)
                if previous is not None:
                    if frame.step <= previous.step or frame.time <= previous.time:
                        raise ValueError("non-increasing Step or Time")
                    if not np.array_equal(frame.box, previous.box):
                        raise ValueError("box changed")
                    if not np.array_equal(frame.ids, previous.ids) or not np.array_equal(
                        frame.species, previous.species
                    ):
                        raise ValueError("particle ids or species changed")
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"frame {number}: {exc}") from exc
            previous = frame
            if frame.step >= start and (stop is None or frame.step <= stop):
                yield frame


def lag_grid(steps, times, maximum):
    if len(times) < 2:
        raise ValueError("need at least two selected frames")
    stride = np.diff(steps)
    dt = (times[-1] - times[0]) / (len(times) - 1)
    # HIVE writes Time to eight decimal places. Require uniform steps too.
    if np.any(stride != stride[0]) or not np.allclose(np.diff(times), dt, rtol=1e-5, atol=2e-8):
        raise ValueError("uneven sampling, use --stop-step to omit a short final interval")
    if maximum is None:
        maximum = len(times) // 2
    if not 1 <= maximum < len(times):
        raise ValueError("--max-lag must be between 1 and the frame count minus one")
    return np.arange(maximum + 1) * dt


def parser(description, *, dynamic=True):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("trajectory", type=Path, help="periodic HIVE .xyz or .xyz.gz")
    cli.add_argument("--start-step", type=int, default=0, help="first Step to include")
    cli.add_argument("--stop-step", type=int, help="last Step to include")
    if dynamic:
        cli.add_argument("--max-lag", type=int, help="in frames (default: half the window)")
    return cli


def run(cli, required, analyze):
    args = cli.parse_args()
    try:
        selected = frames(args.trajectory, required, args.start_step, args.stop_step)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rows = iter(analyze(selected, args))
            first = next(rows, None)
            if first is None:
                raise ValueError("no frames in selected window")
            writer = csv.DictWriter(sys.stdout, fieldnames=list(first), lineterminator="\n")
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
    except (ValueError, OSError, EOFError, ArithmeticError) as exc:
        cli.error(str(exc))
