"""Strict reader for Particle/Dance periodic, fixed-composition trajectory analysis."""

import argparse
import csv
import gzip
import io
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Match Rust loader limits in crates/hive-analytics/src/export.rs and
# crates/hive-core/src/config/mod.rs.
MAX_TRAJECTORY_BYTES = 256 * 1024 * 1024
MAX_PARTICLE_COUNT = 1_000_000
MAX_LINE_BYTES = 1024 * 1024


class _CappedReader(io.BufferedIOBase):
    """Binary stream wrapper that enforces a cap on uncompressed bytes read."""

    def __init__(self, inner, max_bytes):
        self._inner = inner
        self._max_bytes = max_bytes
        self._bytes_read = 0

    @property
    def name(self) -> Any:
        return getattr(self._inner, "name", None)

    def readable(self) -> bool:
        return True

    def _read_chunk(self, size: int, reader) -> bytes:
        if self._bytes_read > self._max_bytes:
            raise ValueError(f"trajectory stream exceeds maximum allowed size of {self._max_bytes} bytes")
        remaining = self._max_bytes - self._bytes_read
        to_read = min(size, remaining + 1)
        chunk: bytes = reader(to_read)
        self._bytes_read += len(chunk)
        if self._bytes_read > self._max_bytes:
            raise ValueError(f"trajectory stream exceeds maximum allowed size of {self._max_bytes} bytes")
        return chunk

    def read1(self, size: int = -1, /) -> bytes:
        reader = getattr(self._inner, "read1", self._inner.read)
        if size is None or size < 0:
            size = io.DEFAULT_BUFFER_SIZE
        return self._read_chunk(size, reader)

    def read(self, size: int | None = -1, /) -> bytes:
        if size is None or size < 0:
            chunks = []
            while True:
                chunk = self._read_chunk(io.DEFAULT_BUFFER_SIZE, self._inner.read)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        return self._read_chunk(size, self._inner.read)

    def close(self):
        if not self.closed:
            try:
                self._inner.close()
            finally:
                super().close()


def _readline_bounded(stream, max_chars=MAX_LINE_BYTES):
    line = stream.readline(max_chars + 1)
    if len(line) > max_chars and not line.endswith("\n"):
        raise ValueError(f"line exceeds maximum length of {max_chars} characters")
    return line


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


def _read_frame(  # noqa: C901 - legacy function predating C901 gate
    stream,
    count,
    required,
    max_particles=MAX_PARTICLE_COUNT,
    max_line_bytes=MAX_LINE_BYTES,
):
    if count < 1:
        raise ValueError("empty frame")
    if count > max_particles:
        raise ValueError(f"particle count {count} exceeds maximum allowed {max_particles}")
    header = {}
    for token in shlex.split(_readline_bounded(stream, max_line_bytes)):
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
        row = _readline_bounded(stream, max_line_bytes).split()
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


def frames(  # noqa: C901 - legacy function predating C901 gate
    path,
    required,
    start=0,
    stop=None,
    max_bytes=MAX_TRAJECTORY_BYTES,
    max_particles=MAX_PARTICLE_COUNT,
    max_line_bytes=MAX_LINE_BYTES,
):
    """Yield the inclusive Step window, aligned by explicit particle id."""
    if start < 0 or (stop is not None and stop < start):
        raise ValueError("invalid Step window")
    if max_bytes < 1 or max_particles < 1 or max_line_bytes < 1:
        raise ValueError("invalid reader limits")
    previous = None
    with open(path, "rb") as raw:
        head = raw.peek(2)[:2]
        is_gzip = head == b"\x1f\x8b" or Path(path).suffix.lower() == ".gz"
        inner = gzip.GzipFile(fileobj=raw, mode="rb") if is_gzip else raw
        try:
            capped = _CappedReader(inner, max_bytes)
            with io.TextIOWrapper(capped, encoding="utf-8") as stream:
                number = 0
                while True:
                    number += 1
                    try:
                        line = _readline_bounded(stream, max_line_bytes)
                        if not line:
                            break
                        frame = _read_frame(
                            stream,
                            int(line),
                            required,
                            max_particles=max_particles,
                            max_line_bytes=max_line_bytes,
                        )
                        if previous is not None:
                            if frame.step <= previous.step or frame.time <= previous.time:
                                raise ValueError("non-increasing Step or Time")
                            if not np.array_equal(frame.box, previous.box):
                                raise ValueError(
                                    "box changed, as at constant pressure; use a run with a fixed box"
                                )
                            if not np.array_equal(frame.ids, previous.ids) or not np.array_equal(
                                frame.species, previous.species
                            ):
                                raise ValueError("particle ids or species changed")
                    except (ValueError, OverflowError) as exc:
                        raise ValueError(f"frame {number}: {exc}") from exc
                    previous = frame
                    if frame.step >= start and (stop is None or frame.step <= stop):
                        yield frame
        finally:
            if is_gzip:
                inner.close()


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
