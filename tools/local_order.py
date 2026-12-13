"""Measure film and bulk bond order with freud and optionally map it to GSD."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from hive_xyz import frames, parser, run


def _measure(frame, selection, cutoff, min_neighbors):
    try:
        import freud
    except ImportError as exc:
        raise ValueError("install freud-analysis to measure local order") from exc

    dim = len(frame.box)
    if not 0 < cutoff < min(frame.box) / 2:
        raise ValueError("cutoff must be positive and below half the shortest box length")
    # Translate HIVE's [0,L) cell into the centered cell shared by freud and GSD.
    coords = frame.vectors["pos"][selection]
    positions = np.zeros((len(coords), 3), dtype=np.float32)
    positions[:, :dim] = coords % frame.box - frame.box / 2
    lengths = frame.box.astype(np.float32)
    if not np.isfinite(lengths).all() or not 0 < np.float32(cutoff) < lengths.min() / 2:
        raise ValueError("cell or cutoff outside freud's single-precision range")
    positions[:, :dim] -= np.where(positions[:, :dim] >= lengths / 2, lengths, 0)
    box = freud.box.Box(*lengths, is2D=dim == 2)
    query = freud.locality.AABBQuery(box, positions)
    # https://freud.readthedocs.io/en/stable/topics/querying.html
    neighbors = query.query(positions, dict(mode="ball", r_max=cutoff, exclude_ii=True)).toNeighborList()
    if np.any(neighbors.distances == 0):
        raise ValueError(f"step {frame.step}: coincident particles at freud precision")
    counts = neighbors.neighbor_counts
    valid = counts >= min_neighbors
    n = int(valid.sum())
    summary = dict(
        step=frame.step,
        time=frame.time,
        dimensions=dim,
        particles=len(coords),
        cutoff=cutoff,
        min_neighbors=min_neighbors,
        qualified_sites=n,
        qualified_fraction=n / len(coords),
        mean_coordination=float(counts.mean()),
    )
    props = dict(coordination=counts, order_qualified=valid.astype(np.uint8))

    # Average the complex components before taking the norm for global order.
    # https://freud.readthedocs.io/en/stable/modules/order.html
    if dim == 2:
        op = freud.order.Hexatic(k=6).compute(query, neighbors=neighbors)
        psi = op.particle_order
        if not np.isfinite(psi[valid]).all():
            raise ValueError(f"step {frame.step}: invalid hexatic order")
        values = psi[valid].astype(np.complex128)
        summary["mean_abs_psi6"] = float(np.abs(values).mean()) if n else None
        summary["global_psi6"] = float(abs(values.mean())) if n else None
        props.update(
            abs_psi6=np.where(valid, np.abs(psi), np.nan),
            psi6_real=np.where(valid, psi.real, np.nan),
            psi6_imag=np.where(valid, psi.imag, np.nan),
        )
    else:
        op = freud.order.Steinhardt([4, 6]).compute(query, neighbors=neighbors)
        for degree, local, harmonics in zip((4, 6), op.particle_order.T, op.particle_harmonics, strict=True):
            if not np.isfinite(local[valid]).all() or not np.isfinite(harmonics[valid]).all():
                raise ValueError(f"step {frame.step}: invalid Steinhardt order")
            props[f"q{degree}"] = np.where(valid, local, np.nan)
            summary[f"mean_q{degree}"] = float(local[valid].mean(dtype=float)) if n else None
            global_q = None
            if n:
                mean = harmonics[valid].mean(axis=0, dtype=np.complex128)
                global_q = float(np.linalg.norm(mean) * np.sqrt(4 * np.pi / (2 * degree + 1)))
            summary[f"global_q{degree}"] = global_q
    return summary, positions, props


@contextmanager
def _output(path):
    if path is None:
        yield None
        return
    try:
        import gsd.hoomd
    except ImportError as exc:
        raise ValueError("install gsd to write --gsd") from exc
    # Exclusive creation protects the input and any pre-existing analysis.
    output = gsd.hoomd.open(path, mode="x")
    try:
        with output:
            yield output
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


def _append(output, frame, selection, summary, positions, props):
    import gsd.hoomd

    snapshot = gsd.hoomd.Frame()
    snapshot.configuration.step = frame.step
    snapshot.configuration.box = [*frame.box, *([0] * (6 - len(frame.box)))]
    snapshot.configuration.dimensions = len(frame.box)
    types, typeid = np.unique(frame.species[selection], return_inverse=True)
    snapshot.particles.N = len(positions)
    snapshot.particles.types = types.tolist()
    snapshot.particles.typeid = typeid.astype(np.uint32)
    snapshot.particles.position = positions
    # https://www.ovito.org/manual/reference/file_formats/input/gsd.html
    snapshot.log["particles/hive_id"] = frame.ids[selection]
    for key, array in props.items():
        snapshot.log[f"particles/{key}"] = array
    for key in ("time", "cutoff", "min_neighbors"):
        snapshot.log[key] = np.array([summary[key]])
    output.append(snapshot)


def _analyze(selected, cutoff, species, min_neighbors, gsd):
    if type(min_neighbors) is not int or min_neighbors < 1:
        raise ValueError("min_neighbors must be a positive integer")
    seen = False
    try:
        with _output(gsd) as output:
            for frame in selected:
                seen = True
                selection = slice(None) if species is None else frame.select(species)
                row, positions, props = _measure(frame, selection, cutoff, min_neighbors)
                if output is not None:
                    _append(output, frame, selection, row, positions, props)
                yield row
            if not seen:
                raise ValueError("no frames in selected window")
    except RuntimeError as exc:
        raise ValueError(f"local-order analysis failed: {exc}") from exc


def iter_order(trajectory, cutoff, *, species=None, start_step=0, stop_step=None, gsd=None, min_neighbors=3):
    """Yield one summary per frame. Exhaust the iterator to finish the GSD file."""
    selected = frames(trajectory, ("pos",), start_step, stop_step)
    yield from _analyze(selected, cutoff, species, min_neighbors, gsd)


if __name__ == "__main__":
    cli = parser(__doc__, dynamic=False)
    cli.add_argument("--cutoff", type=float, required=True, help="exclusive neighbor radius")
    cli.add_argument("--species", help="restrict centers and neighbors to this species")
    cli.add_argument("--min-neighbors", type=int, default=3, help="qualifying count (default 3)")
    cli.add_argument("--gsd", type=Path, help="create a new GSD with per-particle properties")
    run(cli, ("pos",), lambda selected, a: _analyze(selected, a.cutoff, a.species, a.min_neighbors, a.gsd))
