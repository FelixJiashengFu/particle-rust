"""Compare collective charge displacement with the independent-ion contribution."""

from typing import Any

import numpy as np

from hive_xyz import lag_grid, parser, run


def charges_for(species, entries):
    mapping = {}
    for entry in entries:
        name, sep, raw = entry.partition("=")
        if not sep or not name or name in mapping:
            raise ValueError("supply each --charge Species=value exactly once")
        mapping[name] = float(raw)
    names = set(species.tolist())
    if names != mapping.keys():
        raise ValueError(f"specify charges for exactly {sorted(names)}, including neutrals")
    charges = np.array([mapping[name] for name in species])
    if not np.isfinite(charges).all() or not np.any(charges):
        raise ValueError("need finite charges with at least one charged particle")
    if abs(charges.sum()) > 1e-12 * np.abs(charges).sum():
        raise ValueError("non-neutral cell: collective displacement depends on reference frame")
    return charges


def curve(positions, charges, volume, kbt, grid):
    dim = positions.shape[-1]
    # Subtract the first frame before summing to limit cancellation for long runs.
    moment = np.einsum("tnd,n->td", positions - positions[0], charges)
    for lag, time in enumerate(grid[1:], 1):
        change = moment[lag:] - moment[:-lag]
        collective = np.mean(np.sum(change**2, axis=1))
        dr = positions[lag:] - positions[:-lag]
        independent = np.einsum("tnd,tnd,n->", dr, dr, charges**2) / len(dr)
        denominator = 2 * dim * volume * kbt * time
        yield dict(
            lag_frames=lag,
            lag_time=time,
            origins=len(dr),
            dimensions=dim,
            cell_measure=volume,
            kbt=kbt,
            charged_particles=len(charges),
            collective_msd=collective,
            self_msd=independent,
            distinct_msd=collective - independent,
            collective_over_self=collective / independent if independent else None,
            sigma_collective_lag=collective / denominator,
            sigma_self_lag=independent / denominator,
        )


def analyze(selected, args):
    if not np.isfinite(args.kbt) or args.kbt <= 0:
        raise ValueError("--kbt must be positive and finite")
    steps, times = [], []
    positions: list[Any] = []
    for frame in selected:
        if not positions:
            q = charges_for(frame.species, args.charge)
            mobile = q != 0
            volume = np.prod(frame.box)
        steps.append(frame.step)
        times.append(frame.time)
        positions.append(frame.vectors["unwrapped_pos"][mobile])
    grid = lag_grid(steps, times, args.max_lag)
    yield from curve(np.stack(positions), q[mobile], volume, args.kbt, grid)


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument(
        "--charge",
        action="append",
        required=True,
        metavar="Species=q",
        help="repeat once per species, including neutral beads",
    )
    cli.add_argument("--kbt", required=True, type=float, help="thermal energy in model units")
    run(cli, ("unwrapped_pos",), analyze)
