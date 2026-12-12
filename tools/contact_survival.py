"""Track the same tracer–site pairs across saved frames, including recontacts."""

import numpy as np

from hive_xyz import lag_grid, parser, run


def contacts(frame, tracer, site, cutoff):
    if tracer == site:
        raise ValueError("choose two different species")
    if not 0 < cutoff <= frame.box.min() / 2:
        raise ValueError("cutoff must be positive and at most half the shortest box length")
    pos = frame.vectors["pos"]
    left, right = pos[frame.select(tracer)], pos[frame.select(site)]
    pairs = set()
    # Bound temporary displacement storage even for asymmetric mixtures.
    block = max(1, 65536 // len(right))
    for start in range(0, len(left), block):
        dr = left[start : start + block, None, :] - right[None, :, :]
        dr -= frame.box * np.rint(dr / frame.box)
        i, j = np.nonzero(np.sum(dr * dr, axis=-1) <= cutoff**2)
        # Within-species ranks are stable because the reader sorts and checks ids.
        pairs.update(((i + start) * len(right) + j).tolist())
    return pairs


def survival(history, grid):
    """Pool pair-origins, restricting each denominator to observable endpoints."""
    total = [0] * len(grid)
    continuous = [0] * len(grid)
    endpoint = [0] * len(grid)
    for origin, initial in enumerate(history):
        if not initial:
            continue
        alive = initial.copy()
        for lag in range(min(len(grid), len(history) - origin)):
            current = history[origin + lag]
            alive.intersection_update(current)
            total[lag] += len(initial)
            continuous[lag] += len(alive)
            endpoint[lag] += len(initial & current)
    for lag, time in enumerate(grid):
        n = total[lag]
        yield dict(
            lag_frames=lag,
            lag_time=time,
            origins=len(history) - lag,
            pair_origins=n,
            continuous_pairs=continuous[lag],
            endpoint_pairs=endpoint[lag],
            survival=continuous[lag] / n if n else None,
            endpoint_probability=endpoint[lag] / n if n else None,
        )


def analyze(selected, args):
    steps, times, history = [], [], []
    for frame in selected:
        steps.append(frame.step)
        times.append(frame.time)
        history.append(contacts(frame, args.tracer, args.site, args.cutoff))
    yield from survival(history, lag_grid(steps, times, args.max_lag))


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--tracer", required=True)
    cli.add_argument("--site", required=True)
    cli.add_argument("--cutoff", type=float, required=True)
    run(cli, ("pos",), analyze)
