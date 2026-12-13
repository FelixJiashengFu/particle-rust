"""Species-resolved displacement moments and velocity memory over all time origins."""

import numpy as np

from hive_xyz import lag_grid, parser, run


def dynamics(positions, velocities, grid):
    count, particles, dim = positions.shape
    integral = 0.0
    initial = previous = None
    for lag, time in enumerate(grid):
        origins = count - lag
        # Mean of per-particle vector dot products, not a product of bulk velocities.
        vacf = np.einsum("tnd,tnd->", velocities[:origins], velocities[lag:])
        vacf /= origins * particles
        if lag == 0:
            initial = vacf
        else:
            integral += (vacf + previous) * (time - grid[lag - 1]) / (2 * dim)
        previous = vacf
        dr = positions[lag:] - positions[:origins]
        r2 = np.einsum("tnd,tnd->tn", dr, dr)
        msd = r2.mean()
        fourth = np.mean(r2**2)
        alpha = dim * fourth / ((dim + 2) * msd**2) - 1 if msd else None
        yield dict(
            lag_frames=lag,
            lag_time=time,
            origins=origins,
            particles=particles,
            dimensions=dim,
            msd=msd,
            fourth_moment=fourth,
            alpha2=alpha,
            vacf=vacf,
            normalized_vacf=vacf / initial if initial else None,
            diffusion_vacf_running=integral,
            diffusion_msd_lag=msd / (2 * dim * time) if time else None,
        )


def analyze(selected, args):
    steps, times, pos, vel = [], [], [], []
    for frame in selected:
        mask = frame.select(args.species)
        steps.append(frame.step)
        times.append(frame.time)
        pos.append(frame.vectors["unwrapped_pos"][mask])
        vel.append(frame.vectors["velo"][mask])
    grid = lag_grid(steps, times, args.max_lag)
    yield from dynamics(np.stack(pos), np.stack(vel), grid)


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--species", required=True, help="exact species token in the trajectory")
    run(cli, ("unwrapped_pos", "velo"), analyze)
