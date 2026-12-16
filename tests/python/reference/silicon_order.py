"""Map local tetrahedral order, coordination and neighbor exchange in a 3D network."""

import numpy as np

from hive_xyz import parser, run


def sites(frame, species, cutoff):
    if len(frame.box) != 3:
        raise ValueError("tetrahedral analysis requires a periodic 3D cell")
    if not 0 < cutoff <= frame.box.min() / 2:
        raise ValueError("cutoff must be positive and at most half the shortest box length")
    mask = frame.select(species)
    ids = frame.ids[mask]
    xyz = frame.vectors["pos"][mask]
    if len(ids) < 5:
        raise ValueError("need a central particle and at least four like neighbors")
    pairs = np.triu_indices(4, 1)
    for index, center in enumerate(xyz):
        dr = xyz - center
        dr -= frame.box * np.rint(dr / frame.box)
        r2 = np.einsum("ij,ij->i", dr, dr)
        r2[index] = np.inf
        if np.any(r2 == 0):
            raise ValueError(f"step {frame.step}: coincident particles at id {ids[index]}")
        # Stable sort breaks equal-distance ties by the already sorted particle ID.
        nearest = np.argsort(r2, kind="stable")[:4]
        directions = dr[nearest] / np.sqrt(r2[nearest, None])
        cosines = (directions @ directions.T)[pairs]
        q = 1 - 3 / 8 * np.sum((cosines + 1 / 3) ** 2)
        shell = set(ids[r2 < cutoff**2].tolist())
        yield int(ids[index]), q, np.sqrt(r2[nearest[-1]]), shell


def analyze(selected, args):
    previous = {}
    previous_step = None
    for frame in selected:
        current = {}
        values, counts = [], []
        gained: list[int] = []
        lost: list[int] = []
        for particle, q, fourth, shell in sites(frame, args.species, args.cutoff):
            current[particle] = shell
            values.append(q)
            counts.append(len(shell))
            if previous_step is not None:
                gained.append(len(shell - previous[particle]))
                lost.append(len(previous[particle] - shell))
            if args.per_site:
                yield dict(
                    step=frame.step,
                    time=frame.time,
                    id=particle,
                    coordination=len(shell),
                    tetrahedral_q=q,
                    fourth_distance=fourth,
                    previous_step=previous_step,
                    gained=gained[-1] if gained else None,
                    lost=lost[-1] if lost else None,
                )
        if not args.per_site:
            coordination = np.asarray(counts)
            yield dict(
                step=frame.step,
                time=frame.time,
                particles=len(values),
                mean_tetrahedral_q=np.mean(values),
                mean_coordination=coordination.mean(),
                under_four_fraction=np.mean(coordination < 4),
                four_neighbors_fraction=np.mean(coordination == 4),
                over_four_fraction=np.mean(coordination > 4),
                previous_step=previous_step,
                mean_gained=np.mean(gained) if gained else None,
                mean_lost=np.mean(lost) if lost else None,
            )
        previous = current
        previous_step = frame.step


if __name__ == "__main__":
    cli = parser(__doc__, dynamic=False)
    cli.add_argument("--species", default="Si", help="central and neighbor species")
    cli.add_argument("--cutoff", type=float, default=2.8, help="exclusive coordination radius")
    cli.add_argument("--per-site", action="store_true", help="one row per particle per frame")
    run(cli, ("pos",), analyze)
