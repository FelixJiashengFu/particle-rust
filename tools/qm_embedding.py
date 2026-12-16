"""Compare a molecule in vacuum and in a fixed, finite set of external point charges."""

import csv
from pathlib import Path

import numpy as np

from hive_xyz import frames
from molecular_qm import geometry, metadata, nuclear_gradient, parser, reference, run_cli, solve


def environment(args, qm_ids, xyz):  # noqa: C901 - legacy function predating C901 gate
    """Match explicit HIVE IDs, or read external coordinates in the same molecular frame."""
    columns = ["id", "charge_e"]
    if args.step is None:
        columns += ["x_angstrom", "y_angstrom", "z_angstrom"]
    with args.charges.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != columns:
            raise ValueError(f"charge CSV needs header {','.join(columns)}")
        data = list(rows)
    if not data or any(len(row) != len(columns) for row in data):
        raise ValueError("empty or malformed charge list")
    ids = [int(row[0]) for row in data]
    charges = np.array([row[1] for row in data], dtype=float)
    if len(set(ids)) != len(ids) or set(ids).intersection(qm_ids) or min(ids) < 0:
        raise ValueError("external IDs must be unique, nonnegative and disjoint from QM atoms")
    if args.step is None:
        positions = np.array([row[2:] for row in data], dtype=float)
    else:
        frame = next(frames(args.input, ("pos",), args.step, args.step), None)
        if frame is None:
            raise ValueError("step missing")
        pos = dict(zip(frame.ids, frame.vectors["pos"]))
        if not set(ids) <= pos.keys():
            raise ValueError("unknown external particle id")
        delta = np.array([pos[i] - pos[qm_ids[0]] for i in ids])
        delta -= frame.box * np.rint(delta / frame.box)
        positions = np.zeros((len(ids), 3))
        positions[:, : len(frame.box)] = delta * args.angstrom_per_unit
        # Each selected MM particle must have a single consistent image for all QM atoms.
        for r in xyz:
            if np.any(
                np.abs(positions[:, : len(frame.box)] - r[: len(frame.box)])
                >= frame.box * args.angstrom_per_unit / 2
            ):
                raise ValueError("ambiguous image of external charge, select a nearer environment")
    if not np.isfinite(positions).all() or not np.isfinite(charges).all():
        raise ValueError("non-finite external coordinates or charges")
    if len(np.unique(positions, axis=0)) != len(ids):
        raise ValueError("duplicate point-charge locations")
    if not np.isfinite(args.min_distance) or args.min_distance <= 0:
        raise ValueError("minimum separation must be positive")
    nearest = min(float(np.linalg.norm(positions - r, axis=1).min()) for r in xyz)
    if nearest < args.min_distance:
        raise ValueError(f"point charge too close to a nucleus ({nearest:g} angstrom)")
    return ids, positions, charges, nearest


def calculate(args):
    from pyscf import qmmm

    if args.multiplicity != 1:
        raise ValueError("only closed-shell singlets supported")
    ids, symbols, xyz = geometry(args)
    ext_ids, pos, charges, nearest = environment(args, ids, xyz)
    vacuum = solve(reference(args, symbols, xyz))
    embedded = solve(qmmm.mm_charge(reference(args, symbols, xyz), pos, charges, unit="Angstrom"))
    deriv = nuclear_gradient(embedded, args.method)
    forces = -deriv.kernel()
    mm_forces = -(deriv.grad_hcore_mm(embedded.make_rdm1()) + deriv.grad_nuc_mm())
    moment = embedded.dip_moment(unit="Debye", verbose=0)
    free = vacuum.dip_moment(unit="Debye", verbose=0)
    shifts = embedded.mulliken_pop(verbose=0)[1] - vacuum.mulliken_pop(verbose=0)[1]
    result = metadata(args, ids, embedded)
    result.update(
        boundary="finite point charges",
        vacuum_energy_eh=float(vacuum.e_tot),
        delta_energy_eh=float(embedded.e_tot - vacuum.e_tot),
        nearest_external_angstrom=nearest,
        external_charge_e=float(charges.sum()),
        vacuum_dipole_debye=free.tolist(),
        qm_dipole_debye=moment.tolist(),
        induced_dipole_debye=(moment - free).tolist(),
        qm_sites=[
            dict(id=i, force_eh_per_bohr=f.tolist(), delta_mulliken_e=float(dq))
            for i, f, dq in zip(ids, forces, shifts, strict=True)
        ],
        external_sites=[
            dict(id=i, xyz_angstrom=r.tolist(), charge_e=float(q), force_eh_per_bohr=f.tolist())
            for i, r, q, f in zip(ext_ids, pos, charges, mm_forces, strict=True)
        ],
        net_force_eh_per_bohr=(forces.sum(axis=0) + mm_forces.sum(axis=0)).tolist(),
    )
    return result


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument("--charges", type=Path, required=True, help="CSV of explicit external charges")
    cli.add_argument(
        "--min-distance",
        type=float,
        default=1.0,
        help="reject QM–charge separations below this value in angstrom",
    )
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
