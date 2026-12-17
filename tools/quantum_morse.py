"""Fit a HIVE Morse pair to a singlet H2 FCI scan or a dissociation-referenced CSV."""

import argparse
import csv
import re
from pathlib import Path

import numpy as np

from qm_envelope import add_output_arguments, run_qm_cli

HARTREE_EV = 27.211386245988
DISTANCES = (
    0.48,
    0.52,
    0.56,
    0.60,
    0.64,
    0.68,
    0.70,
    0.72,
    0.74,
    0.76,
    0.78,
    0.82,
    0.86,
    0.90,
    0.96,
    1.02,
    1.10,
    1.20,
    1.35,
    1.50,
    1.70,
    1.90,
    2.10,
    2.40,
    2.80,
    3.40,
    4.00,
)


def h2_scan(basis, distances=DISTANCES):
    import pyscf
    from pyscf import fci, gto, scf

    atom = gto.M(atom="H 0 0 0", spin=1, basis=basis, verbose=0)
    separated = 2 * scf.UHF(atom).kernel()
    rows = []
    for r in distances:
        mol = gto.M(atom=[("H", (0, 0, 0)), ("H", (0, 0, r))], unit="Angstrom", basis=basis, verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        if not mf.converged:
            raise RuntimeError(f"RHF did not converge at {r} angstrom")
        solver = fci.FCI(mf, singlet=True)
        solver.conv_tol = 1e-11
        total, _ = solver.kernel()
        if not solver.converged:
            raise RuntimeError(f"singlet FCI did not converge at {r} angstrom")
        rows.append(
            dict(
                r_angstrom=r,
                rhf_eh=float(mf.e_tot),
                fci_eh=float(total),
                correlation_eh=float(total - mf.e_tot),
                interaction_ev=float((total - separated) * HARTREE_EV),
            )
        )
    return dict(
        pyscf_version=pyscf.__version__, basis=basis, method="singlet FCI", separated_eh=float(separated)
    ), rows


def read_curve(path):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        return [
            dict(r_angstrom=float(row["r_angstrom"]), interaction_ev=float(row["interaction_ev"]))
            for row in reader
        ]


def morse(r, depth, width, equilibrium):
    y = np.exp(-width * (r - equilibrium))
    return depth * y * (y - 2)


def fit(rows, length_scale, energy_scale):
    from scipy.optimize import least_squares

    if not all(np.isfinite(x) and x > 0 for x in (length_scale, energy_scale)):
        raise ValueError("positive finite length and energy scales are required")
    ordered = sorted(rows, key=lambda row: row["r_angstrom"])
    r = np.array([row["r_angstrom"] for row in ordered], dtype=float)
    energy = np.array([row["interaction_ev"] for row in ordered], dtype=float)
    if (
        len(r) < 9
        or not np.isfinite(r).all()
        or not np.isfinite(energy).all()
        or np.any(r <= 0)
        or np.any(np.diff(r) <= 0)
    ):
        raise ValueError("need at least nine distinct positive distances and finite energies")
    # Interleave held-out distances, keeping both endpoints in the training set.
    train = np.arange(len(r)) % 3 != 1
    train[-1] = True
    x, target = r[train], energy[train]
    best = target.argmin()
    if best in (0, len(x) - 1) or target[best] >= 0:
        raise ValueError("sample both sides of a negative well, with separated atoms at zero")
    start = [-target[best], 1.5 / x[best], x[best]]
    solution = least_squares(
        lambda p: morse(x, *p) - target,
        start,
        bounds=([0, 0, x[0]], [np.inf, np.inf, x[-1]]),
        x_scale="jac",
        max_nfev=2000,
    )
    if not solution.success or solution.active_mask.any() or np.linalg.matrix_rank(solution.jac) < 3:
        raise ValueError("underconstrained or failed fit, inspect the sampled well")
    depth, width, re = solution.x
    predicted = morse(r, depth, width, re)
    residual = predicted - energy

    def rmse(mask):
        return float(np.sqrt(np.mean(residual[mask] ** 2)))

    # If r_angstrom = L * r_model, the exponent coefficient scales by L.
    params = dict(De=float(depth / energy_scale), a=float(width * length_scale), re=float(re / length_scale))
    diagnostics = dict(
        depth_ev=float(depth),
        a_inverse_angstrom=float(width),
        equilibrium_angstrom=float(re),
        train_rmse_ev=rmse(train),
        holdout_rmse_ev=rmse(~train),
        max_abs_error_ev=float(abs(residual).max()),
    )
    points = [
        dict(row, split="fit" if use else "holdout", morse_ev=float(v), residual_ev=float(err))
        for row, use, v, err in zip(ordered, train, predicted, residual, strict=True)
    ]
    return params, diagnostics, points


def report(args):
    if args.csv is None:
        if args.pair != "H-H":
            raise ValueError("the built-in scan is H-H only, supply --csv for another pair")
        source, rows = h2_scan(args.basis)
    else:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*-[A-Za-z][A-Za-z0-9_]*", args.pair):
            raise ValueError("specify two species as A-B")
        source, rows = dict(csv=args.csv.name), read_curve(args.csv)
    params, diagnostics, points = fit(rows, args.angstrom_per_unit, args.ev_per_energy_unit)
    return dict(
        source=source,
        angstrom_per_unit=args.angstrom_per_unit,
        ev_per_energy_unit=args.ev_per_energy_unit,
        fit=diagnostics,
        hive_fragment={"interactions": {"morse": {args.pair: params}}},
        curve=points,
    )


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--basis", choices=["sto-3g", "cc-pvdz"], default="cc-pvdz")
    cli.add_argument("--csv", type=Path, help="r_angstrom,interaction_ev with separated limit zero")
    cli.add_argument("--pair", help="HIVE species pair for the fitted curve")
    cli.add_argument("--angstrom-per-unit", type=float, required=True)
    cli.add_argument("--ev-per-energy-unit", type=float, required=True)
    add_output_arguments(cli)
    return cli


if __name__ == "__main__":
    cli = parser()
    args = cli.parse_args()
    if args.csv and not args.pair:
        cli.error("name the species explicitly with --pair for CSV input")
    if args.pair is None:
        args.pair = "H-H"
    run_qm_cli(cli, report, tool="quantum_morse", script_path=Path(__file__), args=args)
