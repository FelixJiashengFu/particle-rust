"""Search for a first-order saddle and trace the mass-weighted IRC in both directions."""

import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from molecular_qm import (
    geometry,
    metadata,
    nuclear_gradient,
    parser,
    reference,
    run_cli,
    solve,
    staged_outputs,
)


def evaluate(args, symbols, xyz):
    mf = solve(reference(args, symbols, xyz))
    grad = nuclear_gradient(mf, args.method).kernel()
    if not np.isfinite(grad).all():
        raise RuntimeError("non-finite gradient")
    return mf, grad, float(np.linalg.norm(grad, axis=1).max())


def modes(mf):
    from pyscf.hessian.thermo import harmonic_analysis

    vibration = harmonic_analysis(mf.mol, mf.Hessian().kernel(), imaginary_freq=False)
    freq = vibration["freq_wavenumber"]
    if not len(freq) or not np.isfinite(freq).all():
        raise RuntimeError("invalid vibrational Hessian")
    return freq, vibration["norm_mode"]


def follow(args, symbols, xyz, saddle, mode, sign):
    root = np.sqrt(saddle.mol.atom_mass_list(isotope_avg=True))[:, None]
    energy = float(saddle.e_tot)
    distance = 0.0
    records: list[dict[str, Any]] = []
    left_saddle = False
    # dq/ds = -grad_q E / |grad_q E|, q = sqrt(m) x.
    # At the saddle the gradient vanishes, so launch along the unstable mode.
    tangent = sign * mode * root
    for index in range(args.irc_steps):
        ds = args.ds
        while ds >= args.ds / 1024:
            direction = tangent
            if index:
                mid = xyz + 0.5 * ds * tangent / root
                _, g, _ = evaluate(args, symbols, mid)
                descent = -g / root
                if np.sum(descent * tangent) <= 0:
                    ds *= 0.5
                    continue
                direction = descent / np.linalg.norm(descent)
            trial = xyz + ds * direction / root
            mf, grad, maximum = evaluate(args, symbols, trial)
            if mf.e_tot < energy:
                break
            ds *= 0.5
        else:
            return dict(status="stalled", points=records)
        distance += ds
        xyz, energy = trial, float(mf.e_tot)
        records.append(
            dict(
                s_angstrom_sqrt_u=sign * distance,
                xyz_angstrom=xyz.tolist(),
                energy_eh=energy,
                max_force_eh_per_bohr=maximum,
            )
        )
        # A small first displacement can still satisfy the force tolerance on
        # the downhill side of the saddle. Track departure before classifying
        # another negative-curvature stationary point as an endpoint.
        if maximum > args.force_tol:
            left_saddle = True
        else:
            freq, _ = modes(mf)
            stable = bool(np.all(freq > 0))
            if stable or left_saddle or maximum == 0:
                return dict(
                    status="minimum" if stable else "nonminimum",
                    endpoint_cm_inverse=freq.tolist(),
                    points=records,
                )
        descent = -grad / root
        tangent = descent / np.linalg.norm(descent)
    return dict(status="step_limit", points=records)


def calculate(args):  # noqa: C901 - legacy function predating C901 gate
    if args.multiplicity != 1 or args.max_steps < 1 or args.irc_steps < 0:
        raise ValueError("use a singlet, positive optimization budget and nonnegative IRC budget")
    if not 0 < args.ds <= 0.15 or not 0 < args.force_tol <= 3e-4:
        raise ValueError("require 0 < ds <= 0.15 and 0 < force-tol <= 3e-4")
    with staged_outputs(out=args.out, message="choose a fresh output path") as stage:
        ids, symbols, xyz = geometry(args)
        if len(ids) < 2:
            raise ValueError("need at least two nuclei")
        initial = xyz.copy()
        if not args.verify_only:
            from pyscf.geomopt import geometric_solver

            start = solve(reference(args, symbols, xyz))
            with redirect_stdout(sys.stderr):
                ok, mol = geometric_solver.kernel(
                    nuclear_gradient(start, args.method),
                    transition=True,
                    hessian=True,
                    coordsys="cart",
                    frequency=False,
                    assert_convergence=True,
                    maxsteps=args.max_steps,
                    convergence_grms=2e-5,
                    convergence_gmax=3e-5,
                )
            if not ok:
                raise RuntimeError("saddle optimization did not converge")
            xyz = mol.atom_coords(unit="Angstrom")
        saddle, _, maximum = evaluate(args, symbols, xyz)
        if maximum > 5e-5:
            raise ValueError("saddle force check failed")
        freq, modes_xyz = modes(saddle)
        if np.count_nonzero(freq < 0) != 1 or freq.min() > -20 or np.any(freq == 0):
            raise ValueError("expected exactly one imaginary mode of magnitude >= 20 cm^-1")
        mode = modes_xyz[np.argmin(freq)]
        report = metadata(args, ids, saddle)
        report.update(
            geometric_version=None if args.verify_only else version("geometric"),
            initial_xyz_angstrom=initial.tolist(),
            max_force_eh_per_bohr=maximum,
            wavenumbers_cm_inverse=freq.tolist(),
            unstable_mode_per_sqrt_u=mode.tolist(),
            masses_u=saddle.mol.atom_mass_list(isotope_avg=True).tolist(),
        )
        if args.irc_steps:
            paths = [follow(args, symbols, xyz, saddle, mode, sign) for sign in (-1, 1)]
            report.update(
                irc=paths,
                ds_angstrom_sqrt_u=args.ds,
                endpoint_tol_eh_per_bohr=args.force_tol,
                both_minima=all(path["status"] == "minimum" for path in paths),
            )
        if args.out:
            with stage["out"].open("x", encoding="utf-8") as out:
                print(len(ids), file=out)
                print("First-order saddle in angstrom", file=out)
                for s, r in zip(symbols, xyz, strict=True):
                    print(s, *r, file=out)
            stage.publish()
    return report


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument("--verify-only", action="store_true", help="skip optimization of supplied TS")
    cli.add_argument("--out", type=Path, help="new XYZ for verified saddle")
    cli.add_argument("--max-steps", type=int, default=60)
    cli.add_argument("--irc-steps", type=int, default=0, help="accepted steps per sign, 0 for TS only")
    cli.add_argument("--ds", type=float, default=0.04, help="maximum step in angstrom sqrt(u)")
    cli.add_argument("--force-tol", type=float, default=1e-4, help="IRC endpoint in Eh/bohr")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
