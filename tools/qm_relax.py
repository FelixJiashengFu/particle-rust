"""Relax a molecular geometry with PySCF gradients and geomeTRIC."""

import sys
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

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


def max_norm(vectors):
    if not np.isfinite(vectors).all():
        raise ValueError("non-finite gradient")
    return float(np.linalg.norm(vectors, axis=1).max())


def calculate(args):
    if args.max_steps < 1:
        raise ValueError("--max-steps must be positive")
    with staged_outputs(out=args.out, message="choose a fresh XYZ output path") as stage:
        ids, symbols, xyz = geometry(args)
        if len(ids) < 2:
            raise ValueError("relaxation requires at least two atoms")
        from pyscf.geomopt import geometric_solver

        history = []

        def record(state):
            energy = float(state["energy"])
            if not np.isfinite(energy):
                raise ValueError("non-finite trial energy")
            history.append(
                dict(
                    energy_eh=energy,
                    max_force_eh_per_bohr=max_norm(state["gradients"]),
                    xyz_angstrom=state["mol"].atom_coords(unit="Angstrom").tolist(),
                )
            )

        start = solve(reference(args, symbols, xyz))
        initial = float(start.e_tot)
        with redirect_stdout(sys.stderr):
            converged, optimized = geometric_solver.kernel(
                nuclear_gradient(start, args.method),
                callback=record,
                maxsteps=args.max_steps,
                assert_convergence=True,
                convergence_gmax=1e-4,
                convergence_grms=5e-5,
                convergence_energy=1e-7,
            )
        if not converged:
            raise RuntimeError("optimization did not converge, no geometry written")
        # Rebuild from scratch so that a stale scanner density cannot certify the result.
        coords = optimized.atom_coords(unit="Angstrom")
        final = solve(reference(args, symbols, coords))
        maximum = max_norm(nuclear_gradient(final, args.method).kernel())
        if maximum > 3e-4:
            raise RuntimeError("independent final force check failed, no geometry written")
        report = metadata(args, ids, final)
        report.update(
            geometric_version=version("geometric"),
            initial_energy_eh=initial,
            energy_change_eh=float(final.e_tot - initial),
            max_force_eh_per_bohr=maximum,
            initial_xyz_angstrom=xyz.tolist(),
            gradient_evaluations=history,
            output_xyz=args.out.name,
        )
        lines = [
            str(len(ids)),
            f"Relaxed {args.method}/{args.basis} in angstrom, "
            f"charge {args.charge}, multiplicity {args.multiplicity}, E {final.e_tot:.12f} Eh",
        ]
        lines.extend(f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip(symbols, coords, strict=True))
        with stage["out"].open("x", encoding="utf-8") as stream:
            stream.write("\n".join(lines) + "\n")
        stage.publish()
    return report


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument("--out", type=Path, required=True, help="new single-frame XYZ in angstrom")
    cli.add_argument("--max-steps", type=int, default=100)
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
