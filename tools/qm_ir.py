"""Harmonic IR stick intensities and mass substitutions at a stationary geometry."""

import numpy as np

from molecular_qm import geometry, metadata, nuclear_gradient, parser, reference, run_cli, solve

# Convert Debye^2 / (angstrom^2 u) to km/mol for integrated IR intensities.
IR_FACTOR = 42.25606154


def masses_for(ids, default, substitutions):
    masses = np.asarray(default, dtype=float).copy()
    seen = set()
    for item in substitutions:
        raw, sep, value = item.partition("=")
        if not sep:
            raise ValueError("specify --mass ID=amu")
        idx, mass = int(raw), float(value)
        if idx in seen or idx not in ids or not np.isfinite(mass) or mass <= 0:
            raise ValueError("supply a unique existing ID and a positive finite mass")
        masses[ids.index(idx)] = mass
        seen.add(idx)
    return masses


def derivative(args, symbols, xyz, mode):
    def dipole(offset):
        trial = solve(reference(args, symbols, xyz + offset * mode))
        return trial.dip_moment(unit="Debye", verbose=0)

    return (dipole(args.dq) - dipole(-args.dq)) / (2 * args.dq)


def normal_modes(args):
    if args.multiplicity != 1:
        raise ValueError("vibrational analysis requires a closed-shell singlet")
    if not 0 < args.dq <= 0.05:
        raise ValueError("use 0 < --dq <= 0.05 in angstrom sqrt(u)")
    ids, symbols, xyz = geometry(args)
    if len(ids) < 2:
        raise ValueError("vibrational analysis requires at least two atoms")
    from pyscf.hessian.thermo import harmonic_analysis

    mf = solve(reference(args, symbols, xyz))
    masses = masses_for(ids, mf.mol.atom_mass_list(isotope_avg=True), args.mass)
    grad = nuclear_gradient(mf, args.method)
    maximum = float(np.linalg.norm(grad.kernel(), axis=1).max())
    if not np.isfinite(maximum) or maximum > 3e-4:
        raise ValueError("optimize at this level before vibrational analysis")
    modes = harmonic_analysis(mf.mol, mf.Hessian().kernel(), mass=masses, imaginary_freq=False)
    frequencies = modes["freq_wavenumber"]
    if not np.isfinite(frequencies).all() or np.any(frequencies <= 0):
        raise ValueError("nonpositive or invalid vibrational mode, verify the minimum")
    return ids, symbols, xyz, mf, masses, maximum, modes


def calculate(args):
    ids, symbols, xyz, mf, masses, maximum, modes = normal_modes(args)
    frequencies = modes["freq_wavenumber"]
    lines = []
    for n, (frequency, mode) in enumerate(zip(frequencies, modes["norm_mode"], strict=True), 1):
        slope = derivative(args, symbols, xyz, mode)
        lines.append(
            dict(
                mode=n,
                wavenumber_cm_inverse=float(frequency),
                intensity_km_mol=float(IR_FACTOR * (slope @ slope)),
                dipole_derivative_debye_per_angstrom_sqrt_u=slope.tolist(),
                displacement_per_sqrt_u=mode.tolist(),
            )
        )
    result = metadata(args, ids, mf)
    result.update(
        masses_u=masses.tolist(), dq_angstrom_sqrt_u=args.dq, max_force_eh_per_bohr=maximum, lines=lines
    )
    return result


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument(
        "--mass",
        action="append",
        default=[],
        metavar="ID=amu",
        help="replace the mass of one site, repeat for multiple atoms",
    )
    cli.add_argument("--dq", type=float, default=0.002, help="central-difference step in angstrom sqrt(u)")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
