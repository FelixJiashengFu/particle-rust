"""Static Placzek Raman activities and a relative Stokes spectrum at a minimum."""

from pathlib import Path

import numpy as np

from molecular_qm import metadata, reference, run_cli, solve, staged_outputs
from qm_ir import command as ir_command
from qm_ir import normal_modes


def polarizability(args, symbols, xyz):
    """Differentiate dipole in atomic units with respect to a uniform field."""
    from pyscf.data.nist import BOHR

    mf = reference(args, symbols, xyz)
    core = mf.get_hcore()
    position = mf.mol.intor_symmetric("int1e_r", comp=3)

    def dipole(field, axis):
        trial = reference(args, symbols, xyz)
        trial.conv_tol = 1e-12
        trial.conv_tol_grad = 1e-9
        # Electronic dipole is -r. The nuclear term is constant at fixed geometry.
        trial.get_hcore = lambda *unused: core + field * position[axis]
        return solve(trial).dip_moment(unit="AU", verbose=0)

    f = args.field
    tensor = np.column_stack([(dipole(f, j) - dipole(-f, j)) / (2 * f) for j in range(3)]) * BOHR**3
    if not np.isfinite(tensor).all():
        raise RuntimeError("invalid finite-field response")
    return (tensor + tensor.T) / 2


def invariants(tensor):
    mean = float(np.trace(tensor)) / 3
    gamma2 = 1.5 * float(np.sum((tensor - mean * np.eye(3)) ** 2))
    activity = 45 * mean**2 + 7 * gamma2
    ratio = 3 * gamma2 / (45 * mean**2 + 4 * gamma2) if activity > 1e-12 else None
    return activity, ratio


def stokes(nu, activity, laser_nm, temperature):
    from scipy.constants import c, h, k

    scattered = 1e7 / laser_nm - nu
    if scattered <= 0:
        return 0.0
    return activity * scattered**4 / (nu * -np.expm1(-100 * h * c * nu / (k * temperature)))


def calculate(args):
    if not 1e-5 <= args.field <= 0.01 or not 100 <= args.laser_nm <= 1e5:
        raise ValueError("use 1e-5 to 0.01 au fields and 100 to 100000 nm laser wavelength")
    if not 0 < args.temperature <= 10000 or not 0.1 <= args.fwhm <= 1000:
        raise ValueError("check positive temperature (K) and linewidth (cm^-1)")
    with staged_outputs(csv=args.csv, message="choose a new spectrum CSV") as stage:
        ids, symbols, xyz, mf, masses, maximum, modes = normal_modes(args)
        lines, weights = [], []
        for i, (nu, mode) in enumerate(zip(modes["freq_wavenumber"], modes["norm_mode"], strict=True), 1):
            plus = polarizability(args, symbols, xyz + args.dq * mode)
            minus = polarizability(args, symbols, xyz - args.dq * mode)
            slope = (plus - minus) / (2 * args.dq)
            activity, ratio = invariants(slope)
            weights.append(stokes(float(nu), activity, args.laser_nm, args.temperature))
            lines.append(
                dict(
                    mode=i,
                    wavenumber_cm_inverse=float(nu),
                    activity_angstrom4_per_u=activity,
                    polarized_depolarization_ratio=ratio,
                    derivative_angstrom2_per_sqrt_u=slope.tolist(),
                    displacement_per_sqrt_u=mode.tolist(),
                )
            )
        scale = max(weights, default=0.0)
        for row, w in zip(lines, weights, strict=True):
            row["relative_stokes"] = float(w / scale) if scale else 0.0
        report = metadata(args, ids, mf)
        report.update(
            masses_u=masses.tolist(),
            dq_angstrom_sqrt_u=args.dq,
            field_au=args.field,
            max_force_eh_per_bohr=maximum,
            laser_nm=args.laser_nm,
            temperature_k=args.temperature,
            fwhm_cm_inverse=args.fwhm,
            lines=lines,
        )
        if args.csv:
            stop = np.ceil(max(modes["freq_wavenumber"]) + 3 * args.fwhm)
            step = min(1.0, args.fwhm / 8)
            if not np.isfinite(stop) or stop / step > 2000000:
                raise ValueError("spectrum grid too large, check masses and linewidth")
            grid = np.arange(0, stop + step, step)
            profile = np.zeros_like(grid)
            for row in lines:
                delta = (grid - row["wavenumber_cm_inverse"]) / args.fwhm
                profile += row["relative_stokes"] * np.exp(-4 * np.log(2) * delta**2)
            if profile.max() > 0:
                profile /= profile.max()
            with stage["csv"].open("x", encoding="utf-8") as out:
                np.savetxt(
                    out,
                    np.column_stack([grid, profile]),
                    delimiter=",",
                    fmt="%.10g",
                    header="shift_cm_inverse,relative_intensity",
                    comments="",
                )
            stage.publish()
    return report


def command():
    cli = ir_command()
    cli.description = __doc__
    cli.add_argument("--field", type=float, default=0.001, help="electric field step, atomic units")
    cli.add_argument("--laser-nm", type=float, default=532.0)
    cli.add_argument("--temperature", type=float, default=298.15, help="kelvin")
    cli.add_argument("--fwhm", type=float, default=10.0, help="Gaussian FWHM in cm^-1")
    cli.add_argument("--csv", type=Path, help="new file for the normalized spectrum")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
