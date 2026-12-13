"""Singlet vertical excitations, length-gauge oscillator strengths and UV-visible profiles."""

import csv
from pathlib import Path

import numpy as np

from molecular_qm import geometry, metadata, parser, reference, run_cli, solve, staged_outputs

HC_EV_NM = 1239.841984332


def transitions(mf, count, tda):
    from pyscf.data import nist

    occupied = np.count_nonzero(mf.mo_occ)
    maximum = occupied * (len(mf.mo_occ) - occupied)
    if not 1 <= count <= maximum:
        raise ValueError(f"expected 1..{maximum} singlet roots for this basis")
    if tda:
        td = mf.TDA()
    elif hasattr(mf, "xc"):
        td = mf.TDDFT()
    else:
        td = mf.TDHF()
    td.nstates = count
    td.singlet = True
    td.conv_tol = 1e-8
    td.kernel()
    if len(td.e) != count or not np.all(td.converged):
        raise RuntimeError("missing or unconverged excitation, reduce --states or check reference")
    if not np.isrealobj(td.e) or not np.isfinite(td.e).all() or np.any(td.e <= 0):
        raise ValueError("expected finite positive real excitation energies")
    strengths = td.oscillator_strength(gauge="length")
    moments = td.transition_dipole()
    if not np.isfinite(moments).all() or not np.isfinite(strengths).all() or np.any(strengths < 0):
        raise ValueError("invalid transition properties")
    rows = []
    for n, (root, strength, mu) in enumerate(zip(td.e, strengths, moments, strict=True), 1):
        ev = float(root * nist.HARTREE2EV)
        rows.append(
            dict(
                state=n,
                energy_ev=ev,
                wavelength_nm=HC_EV_NM / ev,
                oscillator_strength=float(strength),
                transition_dipole_au=mu.tolist(),
            )
        )
    return rows


def spectrum(rows, fwhm):
    """Area-normalized Gaussians in energy. Retain only positive photon energies."""
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError("expected positive finite --fwhm-ev")
    sigma = fwhm / np.sqrt(8 * np.log(2))
    centers = [r["energy_ev"] for r in rows]
    lo = max(sigma / 16, min(centers) - 7 * sigma)
    hi = max(centers) + 7 * sigma
    samples = (hi - lo) / (sigma / 16)
    if not np.isfinite(samples) or samples > 200000 or hi <= lo:
        raise ValueError("unresolvable profile, adjust --fwhm-ev")
    energy = np.linspace(lo, hi, int(np.ceil(samples)) + 1)
    intensity = np.zeros_like(energy)
    for row in rows:
        z = (energy - row["energy_ev"]) / sigma
        intensity += row["oscillator_strength"] * np.exp(-0.5 * z * z)
    return energy, intensity / (np.sqrt(2 * np.pi) * sigma)


def plot(path, report, energy, density):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 5), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    top.plot(energy, density, color="#00695f", linewidth=1.8)
    top.fill_between(energy, density, color="#009688", alpha=0.13)
    top.set_ylabel("Strength density (eV⁻¹)")
    method = report["response"] + (" / TDA" if report["tamm_dancoff"] else "")
    top.set_title(
        f"{method} · {report['method'].upper()} / {report['basis']} · FWHM {report['fwhm_ev']:g} eV",
        loc="left",
        pad=15,
    )
    for row in report["transitions"]:
        bottom.vlines(row["energy_ev"], 0, row["oscillator_strength"], color="#a94716", lw=2)
    bottom.set_xlabel("Photon energy (eV)")
    bottom.set_ylabel("Strength f")
    for axis in [top, bottom]:
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
        axis.set_ylim(bottom=0)
        axis.margins(x=0.02)
    with path.open("xb") as stream:
        fig.savefig(stream, format="svg")


def calculate(args):
    if args.multiplicity != 1:
        raise ValueError("only closed-shell singlet references are supported")
    with staged_outputs(
        plot_svg=args.plot_svg,
        spectrum_csv=args.spectrum_csv,
        message="choose a distinct new spectrum output path for each file",
    ) as stage:
        ids, symbols, xyz = geometry(args)
        mf = solve(reference(args, symbols, xyz))
        rows = transitions(mf, args.states, args.tda)
        result = metadata(args, ids, mf)
        response = "TDHF" if args.method == "hf" else "TDDFT"
        result.update(
            response=response,
            tamm_dancoff=args.tda,
            gauge="length",
            transitions=rows,
            partial_strength_sum=sum(r["oscillator_strength"] for r in rows),
        )
        if args.spectrum_csv or args.plot_svg:
            energy, density = spectrum(rows, args.fwhm_ev)
            result.update(fwhm_ev=args.fwhm_ev, profile_points=len(energy))
        if args.plot_svg:
            plot(stage["plot_svg"], result, energy, density)
        if args.spectrum_csv:
            with stage["spectrum_csv"].open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["energy_ev", "wavelength_nm", "strength_per_ev"])
                writer.writerows(zip(energy, HC_EV_NM / energy, density))
        if args.plot_svg or args.spectrum_csv:
            stage.publish()
    return result


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument("--states", type=int, default=5, help="number of singlet roots")
    cli.add_argument("--tda", action="store_true", help="use the Tamm-Dancoff approximation")
    cli.add_argument("--spectrum-csv", type=Path, help="new path for a Gaussian profile")
    cli.add_argument("--plot-svg", type=Path, help="new path for a two-panel spectral plot")
    cli.add_argument("--fwhm-ev", type=float, default=0.2, help="profile FWHM in eV")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
