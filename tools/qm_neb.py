"""Climbing-image nudged elastic band between aligned, atom-mapped molecular minima."""

from argparse import Namespace
from pathlib import Path

import numpy as np

from molecular_qm import geometry, parser, run_cli, staged_outputs
from qm_engine import Engine, backend_options


def calculator(engine):
    from ase.calculators.calculator import Calculator, all_changes
    from ase.units import Bohr, Hartree

    class Molecular(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            if self.atoms is None:
                raise ValueError("atoms must be provided to calculate energy and forces")
            energy, force = engine.point(self.atoms.get_chemical_symbols(), self.atoms.positions)
            self.results = dict(energy=energy * Hartree, forces=force * (Hartree / Bohr))

    return Molecular()


def endpoints(args):
    ids, symbols, a = geometry(args)
    other = Namespace(
        **{
            **vars(args),
            "input": args.product,
            "conformer": None,
            "step": None,
            "element": None,
            "ids": None,
            "angstrom_per_unit": None,
        }
    )
    _, second, b = geometry(other)
    if symbols != second or len(ids) < 2 or not np.isfinite([a, b]).all():
        raise ValueError("supply finite endpoints with matching ordered elements")
    # Best proper rotation after centering. Preserve the supplied frame for interpolation.
    x, y = a - a.mean(axis=0), b - b.mean(axis=0)
    u, _, v = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.linalg.det(u @ v)
    if np.linalg.norm(x @ u @ v - y) < 1e-6:
        raise ValueError("endpoints differ only by rigid motion")
    return ids, symbols, a, b


def calculate(args):  # noqa: C901 - legacy function predating C901 gate
    if args.images < 3 or args.steps < 1 or not 0 < args.fmax <= 0.1:
        raise ValueError("need >=3 images, positive step limit and 0 < fmax <= 0.1 eV/A")
    with staged_outputs(peak=args.peak, message="choose a new path for the peak geometry") as stage:
        ids, symbols, a, b = endpoints(args)
        import ase
        import pyscf
        from ase import Atoms
        from ase.mep import NEB
        from ase.optimize import FIRE

        engine = Engine(args)
        images = [Atoms(symbols, positions=x) for x in np.linspace(a, b, args.images)]
        for image in images:
            image.calc = calculator(engine)
            if np.min(image.get_all_distances()[np.triu_indices(len(ids), 1)]) < 0.2:
                raise ValueError("linear path contains overlapping nuclei, check mapping and alignment")
        ends = [float(np.linalg.norm(im.get_forces(), axis=1).max()) for im in (images[0], images[-1])]
        if max(ends) > 0.02:
            raise ValueError("relax both endpoints at this level to <= 0.02 eV/angstrom")
        neb = NEB(images, method="improvedtangent", k=0.1)
        if args.interpolate == "idpp":
            neb.interpolate(method="idpp")
        stages = []
        for climb, tol in [(False, max(args.fmax, 0.05)), (True, args.fmax)]:
            neb.climb = climb
            opt = FIRE(neb, logfile=None, maxstep=0.08)
            opt.run(fmax=tol, steps=args.steps)
            residual = float(np.linalg.norm(neb.get_forces(), axis=1).max())
            if not residual <= tol:
                raise RuntimeError(f"NEB did not converge (climb={climb}, residual={residual} eV/A)")
            stages.append(dict(climb=climb, steps=opt.nsteps, max_neb_force_ev_per_angstrom=residual))
        energy = np.array([im.get_potential_energy() for im in images])
        peak = int(np.argmax(energy))
        if energy[peak] <= max(energy[0], energy[-1]):
            raise RuntimeError("no interior barrier above both endpoints")
        coords = np.array([im.positions for im in images])
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=(1, 2)))]
        if args.peak:
            with stage["peak"].open("x", encoding="utf-8") as out:
                print(len(ids), file=out)
                print("CI-NEB saddle guess in angstrom, verify by Hessian", file=out)
                for s, r in zip(symbols, coords[peak], strict=True):
                    print(s, *r, file=out)
            stage.publish()
    return dict(
        pyscf_version=pyscf.__version__,
        ase_version=ase.__version__,
        backend=engine.info,
        method=args.method,
        basis=args.basis,
        conv_tol=1e-10,
        dft_grid_level=3 if args.method != "hf" else None,
        charge=args.charge,
        multiplicity=args.multiplicity,
        ids=ids,
        symbols=symbols,
        scf_calls=engine.calls,
        stages=stages,
        interpolation=args.interpolate,
        endpoint_max_force_ev_per_angstrom=ends,
        peak_index=peak,
        forward_barrier_ev=float(energy[peak] - energy[0]),
        reverse_barrier_ev=float(energy[peak] - energy[-1]),
        energy_ev=energy.tolist(),
        arc_angstrom=arc.tolist(),
        xyz_angstrom=coords.tolist(),
    )


def command():
    cli = backend_options(parser(__doc__, modes=False))
    cli.add_argument("product", type=Path, help="plain molecular XYZ in same frame and atom order")
    cli.add_argument("--images", type=int, default=7, help="total, including endpoints")
    cli.add_argument("--interpolate", choices=["linear", "idpp"], default="linear")
    cli.add_argument("--fmax", type=float, default=0.01, help="eV/angstrom")
    cli.add_argument("--steps", type=int, default=150, help="per FIRE stage")
    cli.add_argument("--peak", type=Path, help="new XYZ for subsequent saddle search")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
