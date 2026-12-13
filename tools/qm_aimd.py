"""Isolated Born-Oppenheimer molecular dynamics with velocity Verlet and NVE diagnostics."""

from pathlib import Path

import numpy as np

from molecular_qm import geometry, metadata, parser, run_cli, staged_outputs
from qm_engine import Engine, backend_options


def initial_velocity(mass, thermal_energy, seed):
    """Gaussian draws, remove translation, then rescale to the requested initial K."""
    if thermal_energy == 0:
        return np.zeros((len(mass), 3))
    v = np.random.default_rng(seed).standard_normal((len(mass), 3)) / np.sqrt(mass)
    v -= np.sum(mass * v, axis=0) / mass.sum()
    return v * np.sqrt((v.size - 3) * thermal_energy / np.sum(mass * v**2))


def advance(position, velocity, force, mass, dt, point):
    """One kick-drift-kick step. All quantities including the callback use atomic units."""
    half = velocity + (dt / 2) * force / mass
    x = position + dt * half
    energy, f = point(x)
    return x, half + (dt / 2) * f / mass, f, energy


def frame(stream, ids, symbols, x, v, f, record):
    from pyscf.data import nist

    print(len(ids), file=stream)
    print(
        "Properties=species:S:1:pos:R:3:id:I:1:vel_angstrom_fs:R:3:forces:R:3",
        'pbc="F F F"',
        f"Step={record['step']} time_fs={record['time_fs']:.12g}",
        f"energy={record['potential_eh'] * nist.HARTREE2EV:.15g}",
        file=stream,
    )
    for idx, s, r, vel, force in zip(ids, symbols, x, v, f, strict=True):
        print(s, *r, idx, *vel, *force, file=stream)


def calculate(args):
    if args.steps < 1 or not 0 < args.dt_fs <= 2 or args.seed < 0:
        raise ValueError("require positive step count, 0 < dt <= 2 fs and nonnegative seed")
    if not 0 <= args.temperature <= 10000:
        raise ValueError("initial temperature must be between 0 and 10000 K")
    with staged_outputs(out=args.out, message="choose a fresh trajectory filename") as stage:
        ids, symbols, xyz = geometry(args)
        if len(ids) < 2:
            raise ValueError("need at least two atoms")
        from pyscf.data import nist

        engine = Engine(args)
        initial, force = engine.evaluate(symbols, xyz)
        potential = float(initial.e_tot)
        result = metadata(args, ids, initial)
        masses = initial.mol.atom_mass_list(isotope_avg=True)
        mass = masses[:, None] * nist.AMU2AU
        fs_per_au = nist.HBAR / nist.HARTREE2J * 1e15
        kb = nist.BOLTZMANN / nist.HARTREE2J
        dt = args.dt_fs / fs_per_au
        x = xyz / nist.BOHR
        v = initial_velocity(mass, args.temperature * kb, args.seed)
        dof = v.size - 3
        records = []

        def point(pos):
            return engine.point(symbols, pos * nist.BOHR)

        with stage["out"].open("x", encoding="utf-8") as stream:
            for i in range(args.steps + 1):
                if i:
                    x, v, force, potential = advance(x, v, force, mass, dt, point)
                kinetic = float(0.5 * np.sum(mass * v**2))
                total = kinetic + potential
                if not np.isfinite(total):
                    raise RuntimeError("non-finite NVE energy")
                if i == 0:
                    baseline = total
                drift = total - baseline
                if args.max_drift is not None and abs(drift) > args.max_drift:
                    raise RuntimeError(f"energy drift limit exceeded at step {i}: {drift} Eh")
                record = dict(
                    step=i,
                    time_fs=i * args.dt_fs,
                    potential_eh=potential,
                    kinetic_eh=kinetic,
                    total_eh=total,
                    drift_eh=drift,
                    temperature_k=2 * kinetic / (kb * dof),
                    momentum_au=np.sum(mass * v, axis=0).tolist(),
                )
                records.append(record)
                frame(
                    stream,
                    ids,
                    symbols,
                    x * nist.BOHR,
                    v * nist.BOHR / fs_per_au,
                    force * nist.HARTREE2EV / nist.BOHR,
                    record,
                )
        # Publish only complete trajectories, with exclusive destination creation.
        stage.publish()
    result.update(
        backend=engine.info,
        ensemble="NVE",
        masses_u=masses.tolist(),
        seed=args.seed,
        initial_temperature_k=args.temperature,
        dt_fs=args.dt_fs,
        degrees_of_freedom=dof,
        steps=args.steps,
        scf_calls=engine.calls,
        trajectory=args.out.name,
        records=records,
        max_abs_drift_eh=max(abs(r["drift_eh"]) for r in records),
    )
    return result


def positive(text):
    value = float(text)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("expected positive finite drift tolerance")
    return value


def command():
    cli = backend_options(parser(__doc__, modes=False))
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--dt-fs", type=float, default=0.1)
    cli.add_argument("--temperature", type=float, default=300.0, help="initial kelvin only")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--max-drift", type=positive, help="abort above this absolute energy drift in Eh")
    cli.add_argument("--out", type=Path, required=True, help="new nonperiodic Extended XYZ")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
