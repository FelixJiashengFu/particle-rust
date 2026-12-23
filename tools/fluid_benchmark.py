"""Check constant pressure, viscosity and diffusion against published Lennard-Jones data."""

import argparse
import csv
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

# Linear force shift at 2.5 sigma, N = 10000: density, pressure, its error, energy per particle.
# https://www.nist.gov/mml/csd-mml/informatics/lammps-md-equation-state-pressure-vs-density-linear-force-shifted-potential
NIST = {
    0.75: [(0.7, 5.198e-2, 2.8e-4, -3.801), (0.8, 0.9281, 4.6e-4, -4.319), (0.9, 3.010, 2.9e-4, -4.732)],
    1.00: [
        (0.05, 4.230e-2, 4.4e-6, -0.3344),
        (0.1, 7.113e-2, 1.5e-5, -0.6599),
        (0.6, 0.3649, 1.6e-4, -3.121),
        (0.7, 0.9132, 2.6e-4, -3.624),
        (0.8, 2.206, 3.7e-4, -4.087),
        (0.9, 4.782, 5.6e-4, -4.423),
    ],
    1.50: [
        (0.1, 0.1349, 1.6e-5, -0.5241),
        (0.2, 0.2542, 2.7e-5, -1.015),
        (0.3, 0.3834, 6.2e-5, -1.484),
        (0.6, 1.422, 1.2e-4, -2.877),
        (0.7, 2.495, 4.7e-4, -3.316),
        (0.8, 4.466, 5.1e-4, -3.674),
        (0.9, 7.886, 7.2e-4, -3.876),
    ],
}
# States used by default. The rest of the table serves to estimate compressibilities.
STATES = [
    (0.75, 0.8),
    (0.75, 0.9),
    (1.0, 0.05),
    (1.0, 0.7),
    (1.0, 0.8),
    (1.0, 0.9),
    (1.5, 0.1),
    (1.5, 0.3),
    (1.5, 0.7),
    (1.5, 0.9),
]


class Transport(NamedTuple):
    temperature: float
    density: float
    viscosity: float
    viscosity_error: float
    diffusion: float


# K. Meier, dissertation, Universitaet der Bundeswehr Hamburg, 2002, tables D.2, D.3 and D.7, and
# J. Chem. Phys. 121, 3671 (2004): full potential, N = 1372. Viscosities carry 3 %, the value at the
# triple point is extrapolated to an infinite system. Diffusion is not corrected for system size.
TRANSPORT = [
    Transport(0.722, 0.8442, 3.258, 0.033, 0.0326),
    Transport(1.0, 0.7, 1.222, 0.037, 0.11111),
    Transport(1.2, 0.9, 3.627, 0.109, 0.048709),
]
# A liquid and a gas-like fluid, whose compressibilities differ by a factor of 15.
RESPONSE_STATES = [(1.0, 0.7), (1.5, 0.3)]
# Relative change of the pressure to either side of these states.
PRESSURE_SPAN = 0.2
# A shift at 5 sigma changes the force by 3e-4, which stands in for the full potential.
FULL_CUTOFF = 5.0
# The stress of these liquids is uncorrelated after two time units.
WINDOW = 2.5

MODEL = """name: LJ reference fluid
simulation:
  count: {count}
  threeDimensions: true
  size: {{ width: {edge:.6f}, height: {edge:.6f}, depth: {edge:.6f} }}
  boundary: periodic
  initialLattice: true
  initTemperature: {temperature}
  minGridSize: {cutoff}
  dT: 0.004
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: {target:.6f}
  maxVelocity: 1000
  maxForce: 1000000
  compressibility: {compressibility:.4g}
  barostatTau: {tau}
  barostatEvery: 10
particles:
  A: {{ mass: 1, distribution: 1, radius: 0.5 }}
interactions:
  lennardJones:
    A-A: {{ epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: {cutoff} }}
"""


@dataclass
class Protocol:
    binary: Path
    out: Path
    backend: str
    seeds: list[int]
    particles: int
    equilibrate: int
    steps: int
    threads: int | None = None

    def at_least(self, seeds, steps):
        """The same protocol, extended for quantities that converge slowly."""
        count = max(seeds, len(self.seeds))
        return replace(self, seeds=list(range(1, count + 1)), steps=max(steps, self.steps))


def compressibility(temperature, density):
    """Estimate of kappa_T from the neighboring entries of the table."""
    rows = NIST[temperature]
    rho, pressure = np.array([row[:2] for row in rows]).T
    slope = np.gradient(pressure, rho, edge_order=1)[list(rho).index(density)]
    return 1 / (density * slope)


def model(count, temperature, density, cutoff, kappa=0.1, tau=1.0):
    return MODEL.format(
        count=count,
        edge=(count / density) ** (1 / 3),
        temperature=temperature,
        target=3 * temperature,
        cutoff=cutoff,
        compressibility=kappa,
        tau=tau,
    )


def compare(value, error, reference, reference_error, tolerance, precision=0.01):
    """Pass within four combined errors, or within a tolerance that covers finite-size effects.

    A comparison with a combined relative error above `precision` accepts almost anything and
    fails too.
    """
    if not all(math.isfinite(v) for v in (value, error, reference, reference_error)) or error <= 0:
        raise ValueError("comparison needs finite values with a positive error")
    combined = math.hypot(error, reference_error)
    difference = value - reference
    precise = combined <= precision * abs(reference)
    return dict(
        value=value,
        error=error,
        reference=reference,
        reference_error=reference_error,
        deviation=difference / combined,
        relative=difference / abs(reference),
        precise=precise,
        passed=precise and abs(difference) <= max(4 * combined, tolerance * abs(reference)),
    )


def study(protocol, kind, name, yaml, options):
    """Run one native study and return its summary."""
    config = protocol.out / f"{name}.yml"
    config.write_text(yaml, encoding="utf-8")
    target = protocol.out / name
    command = [str(protocol.binary), "fluid", kind, str(config), "--backend", protocol.backend]
    command += ["--seeds", ",".join(map(str, protocol.seeds)), "--equilibrate", str(protocol.equilibrate)]
    command += ["--steps", str(protocol.steps), "--out", str(target), *options]
    environment = dict(os.environ)
    if protocol.threads:
        environment["RAYON_NUM_THREADS"] = str(protocol.threads)
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, env=environment)
    return json.loads((target / "summary.json").read_text(encoding="utf-8"))


def equation_of_state(protocol):
    rows = []
    for temperature, density in STATES:
        reference = next(row for row in NIST[temperature] if row[0] == density)
        _, pressure, pressure_error, energy = reference
        kappa = compressibility(temperature, density)
        yaml = model(protocol.particles, temperature, density, 2.5, kappa)
        name = f"eos-t{temperature}-r{density}"
        result = study(protocol, "state", name, yaml, ["--pressure", str(pressure)])["response"]
        rho, u = result["density"], result["potential_per_particle"]
        # A pressure error shifts the density by rho*kappa*dp. The energy follows the density.
        shift = density * kappa * pressure_error
        shared = dict(temperature=temperature, density=density, pressure=pressure)
        rows.append(
            dict(shared, quantity="density", **compare(rho["value"], rho["sem"], density, shift, 2e-3))
        )
        rows.append(
            dict(
                shared,
                quantity="energy",
                **compare(u["value"], u["sem"], energy, abs(energy) / density * shift + 5e-4, 2e-3),
            )
        )
    return rows


def mean_compressibility(results, step) -> tuple[float, float, float, float]:
    """Mean of kappa_T over a range of pressure, from fluctuations and from densities.

    `results` belong to three pressures that are `step` apart. The mean is an integral, which
    Simpson's rule takes over the fluctuations. It equals ln(rho_3/rho_1) over the range, for every
    system size.
    """
    kappas = [r["compressibility"] for r in results]
    low, high = results[0]["density"], results[2]["density"]
    weights = (1 / 6, 4 / 6, 1 / 6)
    fluctuation = sum(w * k["value"] for w, k in zip(weights, kappas, strict=True))
    fluctuation_error = math.hypot(*(w * k["sem"] for w, k in zip(weights, kappas, strict=True)))
    slope = math.log(high["value"] / low["value"]) / (2 * step)
    slope_error = math.hypot(*(r["sem"] / r["value"] for r in (low, high))) / (2 * step)
    return fluctuation, fluctuation_error, slope, slope_error


def response(protocol):
    """Fluctuations of the volume against the change of the density with pressure.

    A small box is enough and gets by with one CPU thread, so that all runs go side by side. A fast
    barostat yields more independent volumes and must not change their distribution.
    """
    protocol = replace(protocol.at_least(seeds=8, steps=100_000), backend="cpu", threads=1)

    def run(state, factor):
        temperature, density = state
        kappa = compressibility(temperature, density)
        pressure = factor * next(row[1] for row in NIST[temperature] if row[0] == density)
        yaml = model(216, temperature, density, 2.5, kappa, tau=0.25)
        name = f"response-t{temperature}-r{density}-p{pressure:.4f}"
        return study(protocol, "state", name, yaml, ["--pressure", str(pressure)])["response"]

    factors = (1 - PRESSURE_SPAN, 1, 1 + PRESSURE_SPAN)
    with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        pending = {state: [pool.submit(run, state, f) for f in factors] for state in RESPONSE_STATES}
        results = {state: [job.result() for job in jobs] for state, jobs in pending.items()}
    rows = []
    for (temperature, density), three in results.items():
        pressure = next(row[1] for row in NIST[temperature] if row[0] == density)
        values = mean_compressibility(three, PRESSURE_SPAN * pressure)
        shared = dict(temperature=temperature, density=density, pressure=pressure)
        rows.append(dict(shared, quantity="compressibility", **compare(*values, 0.0, 0.05)))
    return rows


def transport(protocol):
    protocol = protocol.at_least(seeds=8, steps=100_000)
    rows = []
    for state in TRANSPORT:
        temperature, density = state.temperature, state.density
        # A simple cubic start needs a cube number. 11^3 is the closest to the reference of 1372.
        yaml = model(1331, temperature, density, FULL_CUTOFF)
        name = f"transport-t{temperature}-r{density}"
        result = study(protocol, "viscosity", name, yaml, ["--window", str(WINDOW)])
        eta, (species,) = result["viscosity"], result["diffusion"]
        shared = dict(temperature=temperature, density=density, pressure=result["pressure"]["value"])
        rows.append(
            dict(
                shared,
                quantity="viscosity",
                **compare(eta["value"], eta["sem"], state.viscosity, state.viscosity_error, 0.05, 0.05),
            )
        )
        d = species["periodic"]
        rows.append(
            dict(
                shared,
                quantity="diffusion",
                **compare(d["value"], d["sem"], state.diffusion, 0.01 * state.diffusion, 0.03, 0.02),
            )
        )
    return rows


def openmm_averages(temperature, pressure, density, count, steps, seed):
    """Density and energy of the same model with OpenMM's Monte Carlo barostat."""
    import openmm as mm

    kelvin = temperature / 0.00831446261815324
    edge = (count / density) ** (1 / 3)
    side = round(count ** (1 / 3))
    system = mm.System()
    system.setDefaultPeriodicBoxVectors([edge, 0, 0], [0, edge, 0], [0, 0, edge])
    energy = "4*(u*(u-1)-c*(c-1)+6*(r/2.5-1)*c*(2*c-1));u=(1/r)^6; c=(1/2.5)^6"
    force = mm.CustomNonbondedForce(energy)
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(2.5)
    for _ in range(count):
        system.addParticle(1.0)
        force.addParticle([])
    system.addForce(force)
    # OpenMM expects bar. One kJ/mol/nm^3 is 16.6053906717 bar.
    barostat = mm.MonteCarloBarostat(pressure * 16.6053906717, kelvin, 25)
    barostat.setRandomNumberSeed(seed)
    system.addForce(barostat)
    integrator = mm.LangevinMiddleIntegrator(kelvin, 1.0, 0.004)
    integrator.setRandomNumberSeed(seed)
    context = mm.Context(system, integrator)
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)
    context.setPositions((grid + 0.5) * edge / side)
    context.setVelocitiesToTemperature(kelvin, seed)
    integrator.step(steps // 4)
    volumes, energies = [], []
    for _ in range(steps // 50):
        integrator.step(50)
        state = context.getState(energy=True)
        volumes.append(state.getPeriodicBoxVolume()._value)
        energies.append(state.getPotentialEnergy()._value / count)
    return count / np.mean(volumes), float(np.mean(energies))


def openmm(protocol):
    """Both codes at the same state, without any published number in between."""
    protocol = protocol.at_least(seeds=8, steps=40_000)
    rows = []
    for temperature, density in RESPONSE_STATES:
        _, pressure, *_ = next(row for row in NIST[temperature] if row[0] == density)
        yaml = model(1000, temperature, density, 2.5, compressibility(temperature, density))
        name = f"openmm-t{temperature}-r{density}"
        native = study(protocol, "state", name, yaml, ["--pressure", str(pressure)])["response"]
        runs = [
            openmm_averages(temperature, pressure, density, 1000, protocol.steps, seed)
            for seed in protocol.seeds
        ]
        shared = dict(temperature=temperature, density=density, pressure=pressure)
        keys = dict(density="density", energy="potential_per_particle")
        for (quantity, key), values in zip(keys.items(), np.array(runs).T, strict=True):
            error = float(values.std(ddof=1) / math.sqrt(len(values)))
            mine = native[key]
            reference = float(values.mean())
            result = compare(mine["value"], mine["sem"], reference, error, 2e-3)
            rows.append(dict(shared, quantity=quantity, **result))
    return rows


PARTS = dict(eos=equation_of_state, response=response, transport=transport, openmm=openmm)


def write(protocol, part, rows):
    with (protocol.out / f"{part}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{part}: {sum(row['passed'] for row in rows)} of {len(rows)} comparisons passed")
    for row in rows:
        verdict = "" if row["passed"] else "  FAILED" if row["precise"] else "  TOO IMPRECISE"
        print(
            f"  T={row['temperature']:<6} rho={row['density']:<7} {row['quantity']:<16}"
            f"{row['value']:.5f} +- {row['error']:.5f}  reference {row['reference']:.5f}"
            f"  {100 * row['relative']:+.2f} %  {row['deviation']:+.1f} sigma{verdict}"
        )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "parts", nargs="*", metavar="PART", help="eos, response, transport or openmm [default: eos]"
    )
    cli.add_argument("--binary", type=Path, default=os.environ.get("HIVE_BIN"), help="native executable")
    cli.add_argument("--out", type=Path, required=True, help="new directory")
    cli.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    cli.add_argument("--seeds", type=int, default=4, help="independent runs per state")
    cli.add_argument("--particles", type=int, default=2744, help="cube number, for eos")
    cli.add_argument("--equilibrate", type=int, default=10_000)
    cli.add_argument("--steps", type=int, default=20_000)
    args = cli.parse_args(argv)
    parts = args.parts or ["eos"]
    if unknown := set(parts) - set(PARTS):
        cli.error(f"unknown part: {', '.join(sorted(unknown))}")
    if args.binary is None or not args.binary.is_file():
        cli.error("--binary needs the native executable")
    if args.seeds < 2 or round(args.particles ** (1 / 3)) ** 3 != args.particles:
        cli.error("use at least two seeds and a cube number of particles")
    args.out.mkdir(parents=True)
    protocol = Protocol(
        binary=args.binary.resolve(),
        out=args.out,
        backend=args.backend,
        seeds=list(range(1, args.seeds + 1)),
        particles=args.particles,
        equilibrate=args.equilibrate,
        steps=args.steps,
    )
    passed = True
    for part in parts:
        rows = PARTS[part](protocol)
        write(protocol, part, rows)
        passed &= all(row["passed"] for row in rows)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
