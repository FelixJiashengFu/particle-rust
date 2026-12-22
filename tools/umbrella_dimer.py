"""OpenMM radial umbrella benchmark for a model pair with a common outer harmonic wall."""

from __future__ import annotations

import math
from importlib.metadata import version

from umbrella_windows import R_KJ, TEMPERATURE, Window, validate_sampling

MASS_DA = 39.948
SIGMA_NM = 0.34
EPSILON_KBT = 2.0
KAPPA = 250.0
WALL_START_NM = 1.10
WALL_KAPPA = 1000.0
FRICTION_PER_PS = 6.0
CENTERS = tuple(i / 100 for i in range(34, 107, 6))
PAIR_ENERGY = "rt*(4*epsilon*((sigma/r)^12-(sigma/r)^6) + 0.5*kappa*(r-center)^2 + 0.5*wall_kappa*max(0,r-wall_start)^2)"


def _radial_moments(center: float) -> tuple[float, float]:
    # Integrate over orientations first. Only the center-dependent umbrella is removed by WHAM.
    import numpy as np

    r = np.linspace(0.1, 2.0, 19001)
    u = 4 * EPSILON_KBT * ((SIGMA_NM / r) ** 12 - (SIGMA_NM / r) ** 6)
    u += 0.5 * WALL_KAPPA * np.maximum(0.0, r - WALL_START_NM) ** 2
    weights = r**2 * np.exp(-u - 0.5 * KAPPA * (r - center) ** 2)
    average = float(np.average(r, weights=weights))
    variance = float(np.average((r - average) ** 2, weights=weights))
    return average, math.sqrt(variance)


def _system(center: float):
    import openmm as mm

    system = mm.System()
    system.addParticle(MASS_DA)
    system.addParticle(MASS_DA)
    # Only one interacting pair. No cutoff, box, constraints or periodic images.
    force = mm.CustomBondForce(PAIR_ENERGY)
    force.addGlobalParameter("rt", R_KJ * TEMPERATURE)
    force.addGlobalParameter("epsilon", EPSILON_KBT)
    force.addGlobalParameter("sigma", SIGMA_NM)
    force.addGlobalParameter("kappa", KAPPA)
    force.addGlobalParameter("center", center)
    force.addGlobalParameter("wall_start", WALL_START_NM)
    force.addGlobalParameter("wall_kappa", WALL_KAPPA)
    force.setUsesPeriodicBoundaryConditions(False)
    force.addBond(0, 1, [])
    system.addForce(force)
    return system


def _sample(
    index: int, center: float, seed: int, samples: int, equil_steps: int, stride: int, dt: float
) -> Window:
    import openmm as mm
    from openmm import unit

    system = _system(center)
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE, FRICTION_PER_PS, dt)
    integrator.setRandomNumberSeed(seed)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions([[-center / 2, 0, 0], [center / 2, 0, 0]])
    context.setVelocitiesToTemperature(TEMPERATURE, seed + 1)
    integrator.step(equil_steps)
    values = []
    for _ in range(samples):
        integrator.step(stride)
        state = context.getState(positions=True)
        positions = state.getPositions().value_in_unit(unit.nanometer)
        r = math.dist(positions[0], positions[1])
        if not math.isfinite(r) or r <= 0:
            raise ValueError(f"invalid separation in window {index}")
        values.append(r)
    expected, sd = _radial_moments(center)
    source = dict(
        integrator_seed=seed,
        velocity_seed=seed + 1,
        expected_mean=expected,
        expected_sd=sd,
        mean_error=math.fsum(values) / len(values) - expected,
    )
    return Window(f"r{index:02d}", center, KAPPA, equil_steps + stride, stride, values, source)


def dimer_windows(
    seed: int, samples: int, equil_steps: int, stride: int, *, half_step: bool = False
) -> tuple[list[Window], dict]:
    """Sample the restrained distance in nm at 2 fs or 1 fs over matched time grids."""
    factor = 2 if half_step else 1
    dt = 0.002 / factor
    equil_steps *= factor
    stride *= factor
    validate_sampling(len(CENTERS), seed, samples, equil_steps, stride)
    windows = [
        _sample(i, center, seed + 2 * i, samples, equil_steps, stride, dt) for i, center in enumerate(CENTERS)
    ]
    return windows, dict(
        source="OpenMM",
        model="confined-lj-dimer",
        openmm_version=version("openmm"),
        platform="Reference",
        integrator="LangevinMiddleIntegrator",
        temperature_k=TEMPERATURE,
        mass_per_particle_da=MASS_DA,
        friction_per_ps=FRICTION_PER_PS,
        dt=dt,
        time_unit="ps",
        equil_steps=equil_steps,
        seed=seed,
        cv="r",
        cv_unit="nm",
        dimensions=3,
        periodic=False,
        cutoff_nm=None,
        sigma_nm=SIGMA_NM,
        epsilon_kbt=EPSILON_KBT,
        wall_start_nm=WALL_START_NM,
        wall_kappa_kbt_nm2=WALL_KAPPA,
        rt_kj_mol=R_KJ * TEMPERATURE,
        energy_expression_kj_mol=PAIR_ENERGY,
        analytic_pmf_kbt="8*((0.34/r)^12-(0.34/r)^6)+500*max(0,r-1.1)^2-2*ln(r)",
        expected_mean_method="Radial Boltzmann weights on 19001 equally spaced points from 0.1 to 2 nm",
        note=(
            "Synthetic confined pair. The common outer wall is part of the target Hamiltonian and remains "
            "after removing the umbrellas. The radial PMF includes the 3D shell factor r². "
            "No standard-state binding free energy is inferred."
        ),
    )
