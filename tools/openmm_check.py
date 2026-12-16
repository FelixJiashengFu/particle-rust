"""Audit single-species, periodic force-shifted LJ snapshots against OpenMM Reference."""

import argparse
import csv
import json
import math
from importlib.metadata import version
from pathlib import Path

import numpy as np

from hive_xyz import frames


def _reference(frame, sigma, epsilon, rc):
    import openmm as mm

    if 2 * rc >= min(frame.box):
        raise ValueError("cutoff must be less than half each periodic length")
    system = mm.System()
    # Embed a 2D film in z=0 with no interactions between periodic images along z.
    sides = np.pad(frame.box, (0, 3 - len(frame.box)), constant_values=max(frame.box))
    system.setDefaultPeriodicBoxVectors(*np.diag(sides))
    # https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomNonbondedForce.html
    # Supply *only* energy. OpenMM differentiates it independently for each pair.
    energy = "4*eps*(u*(u-1)-c*(c-1)+6*(r/rc-1)*c*(2*c-1));u=(sigma/r)^6; c=(sigma/rc)^6"
    force = mm.CustomNonbondedForce(energy)
    for key, value in (("eps", epsilon), ("sigma", sigma), ("rc", rc)):
        force.addGlobalParameter(key, value)
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    force.setCutoffDistance(rc)
    force.setUseLongRangeCorrection(False)
    for _ in frame.ids:
        system.addParticle(1.0)
        force.addParticle([])
    system.addForce(force)
    return mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))


def audit(trajectory, thermo, *, sigma, epsilon, rc):  # noqa: C901 - legacy function predating C901 gate
    """Compare all frames and all active Cartesian components. No fitting or time integration."""
    from openmm import unit

    if not all(math.isfinite(v) and v > 0 for v in (sigma, epsilon, rc)):
        raise ValueError("sigma, epsilon and rc must be finite and positive")
    samples = {}
    with Path(thermo).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(line for line in stream if not line.startswith("#")):
            step = int(row["step"])
            if step in samples:
                raise ValueError("duplicate thermo step")
            samples[step] = (float(row["time"]), float(row["potential_energy"]))

    report = dict(
        openmm=version("openmm"),
        platform="Reference",
        sigma=sigma,
        epsilon=epsilon,
        rc=rc,
        units="reduced",
        passed=True,
        signal_frames=0,
        frames=[],
        max_abs_force_error=0.0,
        max_abs_energy_error=0.0,
    )
    context = None
    for frame in frames(trajectory, ("pos", "force")):
        if context is None:
            if len(np.unique(frame.species)) != 1 or len(frame.ids) < 2:
                raise ValueError("expected one species and at least two particles")
            context = _reference(frame, sigma, epsilon, rc)
        if frame.step not in samples:
            raise ValueError(f"missing thermo sample at step {frame.step}")
        time, potential = samples[frame.step]
        if not math.isclose(time, frame.time, rel_tol=0, abs_tol=2e-8) or not math.isfinite(potential):
            raise ValueError(f"invalid energy or mismatched time at step {frame.step}")
        d = len(frame.box)
        context.setPositions(np.pad(frame.vectors["pos"], ((0, 0), (0, 3 - d))))
        state = context.getState(energy=True, forces=True)
        ref = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)[:, :d]
        if not math.isfinite(ref) or not np.isfinite(force).all():
            raise ValueError(f"non-finite OpenMM result at step {frame.step}")
        df = np.abs(force - frame.vectors["force"])
        de = abs(ref - potential)
        # HIVE stores f32 and exports six decimal places. Include an absolute
        # floor near zero. Force clipping remains visible as a failed comparison.
        ok = bool(de <= 0.002 + 2e-5 * abs(ref) and np.all(df <= 0.002 + 1e-4 * np.abs(force)))
        if abs(ref) > 0.002 or np.max(np.abs(force)) > 0.002:
            report["signal_frames"] += 1
        report["passed"] &= ok
        report["frames"].append(
            dict(
                step=frame.step,
                particles=len(frame.ids),
                passed=ok,
                hive_energy=potential,
                reference_energy=ref,
                max_abs_force_error=float(df.max()),
                abs_energy_error=de,
            )
        )
        report["max_abs_force_error"] = max(report["max_abs_force_error"], float(df.max()))
        report["max_abs_energy_error"] = max(report["max_abs_energy_error"], de)
    if context is None:
        raise ValueError("empty trajectory")
    if report["passed"] and not report["signal_frames"]:
        report["passed"] = False
        report["reason"] = "no_resolvable_interaction"
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trajectory", type=Path)
    cli.add_argument("thermo", type=Path)
    for name in ("sigma", "epsilon", "rc"):
        cli.add_argument("--" + name, type=float, required=True)
    try:
        result = audit(**vars(cli.parse_args()))
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["passed"]:
            raise SystemExit(1)
    except (OSError, ArithmeticError, ValueError, KeyError, ImportError, csv.Error) as exc:
        cli.error(str(exc))
