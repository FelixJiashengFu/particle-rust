"""Step-halving test for the bundled NVE force-shifted Lennard-Jones system."""

import argparse
import json
import math
import os
import subprocess
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from research import sha256


def _build_nve_config(example_path, dt):
    import yaml

    model = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict) or not isinstance(model.get("simulation"), dict):
        raise ValueError("expected a simulation mapping in shifted-lj.yml")
    simulation = dict(model["simulation"])
    simulation["integrator"] = "velocityVerlet"
    simulation["dT"] = dt
    return yaml.safe_dump({**model, "simulation": simulation}, sort_keys=False)


def check(binary, out, *, seed=42, backend="cpu"):
    import physical_validation as pv

    # Hold the physical interval, sample times, particle locations and velocities
    # fixed. Only the integration timestep and number of updates change.
    if not 0 <= seed < 2**64 or backend not in ("cpu", "gpu"):
        raise ValueError("use an unsigned 64-bit seed and cpu or gpu")
    if out.exists() or out.is_symlink():
        raise ValueError("output already exists")
    binary = binary.resolve(strict=True)
    example = Path(__file__).with_name("examples") / "shifted-lj.yml"
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".nve-", dir=out.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        runs: list[dict[str, Any]] = []
        simulations = []
        for stride in (1, 2, 4):
            dt = 0.008 / stride
            name = f"nve-{dt:.3f}"
            (folder / (name + ".yml")).write_text(_build_nve_config(example, dt), encoding="utf-8")
            args = [
                "run",
                name + ".yml",
                "--steps",
                str(125 * stride),
                "--thermo-every",
                str(stride),
                "--seed",
                str(seed),
                "--backend",
                backend,
                "--out-csv",
                name + ".csv",
                "--out-json",
                name + ".json",
            ]
            subprocess.run([binary, *args], cwd=folder, check=True, stdout=subprocess.DEVNULL)
            summary = json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))
            p = summary["provenance"]
            if (
                summary["integrator"] != "VelocityVerlet"
                or summary["thermostat"] != "None"
                or p["annealing"]
                or p["seed"] != seed
                or p["backend"] != backend
                or not math.isclose(dt, p["dt"], rel_tol=1e-6)
            ):
                raise ValueError("incompatible native run metadata")
            data = np.genfromtxt(folder / (name + ".csv"), delimiter=",", names=True)
            energy = data["total_energy"]
            if (
                len(energy) != 126
                or not np.isfinite(energy).all()
                or energy.std() == 0
                or not np.allclose(data["time"], np.arange(126) * 0.008, rtol=1e-6, atol=1e-8)
            ):
                raise ValueError("invalid energy data or unequal simulation windows")
            if runs and not math.isclose(runs[0]["e0"], energy[0], abs_tol=0.001):
                raise ValueError("initial energies differ")
            obs = pv.data.ObservableData(constant_of_motion=energy)
            simulations.append(pv.data.SimulationData(dt=dt, observables=obs))
            runs.append(
                dict(
                    dt=dt,
                    steps=125 * stride,
                    argv=args,
                    e0=float(energy[0]),
                    energy_sd=float(energy.std()),
                    delta_energy=float(energy[-1] - energy[0]),
                )
            )
        # https://physical-validation.readthedocs.io/en/stable/examples/integrator_validation.html
        deviation = float(pv.integrator.convergence(simulations, verbose=False))
        ratios = [a["energy_sd"] / b["energy_sd"] for a, b in zip(runs, runs[1:])]
        report = dict(
            backend=backend,
            seed=seed,
            binary_sha256=sha256(binary),
            physical_validation=version("physical-validation"),
            samples_per_run=126,
            runs=runs,
            expected_ratio=4,
            measured_ratios=ratios,
            max_relative_deviation=deviation,
        )
        (folder / "convergence.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        folder.rename(out)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, required=not os.environ.get("HIVE_BIN"), default=os.environ.get("HIVE_BIN")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    try:
        print(json.dumps(check(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
