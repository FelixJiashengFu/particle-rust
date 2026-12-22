"""Prepare nonperiodic harmonic umbrella CSVs and accompanying .csv.json provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev
from typing import Any, BinaryIO

R_KJ = 0.00831446261815324  # kJ mol^-1 K^-1
MAX_SAMPLES = 1_000_000
CSV_LIMIT = 64 * 1024**2
CENTERS = tuple(i / 5 for i in range(-6, 7))
KAPPA = 24.0
TEMPERATURE = 300.0
DOUBLE_WELL = "rt*(3*(x^2-1)^2 + 0.5*kappa*((x-center)^2+y^2+z^2))"


@dataclass
class Window:
    label: str
    center: float
    kappa: float
    first_step: int
    stride: int
    values: list[float]
    source: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return dict(
            label=self.label,
            center=self.center,
            kappa=self.kappa,
            first_step=self.first_step,
            stride=self.stride,
            samples=len(self.values),
            mean=mean(self.values),
            sd=stdev(self.values),
            min=min(self.values),
            max=max(self.values),
            **self.source,
        )


def _expected_mean(center: float) -> float:
    # The y,z integrals are independent of x. Tail weights at |x|=4 are below exp(-675).
    import numpy as np

    x = np.linspace(-4.0, 4.0, 8193)
    weights = np.exp(-3 * (x**2 - 1) ** 2 - 0.5 * KAPPA * (x - center) ** 2)
    return float(np.average(x, weights=weights))


def _sample(index: int, center: float, seed: int, samples: int, equil_steps: int, stride: int) -> Window:
    import openmm as mm
    from openmm import unit

    system = mm.System()
    system.addParticle(1.0)
    force = mm.CustomExternalForce(DOUBLE_WELL)
    force.addGlobalParameter("rt", R_KJ * TEMPERATURE)
    force.addGlobalParameter("kappa", KAPPA)
    force.addGlobalParameter("center", center)
    force.addParticle(0, [])
    system.addForce(force)
    integrator = mm.LangevinMiddleIntegrator(TEMPERATURE, 8.0, 0.004)
    integrator.setRandomNumberSeed(seed)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions([[center, 0.0, 0.0]])
    context.setVelocitiesToTemperature(TEMPERATURE, seed + 1)
    integrator.step(equil_steps)
    values = []
    for _ in range(samples):
        integrator.step(stride)
        state = context.getState(positions=True)
        x = state.getPositions().value_in_unit(unit.nanometer)[0][0]
        if not math.isfinite(x):
            raise ValueError(f"non-finite coordinate in window {index}")
        values.append(x)
    expected = _expected_mean(center)
    source = dict(
        integrator_seed=seed,
        velocity_seed=seed + 1,
        expected_mean=expected,
        mean_error=mean(values) - expected,
    )
    return Window(f"w{index:02d}", center, KAPPA, equil_steps + stride, stride, values, source)


def validate_sampling(n: int, seed: int, samples: int, equil_steps: int, stride: int) -> None:
    if not 1 <= seed <= 2**31 - 2 * n:
        raise ValueError(f"use a positive seed with space for {2 * n} signed 32-bit seeds")
    if samples < 2 or samples * n > MAX_SAMPLES:
        raise ValueError("need >=2 samples per window and <=1,000,000 total")
    if not (1 <= stride < 2**31 and 1 <= equil_steps < 2**31):
        raise ValueError("stride and equil-steps must be positive 32-bit integers")


def openmm_windows(seed: int, samples: int, equil_steps: int, stride: int) -> tuple[list[Window], dict]:
    """Sample a separable test system with known equilibrium PMF and independent random streams."""
    validate_sampling(len(CENTERS), seed, samples, equil_steps, stride)
    windows = [
        _sample(i, center, seed + 2 * i, samples, equil_steps, stride) for i, center in enumerate(CENTERS)
    ]
    return windows, dict(
        source="OpenMM",
        model="double-well",
        openmm_version=version("openmm"),
        platform="Reference",
        integrator="LangevinMiddleIntegrator",
        temperature_k=TEMPERATURE,
        mass_da=1.0,
        friction_per_ps=8.0,
        dt=0.004,
        time_unit="ps",
        equil_steps=equil_steps,
        seed=seed,
        cv="x",
        cv_unit="nm",
        energy_expression_kj_mol=DOUBLE_WELL,
        rt_kj_mol=R_KJ * TEMPERATURE,
        analytic_pmf_kbt="3*(x^2-1)^2",
        analytic_barrier_kbt=3.0,
        expected_mean_method="Boltzmann weights on 8193 equally spaced points from -4 to +4 nm",
        note="Synthetic double well. Check correlations and independent seeds before inferring uncertainty.",
    )


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _keys(obj: Any, required: str, optional: str = "") -> None:
    fields = set(required.split())
    if not isinstance(obj, dict) or not fields <= obj.keys() <= fields.union(optional.split()):
        raise ValueError(f"expected exactly these fields [{required}] with optional [{optional}]")


def _number(value: Any, name: str, positive: bool = False) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"invalid {name}")
    return float(value)


def _validate_manifest(spec: dict) -> float:
    _keys(spec, "cv cv_unit time_unit dt temperature_k energy_unit windows", "bias discard")
    names = [spec["cv"]] + ([spec["bias"]] if "bias" in spec else [])
    if any(not isinstance(k, str) or not re.fullmatch(r"[\w.-]+", k) for k in names):
        raise ValueError("expected named CV and optional bias columns")
    if len(set(names + ["time"])) != len(names) + 1:
        raise ValueError("time, CV and optional bias columns must be distinct")
    if spec["cv_unit"] not in ("nm", "angstrom", "1") or spec["time_unit"] not in ("ps", "fs"):
        raise ValueError("use nm/angstrom/1 and ps/fs")
    _number(spec["dt"], "dt", positive=True)
    discard = spec.get("discard", 0)
    if type(discard) is not int or discard < 0:
        raise ValueError("discard must be a nonnegative integer")
    if not isinstance(spec["windows"], list) or not 2 <= len(spec["windows"]) <= 256:
        raise ValueError("expected 2 to 256 windows")
    thermal = R_KJ * _number(spec["temperature_k"], "temperature_k", positive=True)
    if spec["energy_unit"] not in ("kJ/mol", "kcal/mol", "kBT"):
        raise ValueError("energy_unit must be kJ/mol, kcal/mol or kBT")
    return _number(
        {"kJ/mol": thermal, "kcal/mol": thermal / 4.184, "kBT": 1.0}[spec["energy_unit"]], "RT", True
    )


def _column_indices(fields: list[str], spec: dict) -> tuple[int, ...]:
    required = ["time", spec["cv"]]
    if "bias" in spec:
        required.append(spec["bias"])
    if len(fields) != len(set(fields)) or not set(required).issubset(fields):
        raise ValueError(f"need unique FIELDS including {required}")
    return tuple(fields.index(name) for name in required)


def _read_values(row: list[str], positions: tuple[int, ...], line_number: int) -> list[float]:
    fields = [row[i] for i in positions]
    if any(not value.isascii() or "_" in value for value in fields):
        raise ValueError(f"line {line_number}: invalid numeric field")
    values = [float(v) for v in fields]
    if not all(math.isfinite(x) for x in values):
        raise ValueError(f"line {line_number}: non-finite data")
    return values


def _colvar_rows(stream: BinaryIO, digest: Any, spec: dict) -> Iterator[tuple[int, list[float]]]:
    fields: list[str] = []
    positions: tuple[int, ...] = ()
    for line_number, raw in enumerate(iter(lambda: stream.readline(1024**2 + 1), b""), 1):
        if len(raw) > 1024**2 or stream.tell() > 256 * 1024**2:
            raise ValueError("COLVAR exceeds 1 MiB per line or 256 MiB per file")
        digest.update(raw)
        row = raw.decode("utf-8-sig").split()
        if row[:2] == ["#!", "FIELDS"]:
            if fields and row[2:] != fields:
                raise ValueError("changed FIELDS on restart")
            fields = row[2:]
            positions = _column_indices(fields, spec)
        elif row[:2] == ["#!", "SET"] and row[2:3] in ([f"min_{spec['cv']}"], [f"max_{spec['cv']}"]):
            raise ValueError("periodic CV metadata cannot be used with linear umbrellas")
        elif row and not row[0].startswith("#"):
            if len(row) != len(fields):
                raise ValueError(f"line {line_number}: data do not match #! FIELDS")
            yield line_number, _read_values(row, positions, line_number)


def time_to_step(time: float, dt: float) -> int:
    """Recover an integral simulation step from a printed absolute time, with no guessed offset."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    ratio = time / dt
    if not 0 <= ratio < 2**53:
        raise ValueError("time/dt must be nonnegative and resolvable")
    step = round(ratio)
    # PLUMED PRINT commonly writes six decimal places. Reject ambiguous grid assignments.
    tolerance = min(0.01 * dt, 5.01e-7 + 2 * math.ulp(time))
    if abs(time - step * dt) > tolerance:
        raise ValueError("time is off the integrator step grid")
    return step


def _check_bias(x: float, center: float, kappa: float, observed: float) -> None:
    # RESTRAINT with one ARG, no SLOPE. Bound propagation of PRINT rounding in x and bias.
    dx = x - center
    predicted = 0.5 * kappa * dx**2
    half = 5.01e-7
    tolerance = half * (1 + kappa * (abs(dx) + 0.5 * half))
    if not math.isfinite(predicted + tolerance) or observed < 0 or abs(predicted - observed) > tolerance:
        raise ValueError(f"inconsistent harmonic bias: {observed} vs {predicted}")


def _read_window(path: Path, entry: dict, spec: dict, thermal: float, remaining: int) -> Window:
    center = _number(entry["center"], "center")
    raw_kappa = _number(entry["kappa"], "kappa", True)
    kappa = _number(raw_kappa / thermal, "reduced kappa", True)
    digest = hashlib.sha256()
    values: list[float] = []
    first = stride = 0
    discard = spec.get("discard", 0)
    with path.open("rb") as stream:
        for i, (line, row) in enumerate(_colvar_rows(stream, digest, spec)):
            step = time_to_step(row[0], spec["dt"])
            if i == 0:
                first = step
            elif i == 1:
                stride = step - first
            if i and (stride <= 0 or step != first + i * stride):
                raise ValueError(f"line {line}: expected uniform increasing steps")
            if len(row) == 3:
                _check_bias(row[1], center, raw_kappa, row[2])
            if i >= discard:
                if len(values) >= remaining:
                    raise ValueError("more than 1,000,000 samples in total")
                values.append(row[1])
    if len(values) < 2:
        raise ValueError("need >=2 samples after discard")
    source = dict(file=entry["file"], sha256=digest.hexdigest(), input_kappa=raw_kappa)
    return Window(entry["label"], center, kappa, first + discard * stride, stride, values, source)


def _source_path(folder: Path, entry: dict) -> Path:
    _keys(entry, "label file center kappa")
    if not isinstance(entry["label"], str) or not re.fullmatch(
        r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", entry["label"]
    ):
        raise ValueError("invalid window label")
    if not isinstance(entry["file"], str) or Path(entry["file"]).anchor:
        raise ValueError("expected relative file path")
    path = (folder / entry["file"]).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError("COLVAR must be a regular file under the manifest directory")
    return path


def plumed_windows(manifest: Path) -> tuple[list[Window], dict]:
    """Read fixed harmonic umbrellas from PLUMED PRINT files. No PLUMED runtime needed."""
    with manifest.open("rb") as stream:
        raw = stream.read(1024**2 + 1)
    if len(raw) > 1024**2:
        raise ValueError("manifest exceeds 1 MiB")
    spec = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_keys)
    thermal = _validate_manifest(spec)
    windows: list[Window] = []
    remaining = MAX_SAMPLES
    for entry in spec.pop("windows"):
        path = _source_path(manifest.parent.resolve(), entry)
        try:
            window = _read_window(path, entry, spec, thermal, remaining)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if any(w.label == window.label or w.source["sha256"] == window.source["sha256"] for w in windows):
            raise ValueError("duplicate label or identical COLVAR inputs")
        if windows and window.center <= windows[-1].center:
            raise ValueError("centers must be strictly increasing")
        windows.append(window)
        remaining -= len(window.values)
    return windows, dict(
        source="PLUMED COLVAR",
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
        input_energy_per_kbt=thermal,
        bias_checked="bias" in spec,
        note="Requires one static harmonic restraint on a nonperiodic CV, common temperature and Hamiltonian.",
        **spec,
    )


@contextmanager
def new_file(path: Path) -> Iterator[BinaryIO]:
    """Create an exclusive binary output and roll it back if writing fails."""
    stream = path.open("xb")
    try:
        with stream:
            yield stream
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def save_windows(output: Path, windows: list[Window], provenance: dict) -> None:
    """Write the exact five-column native contract and a provenance sidecar."""
    report = dict(provenance, kappa_unit="kBT / cv_unit^2", windows=[w.summary() for w in windows])
    digest = hashlib.sha256()
    with new_file(output) as csv, new_file(Path(f"{output}.json")) as sidecar:
        header = b"window,step,cv,center,kappa\n"
        csv.write(header)
        digest.update(header)
        for window in windows:
            for i, value in enumerate(window.values):
                step = window.first_step + i * window.stride
                row = f"{window.label},{step},{value},{window.center},{window.kappa}\n".encode("ascii")
                csv.write(row)
                digest.update(row)
            if csv.tell() > CSV_LIMIT:
                raise ValueError("CSV exceeds 64 MiB")
        csv.flush()
        report["csv_sha256"] = digest.hexdigest()
        raw = (json.dumps(report, allow_nan=False, indent=2) + "\n").encode("utf-8")
        if len(raw) > 1024**2:
            raise ValueError("CSV sidecar exceeds 1 MiB")
        sidecar.write(raw)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="source", required=True)
    demo = commands.add_parser(
        "openmm",
        help="sample a synthetic double well on the Reference platform",
        description="13 windows (-1.2 to 1.2 nm), kappa=24 kBT/nm^2, PMF/kBT=3*(x^2-1)^2 with x in nm.",
    )
    dimer = commands.add_parser(
        "dimer",
        help="sample a confined 3D Lennard-Jones pair on OpenMM Reference",
        description="13 radial windows (0.34 to 1.06 nm), kappa=250 kBT/nm^2 at 300 K. "
        "Every window shares an outer harmonic wall (1000 kBT/nm^2 beyond 1.1 nm). "
        "The radial PMF retains that wall and the -2 ln(r/nm) term. No standard-state binding estimate.",
    )
    dimer.add_argument(
        "--half-step",
        action="store_true",
        help="run 1 fs instead of 2 fs, doubling equil-steps and stride to keep physical times fixed",
    )
    for sub, seed, samples, equil, stride in ((demo, 1729, 2000, 2500, 100), (dimer, 4739, 1200, 5000, 250)):
        sub.add_argument("--seed", type=int, default=seed, help=f"first random seed ({seed})")
        sub.add_argument(
            "--samples", type=int, default=samples, help=f"production samples per window ({samples})"
        )
        sub.add_argument(
            "--equil-steps", type=int, default=equil, help=f"initial discarded MD steps ({equil})"
        )
        sub.add_argument("--stride", type=int, default=stride, help=f"MD steps per sample ({stride})")
    plumed = commands.add_parser(
        "plumed",
        help="import PLUMED PRINT files from a JSON manifest",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""Single static harmonic restraint per window. Example manifest:
{"cv":"d","cv_unit":"nm","time_unit":"ps","dt":0.002,"temperature_k":300,
 "energy_unit":"kJ/mol","bias":"restraint.bias","discard":50,"windows":[
 {"label":"w0","file":"win0/COLVAR","center":0.30,"kappa":1000},
 {"label":"w1","file":"win1/COLVAR","center":0.35,"kappa":1000}]}
Use nm/angstrom/1 for CV and center, ps/fs for time and MD timestep dt, and
kJ/mol, kcal/mol or kBT for energy. Input kappa has energy/CV^2 units.
Optional bias checks one PRINT column (>=6 decimal places recommended).
Optional discard drops this many initial data rows from every window.""",
    )
    plumed.add_argument("manifest", type=Path)
    for sub in (demo, dimer, plumed):
        sub.add_argument("--output", type=Path, required=True, help="new CSV path, also writes <path>.json")
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or Path(f"{args.output}.json").exists():
            raise FileExistsError("refusing to replace existing CSV or sidecar")
        if args.source == "openmm":
            windows, report = openmm_windows(args.seed, args.samples, args.equil_steps, args.stride)
        elif args.source == "dimer":
            from umbrella_dimer import dimer_windows

            windows, report = dimer_windows(
                args.seed, args.samples, args.equil_steps, args.stride, half_step=args.half_step
            )
        else:
            windows, report = plumed_windows(args.manifest)
        save_windows(args.output, windows, report)
    except (OSError, ValueError, ArithmeticError, ImportError, RecursionError) as exc:
        parser.error(str(exc))
    print(f"Wrote {len(windows)} windows to {args.output} and {args.output}.json")


if __name__ == "__main__":
    main()
