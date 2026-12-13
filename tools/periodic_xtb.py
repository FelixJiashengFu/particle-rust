"""Periodic GFN-xTB labels and optional classical force errors for 3D HIVE cells."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from hive_xyz import frames

BOHR_ANGSTROM = 0.529177210903
HARTREE_EV = 27.211386245988


def atom_numbers(labels, entries):
    mapping = {}
    for item in entries:
        name, sep, raw = item.partition("=")
        if not sep or name in mapping or not 1 <= int(raw) <= 86:
            raise ValueError("use one --atomic-number Species=Z per species (Z=1..86)")
        mapping[name] = int(raw)
    if mapping.keys() != set(labels.tolist()):
        raise ValueError("explicit atomic numbers must cover exactly the frame species")
    numbers = np.array([mapping[s] for s in labels], dtype=np.int32)
    if numbers.sum() % 2:
        raise ValueError("only neutral even-electron cells are supported")
    return numbers


def evaluate(frame, args):
    if len(frame.box) != 3:
        raise ValueError("expected full 3D periodicity")
    scale = args.angstrom_per_unit
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid length conversion")
    energy_scale = args.ev_per_energy_unit
    if energy_scale is not None and (not np.isfinite(energy_scale) or energy_scale <= 0):
        raise ValueError("invalid energy conversion")
    if not np.isfinite(args.bond_threshold) or args.bond_threshold <= 0:
        raise ValueError("bond-order threshold must be positive")
    numbers = atom_numbers(frame.species, args.atomic_number)
    xyz = np.mod(frame.vectors["pos"], frame.box) * scale
    if len(np.unique(xyz, axis=0)) != len(numbers):
        raise ValueError("coincident nuclei in periodic cell")
    from tblite.interface import Calculator

    box = frame.box * scale
    calc = Calculator(
        args.method,
        numbers,
        xyz / BOHR_ANGSTROM,
        lattice=np.diag(box / BOHR_ANGSTROM),
        periodic=np.ones(3, dtype=bool),
        charge=0.0,
        uhf=0,
    )
    calc.set("verbosity", 0)
    calc.set("accuracy", 0.01)
    calc.set("temperature", 0.00095)
    result = calc.singlepoint()
    force = -result.get("gradient") * (HARTREE_EV / BOHR_ANGSTROM)
    charges = result.get("charges")
    orders = result.get("bond-orders")
    if orders.ndim == 3 and orders.shape[-1] == 1:
        orders = orders[:, :, 0]
    if orders.shape != (len(numbers), len(numbers)) or not np.isfinite(orders).all():
        raise ValueError("unexpected bond-order matrix")
    i, j = np.where(np.triu(orders, 1) >= args.bond_threshold)
    pairs = [
        dict(ids=[int(frame.ids[a]), int(frame.ids[b])], order=float(orders[a, b])) for a, b in zip(i, j)
    ]
    atoms = [
        dict(
            id=int(idx),
            atomic_number=int(z),
            xyz_angstrom=r.tolist(),
            force_ev_per_angstrom=f.tolist(),
            charge_e=float(q),
        )
        for idx, z, r, f, q in zip(frame.ids, numbers, xyz, force, charges, strict=True)
    ]
    output = dict(
        step=frame.step,
        time_model=frame.time,
        tblite_version=version("tblite"),
        method=args.method,
        electronic_temperature_eh=0.00095,
        angstrom_per_unit=scale,
        box_angstrom=box.tolist(),
        energy_ev=float(result.get("energy")) * HARTREE_EV,
        atoms=atoms,
        bond_threshold=args.bond_threshold,
        pairs=pairs,
    )
    if energy_scale is not None:
        reference = frame.vectors["force"] * (energy_scale / scale)
        diff = force - reference
        output.update(
            ev_per_energy_unit=energy_scale,
            force_component_rmse_ev_per_angstrom=float(np.sqrt(np.mean(diff**2))),
            max_force_error_ev_per_angstrom=float(np.linalg.norm(diff, axis=1).max()),
        )
    return output


def analyze(args):
    required = ("pos", "force") if args.ev_per_energy_unit is not None else ("pos",)
    if len(set(args.steps)) != len(args.steps) or min(args.steps) < 0:
        raise ValueError("specify unique nonnegative steps")
    wanted = set(args.steps)
    selected = [f for f in frames(args.input, required) if f.step in wanted]
    if len(selected) != len(wanted):
        raise ValueError("one or more requested steps missing")
    rows = [evaluate(f, args) for f in selected]
    for row in rows:
        row["delta_ev_from_first"] = row["energy_ev"] - rows[0]["energy_ev"]
    return rows


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--steps", nargs="+", required=True, type=int, help="exact Step values")
    cli.add_argument("--method", choices=["GFN1-xTB", "GFN2-xTB"], default="GFN2-xTB")
    cli.add_argument("--atomic-number", action="append", required=True, metavar="Species=Z")
    cli.add_argument("--angstrom-per-unit", required=True, type=float)
    cli.add_argument("--ev-per-energy-unit", type=float, help="also compare saved HIVE forces")
    cli.add_argument("--bond-threshold", type=float, default=0.3)
    return cli


if __name__ == "__main__":
    command = parser()
    try:
        print(json.dumps(analyze(command.parse_args()), indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError, ImportError, ArithmeticError) as error:
        command.error(str(error))
