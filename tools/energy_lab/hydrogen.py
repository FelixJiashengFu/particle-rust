"""Charge, hydrogen recovery and stack DC energy from synchronized time series."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from statistics import mean, stdev
from typing import Any

REQUIRED = ("condition", "run_id", "time_s", "current_a", "stack_voltage_v")
OPTIONAL = ("cumulative_h2_mmol",)

# NIST CODATA 2022 and Chemistry WebBook (sources in docs/energy-hydrogen.md).
FARADAY_C_PER_MOL = 96485.33212331002
H2_G_PER_MOL = 2.01588


@dataclass(frozen=True, slots=True)
class _Reading:
    time_s: float
    current_a: float
    stack_voltage_v: float
    cumulative_h2_mmol: float | None


def _number(value: str, key: str, line: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {line}: expected a number for {key}") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"row {line}: {key} must be finite and nonnegative")
    return number


def _group(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[_Reading]]:
    groups: dict[tuple[str, str], list[_Reading]] = defaultdict(list)
    required, allowed = set(REQUIRED), set(REQUIRED + OPTIONAL)
    for i, row in enumerate(rows, start=2):
        if not required <= row.keys() <= allowed or not all(isinstance(v, str) for v in row.values()):
            raise ValueError(f"row {i}: expected columns {REQUIRED} and optional {OPTIONAL}")
        condition, run_id = row["condition"].strip(), row["run_id"].strip()
        if not condition or not run_id:
            raise ValueError(f"row {i}: condition and run_id must be nonempty")
        t, current, voltage = (_number(row[key], key, i) for key in REQUIRED[2:])
        if current > 0 and voltage == 0:
            raise ValueError(f"row {i}: positive current requires positive stack_voltage_v")
        gas = row.get("cumulative_h2_mmol", "").strip()
        reading = _Reading(t, current, voltage, _number(gas, "cumulative_h2_mmol", i) if gas else None)
        group = groups[condition, run_id]
        if group and t <= group[-1].time_s:
            raise ValueError(f"row {i}: time_s must strictly increase within {condition}/{run_id}")
        group.append(reading)
    return groups


def _check_gas(readings: list[_Reading]) -> None:
    gas = [r.cumulative_h2_mmol for r in readings if r.cumulative_h2_mmol is not None]
    if not gas:
        return
    if readings[0].cumulative_h2_mmol is None or readings[-1].cumulative_h2_mmol is None:
        raise ValueError("cumulative_h2_mmol requires readings at both endpoints, or no readings")
    if any(b < a for a, b in pairwise(gas)):
        raise ValueError("cumulative_h2_mmol decreased: check for counter resets or split the run")


def _integrate(readings: list[_Reading], cells: int) -> tuple[list[dict[str, Any]], float, float]:
    first = prev = readings[0]
    charge_c = energy_j = model_delta_j = 0.0
    series: list[dict[str, Any]] = []
    for now in readings:
        dt = now.time_s - prev.time_s
        i0, i1 = prev.current_a, now.current_a
        v0, v1 = prev.stack_voltage_v, now.stack_voltage_v
        charge_c += dt * (0.5 * i0 + 0.5 * i1)
        energy_j += dt * (0.5 * i0 * v0 + 0.5 * i1 * v1)
        # Integral of linearly interpolated power minus that of linear I times linear V.
        model_delta_j += dt * (i1 - i0) * (v1 - v0) / 6.0
        ideal = charge_c * cells * (1000.0 / (2 * FARADAY_C_PER_MOL))
        if not all(map(math.isfinite, (charge_c, energy_j, model_delta_j, ideal))):
            raise ValueError("nonfinite integral: check electrical units and time scale")
        start, end = first.cumulative_h2_mmol, now.cumulative_h2_mmol
        series.append(
            {
                "elapsed_s": now.time_s - first.time_s,
                "current_a": i1,
                "stack_voltage_v": v1,
                "energy_wh": energy_j / 3600,
                "ideal_h2_mmol": ideal,
                "measured_h2_mmol": end - start if end is not None and start is not None else None,
            }
        )
        prev = now
    return series, charge_c, model_delta_j / 3600


def _specific_energy(energy_wh: float, h2_mmol: float) -> float:
    # Wh/g and kWh/kg have the same numerical value.
    return energy_wh / h2_mmol * (1000 / H2_G_PER_MOL)


def _run(readings: list[_Reading], cells: int) -> dict[str, Any]:
    if len(readings) < 2:
        raise ValueError("at least two samples required")
    _check_gas(readings)
    series, charge, delta = _integrate(readings, cells)
    final = series[-1]
    duration, energy = final["elapsed_s"], final["energy_wh"]
    ideal, measured = final["ideal_h2_mmol"], final["measured_h2_mmol"]
    if ideal <= 0 or energy <= 0:
        raise ValueError("integrated charge and energy must both be positive")
    flags: list[str] = []
    if measured is None:
        flags.append("No gas readings. Only ideal hydrogen and ideal specific energy are available.")
    elif measured == 0:
        flags.append("No net H2 collected. Measured specific energy is undefined.")
    elif measured > ideal:
        flags.append(
            "Apparent Faradaic efficiency exceeds 100%. Check gas calibration, timing and cell count."
        )
    summary = {
        "samples": len(series),
        "cells": cells,
        "duration_s": duration,
        "max_gap_s": max(b.time_s - a.time_s for a, b in pairwise(readings)),
        "charge_c": charge,
        "energy_wh": energy,
        "power_model_delta_wh": delta,
        "ideal_h2_mmol": ideal,
        "measured_h2_mmol": measured,
        "faradaic_efficiency_pct": measured / ideal * 100 if measured is not None else None,
        "ideal_kwh_per_kg": _specific_energy(energy, ideal),
        "measured_kwh_per_kg": _specific_energy(energy, measured) if measured else None,
        "measured_mmol_per_h": measured / duration * 3600 if measured is not None else None,
    }
    if any(isinstance(v, float) and not math.isfinite(v) for v in summary.values()):
        raise ValueError("nonfinite result: check measurement units and time scale")
    return {**summary, "flags": flags, "series": series}


def _condition(condition: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    # Give each run one vote, regardless of sample cadence or duration.
    summary: dict[str, Any] = {
        "condition": condition,
        "runs": len(runs),
        "measured_runs": sum(r["measured_h2_mmol"] is not None for r in runs),
        "positive_yield_runs": sum(bool(r["measured_h2_mmol"]) for r in runs),
        "flagged_runs": sum(bool(r["flags"]) for r in runs),
    }
    for key in ("ideal_kwh_per_kg", "measured_kwh_per_kg", "faradaic_efficiency_pct", "measured_mmol_per_h"):
        values = [r[key] for r in runs if r[key] is not None]
        summary[f"mean_{key}"] = mean(values) if values else None
        summary[f"sd_{key}"] = stdev(values) if len(values) > 1 else None
    return summary


def analyze(rows: list[dict[str, str]], *, cells: int = 1) -> dict[str, Any]:
    """Analyze one series stack size across conditions, preserving each run's input order."""
    if not rows:
        raise ValueError("expected at least one hydrogen run")
    if isinstance(cells, bool) or not isinstance(cells, int) or cells < 1:
        raise ValueError("cells must be a positive integer")
    runs = []
    conditions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    warnings: list[str] = []
    for (condition, run_id), readings in _group(rows).items():
        try:
            result = _run(readings, cells)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{condition}/{run_id}: {exc}") from exc
        run = {"condition": condition, "run_id": run_id, **result}
        runs.append(run)
        conditions[condition].append(run)
        warnings.extend(f"{condition}/{run_id}: {flag}" for flag in run["flags"])
    return {
        "runs": runs,
        "conditions": [_condition(name, group) for name, group in conditions.items()],
        "warnings": warnings,
    }
