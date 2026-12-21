"""Cycle-resolved retention, coulombic efficiency and first threshold detection."""

from __future__ import annotations

import math
import re
import statistics as stats
from collections import Counter, defaultdict
from itertools import pairwise
from typing import Any

REQUIRED = ("condition", "cell_id", "cycle", "discharge_ah")
OPTIONAL = ("charge_ah",)


def _capacity(raw: str, key: str, line: int, *, zero_ok: bool = False) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Row {line}: {key} must be numeric") from exc
    if "_" in raw or not math.isfinite(value) or value < 0 or (not zero_ok and value == 0):
        sign = "nonnegative" if zero_ok else "positive"
        raise ValueError(f"Row {line}: {key} must be finite and {sign}")
    return value


def _point(row: dict[str, str], line: int, prior: list[dict[str, Any]]) -> dict[str, Any]:
    raw_cycle = row.get("cycle", "").strip()
    if not re.fullmatch(r"[0-9]{1,10}", raw_cycle):
        raise ValueError(f"Row {line}: cycle must be a nonnegative integer of at most ten digits")
    cycle = int(raw_cycle)
    if prior and cycle <= prior[-1]["cycle"]:
        raise ValueError(f"Row {line}: cycle must strictly increase within each cell")
    discharge = _capacity(row.get("discharge_ah", ""), "discharge_ah", line, zero_ok=bool(prior))
    raw_charge = row.get("charge_ah", "").strip()
    charge = _capacity(raw_charge, "charge_ah", line) if raw_charge else None
    reference = prior[0]["discharge_ah"] if prior else discharge
    retention = discharge / reference * 100
    ce = discharge / charge * 100 if charge is not None else None
    if not math.isfinite(retention) or (ce is not None and not math.isfinite(ce)):
        raise ValueError(f"Row {line}: capacity ratio exceeds numeric range")
    return {
        "cycle": cycle,
        "discharge_ah": discharge,
        "charge_ah": charge,
        "retention_pct": retention,
        "ce_pct": ce,
    }


def _group(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    conditions: dict[str, str] = {}
    required, allowed = set(REQUIRED), set(REQUIRED + OPTIONAL)
    for line, row in enumerate(rows, start=2):
        if not required <= row.keys() <= allowed or not all(isinstance(v, str) for v in row.values()):
            raise ValueError(f"Row {line}: expected columns {REQUIRED} and optional {OPTIONAL}")
        cell = row["cell_id"].strip()
        condition = row["condition"].strip()
        if not cell or not condition:
            raise ValueError(f"Row {line}: expected nonempty cell_id and condition")
        if conditions.setdefault(cell, condition) != condition:
            raise ValueError(f"Row {line}: cell_id {cell!r} appears in multiple conditions")
        prior = groups[condition, cell]
        prior.append(_point(row, line, prior))
    return groups


def _projection(points: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Check linearity and a chronological holdout before extrapolating."""
    if len(points) < 8:
        return {"projection_status": "too_few_samples"}
    x = [p["cycle"] - points[0]["cycle"] for p in points]
    y = [p["retention_pct"] for p in points]
    split = len(points) - math.ceil(len(points) / 4)
    train = stats.linear_regression(x[:split], y[:split])
    fit = stats.linear_regression(x, y)
    mae = stats.fmean(abs(train.intercept + train.slope * t - v) for t, v in zip(x[split:], y[split:]))
    if not all(math.isfinite(v) for v in (*train, *fit, mae)):
        raise ValueError("Battery regression exceeds numeric range")
    result: dict[str, Any] = {
        "backtest_mae_pp": mae,
        "backtest_train_n": split,
        "slope_pp_per_cycle": fit.slope,
    }
    if train.slope >= 0 or fit.slope >= 0:
        return result | {"projection_status": "non_declining"}
    r_squared = stats.correlation(x, y) ** 2
    result["fit_r_squared"] = r_squared
    if not math.isfinite(r_squared) or r_squared < 0.95 or mae > 1.0:
        return result | {"projection_status": "poor_fit_or_backtest"}
    elapsed = (threshold - fit.intercept) / fit.slope
    if elapsed <= x[-1] or elapsed > 2 * x[-1]:
        return result | {"projection_status": "outside_horizon"}
    return result | {"projection_status": "projected", "projected_eol_cycle": elapsed + points[0]["cycle"]}


def _at_or_below(value: float, threshold: float) -> bool:
    """Use the same decimal-threshold roundoff tolerance for detection and recovery."""
    return value <= threshold or math.isclose(value, threshold, rel_tol=1e-15)


def _endpoint(points: list[dict[str, Any]], threshold: float, project: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "right_censored",
        "last_above_cycle": points[-1]["cycle"],
        "eol_cycle": None,
        "interpolated_eol_cycle": None,
        "projected_eol_cycle": None,
        "backtest_mae_pp": None,
        "backtest_train_n": None,
        "slope_pp_per_cycle": None,
        "fit_r_squared": None,
        "projection_status": "disabled",
    }
    for previous, current in pairwise(points):
        value = current["retention_pct"]
        high = previous["retention_pct"]
        if value < high and _at_or_below(value, threshold):
            left, right = previous["cycle"], current["cycle"]
            fraction = min(1.0, (high - threshold) / (high - value))
            return result | {
                "status": "observed",
                "last_above_cycle": left,
                "eol_cycle": right,
                "interpolated_eol_cycle": left + fraction * (right - left),
                "projection_status": "already_observed",
            }
    return result | _projection(points, threshold) if project else result


def _cell(
    condition: str,
    cell: str,
    points: list[dict[str, Any]],
    threshold: float,
    project: bool,
    warnings: list[str],
) -> dict[str, Any]:
    if len(points) < 2:
        raise ValueError(f"Cell {cell!r}: at least two observations are required")
    ce = [p["ce_pct"] for p in points if p["ce_pct"] is not None]
    if any(value > 100 for value in ce):
        warnings.append(f"{cell}: CE above 100%. Check charge/discharge pairing and integration.")
    if len(ce) < len(points):
        warnings.append(f"{cell}: CE is available for {len(ce)} of {len(points)} observations.")
    endpoint = _endpoint(points, threshold, project)
    cycle = endpoint["eol_cycle"]
    if cycle is not None and any(
        p["cycle"] > cycle and not _at_or_below(p["retention_pct"], threshold) for p in points
    ):
        warnings.append(
            f"{cell}: capacity rose above threshold after first detection. Inspect the raw trace."
        )
    return {
        "condition": condition,
        "cell_id": cell,
        "n_samples": len(points),
        "reference_cycle": points[0]["cycle"],
        "reference_ah": points[0]["discharge_ah"],
        "last_cycle": points[-1]["cycle"],
        "last_retention_pct": points[-1]["retention_pct"],
        "mean_ce_pct": stats.fmean(ce) if ce else None,
        "n_ce": len(ce),
        "series": points,
        **endpoint,
    }


def _detection_curve(cells: list[dict[str, Any]], series: list[dict[str, Any]]) -> dict[str, Any]:
    """Kaplan–Meier survival to first detection on aligned inspection schedules."""
    missing = {"km_median_detection_cycle": None}
    if len(cells) < 2:
        return missing | {"km_status": "single_cell"}
    detected: Counter[int] = Counter()
    censored: Counter[int] = Counter()
    # Only visits through a cell's first detection or censoring constrain the shared schedule.
    schedule: dict[int, int] = {}
    for cell in cells:
        for index, point in enumerate(cell["series"]):
            cycle = point["cycle"]
            if cycle != schedule.setdefault(index, cycle):
                return missing | {"km_status": "unaligned_cycles"}
            if cycle == cell["eol_cycle"]:
                detected[cycle] += 1
                break
        else:
            censored[cell["last_cycle"]] += 1
    at_risk = len(cells)
    survival = 1.0
    median = None
    inspections = set(schedule.values())
    for visit in series:
        cycle = visit["cycle"]
        if cycle not in inspections:
            continue
        events, exits = detected[cycle], censored[cycle]
        if at_risk:
            survival *= (at_risk - events) / at_risk
            if median is None and (survival < 0.5 or math.isclose(survival, 0.5, rel_tol=1e-14)):
                median = cycle
        visit.update(
            at_risk=at_risk,
            detected=events,
            censored=exits,
            survival_pct=100 * survival if at_risk else None,
        )
        at_risk -= events + exits
    return {"km_status": "estimated", "km_median_detection_cycle": median}


def _condition(name: str, cells: list[dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
    by_cycle: dict[int, list[float]] = defaultdict(list)
    for cell in cells:
        for point in cell["series"]:
            by_cycle[point["cycle"]].append(point["retention_pct"])
    series: list[dict[str, Any]] = [
        {
            "cycle": cycle,
            "n_cells": len(values),
            "mean_retention_pct": stats.fmean(values),
            "sd_retention_pct": stats.stdev(values) if len(values) > 1 else None,
            "at_risk": None,
            "detected": None,
            "censored": None,
            "survival_pct": None,
        }
        for cycle, values in sorted(by_cycle.items())
    ]
    km = _detection_curve(cells, series)
    if km["km_status"] == "unaligned_cycles":
        warnings.append(f"{name}: different observation schedules. Kaplan–Meier curve omitted.")
    if any(point["n_cells"] != len(cells) for point in series):
        warnings.append(f"{name}: replicate counts vary by cycle. Compare matching cells and visits.")
    n_observed = sum(c["status"] == "observed" for c in cells)
    return {
        "condition": name,
        "n_cells": len(cells),
        "n_observed": n_observed,
        "n_right_censored": len(cells) - n_observed,
        "series": series,
        **km,
    }


def analyze(rows: list[dict[str, str]], *, eol_pct: float = 80.0, project: bool = False) -> dict[str, Any]:
    """Analyze paired cycling measurements. Project only with explicit opt-in."""
    if not rows:
        raise ValueError("Battery data must contain observations")
    if type(eol_pct) not in (float, int) or not 0 < eol_pct < 100:
        raise ValueError("eol_pct must be strictly between 0 and 100")
    if not isinstance(project, bool):
        raise ValueError("project must be a boolean")
    warnings: list[str] = []
    cells: list[dict[str, Any]] = []
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    try:
        for (name, cell), points in sorted(_group(rows).items()):
            summary = _cell(name, cell, points, eol_pct, project, warnings)
            cells.append(summary)
            by_condition[name].append(summary)
        conditions = [_condition(name, group, warnings) for name, group in by_condition.items()]
    except OverflowError as exc:
        raise ValueError("Battery data exceed numeric range") from exc
    if any(c["projected_eol_cycle"] is not None for c in cells):
        warnings.append("Linear projections assume unchanged fade. A later knee can invalidate them.")
    return {"eol_pct": eol_pct, "cells": cells, "conditions": conditions, "warnings": warnings}
