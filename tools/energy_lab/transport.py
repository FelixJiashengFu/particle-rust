"""Slope and fit-window diagnostics for native single-trajectory charge transport."""

from __future__ import annotations

import math
import statistics as stats
from typing import Any

REQUIRED = (
    "lag_frames",
    "lag_time",
    "origins",
    "dimensions",
    "cell_measure",
    "kbt",
    "charged_particles",
    "collective_msd",
    "self_msd",
    "distinct_msd",
    "collective_over_self",
    "sigma_collective_lag",
    "sigma_self_lag",
)
OPTIONAL: tuple[str, ...] = ()
_FIXED = ("dimensions", "cell_measure", "kbt", "charged_particles")


def _float(raw: str, key: str, line: int) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Row {line}: invalid {key}") from exc
    if not math.isfinite(value) or "_" in raw:
        raise ValueError(f"Row {line}: invalid {key}")
    return value


def _int(raw: str, key: str, line: int) -> int:
    raw = raw.strip()
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 20 or int(raw) == 0:
        raise ValueError(f"Row {line}: {key} must be a positive integer")
    return int(raw)


def _check_observables(point: dict[str, Any], line: int) -> None:
    c, s = point["collective_msd"], point["self_msd"]
    denom = 2 * point["dimensions"] * point["cell_measure"] * point["kbt"] * point["lag_time"]
    if min(c, s) < 0 or not math.isfinite(denom) or denom <= 0:
        raise ValueError(f"Row {line}: invalid MSD or conductivity denominator")
    # Cauchy–Schwarz applied to the charged displacement vectors.
    if c > s * point["charged_particles"] * (1 + 1e-10):
        raise ValueError(f"Row {line}: collective_msd exceeds charged_particles × self_msd")
    expected = {
        "distinct_msd": c - s,
        "collective_over_self": c / s if s > 0 else None,
        "sigma_collective_lag": c / denom,
        "sigma_self_lag": s / denom,
    }
    for key, target in expected.items():
        value = point[key]
        if value is None or target is None:
            match = value is target
        else:
            match = math.isclose(value, target, rel_tol=1e-9)
        if not match:
            raise ValueError(f"Row {line}: {key} inconsistent with native MSDs and normalization")


def _parse(row: dict[str, str], line: int) -> dict[str, Any]:
    if row.keys() != set(REQUIRED) or not all(isinstance(v, str) for v in row.values()):
        raise ValueError(f"Row {line}: expected native trajectory charge-transport CSV columns")
    point: dict[str, Any] = {}
    for key, raw in row.items():
        if key == "collective_over_self" and not raw.strip():
            point[key] = None
        elif key in ("dimensions", "charged_particles", "lag_frames", "origins"):
            point[key] = _int(raw, key, line)
        else:
            point[key] = _float(raw, key, line)
    if point["dimensions"] not in (2, 3) or point["charged_particles"] < 2:
        raise ValueError(f"Row {line}: expected 2D or 3D and at least two charged particles")
    if min(point["kbt"], point["cell_measure"], point["lag_time"]) <= 0:
        raise ValueError(f"Row {line}: kbt, cell_measure and lag_time must be positive")
    _check_observables(point, line)
    return point


def _trajectory(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    points = [_parse(row, line) for line, row in enumerate(rows, start=2)]
    if not points:
        raise ValueError("No transport observations")
    first = points[0]
    for lag, point in enumerate(points, start=1):
        if any(point[key] != first[key] for key in _FIXED):
            raise ValueError(f"Row {lag + 1}: mixed trajectory metadata")
        if point["lag_frames"] != lag or point["origins"] + lag != first["origins"] + 1:
            raise ValueError(
                f"Row {lag + 1}: expected consecutive lag_frames from one with decreasing origins"
            )
        if not math.isclose(point["lag_time"], lag * first["lag_time"], rel_tol=1e-10):
            raise ValueError(f"Row {lag + 1}: inconsistent lag_time grid")
    return points


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Transport fit exceeds numeric range")
    return value


def _fit(
    component: str,
    points: list[dict[str, Any]],
    window: list[dict[str, Any]],
    normalization: float,
    warnings: list[str],
) -> dict[str, Any]:
    x = [p["lag_time"] for p in window]
    y = [p[component + "_msd"] for p in window]
    slope, intercept = stats.linear_regression(x, y)
    _finite(intercept)
    r2 = _finite(stats.correlation(x, y) ** 2) if min(y) != max(y) else None
    trim = len(x) // 4
    trimmed = (
        stats.linear_regression(x[trim:], y[trim:]).slope,
        stats.linear_regression(x[:-trim], y[:-trim]).slope,
    )
    sigma, later, earlier = (_finite(s / normalization) for s in (slope, *trimmed))
    sensitivity = _finite(100 * max(abs(s / sigma - 1) for s in (later, earlier))) if sigma > 0 else None
    if min(sigma, later, earlier) <= 0:
        warnings.append(f"{component}: a nonpositive slope prevents a stable positive transport estimate.")
    if r2 is None or r2 < 0.95:
        warnings.append(f"{component}: weak or undefined linear fit. Inspect the selected lag range.")
    if sensitivity is not None and sensitivity > 20:
        warnings.append(f"{component}: changing the window shifts the slope by more than 20%.")
    series = []
    for point in points:
        time = point["lag_time"]
        series.append(
            {
                "lag_time": time,
                "origins": point["origins"],
                "msd": point[component + "_msd"],
                "sigma_lag": point["sigma_" + component + "_lag"],
                "fitted_msd": _finite(slope * time + intercept) if x[0] <= time <= x[-1] else None,
            }
        )
    return {
        "component": component,
        "n_lags": len(x),
        "first_lag": x[0],
        "last_lag": x[-1],
        "min_origins": window[-1]["origins"],
        "slope": slope,
        "intercept": intercept,
        "r_squared": r2,
        "sigma": sigma if sigma >= 0 else None,
        "sigma_trim_start": later if later >= 0 else None,
        "sigma_trim_end": earlier if earlier >= 0 else None,
        "sensitivity_pct": sensitivity,
        "series": series,
    }


def analyze(rows: list[dict[str, str]], *, start: float, stop: float) -> dict[str, Any]:
    """Fit charge MSDs over explicit reduced lag times on a native single-trajectory grid."""
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (start, stop)) or not 0 <= start < stop:
        raise ValueError("Specify a finite lag-time window with 0 <= start < stop")
    points = _trajectory(rows)
    # Allow a small endpoint tolerance for native time grids derived from f32 step sizes.
    window = [p for p in points if start * (1 - 1e-6) <= p["lag_time"] <= stop * (1 + 1e-6)]
    if len(window) < 4:
        raise ValueError("Fit window must contain at least four sampled lag times")
    meta = {key: points[0][key] for key in _FIXED}
    normalization = _finite(2 * meta["dimensions"] * meta["cell_measure"] * meta["kbt"])
    warnings = [
        "Overlapping time origins and lag values are correlated. Compare independent seeds and box sizes.",
        "Reduced-unit fits require a diffusive regime. They do not predict battery cycle life.",
    ]
    if window[-1]["origins"] < 10:
        warnings.append("Fewer than ten time origins at the last selected lag.")
    if stop > points[-1]["lag_time"] * (1 + 1e-6):
        warnings.append("Requested stop exceeds the last available lag. Fit uses sampled lags only.")
    try:
        fits = [
            _fit(component, points, window, normalization, warnings) for component in ("collective", "self")
        ]
        collective, independent = (fit["sigma"] for fit in fits)
        ratio = _finite(independent / collective) if collective and independent is not None else None
    except (ArithmeticError, stats.StatisticsError) as exc:
        raise ValueError("Transport fit exceeds numeric precision") from exc
    return {
        "start": start,
        "stop": stop,
        **meta,
        "fits": fits,
        "haven_ratio": ratio,
        "warnings": warnings,
        "conditions": [],
    }
