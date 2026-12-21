"""Single-H adsorption descriptor at 0 V vs RHE from externally computed energies."""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any

_LABELS = ("condition", "site_id", "reference_id")
_ENERGIES = ("slab_ev", "slab_h_ev", "h2_ev", "delta_zpe_ev", "t_delta_s_ev", "other_ev", "uncertainty_ev")
REQUIRED = _LABELS + _ENERGIES
OPTIONAL: tuple[str, ...] = ()


def _ev(text: str, key: str, line: int) -> Fraction:
    """Preserve exact decimal cancellations when testing interval boundaries."""
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"row {line}: expected a number for {key}") from exc
    if value.is_zero():
        return Fraction(0)
    if not value.is_finite() or not 0 < abs(float(value)) < math.inf:
        raise ValueError(f"row {line}: {key} must be a finite representable number")
    return Fraction(value)


def _site(row: dict[str, str], line: int) -> dict[str, Any]:
    if row.keys() != set(REQUIRED) or not all(isinstance(v, str) for v in row.values()):
        raise ValueError(f"row {line}: all HER fields are required: {REQUIRED}")
    labels = {k: row[k].strip() for k in _LABELS}
    if not all(labels.values()):
        raise ValueError(f"row {line}: condition, site_id and reference_id must be nonempty")
    e = {k: _ev(row[k], k, line) for k in _ENERGIES}
    u = e["uncertainty_ev"]
    if u < 0:
        raise ValueError(f"row {line}: uncertainty_ev must be nonnegative")
    delta_e = e["slab_h_ev"] - e["slab_ev"] - e["h2_ev"] / 2
    delta_g = delta_e + e["delta_zpe_ev"] - e["t_delta_s_ev"] + e["other_ev"]
    low, high = delta_g - u, delta_g + u
    return {
        **labels,
        **e,
        "delta_e_ev": delta_e,
        "delta_g_ev": delta_g,
        "abs_delta_g_ev": abs(delta_g),
        "lower_ev": low,
        "upper_ev": high,
        "min_abs_delta_g_ev": max(Fraction(0), abs(delta_g) - u),
        "max_abs_delta_g_ev": abs(delta_g) + u,
        "binding": "favorable" if high < 0 else "unfavorable" if low > 0 else "spans_zero",
    }


def _validate_references(sites: list[dict[str, Any]]) -> None:
    ids: set[tuple[str, str]] = set()
    slabs: dict[str, Fraction] = {}
    reference = sites[0]
    for site in sites:
        condition, label = site["condition"], site["site_id"]
        if (condition, label) in ids:
            raise ValueError(f"{condition}/{label}: duplicate site_id")
        ids.add((condition, label))
        if any(site[k] != reference[k] for k in ("reference_id", "h2_ev")):
            raise ValueError(f"{condition}/{label}: all sites must share reference_id and h2_ev")
        if slabs.setdefault(condition, site["slab_ev"]) != site["slab_ev"]:
            raise ValueError(f"{condition}: all sites on one surface must share slab_ev")


def _summarize(name: str, sites: list[dict[str, Any]]) -> dict[str, Any]:
    best = min(s["abs_delta_g_ev"] for s in sites)
    tied = [s["site_id"] for s in sites if s["abs_delta_g_ev"] == best]
    # A site can be closest if its smallest distance does not exceed any rival's
    # largest distance. Including itself in that comparison is harmless.
    ceiling = min(s["max_abs_delta_g_ev"] for s in sites)
    for site in sites:
        site["plausible_closest"] = site["min_abs_delta_g_ev"] <= ceiling
    return {
        "condition": name,
        "sites": len(sites),
        "closest_site_id": tied[0] if len(tied) == 1 else None,
        "closest_abs_delta_g_ev": best,
        "nominal_ties": len(tied),
        "plausible_sites": sum(s["plausible_closest"] for s in sites),
        "spans_zero_sites": sum(s["binding"] == "spans_zero" for s in sites),
    }


def _numeric_record(record: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in record.items():
        if isinstance(value, Fraction):
            try:
                number = float(value)
            except OverflowError as exc:
                raise ValueError(f"{key} outside numerical range. Check eV units.") from exc
            if value and number == 0:
                raise ValueError(f"{key} underflow. Check eV units.")
            result[key] = number
        else:
            result[key] = value
    return result


def analyze(rows: list[dict[str, str]]) -> dict[str, Any]:
    """Compare sites on each surface under explicit, independently variable bounds."""
    if not rows:
        raise ValueError("expected at least one HER site")
    sites = [_site(row, i) for i, row in enumerate(rows, start=2)]
    _validate_references(sites)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for site in sites:
        groups[site["condition"]].append(site)
    conditions = [_summarize(name, group) for name, group in groups.items()]
    warnings = []
    if any(site["uncertainty_ev"] == 0 for site in sites):
        warnings.append("A zero sensitivity bound holds the site's descriptor fixed. Accuracy is unknown.")
    for group in conditions:
        if group["plausible_sites"] > 1:
            warnings.append(f"{group['condition']}: multiple sites can be closest to zero within the bounds.")
    return {
        "sites": [_numeric_record(site) for site in sites],
        "conditions": [_numeric_record(group) for group in conditions],
        "warnings": warnings,
    }
