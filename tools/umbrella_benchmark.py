"""Check a native WHAM profile against bin integrals for a known OpenMM example."""

import argparse
import hashlib
import json
import math
import re
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp

REGIONS = {"double-well": (-1.20, 1.20), "lj-dimer": (0.35, 1.10), "confined-lj-dimer": (0.35, 1.10)}
QUADRATURE_ORDER = 32


def _read(path, limit):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path} exceeds {limit} bytes")
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _expect(fields, **expected):
    for key, value in expected.items():
        if key not in fields or fields[key] != value:
            raise ValueError(f"expected {key}={value!r}")


def _check_source(profile, meta, digest):
    _expect(profile, schema="particle-umbrella/1", unit="nm", sha256=meta["csv_sha256"])
    if not re.fullmatch("[0-9a-f]{64}", profile["sha256"]):
        raise ValueError("invalid CSV digest")
    if not isinstance(profile.get("source"), dict):
        raise ValueError("need a WHAM report generated with the original OpenMM CSV sidecar present")
    _expect(profile["source"], generator="OpenMM", temperature_k=300, metadata_sha256=digest)
    _expect(
        meta,
        source="OpenMM",
        platform="Reference",
        cv_unit="nm",
        kappa_unit="kBT / cv_unit^2",
        temperature_k=300,
        rt_kj_mol=0.00831446261815324 * 300,
        time_unit="ps",
    )
    model = meta["model"]
    if model == "double-well":
        _expect(
            meta,
            cv="x",
            analytic_pmf_kbt="3*(x^2-1)^2",
            analytic_barrier_kbt=3,
            energy_expression_kj_mol="rt*(3*(x^2-1)^2 + 0.5*kappa*((x-center)^2+y^2+z^2))",
        )
    elif model in ("lj-dimer", "confined-lj-dimer"):
        _expect(
            meta,
            cv="r",
            sigma_nm=0.34,
            epsilon_kbt=2,
            dimensions=3,
            periodic=False,
            cutoff_nm=None,
        )
        if model == "confined-lj-dimer":
            _expect(
                meta,
                wall_start_nm=1.1,
                wall_kappa_kbt_nm2=1000.0,
                analytic_pmf_kbt="8*((0.34/r)^12-(0.34/r)^6)+500*max(0,r-1.1)^2-2*ln(r)",
                energy_expression_kj_mol="rt*(4*epsilon*((sigma/r)^12-(sigma/r)^6) + 0.5*kappa*(r-center)^2 + 0.5*wall_kappa*max(0,r-wall_start)^2)",
            )
        else:
            _expect(
                meta,
                analytic_pmf_kbt="8*((0.34/r)^12-(0.34/r)^6)-2*ln(r)",
                energy_expression_kj_mol="rt*(4*epsilon*((sigma/r)^12-(sigma/r)^6) + 0.5*kappa*(r-center)^2)",
            )
    else:
        raise ValueError("unknown OpenMM model")
    if not 2 <= len(profile["windows"]) <= 256:
        raise ValueError("invalid number of umbrella windows")
    for row, window in zip(profile["windows"], meta["windows"], strict=True):
        _expect(
            row,
            label=window["label"],
            kappa=window["kappa"],
            center=window["center"],
            count=window["samples"],
        )
    return model


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected finite numeric field")
    return float(value)


def _validate_bin(row, center):
    if row["center"] != center or type(row["count"]) is not int or row["count"] < 0:
        raise ValueError("invalid WHAM grid or count")
    p = _number(row["probability"])
    if not 0 <= p <= 1:
        raise ValueError("invalid WHAM probability")
    if not row["count"]:
        if row["free_energy_kbt"] is not None or p != 0:
            raise ValueError("empty bin must have zero mass and no free energy")
        return np.nan
    f = _number(row["free_energy_kbt"])
    if f < 0:
        raise ValueError("negative WHAM free energy")
    return f


def _observations(profile, model):
    rows = profile["bins"]
    n = len(rows)
    low, high = _number(profile["min"]), _number(profile["max"])
    left, right = REGIONS[model]
    if not (2 <= n <= 16384 and low <= left and high >= right and math.isfinite(high - low)):
        raise ValueError("expected a finite WHAM grid spanning the comparison region")
    width = (high - low) / n
    if profile["bin_width"] != width:
        raise ValueError("inconsistent bin width")
    centers = low + (np.arange(n) + 0.5) * width
    obs = np.array([_validate_bin(row, x) for row, x in zip(rows, centers)])
    if sum(row["count"] for row in rows) != sum(w["count"] for w in profile["windows"]):
        raise ValueError("inconsistent sample count")
    if not np.any(obs == 0):
        raise ValueError("expected a zero-referenced WHAM profile")
    mass = np.exp(-np.nan_to_num(obs, nan=np.inf))
    if not np.allclose(mass / mass.sum(), [r["probability"] for r in rows], rtol=1e-8, atol=1e-14):
        raise ValueError("inconsistent WHAM free energies and probability masses")
    core = (centers >= left - 1e-12) & (centers <= right + 1e-12)
    if core.sum() < 16:
        raise ValueError("need at least 16 bin centers in the comparison region")
    return centers[core], obs[core], width


def _reference(centers, width, model):
    """-ln(integral over each bin), referenced to the most populated analytic core bin."""
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE_ORDER)

    def integrate(left, right):
        half = (right - left) / 2
        x = left[:, None] + half[:, None] * (1 + nodes)
        if model == "double-well":
            log_density = -3 * (x**2 - 1) ** 2
        else:
            # Without the common confining wall, r² dr has infinite mass at large r.
            t = (0.34 / x) ** 6
            log_density = 2 * np.log(x) - 8 * (t**2 - t)
            if model == "confined-lj-dimer":
                log_density -= 500 * np.maximum(x - 1.1, 0) ** 2
        return logsumexp(log_density, b=weights, axis=1) + np.log(half)

    left, right = centers - width / 2, centers + width / 2
    logmass = integrate(left, right)
    if model == "confined-lj-dimer":
        cross = (left < 1.1) & (right > 1.1)
        if cross.any():
            wall = np.full_like(left[cross], 1.1)
            logmass[cross] = np.logaddexp(integrate(left[cross], wall), integrate(wall, right[cross]))
    return logmass.max() - logmass


def _barrier(centers, obs, ref):
    targets = []
    masks = []
    for x in (-1, 0, 1):
        d = np.abs(centers - x)
        mask = d <= d.min() + 1e-12
        masks.append(mask)
        targets.append(centers[mask].tolist())

    def estimate(curve):
        left, top, right = (curve[mask].mean() for mask in masks)
        return float(top - (left + right) / 2)

    expected, measured = estimate(ref), estimate(obs)
    valid = math.isfinite(measured)
    return dict(
        continuous_kbt=3.0,
        reference_kbt=expected,
        observed_kbt=measured if valid else None,
        abs_error_kbt=abs(measured - expected) if valid else None,
        nearest_centers_nm=targets,
    )


def _measure(centers, obs, ref, model, max_rmse, max_barrier_error):
    keep = np.isfinite(obs)
    shift = float((obs[keep] - ref[keep]).mean()) if keep.any() else None
    fitted = obs - shift if shift is not None else obs
    error = fitted - ref
    rmse = float(np.sqrt(np.mean(error[keep] ** 2))) if keep.any() else None
    barrier = _barrier(centers, obs, ref) if model == "double-well" else None
    failures = []
    if not keep.all():
        failures.append("unsupported_core_bins")
    if rmse is None or rmse > max_rmse:
        failures.append("rmse")
    if barrier and (barrier["abs_error_kbt"] is None or barrier["abs_error_kbt"] > max_barrier_error):
        failures.append("barrier")
    return dict(
        passed=not failures,
        failures=failures,
        core_bins=len(obs),
        supported_bins=int(keep.sum()),
        subtracted_offset_kbt=shift,
        rmse_kbt=rmse,
        max_abs_kbt=float(np.abs(error[keep]).max()) if keep.any() else None,
        barrier=barrier,
        bins=[
            dict(
                center_nm=float(x),
                reference_kbt=float(ref[i]),
                aligned_kbt=float(fitted[i]) if keep[i] else None,
                error_kbt=float(error[i]) if keep[i] else None,
            )
            for i, x in enumerate(centers)
        ],
    )


def benchmark(profile, sidecar, *, max_rmse=0.25, max_barrier_error=0.4):
    if not all(_number(limit) >= 0 for limit in (max_rmse, max_barrier_error)):
        raise ValueError("thresholds must be finite and nonnegative")
    doc, profile_hash = _read(profile, 64 * 1024**2)
    meta, sidecar_hash = _read(sidecar, 1024**2)
    model = _check_source(doc, meta, sidecar_hash)
    centers, obs, width = _observations(doc, model)
    ref = _reference(centers, width, model)
    result: dict[str, Any] = dict(
        schema="particle-umbrella-benchmark/1",
        model=model,
        profile_sha256=profile_hash,
        metadata_sha256=sidecar_hash,
        csv_sha256=doc["sha256"],
        versions={name: version(name) for name in ("numpy", "scipy")},
        bin_width_nm=width,
        region_nm=list(REGIONS[model]),
        integration=f"{QUADRATURE_ORDER}-point Gauss-Legendre per bin",
        max_rmse_kbt=max_rmse,
        max_barrier_error_kbt=max_barrier_error if model == "double-well" else None,
        note="All core centers must be supported. Errors use equal bin weights and a fitted constant. "
        "Agreement on a finite region does not establish equilibrium or convergence.",
        **_measure(centers, obs, ref, model, max_rmse, max_barrier_error),
    )
    json.dumps(result, allow_nan=False)
    return result


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="native profile.json")
    parser.add_argument("sidecar", type=Path, help="original generator metadata (<windows.csv>.json)")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--max-rmse", type=float, default=0.25, help="core bin RMSE limit in kBT (0.25)")
    parser.add_argument(
        "--max-barrier-error", type=float, default=0.4, help="double-well barrier error limit in kBT (0.4)"
    )
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    try:
        result = benchmark(**args)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
        if not result["passed"]:
            raise SystemExit(1)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
