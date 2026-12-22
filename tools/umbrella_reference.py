"""Reweight 1D harmonic windows with unbinned PyMBAR 4 and check native WHAM on the same CSV."""

import argparse
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import logsumexp

HEADER = "window,step,cv,center,kappa"
MAX_BYTES = 64 * 1024**2
MAX_MATRIX = 8_000_000  # PyMBAR materializes several N x K arrays.


@dataclass
class Window:
    label: str
    center: float
    kappa: float
    steps: list[int] = field(default_factory=list)
    samples: list[float] = field(default_factory=list)
    g: float | None = None
    stride: int = 1

    def append(self, step, cv, center, kappa):
        if (center, kappa) != (self.center, self.kappa):
            raise ValueError(f"{self.label}: center and kappa must be fixed")
        if self.steps and step <= self.steps[-1]:
            raise ValueError(f"{self.label}: steps must increase")
        if len(self.steps) >= 2 and step - self.steps[-1] != self.steps[1] - self.steps[0]:
            raise ValueError(f"{self.label}: nonuniform step spacing")
        self.steps.append(step)
        self.samples.append(cv)

    def thin(self):
        from pymbar import timeseries
        from pymbar.utils import ParameterError

        x = np.asarray(self.samples)
        if len(x) < 8 or np.all(x == x[0]):
            raise ValueError(f"{self.label}: need >=8 nonconstant samples for decorrelation")
        try:
            with np.errstate(over="raise", invalid="raise"):
                g = float(timeseries.statistical_inefficiency(x, fast=len(x) > 4096))
        except ParameterError as exc:
            raise ValueError(f"{self.label}: cannot estimate statistical inefficiency") from exc
        if not math.isfinite(g) or g < 1:
            raise ValueError(f"{self.label}: invalid statistical inefficiency")
        self.g, self.stride = g, math.ceil(g)
        if len(x) <= self.stride:
            raise ValueError(f"{self.label}: fewer than two retained samples after decorrelation")


def _read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("input exceeds 64 MiB")
    return raw


def _row(line, number, lo, hi):
    cols = line.removesuffix("\n").removesuffix("\r").split(",", 5)
    if len(cols) != 5 or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", cols[0]):
        raise ValueError(f"line {number}: expected 5 unquoted fields and a valid window label")
    if not re.fullmatch("[0-9]+", cols[1]) or int(cols[1]) >= 2**64:
        raise ValueError(f"line {number}: expected unsigned 64-bit step")
    if any("_" in v or v != v.strip() for v in cols[2:]):
        raise ValueError(f"line {number}: invalid numeric field")
    cv, center, kappa = map(float, cols[2:])
    if not (lo <= cv <= hi and math.isfinite(center) and math.isfinite(kappa) and kappa > 0):
        raise ValueError(f"line {number}: require finite values, CV inside grid and positive kappa")
    return cols[0], int(cols[1]), cv, center, kappa


def _parse(raw, lo, hi, thin):
    stream = io.TextIOWrapper(io.BytesIO(raw), encoding="ascii", newline="\n")
    if stream.readline().rstrip("\r\n") != HEADER:
        raise ValueError(f"expected {HEADER}")
    windows: list[Window] = []
    for i, line in enumerate(stream, start=2):
        if i > 1_000_001:
            raise ValueError("more than 1,000,000 samples")
        label, step, cv, center, kappa = _row(line, i, lo, hi)
        if not windows or windows[-1].label != label:
            if len(windows) == 256 or any(w.label == label or center <= w.center for w in windows):
                raise ValueError("need <=256 unique contiguous windows with increasing centers")
            windows.append(Window(label, center, kappa))
        windows[-1].append(step, cv, center, kappa)
    if len(windows) < 2 or any(len(w.samples) < 2 for w in windows):
        raise ValueError("need at least two windows with >=2 samples each")
    if thin:
        for w in windows:
            w.thin()
    return windows


def _encode(windows):
    stream = io.BytesIO()
    stream.write((HEADER + "\n").encode())
    for w in windows:
        for idx in range(0, len(w.samples), w.stride):
            stream.write(f"{w.label},{w.steps[idx]},{w.samples[idx]},{w.center},{w.kappa}\n".encode())
    if stream.tell() > MAX_BYTES:
        raise ValueError("thinned CSV would exceed 64 MiB")
    return stream.getvalue()


def _grid(lo, hi, bins):
    if not 2 <= bins <= 16384 or not math.isfinite(hi - lo) or hi <= lo:
        raise ValueError("need 2..16384 bins and finite increasing bounds")
    width = (hi - lo) / bins
    edges = lo + width * np.arange(1, bins)
    centers = lo + (np.arange(bins) + 0.5) * width
    if not (
        np.all(centers[:-1] < edges) and np.all(edges < centers[1:]) and lo < centers[0] and centers[-1] < hi
    ):
        raise ValueError("unresolvable grid")
    return width, edges, centers


def _data(windows, edges):
    counts = np.asarray([len(range(0, len(w.samples), w.stride)) for w in windows])
    if len(windows) * sum(map(int, counts)) > MAX_MATRIX:
        raise ValueError("PyMBAR memory limit: windows x retained samples exceeds 8,000,000")
    x = np.concatenate([w.samples[:: w.stride] for w in windows])
    index = np.searchsorted(edges, x, side="right")
    # A chain of shared occupied bins must link every window.
    support = [set(chunk) for chunk in np.split(index, counts.cumsum()[:-1])]
    connected = support.pop()
    while support:
        for i, group in enumerate(support):
            if not connected.isdisjoint(group):
                connected.update(support.pop(i))
                break
        else:
            raise ValueError("disconnected window histograms")
    if len(connected) < 2:
        raise ValueError("need at least two occupied bins")
    # Common reduced potential cancels for a single temperature and common Hamiltonian.
    biases = np.empty((len(windows), len(x)))
    with np.errstate(over="raise", invalid="raise"):
        for row, w in zip(biases, windows):
            row[:] = 0.5 * w.kappa * (x - w.center) ** 2
    return counts, index, biases


def _fit(counts, biases):
    from pymbar import MBAR

    model = MBAR(biases, counts, solver_protocol="robust", relative_tolerance=1e-11)
    weights = model.weights()
    if not (np.allclose(weights.sum(axis=0), 1, rtol=1e-7) and np.allclose(weights @ counts, 1, rtol=1e-7)):
        raise ValueError("PyMBAR weight normalization failed")
    overlap = model.compute_overlap()
    gap = float(np.real(overlap["scalar"]))
    if not math.isfinite(gap) or gap <= 1e-9:
        raise ValueError("numerically disconnected PyMBAR overlap matrix")
    logw = -logsumexp((model.f_k + np.log(counts))[:, None] - biases, axis=0)
    return model, weights, logw, dict(spectral_gap=gap, matrix=overlap["matrix"].tolist())


def _errors(weights, counts, index, conditional, sum_sq, peak):
    """Shirts & Chodera 2008, Eq. 8 (https://arxiv.org/pdf/0801.1426).

    For bin-to-peak differences of normalized weight columns d, sum(d)=0.
    With A = W sqrt(N_k), d' (I-AA')^+ d = ||d||² + (A'd)' (I-A'A)^+ (A'd).
    Project onto the K-1 nontrivial directions. Disjoint bins give ||d||²
    from their two sums of squared weights. No dense samples-by-bins matrix.
    """
    a = weights * np.sqrt(counts)
    eig, vec = np.linalg.eigh(a.T @ a)
    if eig[-2] >= 1 or not math.isclose(eig[-1], 1, abs_tol=1e-6):
        raise ValueError("ill-conditioned PyMBAR covariance")
    proj = np.stack(
        [np.bincount(index, weights=conditional * col, minlength=len(sum_sq)) for col in a.T], axis=1
    )
    modes = (proj - proj[peak]) @ vec[:, :-1] / np.sqrt(1 - eig[:-1])
    variance = sum_sq + sum_sq[peak] + np.sum(modes**2, axis=1)
    variance[peak] = 0
    return np.sqrt(variance)


def _histogram(centers, index, logw, weights, counts, uncertainty):
    n = len(centers)
    count = np.bincount(index, minlength=n)
    logmass = np.full(n, -np.inf)
    np.logaddexp.at(logmass, index, logw)
    peak = int(logmass.argmax())
    mass = np.exp(logmass - logsumexp(logmass))
    conditional = np.exp(logw - logmass[index])
    sum_sq = np.bincount(index, weights=conditional**2, minlength=n)
    error = _errors(weights, counts, index, conditional, sum_sq, peak) if uncertainty else None
    return [
        dict(
            center=float(center),
            count=int(count[i]),
            probability=float(mass[i]),
            free_energy_kbt=float(logmass[peak] - logmass[i]) if count[i] else None,
            kish_ess=float(1 / sum_sq[i]) if count[i] else None,
            se_kbt=float(error[i]) if count[i] and error is not None else None,
        )
        for i, center in enumerate(centers)
    ]


def _solve(windows, centers, edges, uncertainty):
    from pymbar.utils import BoundsError, ConvergenceError, DataError, ParameterError

    counts, index, biases = _data(windows, edges)
    try:
        model, weights, logw, overlap = _fit(counts, biases)
        se = model.compute_free_energy_differences()["dDelta_f"][0] if uncertainty else None
    except (BoundsError, ConvergenceError, DataError, ParameterError) as exc:
        raise ValueError(f"PyMBAR failed: {exc}") from exc
    rows = [
        dict(
            label=w.label,
            center=w.center,
            kappa=w.kappa,
            input_count=len(w.samples),
            count=int(counts[i]),
            g=w.g,
            stride=w.stride,
            offset_to_first_kbt=float(model.f_k[i]),
            offset_to_first_se_kbt=float(se[i]) if se is not None else None,
        )
        for i, w in enumerate(windows)
    ]
    bins = _histogram(centers, index, logw, weights, counts, uncertainty)
    return rows, bins, overlap


def _verify_native(doc, report):
    if doc["schema"] != "particle-umbrella/1" or doc["sha256"] != report["sha256"]:
        raise ValueError("native schema or CSV digest mismatch")
    if any(doc[k] != report[k] for k in ("min", "max", "bin_width")):
        raise ValueError("native grid mismatch")
    for w, ref in zip(doc["windows"], report["windows"], strict=True):
        if any(w[k] != ref[k] for k in ("label", "center", "kappa", "count")):
            raise ValueError("native window mismatch")
    for row, ref in zip(doc["bins"], report["bins"], strict=True):
        if row["center"] != ref["center"] or row["count"] != ref["count"]:
            raise ValueError("native histogram mismatch")
        p, f = row["probability"], row["free_energy_kbt"]
        if not 0 <= p <= 1 or (row["count"] == 0 and (p != 0 or f is not None)):
            raise ValueError("invalid native probability or empty bin")
        if row["count"] and (not math.isfinite(f) or f < 0):
            raise ValueError("invalid native free energy")
    if not math.isclose(sum(b["probability"] for b in doc["bins"]), 1, abs_tol=1e-8):
        raise ValueError("unnormalized native probabilities")


def _supported(pairs):
    """Sensitivity to weak support, without changing the all-bin pass/fail test."""
    selected = [(a, b) for a, b in pairs if b["count"] and b["kish_ess"] >= 20]
    result: dict[str, Any] = dict(
        min_kish_ess=20,
        bins=len(selected),
        native_mass=sum(a["probability"] for a, _ in selected),
        mbar_mass=sum(b["probability"] for _, b in selected),
        subtracted_offset_kbt=None,
        shifted_rmse_kbt=None,
        conditional_tv=None,
    )
    if len(selected) >= 2:
        f = np.array([[a["free_energy_kbt"], b["free_energy_kbt"]] for a, b in selected])
        delta = f[:, 0] - f[:, 1]
        # Renormalize each curve only for this conditional diagnostic.
        p = np.exp(-f - logsumexp(-f, axis=0))
        result.update(
            subtracted_offset_kbt=float(delta.mean()),
            shifted_rmse_kbt=float(delta.std()),
            conditional_tv=float(np.sum(np.abs(p[:, 0] - p[:, 1])) / 2),
        )
    return result


def _compare(native, report, max_rmse, max_tv):
    doc = json.loads(_read(native))
    _verify_native(doc, report)
    pairs = list(zip(doc["bins"], report["bins"], strict=True))
    delta = [b["free_energy_kbt"] - ref["free_energy_kbt"] for b, ref in pairs if b["count"]]
    rmse = math.sqrt(sum(d * d for d in delta) / len(delta))
    tv = sum(abs(b["probability"] - ref["probability"]) for b, ref in pairs) / 2
    bounds = [(rmse, max_rmse), (tv, max_tv)]
    checks = [value <= limit for value, limit in bounds if limit is not None]
    return dict(
        occupied_bins=len(delta),
        rmse_kbt=rmse,
        max_abs_kbt=max(map(abs, delta)),
        total_variation=tv,
        max_rmse_kbt=max_rmse,
        max_tv=max_tv,
        passed=all(checks) if checks else None,
        supported=_supported(pairs),
    )


def analyze(
    csv, lo, hi, bins, *, native=None, decorrelate=None, assume_independent=False, max_rmse=None, max_tv=None
):
    if native is None and (max_rmse is not None or max_tv is not None):
        raise ValueError("thresholds require --native")
    if decorrelate is not None and (native is not None or assume_independent):
        raise ValueError(
            "compare the thinned CSV in a separate run; do not mix --decorrelate with --native or --assume-independent"
        )
    if max_rmse is not None and not 0 <= max_rmse < math.inf:
        raise ValueError("need finite nonnegative --max-rmse")
    if max_tv is not None and not 0 <= max_tv <= 1:
        raise ValueError("need --max-tv in [0, 1]")
    width, edges, centers = _grid(lo, hi, bins)
    raw = _read(csv)
    windows = _parse(raw, lo, hi, decorrelate is not None)
    kept = _encode(windows) if decorrelate is not None else raw
    uncertainty = assume_independent or decorrelate is not None
    rows, histogram, overlap = _solve(windows, centers, edges, uncertainty)
    report: dict[str, Any] = dict(
        schema="particle-umbrella-mbar/1",
        versions={name: version(name) for name in ("numpy", "scipy", "pymbar")},
        source_sha256=hashlib.sha256(raw).hexdigest(),
        sha256=hashlib.sha256(kept).hexdigest(),
        min=lo,
        max=hi,
        bin_width=width,
        windows=rows,
        bins=histogram,
        overlap=overlap,
        uncertainty="iid_asymptotic_relative_to_peak_and_first_window" if uncertainty else None,
        warnings=["Assumes a common Hamiltonian and temperature, with equilibrated samples in each window."],
        comparison=None,
    )
    if uncertainty:
        report["warnings"].append(
            "Standard errors assume independent retained samples. CV thinning cannot rule out slow hidden modes."
        )
    if min(b["kish_ess"] for b in histogram if b["count"]) < 20:
        report["warnings"].append(
            "At least one occupied bin has Kish ESS below 20. Tail estimates may be unreliable."
        )
    if max(histogram, key=lambda b: b["probability"])["kish_ess"] < 20:
        report["warnings"].append(
            "The zero of free energy is set by a bin with Kish ESS below 20. "
            "Inspect relative differences within supported bins and collect additional samples."
        )
    if native is not None:
        report["comparison"] = _compare(native, report, max_rmse, max_tv)
    json.dumps(report, allow_nan=False)
    if decorrelate is not None:
        with Path(decorrelate).open("xb") as stream:
            stream.write(kept)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--min", type=float, dest="lo", required=True)
    parser.add_argument("--max", type=float, dest="hi", required=True)
    parser.add_argument("--bins", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new JSON report")
    parser.add_argument("--native", type=Path, help="native profile.json for exactly this CSV and grid")
    parser.add_argument("--max-rmse", type=float, help="maximum RMSE in kBT across occupied bins (min zero)")
    parser.add_argument("--max-tv", type=float, help="maximum total variation between probability masses")
    parser.add_argument(
        "--assume-independent", action="store_true", help="compute asymptotic standard errors"
    )
    parser.add_argument(
        "--decorrelate",
        type=Path,
        help="analyze every ceil(g)-th point per window and save this new CSV for WHAM",
    )
    args = vars(parser.parse_args())
    output = args.pop("output")
    try:
        if output.exists() or (args["decorrelate"] and output.resolve() == args["decorrelate"].resolve()):
            raise ValueError("use distinct, new output files")
        report = analyze(**args)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        if report["comparison"] and report["comparison"]["passed"] is False:
            raise SystemExit(1)
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ArithmeticError,
        ImportError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
