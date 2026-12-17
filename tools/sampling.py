"""Diagnose a scalar in one or more HIVE thermo CSVs from the same condition."""

import argparse
import csv
import json
import math
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

MIN_SAMPLES = 8
THERMO_COLUMNS = ("potential_energy", "temperature", "pressure", "kinetic_energy")
ORDER_COLUMNS_2D = ("mean_abs_psi6", "global_psi6")
ORDER_COLUMNS_3D = ("mean_q6", "global_q6")


def _read(path, column, start, stop):
    steps, times, values = [], [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader((line for line in f if not line.startswith("#")), strict=True)
        header = next(rows, [])
        if not {"step", "time", column}.issubset(header) or len(set(header)) != len(header):
            raise ValueError(f"{path.name}: need unique step, time and {column} columns")
        i, j, k = (header.index(key) for key in ("step", "time", column))
        previous = -1
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"{path.name}: wrong row width at CSV record {rows.line_num}")
            step = int(row[i])
            if step <= previous:
                raise ValueError(f"{path.name}: expected increasing nonnegative steps")
            previous = step
            if step >= start and (stop is None or step <= stop):
                steps.append(step)
                times.append(float(row[j]))
                values.append(float(row[k]))

    if len(steps) < MIN_SAMPLES:
        raise ValueError(f"{path.name}: select at least {MIN_SAMPLES} samples")
    if not (np.isfinite(times).all() and np.isfinite(values).all()):
        raise ValueError(f"{path.name}: expected finite times and values")
    stride = steps[1] - steps[0]
    dt = (times[-1] - times[0]) / (len(times) - 1)
    # HIVE prints time to eight decimal places and may append a short final step.
    if (
        any(b - a != stride for a, b in zip(steps, steps[1:]))
        or not np.all(np.diff(times) > 0)
        or not np.allclose(np.diff(times), dt, rtol=1e-6, atol=2e-8)
    ):
        raise ValueError(f"{path.name}: uneven sampling, use --stop-step to omit a short last step")
    return steps, times, np.asarray(values)


def _run(path, steps, times, values, detect):
    from pymbar import timeseries
    from pymbar.utils import ParameterError

    # https://pymbar.readthedocs.io/en/latest/timeseries.html
    # Search a grid of at most 128 candidate origins. Recompute g on the chosen
    # suffix, since PyMBAR 4.0.3 uses (length + 1)/g as its detection score.
    n = len(values)
    nskip = math.ceil(n / 128)
    t0 = 0
    if detect and np.any(values != values[0]):
        t0 = int(timeseries.detect_equilibration(values, fast=True, nskip=nskip)[0])
    tail = values[t0:]
    m = len(tail)
    result = dict(
        file=path.name,
        n=n,
        first_step=steps[0],
        last_step=steps[-1],
        step_stride=steps[1] - steps[0],
        time_stride=(times[-1] - times[0]) / (n - 1),
        nskip=nskip if detect else None,
        t0_index=t0,
        t0_step=steps[t0],
        retained=m,
        mean=float(tail.mean()),
        fast_g=m > 4096,
        g=None,
        n_eff=None,
        sem=None,
        naive_sem=None,
        warnings=[],
    )
    if m < MIN_SAMPLES:
        result["warnings"].append("short_tail")
    if np.all(tail == tail[0]):
        result["warnings"].append("constant")
    elif m >= 2 * MIN_SAMPLES and np.all(tail[m // 2 :] == tail[-1]):
        result["warnings"].append("flat_second_half")
    if result["warnings"]:
        return result
    # A severe initial overlap can dominate autocorrelation and hide drift.
    q1, center, q3 = np.quantile(tail, [0.25, 0.5, 0.75])
    if np.max(np.abs(tail - center)) > 20 * (q3 - q1):
        result["warnings"].append("extreme_excursion")
    try:
        g = float(timeseries.statistical_inefficiency(tail, fast=result["fast_g"]))
    except ParameterError as exc:
        raise ValueError(f"{path.name}: cannot estimate statistical inefficiency") from exc
    if not math.isfinite(g) or g < 1:
        raise ValueError(f"{path.name}: invalid statistical inefficiency")
    sd = float(tail.std(ddof=1))
    result.update(g=g, n_eff=m / g, sem=sd / math.sqrt(m / g), naive_sem=sd / math.sqrt(m))
    if result["n_eff"] < 20:
        result["warnings"].append("low_effective_count")
    return result


def _rank_rhat(halves):
    """Split-chain scale ratio after Blom normal scores, with average ranks for ties."""
    from scipy.special import ndtri
    from scipy.stats import rankdata

    # https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/diagnostics.py#L471-L568
    ranks = rankdata(halves, method="average").reshape(halves.shape)
    scores = ndtri((ranks - 0.375) / (ranks.size + 0.25))
    within = scores.var(axis=1, ddof=1).mean()
    if within == 0 or np.all(halves == halves[:, :1]):
        return None
    return math.sqrt(1 - 1 / halves.shape[1] + scores.mean(axis=1).var(ddof=1) / within)


def _replicas(runs, series):
    """Use a common suffix to avoid comparing different time windows."""
    if len(runs) == 1:
        return None
    m = min(row["retained"] for row in runs)
    common = np.stack([x[-m:] for x in series])
    result = dict(
        count=len(runs),
        common_start_step=max(row["t0_step"] for row in runs),
        common_n=m,
        rhat_bulk=None,
        rhat_folded=None,
        rhat=None,
        warnings=[],
    )
    if m < MIN_SAMPLES:
        result["warnings"].append("short_tail")
    if np.any(common.max(axis=1) == common.min(axis=1)):
        result["warnings"].append("constant")
    if any(np.array_equal(a, b) for a, b in combinations(common, 2)):
        result["warnings"].append("identical_series")
    if result["warnings"]:
        return result
    half = m // 2
    halves = np.vstack((common[:, :half], common[:, -half:]))
    bulk = _rank_rhat(halves)
    folded = _rank_rhat(np.abs(halves - np.median(halves)))
    result.update(rhat_bulk=bulk, rhat_folded=folded)
    if bulk is None or folded is None:
        result["warnings"].append("zero_within_variance")
    else:
        result["rhat"] = max(bulk, folded)
        if result["rhat"] > 1.01:
            result["warnings"].append("check_replica_agreement")
    return result


def _ensemble_summary(runs: list[dict[str, Any]]) -> dict[str, float | None]:
    valid_means = [float(r["mean"]) for r in runs if r.get("mean") is not None]
    ensemble_mean = float(np.mean(valid_means)) if valid_means else None
    if len(valid_means) >= 2:
        ensemble_sem: float | None = float(np.std(valid_means, ddof=1) / math.sqrt(len(valid_means)))
    else:
        ensemble_sem = None
    if runs and all(r.get("sem") is not None for r in runs):
        sems = [float(r["sem"]) for r in runs]
        within_chain_sem: float | None = (
            math.hypot(*sems) / len(runs) if all(math.isfinite(s) for s in sems) else None
        )
    else:
        within_chain_sem = None
    if ensemble_mean is not None and not math.isfinite(ensemble_mean):
        ensemble_mean = None
    if ensemble_sem is not None and not math.isfinite(ensemble_sem):
        ensemble_sem = None
    if within_chain_sem is not None and not math.isfinite(within_chain_sem):
        within_chain_sem = None
    return dict(
        ensemble_mean=ensemble_mean,
        ensemble_sem=ensemble_sem,
        within_chain_sem=within_chain_sem,
    )


def diagnose(paths, column="potential_energy", *, start_step=0, stop_step=None, detect=True):
    """Return JSON-ready diagnostics. Use independent seeds at fixed conditions."""
    paths = [Path(p) for p in paths]
    if not paths or len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("provide at least one CSV and no repeated paths")
    if column in ("time", "step", ""):
        raise ValueError("choose an observable column")
    if start_step < 0 or (stop_step is not None and stop_step < start_step):
        raise ValueError("invalid step range")
    runs: list[dict[str, Any]] = []
    series = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for path in paths:
            steps, times, values = _read(path, column, start_step, stop_step)
            if not runs:
                ref_steps, ref_times = steps, times
            elif steps != ref_steps or not np.allclose(times, ref_times, rtol=0, atol=2e-8):
                raise ValueError("replicas need matching step and time grids")
            series.append(values)
            runs.append(_run(path, steps, times, values, detect))
        return dict(
            column=column,
            detect=detect,
            pymbar_version=version("pymbar"),
            runs=runs,
            replicas=_replicas(runs, series),
            **_ensemble_summary(runs),
        )


def _read_order(path, column, start, stop):  # noqa: C901 - legacy function predating C901 gate
    steps, times, values, qfracs = [], [], [], []
    dim = None
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader((line for line in f if not line.startswith("#")), strict=True)
        header = next(rows, [])
        needed = {"step", "time", "dimensions", "qualified_fraction", column}
        if not needed.issubset(header) or len(set(header)) != len(header):
            raise ValueError(
                f"{path.name}: need unique step, time, dimensions, qualified_fraction and {column} columns"
            )
        i_step = header.index("step")
        i_time = header.index("time")
        i_dim = header.index("dimensions")
        i_qf = header.index("qualified_fraction")
        i_col = header.index(column)
        previous = -1
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"{path.name}: wrong row width at CSV record {rows.line_num}")
            step = int(row[i_step])
            if step <= previous:
                raise ValueError(f"{path.name}: expected increasing nonnegative steps")
            previous = step
            if step >= start and (stop is None or step <= stop):
                row_dim = int(row[i_dim])
                if dim is None:
                    dim = row_dim
                elif row_dim != dim:
                    raise ValueError(f"{path.name}: inconsistent dimensions")
                t = float(row[i_time])
                qf = float(row[i_qf])
                if not (math.isfinite(t) and math.isfinite(qf) and 0.0 <= qf <= 1.0):
                    raise ValueError(f"{path.name}: expected finite time and valid qualified_fraction")
                raw = row[i_col]
                if raw == "":
                    val = None
                else:
                    val = float(raw)
                    if not math.isfinite(val):
                        raise ValueError(f"{path.name}: expected finite values")
                steps.append(step)
                times.append(t)
                qfracs.append(qf)
                values.append(val)
    if not steps:
        raise ValueError(f"{path.name}: select at least one order frame")
    if len(steps) >= 2:
        stride = steps[1] - steps[0]
        dt = (times[-1] - times[0]) / (len(times) - 1)
        if (
            any(b - a != stride for a, b in zip(steps, steps[1:]))
            or not np.all(np.diff(times) > 0)
            or not np.allclose(np.diff(times), dt, rtol=1e-6, atol=2e-8)
        ):
            raise ValueError(f"{path.name}: uneven sampling in order CSV")
    return dim, steps, times, values, qfracs


def _run_order(path, steps, times, values, qfracs, detect):
    n = len(values)
    has_missing = any(v is None for v in values)
    if not has_missing and n >= MIN_SAMPLES:
        result = _run(path, steps, times, np.asarray(values, dtype=float), detect)
        t0 = result["t0_index"]
        tail_qf = qfracs[t0:]
        result["qualified_fraction_min"] = float(min(tail_qf))
        result["qualified_fraction_max"] = float(max(tail_qf))
        return result, np.asarray(values, dtype=float)

    finite_vals = [v for v in values if v is not None]
    warnings = []
    if has_missing:
        warnings.append("missing_values")
    if n < MIN_SAMPLES:
        warnings.append("short_tail")
    if finite_vals and all(v == finite_vals[0] for v in finite_vals):
        warnings.append("constant")
    result = dict(
        file=path.name,
        n=n,
        first_step=steps[0],
        last_step=steps[-1],
        step_stride=(steps[1] - steps[0]) if n >= 2 else None,
        time_stride=((times[-1] - times[0]) / (n - 1)) if n >= 2 else None,
        nskip=None,
        t0_index=0,
        t0_step=steps[0],
        retained=n,
        mean=float(np.mean(finite_vals)) if finite_vals else None,
        fast_g=False,
        g=None,
        n_eff=None,
        sem=None,
        naive_sem=None,
        warnings=warnings,
        qualified_fraction_min=float(min(qfracs)),
        qualified_fraction_max=float(max(qfracs)),
    )
    arr = None if has_missing else np.asarray(values, dtype=float)
    return result, arr


def _replicas_order(runs, series):
    if len(runs) == 1:
        return None
    if any(s is None for s in series):
        m = min(row["retained"] for row in runs)
        warnings = ["missing_values"]
        if m < MIN_SAMPLES:
            warnings.append("short_tail")
        return dict(
            count=len(runs),
            common_start_step=max(row["t0_step"] for row in runs),
            common_n=m,
            rhat_bulk=None,
            rhat_folded=None,
            rhat=None,
            warnings=warnings,
        )
    return _replicas(runs, series)


def _diagnose_order(paths, column, *, start_step=0, stop_step=None, detect=True):
    runs: list[dict[str, Any]] = []
    series = []
    dim = None
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for path in paths:
            row_dim, steps, times, values, qfracs = _read_order(path, column, start_step, stop_step)
            if not runs:
                dim = row_dim
                ref_steps, ref_times = steps, times
            else:
                if row_dim != dim:
                    raise ValueError("replicas need matching dimensions")
                if steps != ref_steps or not np.allclose(times, ref_times, rtol=0, atol=2e-8):
                    raise ValueError("replicas need matching step and time grids")
            run_diag, arr = _run_order(path, steps, times, values, qfracs, detect)
            runs.append(run_diag)
            series.append(arr)
        replicas = _replicas_order(runs, series)
        summary = _ensemble_summary(runs)
        qf_mins = [r["qualified_fraction_min"] for r in runs if r["qualified_fraction_min"] is not None]
        qf_maxs = [r["qualified_fraction_max"] for r in runs if r["qualified_fraction_max"] is not None]
        return dict(
            column=column,
            source="order",
            dimensions=dim,
            detect=detect,
            runs=runs,
            replicas=replicas,
            **summary,
            qualified_fraction_min=min(qf_mins) if qf_mins else None,
            qualified_fraction_max=max(qf_maxs) if qf_maxs else None,
        )


def _order_columns_for(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader((line for line in f if not line.startswith("#")), strict=True)
        header = next(rows, [])
    if set(ORDER_COLUMNS_2D).issubset(header):
        return ORDER_COLUMNS_2D
    if set(ORDER_COLUMNS_3D).issubset(header):
        return ORDER_COLUMNS_3D
    raise ValueError(f"{Path(path).name}: unrecognized bond-order columns")


def diagnose_bundle(
    thermo_paths,
    order_paths=None,
    *,
    thermo_columns=THERMO_COLUMNS,
    start_step=0,
    stop_step=None,
    detect=True,
):
    """Diagnose thermo and optional bond-order observables while keeping top-level potential_energy fields."""
    thermo_paths = [Path(p) for p in thermo_paths]
    if "potential_energy" not in thermo_columns:
        raise ValueError("thermo_columns must include potential_energy")
    observables = {}
    for col in thermo_columns:
        diag = diagnose(thermo_paths, col, start_step=start_step, stop_step=stop_step, detect=detect)
        observables[col] = dict(
            column=diag["column"],
            source="thermo",
            detect=diag["detect"],
            runs=diag["runs"],
            replicas=diag["replicas"],
            ensemble_mean=diag["ensemble_mean"],
            ensemble_sem=diag["ensemble_sem"],
            within_chain_sem=diag["within_chain_sem"],
        )
    if order_paths is not None:
        order_paths = [Path(p) for p in order_paths]
        if len(order_paths) != len(thermo_paths) or len({p.resolve() for p in order_paths}) != len(
            order_paths
        ):
            raise ValueError("provide one unique order CSV per thermo CSV")
        for col in _order_columns_for(order_paths[0]):
            observables[col] = _diagnose_order(
                order_paths, col, start_step=start_step, stop_step=stop_step, detect=detect
            )
    primary = observables["potential_energy"]
    return dict(
        column=primary["column"],
        detect=primary["detect"],
        pymbar_version=version("pymbar"),
        runs=primary["runs"],
        replicas=primary["replicas"],
        ensemble_mean=primary["ensemble_mean"],
        ensemble_sem=primary["ensemble_sem"],
        within_chain_sem=primary["within_chain_sem"],
        observables=observables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs="+", type=Path, help="thermo CSV per independent seed")
    cli.add_argument("--column", default="potential_energy")
    cli.add_argument("--start-step", type=int, default=0, help="first step to include")
    cli.add_argument("--stop-step", type=int, help="last step to include")
    cli.add_argument(
        "--no-detect",
        action="store_false",
        dest="detect",
        help="use the entire selected window without automatic burn-in detection",
    )
    try:
        print(json.dumps(diagnose(**vars(cli.parse_args())), indent=2, allow_nan=False))
    except (ImportError, ValueError, OSError, ArithmeticError, csv.Error) as exc:
        cli.error(str(exc))
