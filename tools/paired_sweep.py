"""Compare two HIVE sweep conditions by matched simulation seed."""

import argparse
import json
import math
import os
from pathlib import Path
import stat
import statistics


MAX_JSON_BYTES = 1024 * 1024


def read_json(path):
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    else:
        if not stat.S_ISREG(os.lstat(path).st_mode):
            raise ValueError(f"expected a regular file: {path}")
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"expected a regular file: {path}")
        with os.fdopen(fd, "rb") as f:
            fd = None
            raw = f.read(MAX_JSON_BYTES + 1)
    finally:
        if fd is not None:
            os.close(fd)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(
            f"JSON file exceeds maximum allowed size of {MAX_JSON_BYTES} bytes: {path}"
        )
    return json.loads(raw.decode("utf-8"))


def sign_test(positive, negative):
    """Two-sided binomial test of equal sign probabilities, excluding ties."""
    n = positive + negative
    if not n:
        return None
    term = tail = 1
    for i in range(1, min(positive, negative) + 1):
        term = term * (n - i + 1) // i
        tail += term
    # Integer arithmetic until the last division avoids factorial overflow.
    return min(1.0, (2 * tail) / (1 << n))


def summarize(pairs):
    deltas = [row["delta"] for row in pairs]
    positive = sum(d > 0 for d in deltas)
    negative = sum(d < 0 for d in deltas)
    deviation = statistics.stdev(deltas)
    p = sign_test(positive, negative)
    return dict(n=len(pairs), mean_delta=statistics.mean(deltas),
                median_delta=statistics.median(deltas), sd_delta=deviation,
                sem_delta=deviation / math.sqrt(len(pairs)),
                positive=positive, negative=negative, ties=len(pairs) - positive - negative,
                sign_test_p=None if p == 0 else p, p_underflow=p == 0)


def read_condition(folder, manifest, index, metric):
    matches = [c for c in manifest["conditions"] if c["condition_index"] == index]
    if len(matches) != 1:
        raise ValueError(f"expected one condition {index}")
    params = matches[0]["params"]
    expected = {**manifest["fixed_overrides"], **params}
    values = {}
    for run in manifest["runs"]:
        if run["condition_index"] != index:
            continue
        seed = run["seed"]
        filename = f"run_c{index:03}_s{seed}.json"
        if type(seed) is not int or seed < 0 or seed in values:
            raise ValueError(f"invalid or duplicate seed {seed} in condition {index}")
        if run["file"] != filename:
            raise ValueError(f"expected file {filename}")
        path = folder / filename
        result = read_json(path)
        source = result["provenance"]
        if (source["seed"] != seed or result["step"] != manifest["steps"]
                or source["overrides"]["params"] != expected):
            raise ValueError(f"run metadata mismatch in {filename}")
        value = result
        for key in metric.split("."):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"missing {metric} in {filename}")
            value = value[key]
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"expected finite numeric {metric} in {filename}")
        values[seed] = value
    if set(values) != set(manifest["seeds"]):
        raise ValueError(f"incomplete or unexpected seed set for condition {index}")
    return params, values


def compare(folder, baseline, candidate, metric):
    if baseline == candidate or min(baseline, candidate) < 0:
        raise ValueError("select two different nonnegative condition indices")
    manifest = read_json(folder / "sweep_summary.json")
    seeds = manifest["seeds"]
    if (any(type(s) is not int or s < 0 for s in seeds)
            or len(seeds) < 2 or len(seeds) != len(set(seeds))):
        raise ValueError("need at least two distinct seeds and no duplicates")
    a_params, a = read_condition(folder, manifest, baseline, metric)
    b_params, b = read_condition(folder, manifest, candidate, metric)
    pairs = [dict(seed=s, baseline=a[s], candidate=b[s], delta=b[s] - a[s])
             for s in sorted(seeds)]
    if not all(math.isfinite(row["delta"]) for row in pairs):
        raise ValueError("non-finite paired difference")
    return dict(metric=metric, steps=manifest["steps"], baseline_condition=baseline,
                candidate_condition=candidate, baseline_params=a_params,
                candidate_params=b_params, summary=summarize(pairs), pairs=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="sweep output directory")
    cli.add_argument("--baseline", type=int, required=True)
    cli.add_argument("--candidate", type=int, required=True)
    cli.add_argument("--metric", required=True, help="dot-separated scalar path in run JSON")
    args = cli.parse_args()
    try:
        report = compare(args.folder, args.baseline, args.candidate, args.metric)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as exc:
        cli.error(f"invalid sweep: {exc}")
