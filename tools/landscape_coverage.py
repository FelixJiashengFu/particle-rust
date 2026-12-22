"""Measure native block-bootstrap coverage on independent paired rotor coordinates."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

import numpy as np

import landscape_demo as demo

FIRST_SEED = 1729
RESAMPLING_SEED = 42
MAX_TV = 0.10
AXIS = dict(min=-180, max=180, bins=36, periodic=True)
REGIONS = {
    "a": dict(x_start=33, x_end=2, y_start=33, y_end=2),
    "b": dict(x_start=21, x_end=26, y_start=21, y_end=26),
}


def _json(path, doc):
    raw = (json.dumps(doc, allow_nan=False, indent=2) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def _wilson(covered, total):
    """Two-sided Wilson score interval for the fraction of draws covering the target."""
    if total < 1 or not 0 <= covered <= total:
        raise ValueError("invalid coverage counts")
    z = NormalDist().inv_cdf(0.975)
    p = covered / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / den
    return [0.0 if not covered else center - margin, 1.0 if covered == total else center + margin]


def _populations(probability, angles):
    """Integrate in physical angle coordinates, independently of native region indexing."""
    seam = (angles >= 150) | (angles < -150)
    plus = (angles >= 30) & (angles < 90)
    pa = float(probability[np.ix_(seam, seam)].sum())
    pb = float(probability[np.ix_(plus, plus)].sum())
    return dict(expected_a=pa, expected_b=pb, expected_delta_f_kbt=math.log(pa / pb))


def _protocol(binary, seeds, frames, bootstrap):
    if not (type(seeds) is int and 1 <= seeds <= 100):
        raise ValueError("seeds must be in 1..100")
    if not (type(frames) is int and 1000 <= frames <= 200000):
        raise ValueError("frames must be in 1000..200000")
    if not (type(bootstrap) is int and 50 <= bootstrap <= 1000):
        raise ValueError("bootstrap must be in 50..1000")
    if not binary.is_file() or binary.suffix.lower() in (".cmd", ".bat"):
        raise ValueError("expected the native Particle/Dance executable")
    return dict(
        schema="particle-landscape-coverage-protocol/1",
        model=demo.MODEL,
        binary_sha256=demo._sha(binary),
        versions={pkg: version(pkg) for pkg in ("numpy", "scipy")},
        draw_seeds=list(range(FIRST_SEED, FIRST_SEED + seeds)),
        seeds=seeds,
        frames=frames,
        bootstrap=bootstrap,
        block_size=1,
        bootstrap_seed=RESAMPLING_SEED,
        nominal_coverage=0.95,
        max_tv=MAX_TV,
        x=AXIS,
        y=AXIS,
        regions=REGIONS,
        sampling="Independent PCG64 draws on the 720 by 720 equilibrium grid. Coordinates only. No physical clock.",
        coverage_rule="Include all seeds. Count missing intervals as uncovered. TV is a separate check.",
        **_populations(demo._probabilities(), demo.ANGLES),
    )


def _write_samples(csv_path, seed, frames):
    draws = demo._draw(seed, frames)
    with csv_path.open("x", encoding="ascii", newline="") as stream:
        stream.write("frame,time_ps,x,y,weight\n")
        for i, (x, y) in enumerate(draws):
            stream.write(f"{i},{i},{x:.2f},{y:.2f},1\n")
    # The checker consumes the same coordinate metadata as the geometric
    # version. No PDB, spatial trajectory or MD clock is asserted here.
    meta = dict(
        schema="particle-landscape-input/1",
        source=demo.SOURCE,
        csv_sha256=demo._sha(csv_path),
        time_kind="index",
        time_method="Independent draws, index only.",
        topology_sha256=None,
        trajectory_sha256=None,
        trajectory_kind="Synthetic torsion sequence only, no coordinate file.",
        frames=frames,
        trajectory_frames=frames,
        start=0,
        stop=frames,
        stride=1,
        pbc=False,
        weights="uniform",
        benchmark=dict(model=demo.MODEL, energy_kbt_radians=demo.ENERGY, seed=seed, frames=frames),
        x=dict(label="Rotor 1", unit="deg", kind="dihedral", periodic=True, atoms=[1, 2, 3, 4]),
        y=dict(label="Rotor 2", unit="deg", kind="dihedral", periodic=True, atoms=[2, 3, 4, 5]),
    )
    _json(Path(f"{csv_path}.json"), meta)
    return meta["csv_sha256"]


def _command(binary, csv_path, output, bootstrap):
    cmd = [str(binary), "landscape", str(csv_path), "--out", str(output)]
    for key in ("x", "y"):
        cmd.extend([f"--bins-{key}", "36", f"--{key}-range", "-180", "180", f"--periodic-{key}"])
    for name, region in REGIONS.items():
        cmd.extend(
            [f"--region-{name}", ",".join(str(region[k]) for k in ("x_start", "x_end", "y_start", "y_end"))]
        )
    return cmd + ["--bootstrap", str(bootstrap), "--block-size", "1", "--seed", str(RESAMPLING_SEED)]


def _verify(doc, check, protocol, seed, digest):
    if check["csv_sha256"] != digest or check["seed"] != seed or check["frames"] != protocol["frames"]:
        raise ValueError("native report input mismatch")
    if any(doc["surface"][key] != AXIS for key in ("x", "y")):
        raise ValueError("native grid mismatch")
    regions = doc["regions"]
    if any(regions[key] != target for key, target in REGIONS.items()):
        raise ValueError("native region mismatch")
    if regions["bootstrap"] != dict(replicates=protocol["bootstrap"], block_size=1, seed=RESAMPLING_SEED):
        raise ValueError("native bootstrap settings mismatch")
    binned = _populations(np.reshape(check["expected_probability"], (36, 36)), np.arange(-175, 180, 10))
    for key, value in binned.items():
        if not math.isclose(value, protocol[key], abs_tol=1e-12, rel_tol=0):
            raise ValueError("binned masses disagree with analytic angle integration")
    actual = regions["comparison"]["delta_f_kbt"]
    replay = check["regions"]["measured_delta_f_kbt"]
    if actual is None or not math.isclose(actual, replay, abs_tol=1e-12, rel_tol=0):
        raise ValueError("native region difference disagrees with the histogram")


def _record(doc, check, protocol):
    comparison = doc["regions"]["comparison"]
    ci = comparison["interval"]
    lo, hi = ci["lower_kbt"], ci["upper_kbt"]
    if ci["requested"] != protocol["bootstrap"] or not 0 <= ci["valid"] <= ci["requested"]:
        raise ValueError("invalid bootstrap draw count")
    available = lo is not None and hi is not None
    if (lo is None) != (hi is None) or (available and not -math.inf < lo <= hi < math.inf):
        raise ValueError("invalid interval bounds")
    truth = protocol["expected_delta_f_kbt"]
    return dict(
        seed=check["seed"],
        native_version=doc["version"],
        count_a=comparison["a"]["count"],
        count_b=comparison["b"]["count"],
        delta_f_kbt=comparison["delta_f_kbt"],
        expected_delta_f_kbt=truth,
        error_kbt=comparison["delta_f_kbt"] - truth,
        lower_kbt=lo,
        upper_kbt=hi,
        valid_draws=ci["valid"],
        covered=available and lo <= truth <= hi,
        total_variation=check["total_variation"],
        tv_passed=check["passed"],
        csv_sha256=check["csv_sha256"],
        profile_sha256=check["profile_sha256"],
    )


def _trial(binary, protocol, seed, parent):
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        path = Path(tmp) / "draws.csv"
        digest = _write_samples(path, seed, protocol["frames"])
        native = Path(tmp) / "native"
        run = subprocess.run(
            _command(binary, path, native, protocol["bootstrap"]),
            capture_output=True,
            timeout=300,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if run.returncode:
            raise ValueError(
                f"native analysis failed for seed {seed}: {run.stderr.decode(errors='replace')[:800]}"
            )
        profile = native / "landscape.json"
        check = demo.check(profile, max_tv=MAX_TV)
        doc = json.loads(profile.read_bytes())
        _verify(doc, check, protocol, seed, digest)
        return _record(doc, check, protocol)


def _summary(protocol, records):
    if [r["seed"] for r in records] != protocol["draw_seeds"]:
        raise ValueError("refusing to summarize an incomplete or reordered seed cohort")
    n = len(records)
    covered = sum(r["covered"] for r in records)
    errors = np.asarray([r["error_kbt"] for r in records])
    return dict(
        schema="particle-landscape-coverage/1",
        seeds=n,
        frames=protocol["frames"],
        bootstrap=protocol["bootstrap"],
        bootstrap_seed=RESAMPLING_SEED,
        block_size=1,
        nominal_coverage=0.95,
        valid_intervals=sum(r["lower_kbt"] is not None for r in records),
        covered=covered,
        coverage=covered / n,
        wilson_95=_wilson(covered, n),
        expected_delta_f_kbt=protocol["expected_delta_f_kbt"],
        bias_kbt=float(errors.mean()),
        rmse_kbt=float(np.sqrt(np.mean(errors**2))),
        max_tv=MAX_TV,
        tv_passes=sum(r["tv_passed"] for r in records),
        note="Descriptive coverage for independent equilibrium draws with a fixed bootstrap RNG. "
        "The first seed is the previously examined demo. Wilson bounds describe coverage, not delta F.",
        records=records,
    )


def run_study(binary: Path, out: Path, seeds: int = 20, frames: int = 36000, bootstrap: int = 200):
    if out.exists() or out.is_symlink():
        raise FileExistsError("choose a new output directory")
    binary = binary.resolve()
    protocol = _protocol(binary, seeds, frames, bootstrap)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        digest = _json(stage / "protocol.json", protocol)
        records = [_trial(binary, protocol, seed, tmp) for seed in protocol["draw_seeds"]]
        if demo._sha(binary) != protocol["binary_sha256"]:
            raise ValueError("native binary changed during the study")
        report = _summary(protocol, records)
        report["protocol_sha256"] = digest
        with (stage / "seeds.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        report["seeds_csv_sha256"] = demo._sha(stage / "seeds.csv")
        _json(stage / "coverage.json", report)
        stage.rename(out)
    return report


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--binary", type=Path, required=True, help="native particle-hive-rs or particle-dance executable"
    )
    cli.add_argument("--out", type=Path, required=True, help="new directory")
    cli.add_argument("--seeds", type=int, default=20, help="1..100 consecutive seeds starting at 1729")
    cli.add_argument("--frames", type=int, default=36000, help="independent draws per seed (1000..200000)")
    cli.add_argument("--bootstrap", type=int, default=200, help="native resamples per seed (50..1000)")
    try:
        result = run_study(**vars(cli.parse_args(argv)))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
    print(
        f"Coverage {result['covered']}/{result['seeds']}, bias {result['bias_kbt']:.6g} kBT, RMSE {result['rmse_kbt']:.6g} kBT"
    )


if __name__ == "__main__":
    main()
