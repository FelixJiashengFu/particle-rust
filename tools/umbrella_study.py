"""Reproduce the four OpenMM validation runs, or reanalyze their saved windows.

Install particle-hive-tools[umbrella] first. Use --saved to avoid a new simulation.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from umbrella_benchmark import benchmark
from umbrella_dimer import dimer_windows
from umbrella_reference import analyze
from umbrella_windows import openmm_windows, save_windows

CASES = ("well", "well-replica", "pair", "pair-half")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def prepare(name, out, saved):
    path = out / f"{name}.csv"
    if saved:
        for suffix in (".csv", ".csv.json"):
            original = saved / f"{name}{suffix}"
            with original.open("rb") as src, (out / original.name).open("xb") as dst:
                shutil.copyfileobj(src, dst)
    elif name.startswith("well"):
        seed = 1729 if name == "well" else 7559
        save_windows(path, *openmm_windows(seed, 10_000, 10_000, 100))
    else:
        save_windows(path, *dimer_windows(4739, 5000, 5000, 250, half_step=name == "pair-half"))
    return path


def run_case(name, out, binary, saved):
    source = prepare(name, out, saved)
    lo, hi, bins = (-2.0, 2.0, 80) if name.startswith("well") else (0.2, 1.5, 130)
    dest = out / name
    command = [
        str(binary),
        "umbrella",
        str(source),
        "--unit",
        "nm",
        "--min",
        str(lo),
        "--max",
        str(hi),
        "--bins",
        str(bins),
        "--bootstrap",
        "200",
        "--block-size",
        "20",
        "--seed",
        "42",
        "--out",
        str(dest),
    ]
    subprocess.run(command, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    profile = dest / "profile.json"
    reference = analyze(source, lo, hi, bins, native=profile, max_rmse=0.05, max_tv=0.02)
    analytic = benchmark(profile, Path(f"{source}.json"))
    save(out / f"{name}-mbar.json", reference)
    save(out / f"{name}-analytic.json", analytic)
    comparison = reference["comparison"]
    return {
        "case": name,
        "model": analytic["model"],
        "csv_sha256": analytic["csv_sha256"],
        "profile_sha256": analytic["profile_sha256"],
        "warnings": json.loads(profile.read_bytes())["warnings"],
        "mbar_rmse_kbt": comparison["rmse_kbt"],
        "total_variation": comparison["total_variation"],
        "analytic_rmse_kbt": analytic["rmse_kbt"],
        "barrier": analytic["barrier"],
        "passed": comparison["passed"] and analytic["passed"],
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, required=True, help="trusted Particle/Dance executable")
    cli.add_argument("--out", type=Path, required=True, help="new output directory")
    cli.add_argument("--saved", type=Path, help="existing CSVs plus their original sidecars")
    cli.add_argument("--case", choices=CASES, help="default runs all four")
    args = cli.parse_args()
    try:
        binary = args.binary.resolve(strict=True)
        args.out.mkdir(parents=True, exist_ok=False)
        names = (args.case,) if args.case else CASES
        results = [run_case(name, args.out, binary, args.saved) for name in names]
        report = dict(
            schema="particle-umbrella-study/1",
            executable_sha256=digest(binary),
            cases=results,
            passed=all(row["passed"] for row in results),
        )
        save(args.out / "study.json", report)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    except (OSError, ValueError, ArithmeticError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
