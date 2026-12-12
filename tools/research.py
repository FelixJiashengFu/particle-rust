"""Run a traceable, fixed-condition ensemble with the native Particle HIVE CLI."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _files(directory):
    for p in sorted(directory.iterdir()):
        if p.is_symlink() or not p.is_file() or not re.fullmatch(r"[a-zA-Z0-9_.-]+", p.name):
            raise ValueError("expected a flat bundle with regular files")
        if p.name != "SHA256SUMS.txt":
            yield p


def _seal(directory):
    from rocrate.rocrate import ROCrate

    # https://www.researchobject.org/ro-crate/specification/1.2/root-data-entity.html
    crate = ROCrate(version="1.2")
    crate.name = "Particle HIVE ensemble"
    crate.description = "Reduced-unit trajectory, sampling diagnostics and structure analysis."
    crate.root_dataset["license"] = "No data reuse license specified. Ask the data owner."
    for path in _files(directory):
        crate.add_file(path, dest_path=path.name, properties={"contentSize": str(path.stat().st_size)})
    crate.metadata.write(directory)
    with (directory / "SHA256SUMS.txt").open("x", encoding="ascii", newline="\n") as stream:
        for p in _files(directory):
            print(sha256(p), p.name, sep="  ", file=stream)


def verify(directory):
    """Verify exact local contents, without opening paths taken from a checksum file."""
    hashes = directory / "SHA256SUMS.txt"
    if hashes.is_symlink() or not hashes.is_file():
        raise ValueError("missing or invalid checksum file")
    entries = {p.name: sha256(p) for p in _files(directory)}
    if not {"manifest.json", "config.yml", "index.html", "diagnostics.json",
            "ro-crate-metadata.json"}.issubset(entries):
        raise ValueError("incomplete research bundle")
    expected = [f"{digest}  {name}" for name, digest in entries.items()]
    if hashes.read_text(encoding="ascii").splitlines() != expected:
        raise ValueError("checksum mismatch, missing or unexpected files")
    return len(entries)


def _execute(directory, binary, args, output=subprocess.PIPE):
    result = subprocess.run([binary, *args], cwd=directory, stdout=output,
                            stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise ValueError(f"{args[0]} failed ({result.returncode}): {result.stderr.strip()}")
    if result.stderr:
        print(result.stderr.strip(), file=sys.stderr)
    return result.stdout


def _select_sk_start_step(diagnostics, xyz_steps, start_step=None):
    """Choose the aligned S(k) start step from manual override or post-equilibration diagnostics."""
    if not xyz_steps:
        raise ValueError("no XYZ frames available for structure factor")
    last_xyz_step = max(xyz_steps)
    if start_step is not None:
        return start_step, "manual", []
    candidates = []
    for obs in diagnostics.get("observables", {}).values():
        if obs.get("source") == "thermo":
            rep = obs.get("replicas")
            candidates.append(rep["common_start_step"] if rep is not None else obs["runs"][0]["t0_step"])
    if not candidates:
        rep = diagnostics.get("replicas")
        candidates.append(rep["common_start_step"] if rep is not None else diagnostics["runs"][0]["t0_step"])
    auto_start = max(candidates)
    if auto_start > last_xyz_step:
        return last_xyz_step, "auto", ["short_sk_window"]
    return auto_start, "auto", []


def _generate(directory, config, binary, seeds, steps, backend, thermo_every, xyz_every,
              cutoff, check_lj, k_max, start_step=None):
    from local_order import iter_order
    from sampling import diagnose_bundle
    from research_report import write_report

    shutil.copyfile(config, directory / "config.yml")
    manifest = dict(schema="hive-research/1", seeds=seeds, steps=steps, backend=backend,
                    thermo_every=thermo_every, xyz_every=xyz_every, cutoff=cutoff, k_max=k_max,
                    check_lj=check_lj, units="reduced", commands=[],
                    binary=_execute(directory, binary, ["--version"]).strip(),
                    binary_sha256=sha256(binary), config_sha256=sha256(directory / "config.yml"),
                    python=platform.python_version(), platform=platform.system() + "-" + platform.machine(),
                    packages={name: version(name) for name in
                              ("numpy", "scipy", "freud-analysis", "gsd", "pymbar", "rocrate")})
    modules = ["research", "sampling", "local_order", "hive_xyz", "research_report"]
    if check_lj:
        manifest["packages"]["openmm"] = version("openmm")
        modules.append("openmm_check")
    manifest["scripts_sha256"] = {name + ".py": sha256(Path(__file__).with_name(name + ".py"))
                                  for name in modules}
    _execute(directory, binary, ["validate", "config.yml"])
    thermo = []
    orders = []
    comparisons = []
    xyz_steps = None
    # Phase 1: run trajectories, compute local order, and optionally audit against OpenMM.
    for seed in seeds:
        print(f"Seed {seed} · {steps} steps · {backend}", file=sys.stderr)
        prefix = f"seed-{seed}"
        xyz = prefix + ".xyz.gz"
        thermo.append(directory / (prefix + ".csv"))
        order_path = directory / (prefix + "-order.csv")
        orders.append(order_path)
        run = ["run", "config.yml", "--backend", backend, "--seed", str(seed), "--steps", str(steps),
               "--thermo-every", str(thermo_every), "--xyz-every", str(xyz_every),
               "--out-xyz", xyz, "--out-csv", thermo[-1].name, "--out-json", prefix + ".json"]
        manifest["commands"].append(run)
        _execute(directory, binary, run)
        summary = json.loads((directory / (prefix + ".json")).read_text(encoding="utf-8"))
        provenance = summary["provenance"]
        if provenance["annealing"]:
            raise ValueError("annealing schedule present, use standalone tools on fixed-condition windows")
        if provenance["seed"] != seed or summary["step"] != steps or provenance["backend"] != backend:
            raise ValueError("native provenance does not match the requested run")
        seed_xyz_steps = []
        with order_path.open("x", newline="", encoding="utf-8") as output:
            for i, row in enumerate(iter_order(directory / xyz, cutoff, gsd=directory / (prefix + ".gsd"))):
                if i == 0:
                    writer = csv.DictWriter(output, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                seed_xyz_steps.append(int(row["step"]))
        if xyz_steps is None:
            xyz_steps = seed_xyz_steps
        elif seed_xyz_steps != xyz_steps:
            raise ValueError("replicas need matching XYZ frame steps")
        if check_lj:
            from openmm_check import audit
            sigma, epsilon, rc = check_lj
            report = audit(directory / xyz, thermo[-1], sigma=sigma, epsilon=epsilon, rc=rc)
            _json(directory / (prefix + "-openmm.json"), report)
            comparisons.append(report["passed"])
    manifest["openmm_passed"] = all(comparisons) if check_lj else None
    diagnostics = diagnose_bundle(thermo, orders)
    sk_start_step, sk_window_mode, sk_warnings = _select_sk_start_step(diagnostics, xyz_steps, start_step)
    diagnostics["sk_start_step"] = sk_start_step
    diagnostics["sk_window_mode"] = sk_window_mode
    diagnostics["warnings"] = sk_warnings
    manifest["sk_start_step"] = sk_start_step
    manifest["sk_window_mode"] = sk_window_mode
    # Phase 2: compute static structure factors over the aligned post-equilibration window.
    for seed in seeds:
        prefix = f"seed-{seed}"
        xyz = prefix + ".xyz.gz"
        spectrum = ["trajectory", "structure-factor", xyz, "--start-step", str(sk_start_step)]
        if k_max is not None:
            spectrum += ["--k-max", str(k_max)]
        manifest["commands"].append(spectrum)
        with (directory / (prefix + "-sk.csv")).open("x", encoding="utf-8") as output:
            _execute(directory, binary, spectrum, output)
    _json(directory / "diagnostics.json", diagnostics)
    _json(directory / "manifest.json", manifest)
    write_report(directory)
    _seal(directory)
    verify(directory)
    return manifest


def study(config, out, *, binary, seeds, steps, backend, thermo_every, xyz_every, cutoff,
          check_lj=None, k_max=None, start_step=None):
    """Never replace an existing study or publish a partially written result."""
    if not 1 <= len(seeds) <= 64 or len(set(seeds)) != len(seeds) or any(
            s < 0 or s >= 2**64 for s in seeds):
        raise ValueError("use 1 to 64 distinct unsigned 64-bit seeds")
    if (min(steps, thermo_every, xyz_every) <= 0 or steps % thermo_every or steps % xyz_every
            or steps // thermo_every < 7 or (check_lj and xyz_every % thermo_every)):
        raise ValueError("use aligned, positive strides, >=8 thermo samples and thermo at each audit frame")
    if start_step is not None and (type(start_step) is not int or not 0 <= start_step <= steps):
        raise ValueError("start_step must be an integer between 0 and steps")
    if any(not math.isfinite(v) or v <= 0 for v in
           [cutoff, *(check_lj or []), *([] if k_max is None else [k_max])]):
        raise ValueError("radii, LJ parameters and k_max must be finite and positive")
    if not config.is_file() or config.stat().st_size > 1024 * 1024:
        raise ValueError("use a regular HIVE YAML file up to 1 MiB")
    if out.exists() or out.is_symlink():
        raise ValueError(f"output already exists: {out}")
    binary = binary.resolve(strict=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".hive-", dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        manifest = _generate(stage, config, binary, seeds, steps, backend, thermo_every, xyz_every,
                             cutoff, check_lj, k_max, start_step=start_step)
        if out.exists() or out.is_symlink():
            raise ValueError(f"output already exists: {out}")
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    run = subs.add_parser("run", help="create a new study for a periodic, fixed-composition YAML")
    run.add_argument("config", type=Path)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--binary", type=Path, default=os.environ.get("HIVE_BIN"),
                     required=not os.environ.get("HIVE_BIN"), help="trusted v0.9+ executable or HIVE_BIN")
    run.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    run.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    run.add_argument("--steps", type=int, default=400)
    run.add_argument("--thermo-every", type=int, default=4)
    run.add_argument("--xyz-every", type=int, default=40)
    run.add_argument("--cutoff", type=float, required=True, help="local-order neighbor radius")
    run.add_argument("--k-max", type=float, help="largest wavenumber, in rad / model length")
    run.add_argument("--start-step", type=int, default=None,
                     help="first step for S(k) window (default: automatic post-equilibration)")
    run.add_argument("--check-lj", type=float, nargs=3, metavar=("SIGMA", "EPSILON", "RC"),
                     help="compare forces and energies with single-species force-shifted LJ")
    check = subs.add_parser("verify", help="check all local files against SHA256SUMS.txt")
    check.add_argument("directory", type=Path)
    options = vars(parser.parse_args())
    try:
        if options.pop("action") == "verify":
            print(f"Verified {verify(**options)} files")
        else:
            manifest = study(**options)
            print(options["out"] / "index.html")
            if manifest["openmm_passed"] is False:
                raise ValueError("OpenMM failed or inconclusive, retained all results for inspection")
    except (ValueError, KeyError, ImportError, ArithmeticError, OSError, RuntimeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
