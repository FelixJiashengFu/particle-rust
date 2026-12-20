"""Run a traceable, fixed-condition ensemble with the native Particle/Dance CLI."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from bundle_contract import (
    SCHEMA_V1,
    SCHEMA_V2,
    collect_bundle_files,
    is_safe_flat_filename,
    required_legacy_v1_files,
    required_v2_files,
    validate_manifest_v2,
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value, *, overwrite=False):
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _write_ro_crate(directory, *, name, description):
    payload = collect_bundle_files(directory, include_ro_crate=False)
    try:
        from rocrate.rocrate import ROCrate

        # https://www.researchobject.org/ro-crate/specification/1.2/root-data-entity.html
        crate = ROCrate(version="1.2")
        crate.name, crate.description = name, description
        crate.root_dataset["license"] = "No data reuse license specified. Ask the data owner."
        for relpath, path in payload:
            crate.add_file(path, dest_path=relpath, properties={"contentSize": str(path.stat().st_size)})
        crate.metadata.write(directory)
        return
    except ImportError:
        pass

    graph = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "about": {"@id": "./"},
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.2"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": name,
            "description": description,
            "license": "No data reuse license specified. Ask the data owner.",
            "hasPart": [{"@id": relpath} for relpath, _ in payload],
        },
    ]
    for relpath, path in payload:
        graph.append({"@id": relpath, "@type": "File", "contentSize": str(path.stat().st_size)})
    doc = {"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": graph}
    _json(directory / "ro-crate-metadata.json", doc, overwrite=True)


def _seal(
    directory,
    *,
    name="Particle/Dance ensemble",
    description="Reduced-unit trajectory, sampling diagnostics and structure analysis.",
    overwrite=False,
):
    _write_ro_crate(directory, name=name, description=description)
    mode = "w" if overwrite else "x"
    with (directory / "SHA256SUMS.txt").open(mode, encoding="ascii", newline="\n") as stream:
        for relpath, path in collect_bundle_files(directory):
            print(sha256(path), relpath, sep="  ", file=stream)


def _zao_conformer_files(molecule_path: Path) -> set[str]:
    try:
        mol = json.loads(molecule_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("invalid molecule.json") from exc
    if not isinstance(mol, dict):
        raise ValueError("invalid molecule.json")
    count = mol.get("conformers")
    if type(count) is not int or count < 1 or count > 99:
        raise ValueError("invalid conformers count in molecule.json")
    return {f"conformer-{i:02d}.xyz" for i in range(1, count + 1)}


def verify(directory):  # noqa: C901 - legacy function predating C901 gate
    """Verify exact local contents, without opening paths taken from a checksum file."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected a regular study directory")
    hashes = directory / "SHA256SUMS.txt"
    if hashes.is_symlink() or not hashes.is_file():
        raise ValueError("missing or invalid checksum file")
    entries = {relpath: sha256(path) for relpath, path in collect_bundle_files(directory)}
    if not {"manifest.json", "ro-crate-metadata.json"}.issubset(entries):
        raise ValueError("incomplete research bundle")
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("invalid manifest.json") from exc
    if not isinstance(manifest, dict):
        raise ValueError("invalid manifest.json")
    schema = manifest.get("schema")
    if schema == SCHEMA_V1:
        # Isolated legacy read-only verification path for archived hive-research/1 bundles.
        required = required_legacy_v1_files(manifest)
    elif schema == SCHEMA_V2:
        meta, _ = validate_manifest_v2(manifest)
        required = required_v2_files(meta["study_kind"], manifest)
        if meta["study_kind"] == "zao" and "molecule.json" in entries:
            required |= _zao_conformer_files(directory / "molecule.json")
    else:
        raise ValueError(f"unsupported manifest schema: {schema!r}")
    if not required.issubset(entries):
        raise ValueError("incomplete research bundle")
    expected = [f"{digest}  {name}" for name, digest in entries.items()]
    if hashes.read_text(encoding="ascii").splitlines() != expected:
        raise ValueError("checksum mismatch, missing or unexpected files")
    return len(entries)


def _safe_local_file(directory, name):
    if not is_safe_flat_filename(name):
        raise ValueError(f"unsafe bundle filename: {name!r}")
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or invalid bundle file: {name}")
    return path


def _lab_condition_series(samples_path, column):
    grouped: dict[tuple[int, int], list[tuple[str, str, str]]] = {}
    with samples_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"condition", "seed", "step", "time", column}.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"samples.csv missing required columns for {column}")
        for row in reader:
            cond = int(row["condition"])
            seed = int(row["seed"])
            raw_val = row[column]
            if raw_val == "":
                raise ValueError(f"missing {column} value in samples.csv for condition {cond}, seed {seed}")
            grouped.setdefault((cond, seed), []).append((row["step"], row["time"], raw_val))
    return grouped


def diagnose_bundle(  # noqa: C901 - legacy function predating C901 gate
    directory, *, column=None, start_step=0, stop_step=None, detect=True
):
    """Compute per-condition PyMBAR and split-chain R-hat diagnostics for a hive-study/2 bundle."""
    import sampling

    directory = Path(directory)
    verify(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_V2:
        raise ValueError("diagnose requires a hive-study/2 bundle")
    kind = manifest.get("study_kind")
    if kind == "zao":
        raise ValueError(
            "PyMBAR time-series diagnostics apply only to MD and lab studies, not zao conformer bundles"
        )
    seeds = manifest.get("seeds")
    conditions = manifest.get("conditions")
    if not isinstance(seeds, list) or not seeds or not isinstance(conditions, list) or not conditions:
        raise ValueError("hive-study/2 manifest missing seeds or conditions")

    if not all(type(seed) is int and 0 <= seed < 2**64 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct unsigned seed integers")
    indices = [c.get("condition_index") for c in conditions if isinstance(c, dict)]
    if (
        len(indices) != len(conditions)
        or not all(type(idx) is int and idx >= 0 for idx in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("expected distinct nonnegative condition indices")
    if not isinstance(manifest.get("artifacts", {}), dict):
        raise ValueError("invalid artifact mapping")
    if column is None:
        column = "potential_per_site" if kind == "lab" else "potential_energy"

    condition_reports = []
    pymbar_version = None

    if kind == "sweep":
        for cond in conditions:
            idx = cond["condition_index"]
            thermo_files = cond.get("thermo_files") or [f"run_c{idx:03}_s{s}_thermo.csv" for s in seeds]
            if len(thermo_files) != len(seeds):
                raise ValueError(f"condition {idx}: thermo_files count does not match seeds")
            paths = [_safe_local_file(directory, name) for name in thermo_files]
            diag = sampling.diagnose(
                paths, column=column, start_step=start_step, stop_step=stop_step, detect=detect
            )
            pymbar_version = diag.get("pymbar_version")
            runs = [dict(seed=seed, **row) for seed, row in zip(seeds, diag["runs"], strict=True)]
            condition_reports.append(
                {
                    "condition_index": idx,
                    "params": cond.get("params", {}),
                    "runs": runs,
                    "replicas": diag["replicas"],
                }
            )
    elif kind == "lab":
        min_samples = getattr(sampling, "MIN_SAMPLES", 8)
        samples_path = _safe_local_file(directory, "samples.csv")
        grouped = _lab_condition_series(samples_path, column)
        with TemporaryDirectory(prefix=".hive-diag-") as tmp:
            tmp_dir = Path(tmp)
            for cond in conditions:
                idx = cond["condition_index"]
                paths = []
                for seed in seeds:
                    rows = grouped.get((idx, seed))
                    if not rows:
                        raise ValueError(f"samples.csv missing rows for condition {idx}, seed {seed}")
                    in_window = [
                        row
                        for row in rows
                        if int(row[0]) >= start_step and (stop_step is None or int(row[0]) <= stop_step)
                    ]
                    if len(in_window) < min_samples:
                        raise ValueError(
                            f"insufficient samples for condition {idx}, seed {seed}: "
                            f"found {len(in_window)} sample(s) in samples.csv, at least {min_samples} "
                            f"required (re-run lab with --samples {min_samples} or higher)"
                        )
                    csv_path = tmp_dir / f"cond-{idx:03}-seed-{seed}.csv"
                    with csv_path.open("w", encoding="utf-8", newline="") as out_f:
                        writer = csv.writer(out_f)
                        writer.writerow(["step", "time", column])
                        writer.writerows(rows)
                    paths.append(csv_path)
                diag = sampling.diagnose(
                    paths, column=column, start_step=start_step, stop_step=stop_step, detect=detect
                )
                pymbar_version = diag.get("pymbar_version")
                runs = [
                    dict(seed=seed, **(row | {"file": "samples.csv"}))
                    for seed, row in zip(seeds, diag["runs"], strict=True)
                ]
                condition_reports.append(
                    {
                        "condition_index": idx,
                        "params": cond.get("params", {}),
                        "runs": runs,
                        "replicas": diag["replicas"],
                    }
                )
    elif kind == "research":
        existing_diag = {}
        diag_path = directory / "diagnostics.json"
        if diag_path.is_file():
            loaded = json.loads(diag_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_diag = loaded
        thermo_paths = [_safe_local_file(directory, f"seed-{seed}.csv") for seed in seeds]
        order_paths = [_safe_local_file(directory, f"seed-{seed}-order.csv") for seed in seeds]
        base_thermo_cols = tuple(getattr(sampling, "THERMO_COLUMNS", ("potential_energy",)))
        order_col_names = set(getattr(sampling, "ORDER_COLUMNS_2D", ())) | set(
            getattr(sampling, "ORDER_COLUMNS_3D", ())
        )
        thermo_columns = list(base_thermo_cols)
        if "potential_energy" not in thermo_columns:
            thermo_columns.insert(0, "potential_energy")
        if column not in thermo_columns and column not in order_col_names:
            thermo_columns.append(column)
        diag = sampling.diagnose_bundle(
            thermo_paths,
            order_paths,
            thermo_columns=tuple(thermo_columns),
            start_step=start_step,
            stop_step=stop_step,
            detect=detect,
        )
        pymbar_version = diag.get("pymbar_version")
        observables = diag.get("observables", {})
        primary_obs = observables.get(column)
        if primary_obs is None:
            raise ValueError(f"observable column {column!r} not found in bundle")
        runs = [dict(seed=seed, **row) for seed, row in zip(seeds, primary_obs["runs"], strict=True)]
        condition_reports.append(
            {
                "condition_index": 0,
                "params": conditions[0].get("params", {}),
                "runs": runs,
                "replicas": primary_obs["replicas"],
            }
        )
        diagnostics_doc = {
            "schema": "hive-diagnostics/2",
            "study_kind": kind,
            "column": column,
            "detect": detect,
            "pymbar_version": pymbar_version,
            "runs": primary_obs["runs"],
            "replicas": primary_obs["replicas"],
            "observables": observables,
            "conditions": condition_reports,
        }
        if "sk_start_step" in existing_diag:
            diagnostics_doc["sk_start_step"] = existing_diag["sk_start_step"]
        elif "sk_start_step" in manifest:
            diagnostics_doc["sk_start_step"] = manifest["sk_start_step"]
        if "sk_window_mode" in existing_diag:
            diagnostics_doc["sk_window_mode"] = existing_diag["sk_window_mode"]
        elif "sk_window_mode" in manifest:
            diagnostics_doc["sk_window_mode"] = manifest["sk_window_mode"]
        diagnostics_doc["warnings"] = existing_diag["warnings"] if "warnings" in existing_diag else []
    else:
        raise ValueError(f"unsupported study_kind: {kind!r}")

    if kind != "research":
        diagnostics_doc = {
            "schema": "hive-diagnostics/2",
            "study_kind": kind,
            "column": column,
            "detect": detect,
            "engine": "pymbar",
            "pymbar_version": pymbar_version,
            "conditions": condition_reports,
        }
    _json(directory / "diagnostics.json", diagnostics_doc, overwrite=True)

    manifest.setdefault("artifacts", {})["diagnostics"] = "diagnostics.json"
    manifest["diagnostics"] = dict(status="available", file="diagnostics.json", column=column)
    _json(directory / "manifest.json", manifest, overwrite=True)

    _seal(
        directory,
        name=manifest.get("name") or "Particle/Dance study",
        description=f"Particle/Dance {kind} study with per-condition PyMBAR and R-hat diagnostics.",
        overwrite=True,
    )
    verify(directory)
    return diagnostics_doc


def _detect_report_lang(directory: Path) -> str:
    index_path = directory / "index.html"
    if index_path.is_file() and not index_path.is_symlink():
        head = index_path.read_text(encoding="utf-8")[:256]
        match = re.search(r'<html\s+lang="([a-z]{2})">', head)
        if match and match.group(1) in ("en", "zh", "uk", "fr", "de"):
            return match.group(1)
    return "en"


def _validate_qm_condition(manifest: dict, condition: int | None) -> None:
    if condition is None:
        return
    schema = manifest.get("schema")
    raw_conds = manifest.get("conditions") if schema == SCHEMA_V2 else None
    valid = (
        {0}
        if schema == SCHEMA_V1 or manifest.get("study_kind") == "zao" or not raw_conds
        else {c["condition_index"] for c in raw_conds if isinstance(c, dict)}
    )
    if condition not in valid:
        raise ValueError(f"condition {condition} is not valid for bundle conditions {sorted(valid)}")


def _validate_qm_target(
    directory: Path,
    tool: str,
    *,
    seed: int | None = None,
    condition: int | None = None,
    label: str | None = None,
) -> tuple[dict, str]:
    from qm_envelope import qm_artifact_filename, validate_condition_arg

    validate_condition_arg(condition)
    directory = Path(directory)
    verify(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    schema = manifest.get("schema")
    if schema not in (SCHEMA_V1, SCHEMA_V2):
        raise ValueError(f"unsupported manifest schema: {schema!r}")
    if not isinstance(seeds := manifest.get("seeds"), list) or not seeds:
        raise ValueError("manifest missing seeds")
    if seed is not None and seed not in seeds:
        raise ValueError(f"seed {seed} is not present in bundle seeds {seeds}")
    _validate_qm_condition(manifest, condition)
    filename = qm_artifact_filename(tool, seed=seed, condition=condition, label=label)
    if not is_safe_flat_filename(filename):
        raise ValueError(f"unsafe QM artifact filename: {filename!r}")
    target = directory / filename
    if target.exists() or target.is_symlink():
        raise ValueError(f"QM artifact already exists in bundle: {filename}")
    existing_qm = manifest.get("qm_results") or []
    if any(isinstance(entry, dict) and entry.get("file") == filename for entry in existing_qm):
        raise ValueError(f"QM artifact already registered in manifest: {filename}")
    artifacts = manifest.get("artifacts")
    if isinstance(artifacts, dict) and filename in artifacts.values():
        raise ValueError(f"QM artifact already registered in artifacts: {filename}")
    return manifest, filename


def preflight_qm_attachment(directory, tool, *, seed=None, condition=None, label=None):
    """Verify bundle integrity and ensure the target QM artifact filename is available."""
    manifest, _ = _validate_qm_target(Path(directory), tool, seed=seed, condition=condition, label=label)
    return manifest["schema"]


def attach_qm_result(directory, envelope, *, seed=None, condition=None, label=None):
    """Attach a hive-qm/1 JSON artifact to a verified study bundle, refresh HTML, and reseal."""
    from qm_envelope import QM_SCHEMA

    if not isinstance(envelope, dict) or envelope.get("schema") != QM_SCHEMA:
        raise ValueError(f"expected a {QM_SCHEMA} envelope")
    if not isinstance(tool := envelope.get("tool"), str):
        raise ValueError("QM envelope missing tool name")
    directory = Path(directory)
    manifest, filename = _validate_qm_target(directory, tool, seed=seed, condition=condition, label=label)

    record = dict(envelope)
    input_block = dict(record.get("input") or {})
    input_block["study_schema"] = manifest["schema"]
    if seed is not None:
        input_block["seed"] = seed
    if condition is not None:
        input_block["condition"] = condition
    record["input"] = input_block

    target = directory / filename
    _json(target, record, overwrite=False)
    digest = sha256(target)

    solver: dict = raw_s if isinstance(raw_s := record.get("solver"), dict) else {}
    summary: dict = raw_m if isinstance(raw_m := record.get("summary"), dict) else {}
    descriptor = dict(
        file=filename,
        schema=QM_SCHEMA,
        tool=tool,
        method=str(solver.get("method") or "unknown"),
        basis=solver.get("basis"),
        seed=seed,
        condition=condition,
        label=label,
        sha256=digest,
        summary=dict(summary),
    )

    manifest["qm_results"] = [*list(manifest.get("qm_results") or []), descriptor]

    artifacts = manifest.setdefault("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("invalid artifact mapping")
    artifact_key = filename.removesuffix(".json")
    if artifact_key in artifacts:
        raise ValueError(f"artifact key already exists in manifest: {artifact_key}")
    artifacts[artifact_key] = filename
    _json(directory / "manifest.json", manifest, overwrite=True)

    is_research = manifest["schema"] == SCHEMA_V1 or manifest.get("study_kind") == "research"
    if is_research and (directory / "index.html").is_file() and (directory / "diagnostics.json").is_file():
        from research_report import write_report

        write_report(directory, lang=_detect_report_lang(directory), overwrite=True)

    _seal(
        directory,
        name=manifest.get("name") or "Particle/Dance ensemble",
        description="Reduced-unit trajectory, sampling diagnostics, structure analysis and QM checks.",
        overwrite=True,
    )
    verify(directory)
    return target


def _execute(directory, binary, args, output=subprocess.PIPE):
    result = subprocess.run([binary, *args], cwd=directory, stdout=output, stderr=subprocess.PIPE, text=True)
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


def _generate(  # noqa: C901 - legacy function predating C901 gate
    directory,
    config,
    binary,
    seeds,
    steps,
    backend,
    thermo_every,
    xyz_every,
    cutoff,
    check_lj,
    k_max,
    start_step=None,
    lang="en",
):
    from local_order import iter_order
    from research_report import write_report
    from sampling import diagnose_bundle

    shutil.copyfile(config, directory / "config.yml")
    binary_text = _execute(directory, binary, ["--version"]).strip()
    binary_version = binary_text.split()[-1] if binary_text else "0.0.0"
    manifest = dict(
        schema=SCHEMA_V2,
        study_kind="research",
        name=Path(config).stem or "Particle/Dance ensemble",
        seeds=seeds,
        steps=steps,
        backend=backend,
        thermo_every=thermo_every,
        xyz_every=xyz_every,
        cutoff=cutoff,
        k_max=k_max,
        check_lj=check_lj,
        units="reduced",
        binary_version=binary_version,
        commands=[],
        binary=binary_text,
        binary_sha256=sha256(binary),
        config_sha256=sha256(directory / "config.yml"),
        parameter_axes=[],
        conditions=[
            {
                "condition_index": 0,
                "params": {},
                "run_files": [f"seed-{seed}.json" for seed in seeds],
                "thermo_files": [f"seed-{seed}.csv" for seed in seeds],
                "config_file": "config.yml",
            }
        ],
        artifacts={
            "diagnostics": "diagnostics.json",
            "report_html": "index.html",
            "ro_crate": "ro-crate-metadata.json",
        },
        diagnostics={
            "status": "available",
            "file": "diagnostics.json",
            "column": "potential_energy",
        },
        python=platform.python_version(),
        platform=platform.system() + "-" + platform.machine(),
        packages={
            name: version(name) for name in ("numpy", "scipy", "freud-analysis", "gsd", "pymbar", "rocrate")
        },
    )
    modules = ["bundle_contract", "research", "sampling", "local_order", "hive_xyz", "research_report"]
    if check_lj:
        manifest["packages"]["openmm"] = version("openmm")
        modules.append("openmm_check")
    manifest["scripts_sha256"] = {
        name + ".py": sha256(Path(__file__).with_name(name + ".py")) for name in modules
    }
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
        run = [
            "run",
            "config.yml",
            "--backend",
            backend,
            "--seed",
            str(seed),
            "--steps",
            str(steps),
            "--thermo-every",
            str(thermo_every),
            "--xyz-every",
            str(xyz_every),
            "--out-xyz",
            xyz,
            "--out-csv",
            thermo[-1].name,
            "--out-json",
            prefix + ".json",
        ]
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
    diagnostics["schema"] = "hive-diagnostics/2"
    diagnostics["study_kind"] = "research"
    diagnostics["engine"] = "pymbar"
    diagnostics["conditions"] = [
        {
            "condition_index": 0,
            "params": {},
            "runs": [dict(seed=seed, **row) for seed, row in zip(seeds, diagnostics["runs"], strict=True)],
            "replicas": diagnostics["replicas"],
        }
    ]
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
    write_report(directory, lang=lang)
    _seal(directory)
    verify(directory)
    return manifest


def study(
    config,
    out,
    *,
    binary,
    seeds,
    steps,
    backend,
    thermo_every,
    xyz_every,
    cutoff,
    check_lj=None,
    k_max=None,
    start_step=None,
    lang="en",
):
    """Never replace an existing study or publish a partially written result."""
    if not 1 <= len(seeds) <= 64 or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**64 for s in seeds):
        raise ValueError("use 1 to 64 distinct unsigned 64-bit seeds")
    if (
        min(steps, thermo_every, xyz_every) <= 0
        or steps % thermo_every
        or steps % xyz_every
        or steps // thermo_every < 7
        or (check_lj and xyz_every % thermo_every)
    ):
        raise ValueError("use aligned, positive strides, >=8 thermo samples and thermo at each audit frame")
    if start_step is not None and (type(start_step) is not int or not 0 <= start_step <= steps):
        raise ValueError("start_step must be an integer between 0 and steps")
    if any(
        not math.isfinite(v) or v <= 0
        for v in [cutoff, *(check_lj or []), *([] if k_max is None else [k_max])]
    ):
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
        manifest = _generate(
            stage,
            config,
            binary,
            seeds,
            steps,
            backend,
            thermo_every,
            xyz_every,
            cutoff,
            check_lj,
            k_max,
            start_step=start_step,
            lang=lang,
        )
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
    run.add_argument(
        "--binary",
        type=Path,
        default=os.environ.get("HIVE_BIN"),
        required=not os.environ.get("HIVE_BIN"),
        help="trusted v0.9+ executable or HIVE_BIN",
    )
    run.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    run.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    run.add_argument("--steps", type=int, default=400)
    run.add_argument("--thermo-every", type=int, default=4)
    run.add_argument("--xyz-every", type=int, default=40)
    run.add_argument("--cutoff", type=float, required=True, help="local-order neighbor radius")
    run.add_argument("--k-max", type=float, help="largest wavenumber, in rad / model length")
    run.add_argument(
        "--start-step",
        type=int,
        default=None,
        help="first step for S(k) window (default: automatic post-equilibration)",
    )
    run.add_argument(
        "--check-lj",
        type=float,
        nargs=3,
        metavar=("SIGMA", "EPSILON", "RC"),
        help="compare forces and energies with single-species force-shifted LJ",
    )
    run.add_argument(
        "--lang",
        choices=["en", "zh", "uk", "fr", "de"],
        default="en",
        help="HTML report language (default: en)",
    )
    check = subs.add_parser("verify", help="check all local files against SHA256SUMS.txt")
    check.add_argument("directory", type=Path)
    diag = subs.add_parser(
        "diagnose",
        help="compute per-condition PyMBAR and split-chain R-hat diagnostics for a hive-study/2 bundle",
    )
    diag.add_argument("directory", type=Path)
    diag.add_argument(
        "--column",
        default=None,
        help="observable column (default: potential_energy for sweep/research, potential_per_site for lab)",
    )
    diag.add_argument("--start-step", type=int, default=0, help="first step to include")
    diag.add_argument("--stop-step", type=int, help="last step to include")
    diag.add_argument(
        "--no-detect", action="store_false", dest="detect", help="skip automatic PyMBAR burn-in detection"
    )
    options = vars(parser.parse_args())
    try:
        action = options.pop("action")
        if action == "verify":
            print(f"Verified {verify(**options)} files")
        elif action == "diagnose":
            report = diagnose_bundle(**options)
            print(
                f"Diagnosed {len(report['conditions'])} condition(s) -> {options['directory'] / 'diagnostics.json'}"
            )
        else:
            manifest = study(**options)
            print(options["out"] / "index.html")
            if manifest["openmm_passed"] is False:
                raise ValueError("OpenMM failed or inconclusive, retained all results for inspection")
    except (ValueError, KeyError, ImportError, ArithmeticError, OSError, RuntimeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
