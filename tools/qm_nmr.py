"""Compute GIAO shieldings and optional same-element referenced shifts."""

import json
from pathlib import Path

import numpy as np

from molecular_qm import geometry, metadata, parser, reference, run_cli, solve


def reference_values(report, ids, method, basis):
    if (
        isinstance(report, dict)
        and report.get("schema") == "hive-qm/1"
        and isinstance(report.get("payload"), dict)
    ):
        report = report["payload"]
    if (report.get("gauge"), report.get("method"), report.get("basis")) != ("GIAO", method, basis):
        raise ValueError("reference must use GIAO and the same method and basis")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("select unique equivalent --reference-ids for each element")
    try:
        sites = {row["id"]: row for row in report["sites"]}
        if len(sites) != len(report["sites"]):
            raise ValueError("duplicate sites in reference")
        groups: dict[str, list[float]] = {}
        for idx in ids:
            atom = sites[idx]
            value = float(atom["isotropic_ppm"])
            if not np.isfinite(value) or value >= 1e6:
                raise ValueError("invalid reference shielding")
            groups.setdefault(atom["element"], []).append(value)
    except (KeyError, TypeError) as exc:
        raise ValueError("missing reference site or invalid shielding report") from exc
    return {key: float(np.mean(values)) for key, values in groups.items()}


def summarize(idx, symbol, tensor, refs):
    if tensor.shape != (3, 3) or not np.isfinite(tensor).all():
        raise ValueError("invalid shielding tensor")
    principal = np.linalg.eigvalsh((tensor + tensor.T) / 2)
    iso = float(np.trace(tensor) / 3)
    ref = refs.get(symbol)
    shift = (ref - iso) / (1 - ref * 1e-6) if ref is not None else None
    return dict(
        id=idx,
        element=symbol,
        shielding_ppm=tensor.tolist(),
        principal_ppm=principal.tolist(),
        isotropic_ppm=iso,
        span_ppm=float(principal[-1] - principal[0]),
        shift_ppm=shift,
    )


def calculate(args):
    if args.multiplicity != 1:
        raise ValueError("this workflow requires a closed-shell singlet")
    if bool(args.reference_json) != bool(args.reference_ids):
        raise ValueError("provide --reference-json with --reference-ids")
    refs = {}
    if args.reference_json:
        report = json.loads(args.reference_json.read_text(encoding="utf-8"))
        refs = reference_values(report, args.reference_ids, args.method, args.basis)
    ids, symbols, xyz = geometry(args)
    if refs and not set(refs).intersection(symbols):
        raise ValueError("no common elements with reference")
    from pyscf.prop import nmr

    mf = solve(reference(args, symbols, xyz))
    driver = nmr.RHF(mf) if args.method == "hf" else nmr.RKS(mf)
    driver.gauge_orig = None
    try:
        tensors = driver.kernel()
    except ValueError as exc:
        if "reshape" in str(exc):
            raise ValueError("install the pyscf-properties revision in docs/QM-NMR.md") from exc
        raise
    result = metadata(args, ids, mf)
    result.update(
        gauge="GIAO",
        reference_ppm=refs,
        reference_ids=args.reference_ids,
        reference_file=args.reference_json.name if args.reference_json else None,
        sites=[summarize(i, s, t, refs) for i, s, t in zip(ids, symbols, tensors, strict=True)],
    )
    return result


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument("--reference-json", type=Path, help="shielding report for the standard")
    cli.add_argument("--reference-ids", nargs="+", type=int, help="average these IDs per element")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
