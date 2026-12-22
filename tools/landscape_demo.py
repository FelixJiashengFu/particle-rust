"""Generate independent five-site rotor conformations or check a native 2D histogram."""

import argparse
import hashlib
import json
import math
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.special import softmax

N = 720  # Discrete half-degree states, centered a quarter degree off the seam.
DEFAULT_SEED = 1729
DEFAULT_FRAMES = 36_000
BOND_NM = 0.154
ANGLE_DEG = 112.0
SOURCE = "coupled-rotor benchmark"
MODEL = "particle-coupled-rotor/1"
ENERGY = "1.2*(1+cos(3*x))+0.9*(1+cos(3*y))+0.85*(1-cos(x-y))+0.4*(1+cos(x))+0.35*(1-sin(y))"
X = "1,2,3,4"
Y = "2,3,4,5"
ANGLES = -180.0 + (np.arange(N) + 0.5) * (360 / N)
SAMPLE_PDB = "dcbd5809953e6109e3e97f27ffc4d89f475f13e64eb5d70026368b637cc5b292"
SAMPLE_XTC = "855a94f1d237826195126940a1c02dc9d91b8d1e2adc21d3d463bbc784dd08d5"


def is_bundled_pair(topology_sha256: str, trajectory_sha256: str) -> bool:
    return (topology_sha256, trajectory_sha256) == (SAMPLE_PDB, SAMPLE_XTC)


def _probabilities():
    """Exact discrete Gibbs distribution. The horizontal coordinate x varies fastest."""
    x = np.deg2rad(ANGLES)[None, :]
    y = np.deg2rad(ANGLES)[:, None]
    u = (
        1.2 * (1 + np.cos(3 * x))
        + 0.9 * (1 + np.cos(3 * y))
        + 0.85 * (1 - np.cos(x - y))
        + 0.4 * (1 + np.cos(x))
        + 0.35 * (1 - np.sin(y))
    )
    return softmax(-u)


def _draw(seed, frames):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if type(frames) is not int or not 1_000 <= frames <= 200_000:
        raise ValueError("expected 1,000..200,000 independent conformations")
    rng = np.random.Generator(np.random.PCG64(seed))
    cumulative = _probabilities().ravel().cumsum()
    cumulative[-1] = 1.0
    index = np.searchsorted(cumulative, rng.random(frames), side="right")
    return np.column_stack((ANGLES[index % N], ANGLES[index // N]))


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _coordinates(angles):
    """Build a chain with constant bond lengths and angles in a local orthonormal frame."""
    xyz = np.zeros((len(angles), 5, 3))
    alpha = np.deg2rad(ANGLE_DEG)
    c, s = np.cos(alpha), np.sin(alpha)
    xyz[:, 0, :2] = (c, s)
    xyz[:, 2, 0] = 1
    for i, phi in enumerate(np.deg2rad(angles).T):
        a, b, d = (xyz[:, i + j] for j in range(3))
        axis = _unit(d - b)
        normal = _unit(np.cross(b - a, axis))
        plane = np.cross(normal, axis)
        radial = np.cos(phi[:, None]) * plane + np.sin(phi[:, None]) * normal
        xyz[:, i + 3] = d - c * axis + s * radial
    return xyz * BOND_NM


def _torsions(xyz):
    """Independent signed angle from projected vectors about each forward bond."""
    a, b, c, d = (xyz[:, i : i + 2, :] for i in range(4))
    axis = _unit(c - b)
    left = a - b
    right = d - c
    v = left - axis * np.sum(axis * left, axis=-1, keepdims=True)
    w = right - axis * np.sum(axis * right, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(np.sum(axis * np.cross(v, w), axis=-1), np.sum(v * w, axis=-1)))


def _max_error(observed, expected):
    if observed.shape != expected.shape or not np.isfinite(observed).all():
        raise ValueError("missing or invalid rotor values")
    err = float(np.max(np.abs((observed - expected + 180.0) % 360.0 - 180.0)))
    if err > 0.001:
        raise ValueError(f"signed torsion error exceeds 0.001 degrees ({err})")
    return err


def _geometry(xyz, angles):
    bonds = np.diff(xyz, axis=1)
    if not np.allclose(np.linalg.norm(bonds, axis=2), BOND_NM, rtol=0, atol=1e-6):
        raise ValueError("incorrect bond lengths")
    unit = _unit(bonds)
    cosines = -np.sum(unit[:, :-1] * unit[:, 1:], axis=2)
    if not np.allclose(cosines, np.cos(np.deg2rad(ANGLE_DEG)), rtol=0, atol=1e-5):
        raise ValueError("incorrect bond angles")
    return _max_error(_torsions(xyz), angles)


def _write_trajectory(pdb, xtc, angles):
    import mdtraj as md

    top = md.Topology()
    residue = top.add_residue("ROT", top.add_chain("A"), resSeq=1)
    sites = [top.add_atom(f"C{i}", md.element.carbon, residue, serial=i) for i in range(1, 6)]
    for a, b in zip(sites, sites[1:]):
        top.add_bond(a, b)
    trajectory = md.Trajectory(_coordinates(angles), top, time=np.arange(len(angles)))
    trajectory[0].save_pdb(pdb, force_overwrite=False)
    # Replace the date-dependent REMARK and use LF so provenance survives checkout.
    text = pdb.read_text(encoding="ascii")
    lines = ["REMARK   1 SYNTHETIC ROTOR ENSEMBLE. INDEX ONLY. NO PHYSICAL CLOCK."]
    lines.extend(line for line in text.splitlines() if not line.startswith("REMARK   1 CREATED WITH"))
    pdb.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    trajectory.save_xtc(xtc, force_overwrite=False)
    reread = md.load_xtc(xtc, top=pdb)
    if reread.n_atoms != 5 or not np.array_equal(reread.time, np.arange(len(angles))):
        raise ValueError("invalid XTC atom count or index grid")
    return _geometry(reread.xyz.astype(float), angles)


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate(out: Path, seed: int = DEFAULT_SEED, frames: int = DEFAULT_FRAMES):
    """Stage the trajectory and run the same dual-engine CSV path as a user import."""
    from landscape_cv import export_cv

    if out.exists() or out.is_symlink():
        raise FileExistsError("choose a new output directory")
    angles = _draw(seed, frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        pdb, xtc, csv = (stage / f"rotors.{suffix}" for suffix in ("pdb", "xtc", "csv"))
        geometry_error = _write_trajectory(pdb, xtc, angles)
        meta = export_cv(topology=pdb, trajectory=xtc, x=X, y=Y, frame_ps=1.0, output=csv)
        data = np.loadtxt(csv, skiprows=1, delimiter=",")
        if not np.array_equal(data[:, :2], np.repeat(np.arange(frames)[:, None], 2, axis=1)) or not np.all(
            data[:, 4] == 1
        ):
            raise ValueError("frame index or weight mismatch")
        csv_error = _max_error(data[:, 2:4], angles)
        if _sha(csv) != meta["csv_sha256"]:
            raise ValueError("CSV digest mismatch")
        meta.update(
            source=SOURCE,
            time_kind="index",
            time_origin="first independent draw",
            time_method="time_ps is a synthetic index with spacing 1. No physical clock or kinetics.",
            benchmark=dict(
                model=MODEL,
                energy_kbt_radians=ENERGY,
                seed=seed,
                frames=frames,
                sampling="Independent categorical PCG64 draws on the discrete equilibrium grid.",
                axis_degrees=dict(first=-179.75, step=0.5, states=N),
                bond_nm=BOND_NM,
                angle_deg=ANGLE_DEG,
                max_xtc_error_deg=geometry_error,
                max_csv_error_deg=csv_error,
                scipy_version=version("scipy"),
                note="Five synthetic sites. Carbon labels are placeholders for topology readers.",
            ),
        )
        (stage / "rotors.csv.json").write_bytes((json.dumps(meta, indent=2, allow_nan=False) + "\n").encode())
        stage.rename(out)
    return meta


def _identify(doc):
    meta = doc["metadata"]
    if doc["schema"] != "particle-landscape/1" or meta["schema"] != "particle-landscape-input/1":
        raise ValueError("expected a native landscape and input metadata")
    if doc["sha256"] != meta["csv_sha256"] or len(doc["sha256"]) != 64:
        raise ValueError("mismatched input checksum")
    for name, atoms in (("x", [1, 2, 3, 4]), ("y", [2, 3, 4, 5])):
        axis = meta[name]
        if (
            axis["atoms"] != atoms
            or axis["unit"] != "deg"
            or axis["periodic"] is not True
            or axis["kind"] != "dihedral"
        ):
            raise ValueError("expected signed dihedrals 1,2,3,4 and 2,3,4,5 in degrees")
    if is_bundled_pair(meta["topology_sha256"], meta["trajectory_sha256"]):
        return DEFAULT_SEED, DEFAULT_FRAMES
    model = meta.get("benchmark", {})
    if (
        meta["source"] != SOURCE
        or meta.get("time_kind") != "index"
        or model.get("model") != MODEL
        or model.get("energy_kbt_radians") != ENERGY
    ):
        raise ValueError("only generated coupled-rotor ensembles can be checked")
    return model["seed"], model["frames"]


def _full_ensemble(doc, frames):
    meta = doc["metadata"]
    if meta["weights"] != "uniform" or meta["pbc"] is not False:
        raise ValueError("expected uniform weights without spatial periodic boundaries")
    if not (
        meta["frames"] == meta["trajectory_frames"] == doc["surface"]["count"] == frames
        and meta["start"] == 0
        and meta["stride"] == 1
        and meta["stop"] == frames
    ):
        raise ValueError("use the complete original ensemble for the analytic benchmark")


def _mapping(axis):
    n = axis["bins"]
    lo, hi = axis["min"], axis["max"]
    if not (
        axis["periodic"] is True
        and type(n) is int
        and 2 <= n <= 512
        and math.isclose(hi - lo, 360.0, rel_tol=0, abs_tol=1e-10)
    ):
        raise ValueError("use two full-period angular axes in degrees")
    # Do not attribute roundoff from an edge bisecting a sampled discrete
    # state to the sampling method. Standard 36 x 36 bins are well separated.
    wrapped = (ANGLES - lo) % 360.0
    width = 360.0 / n
    if np.min(np.abs(wrapped - np.rint(wrapped / width) * width)) < 0.001:
        raise ValueError("grid edges cross discrete rotor states; use 36 bins from -180 to 180")
    return np.floor(wrapped / width).astype(int)


def _compare(surface, draws):
    ix, iy = _mapping(surface["x"]), _mapping(surface["y"])
    nx, ny = surface["x"]["bins"], surface["y"]["bins"]
    if len(surface["cells"]) != nx * ny:
        raise ValueError("cell count does not match the grid")
    target = ix[None, :] + nx * iy[:, None]
    expected = np.bincount(target.ravel(), weights=_probabilities().ravel(), minlength=nx * ny)
    x, y = np.searchsorted(ANGLES, draws).T
    replay = np.bincount(target[y, x], minlength=nx * ny)
    counts = np.asarray([cell["count"] for cell in surface["cells"]])
    measured = np.asarray([cell["probability"] for cell in surface["cells"]], dtype=float)
    if not np.array_equal(counts, replay):
        raise ValueError("native counts disagree with replay of the signed torsions")
    if not np.allclose(measured, replay / len(draws), rtol=1e-10, atol=1e-14):
        raise ValueError("expected native probabilities from uniform sample weights")
    delta = np.abs(expected - measured)
    return dict(
        total_variation=float(delta.sum() / 2),
        max_abs_probability_error=float(delta.max()),
        total_cells=nx * ny,
        supported_cells=int(np.count_nonzero(counts)),
        expected_missing_mass=float(expected[counts == 0].sum()),
        expected_probability=expected.tolist(),
    )


def _extent(region, key, n):
    a, b = region[key + "_start"], region[key + "_end"]
    if type(a) is not int or type(b) is not int or not (0 <= a < n and 0 <= b < n):
        raise ValueError("region extends beyond the grid")
    indices = np.arange(n)
    return (indices - a) % n <= (b - a) % n


def _regions(doc, expected):
    """Compare integrated masses, including cells crossing either or both angular seams."""
    regions = doc.get("regions")
    if not regions:
        return None
    surface = doc["surface"]
    nx, ny = surface["x"]["bins"], surface["y"]["bins"]
    target = np.asarray(expected).reshape(ny, nx)
    mass = np.array([cell["probability"] for cell in surface["cells"]]).reshape(ny, nx)
    a, b = (
        _extent(regions[key], "y", ny)[:, None] & _extent(regions[key], "x", nx)[None, :]
        for key in ("a", "b")
    )
    if np.any(a & b):
        raise ValueError("A and B must be disjoint")
    pa, pb = float(target[a].sum()), float(target[b].sum())
    qa, qb = float(mass[a].sum()), float(mass[b].sum())
    theory = math.log(pa / pb)
    measured = math.log(qa / qb) if qa and qb else None
    return dict(
        expected_a=pa,
        expected_b=pb,
        measured_a=qa,
        measured_b=qb,
        expected_delta_f_kbt=theory,
        measured_delta_f_kbt=measured,
        error_kbt=None if measured is None else measured - theory,
    )


def check(profile: Path, max_tv: float = 0.10) -> dict:
    if not 0 <= max_tv <= 1:
        raise ValueError("--max-tv must be in [0, 1]")
    with profile.open("rb") as stream:
        raw = stream.read(128 * 1024**2 + 1)
    if len(raw) > 128 * 1024**2:
        raise ValueError("profile exceeds 128 MiB")
    doc = json.loads(raw)
    seed, frames = _identify(doc)
    _full_ensemble(doc, frames)
    metrics = _compare(doc["surface"], _draw(seed, frames))
    return dict(
        schema="particle-landscape-benchmark/1",
        model=MODEL,
        profile_sha256=hashlib.sha256(raw).hexdigest(),
        csv_sha256=doc["sha256"],
        seed=seed,
        frames=frames,
        max_tv=max_tv,
        passed=metrics["total_variation"] <= max_tv,
        regions=_regions(doc, metrics["expected_probability"]),
        note="Full discrete equilibrium measure. Row-major, x fastest. TV depends on sample count and grid resolution.",
        **metrics,
    )


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    demo = modes.add_parser("generate", help="write rotors.pdb, rotors.xtc, rotors.csv and its metadata")
    demo.add_argument("--out", required=True, type=Path, help="new directory")
    demo.add_argument("--seed", default=DEFAULT_SEED, type=int)
    demo.add_argument("--frames", default=DEFAULT_FRAMES, type=int, help="independent draws, 1000..200000")
    parity = modes.add_parser(
        "check", help="compare a complete rotor landscape with the exact joint distribution"
    )
    parity.add_argument("--profile", required=True, type=Path)
    parity.add_argument("--output", required=True, type=Path)
    parity.add_argument("--max-tv", default=0.10, type=float, help="maximum total variation distance (0.10)")
    args = cli.parse_args(argv)
    try:
        if args.mode == "generate":
            generate(args.out, args.seed, args.frames)
        else:
            report = check(args.profile, args.max_tv)
            payload = json.dumps(report, indent=2, allow_nan=False)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
            if not report["passed"]:
                raise SystemExit(1)
    except (
        OSError,
        ValueError,
        ImportError,
        ArithmeticError,
        EOFError,
        RuntimeError,
        AttributeError,
        KeyError,
        TypeError,
        IndexError,
    ) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
