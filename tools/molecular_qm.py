"""PySCF single points on isolated molecules or explicitly selected HIVE fragments."""

import argparse
import errno
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bundle_contract import validate_manifest_v2
from hive_xyz import frames

_HARDLINK_FALLBACK_ERRNOS = frozenset(
    code
    for name in ("EPERM", "EOPNOTSUPP", "ENOTSUP", "EXDEV", "EMLINK")
    if (code := getattr(errno, name, None)) is not None
)


def publish_file_exclusive(src, dst):
    """Exclusively create dst and return the file identity for rollback."""
    src = Path(src)
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(dst))
    identity = src.stat()
    try:
        os.link(src, dst)
        return identity
    except OSError as error:
        if error.errno not in _HARDLINK_FALLBACK_ERRNOS:
            raise
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(dst, flags, 0o666)
    identity = None
    try:
        with os.fdopen(fd, "wb") as out:
            identity = os.fstat(out.fileno())
            with src.open("rb") as inp:
                shutil.copyfileobj(inp, out)
    except BaseException:
        if identity is not None and _still_published(dst, identity):
            dst.unlink(missing_ok=True)
        raise
    return identity


def _still_published(target, identity):
    """Do not roll back a path another writer has already replaced."""
    try:
        return os.path.samestat(target.lstat(), identity)
    except OSError:
        return False


class StagedOutputs:
    """Preflight, stage on the target filesystem, and atomically publish QM outputs."""

    def __init__(self, specs, *, message="choose a distinct fresh output path"):
        self._specs = []
        for key, spec in specs.items():
            if spec is None:
                continue
            if isinstance(spec, tuple):
                target, kind = spec
            else:
                target, kind = spec, "file"
            if target is None:
                continue
            if kind not in ("file", "dir"):
                raise ValueError(f"unsupported output kind: {kind!r}")
            self._specs.append((key, Path(target), kind))
        self._message = message
        self._temp_dirs = []
        self._staged = {}
        self._entries = []
        self._retain = False

    def __getitem__(self, key):
        return self._staged.get(key)

    def __enter__(self):
        resolved = [target.resolve() for _, target, _ in self._specs]
        targets = set(resolved)
        if len(resolved) != len(targets) or any(targets.intersection(p.parents) for p in targets):
            raise ValueError(self._message)
        for _, target, _ in self._specs:
            if target.exists() or target.is_symlink():
                raise ValueError(self._message)
        by_parent: dict[Path, TemporaryDirectory[str]] = {}
        try:
            for key, target, kind in self._specs:
                target.parent.mkdir(parents=True, exist_ok=True)
                parent_key = target.parent.resolve()
                temp = by_parent.get(parent_key)
                if temp is None:
                    temp = TemporaryDirectory(prefix=".qm-stage-", dir=target.parent, delete=False)
                    by_parent[parent_key] = temp
                    self._temp_dirs.append(temp)
                staged = Path(temp.name) / target.name
                if kind == "dir":
                    staged.mkdir()
                self._staged[key] = staged
                self._entries.append((key, staged, target, kind))
        except BaseException:
            self._cleanup()
            raise
        return self

    def publish(self):
        published = []
        try:
            for _, staged, target, kind in self._entries:
                if kind == "dir":
                    if target.exists() or target.is_symlink():
                        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target))
                    identity = staged.stat()
                    staged.rename(target)
                else:
                    identity = publish_file_exclusive(staged, target)
                published.append((staged, target, kind, identity))
        except BaseException as error:
            for staged, target, kind, identity in reversed(published):
                if not _still_published(target, identity):
                    continue
                try:
                    if kind == "dir":
                        target.rename(staged)
                    else:
                        target.unlink(missing_ok=True)
                except OSError:
                    pass
            self._retain = True
            recovery = ", ".join(temp.name for temp in self._temp_dirs)
            detail = f"failed to publish output ({error}); staged artifacts preserved in {recovery}"
            if isinstance(error, FileExistsError):
                raise FileExistsError(detail) from error
            raise OSError(detail) from error

    def _cleanup(self):
        for temp in self._temp_dirs:
            temp.cleanup()
        self._temp_dirs.clear()

    def __exit__(self, exc_type, exc, tb):
        if not self._retain:
            self._cleanup()
        return False


def staged_outputs(*, message="choose a distinct fresh output path", **outputs):
    """Create a StagedOutputs context manager for one or more file or directory targets."""
    return StagedOutputs(outputs, message=message)


def _parse_plain_xyz(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3 or int(lines[0]) != len(lines) - 2:
        raise ValueError("provide one molecular XYZ frame in angstrom")
    if any(k in lines[1].lower() for k in ("lattice=", "properties=", "pbc=")):
        raise ValueError("use --step for HIVE Extended XYZ")
    rows = [line.split() for line in lines[2:]]
    if any(len(r) != 4 for r in rows):
        raise ValueError("expected Element x y z")
    return list(range(len(rows))), [r[0] for r in rows], np.array([r[1:] for r in rows], dtype=float)


def _read_regular_json(path: Path, label: str):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or invalid {label}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"invalid {label}") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"invalid {label}")
    return doc


def load_zao_conformer(bundle_dir: Path, conformer: int):
    """Verify ZAO bundle metadata and load 1-based conformer-NN.xyz in angstrom."""
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        raise ValueError("expected a regular ZAO bundle directory")
    if type(conformer) is not int or conformer < 1:
        raise ValueError("--conformer must be a positive 1-based integer")
    manifest = _read_regular_json(bundle_dir / "manifest.json", "manifest.json")
    meta, _ = validate_manifest_v2(manifest)
    if (
        meta["study_kind"] != "zao"
        or meta.get("units") != "physical"
        or meta.get("length_unit") != "angstrom"
    ):
        raise ValueError("expected a physical-unit ZAO hive-study/2 bundle")
    molecule = _read_regular_json(bundle_dir / "molecule.json", "molecule.json")
    if molecule.get("schema") != "particle-dance/zao-1" or molecule.get("coordinates") != "angstrom":
        raise ValueError("invalid molecule.json in ZAO bundle")
    count = molecule.get("conformers")
    if type(count) is not int or count < 1 or count > 99:
        raise ValueError("invalid conformers count in molecule.json")
    if conformer > count:
        raise ValueError(f"conformer {conformer} out of range 1..{count}")
    xyz_path = bundle_dir / f"conformer-{conformer:02d}.xyz"
    if xyz_path.is_symlink() or not xyz_path.is_file():
        raise ValueError(f"missing or invalid {xyz_path.name}")
    ids, symbols, xyz = _parse_plain_xyz(xyz_path)
    expected_atoms = molecule.get("atoms")
    if expected_atoms is not None and len(symbols) != expected_atoms:
        raise ValueError(f"{xyz_path.name} atom count does not match molecule.json")
    return ids, symbols, xyz


def geometry(args):  # noqa: C901 - legacy function predating C901 gate
    conformer = getattr(args, "conformer", None)
    if args.input.is_dir():
        if args.step is not None or args.ids or args.element or args.angstrom_per_unit is not None:
            raise ValueError("ZAO bundle input cannot be combined with HIVE trajectory flags")
        if conformer is None:
            raise ValueError("ZAO bundle directory requires --conformer N (1-based index)")
        return load_zao_conformer(args.input, conformer)
    if conformer is not None:
        raise ValueError("--conformer requires a ZAO bundle directory")
    if args.step is None:
        if args.ids or args.element or args.angstrom_per_unit is not None:
            raise ValueError("HIVE extraction requires --step")
        return _parse_plain_xyz(args.input)

    scale = args.angstrom_per_unit
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("supply a positive --angstrom-per-unit for HIVE coordinates")
    if not args.ids or len(set(args.ids)) != len(args.ids):
        raise ValueError("select unique particle --ids")
    frame = next(frames(args.input, ("pos",), args.step, args.step), None)
    if frame is None:
        raise ValueError("requested Step not found")
    by_id = {int(i): j for j, i in enumerate(frame.ids)}
    if not set(args.ids) <= by_id.keys():
        raise ValueError("unknown particle id")
    indices = [by_id[i] for i in args.ids]
    labels = frame.species[indices]
    mapping = {}
    for entry in args.element or []:
        label, sep, symbol = entry.partition("=")
        if not sep or label in mapping:
            raise ValueError("expected one --element Label=Element per selected species")
        mapping[label] = symbol
    if set(labels) != mapping.keys():
        raise ValueError(f"explicitly map exactly {sorted(set(labels.tolist()))}")
    pos = frame.vectors["pos"][indices]
    delta = pos - pos[0]
    delta -= frame.box * np.rint(delta / frame.box)
    if np.any(np.ptp(delta, axis=0) >= frame.box / 2):
        raise ValueError("fragment spans half a cell or more, supply a whole molecular XYZ")
    xyz = np.zeros((len(indices), 3))
    xyz[:, : len(frame.box)] = delta * scale
    return args.ids, [mapping[label] for label in labels], xyz


def frontier(energy, occupation):
    filled = energy[occupation > 0]
    empty = energy[occupation == 0]
    homo = float(filled.max()) if filled.size else None
    lumo = float(empty.min()) if empty.size else None
    gap = lumo - homo if homo is not None and lumo is not None else None
    return dict(homo_eh=homo, lumo_eh=lumo, orbital_gap_eh=gap)


def reference(args, symbols, xyz):
    """Build an unrun HF/KS reference for Cartesian coordinates in angstrom."""
    from pyscf import dft, gto, scf
    from pyscf.data.elements import ELEMENTS

    if not np.isfinite(xyz).all() or any(s not in ELEMENTS[1:37] for s in symbols):
        raise ValueError("use finite coordinates and canonical H through Kr symbols")
    if len(np.unique(xyz, axis=0)) != len(symbols):
        raise ValueError("coincident nuclei")
    spin = args.multiplicity - 1
    electrons = sum(ELEMENTS.index(s) for s in symbols) - args.charge
    if electrons <= 0 or not 0 <= spin <= electrons or (electrons - spin) % 2:
        raise ValueError("charge and multiplicity inconsistent with electron count")
    mol = gto.M(
        atom=list(zip(symbols, xyz)),
        unit="Angstrom",
        basis=args.basis,
        charge=args.charge,
        spin=spin,
        verbose=0,
    )
    if args.method == "hf":
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if spin else dft.RKS(mol)
        mf.xc = args.method
        mf.grids.level = 3
    mf.conv_tol = 1e-10
    return mf


def solve(mf):
    mf.kernel()
    if not mf.converged or not np.isfinite(mf.e_tot):
        raise RuntimeError("SCF failed to converge, refusing to report observables")
    return mf


def nuclear_gradient(mf, method):
    """Build a PySCF nuclear-gradient solver with DFT grid response enabled."""
    grad = mf.nuc_grad_method()
    if method != "hf":
        grad.grid_response = True
    return grad


def metadata(args, ids, mf):
    """Record enough geometry and reference information to reproduce a single point."""
    import pyscf

    info = dict(
        pyscf_version=pyscf.__version__,
        method=args.method,
        basis=args.basis,
        charge=args.charge,
        multiplicity=args.multiplicity,
        step=args.step,
        angstrom_per_unit=args.angstrom_per_unit,
        ids=ids,
        boundary="isolated",
        symbols=[mf.mol.atom_symbol(i) for i in range(mf.mol.natm)],
        xyz_angstrom=mf.mol.atom_coords(unit="Angstrom").tolist(),
        total_energy_eh=float(mf.e_tot),
    )
    if getattr(args, "conformer", None) is not None:
        info["conformer"] = args.conformer
    return info


def calculate(args):
    import pyscf

    ids, symbols, xyz = geometry(args)
    if args.modes and (args.multiplicity != 1 or len(ids) < 2):
        raise ValueError("modes require a closed-shell molecule with at least two atoms")
    mf = solve(reference(args, symbols, xyz))
    mol = mf.mol
    spin = mol.spin
    grad = nuclear_gradient(mf, args.method)
    force = -grad.kernel()
    _, charges = mf.mulliken_pop(verbose=0)
    orbitals = (
        {key: frontier(e, occ) for key, e, occ in zip(("alpha", "beta"), mf.mo_energy, mf.mo_occ)}
        if spin
        else {"restricted": frontier(mf.mo_energy, mf.mo_occ)}
    )
    max_force = float(np.linalg.norm(force, axis=1).max())
    result = dict(
        pyscf_version=pyscf.__version__,
        method=args.method,
        basis=args.basis,
        charge=args.charge,
        multiplicity=args.multiplicity,
        electrons=mol.nelectron,
        step=args.step,
        angstrom_per_unit=args.angstrom_per_unit,
        boundary="isolated",
        total_energy_eh=float(mf.e_tot),
        dipole_debye=mf.dip_moment(unit="Debye", verbose=0).tolist(),
        frontier=orbitals,
        max_force_eh_per_bohr=max_force,
        atoms=[
            dict(
                id=i,
                element=s,
                xyz_angstrom=r.tolist(),
                mulliken_charge_e=float(q),
                force_eh_per_bohr=f.tolist(),
            )
            for i, s, r, q, f in zip(ids, symbols, xyz, charges, force)
        ],
    )
    if spin:
        result["spin_squared"] = float(mf.spin_square()[0])
    if args.modes:
        from pyscf.hessian.thermo import harmonic_analysis

        if max_force > 3e-4:
            raise ValueError("geometry is not stationary enough for --modes, optimize first")
        modes = harmonic_analysis(mol, mf.Hessian().kernel(), imaginary_freq=False)
        result["modes"] = [
            dict(wavenumber_cm_inverse=float(freq), reduced_mass_amu=float(mass), displacement=mode.tolist())
            for freq, mass, mode in zip(modes["freq_wavenumber"], modes["reduced_mass"], modes["norm_mode"])
        ]
    return result


def parser(description=__doc__, *, modes=True):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument(
        "input", type=Path, help="single XYZ (angstrom), HIVE trajectory, or ZAO bundle directory"
    )
    cli.add_argument("--conformer", type=int, default=None, help="1-based conformer index for a ZAO bundle")
    cli.add_argument("--step", type=int, help="exact Step for HIVE input")
    cli.add_argument("--ids", nargs="+", type=int, help="HIVE fragment IDs, first sets origin")
    cli.add_argument("--element", action="append", help="repeat Label=Element for HIVE species")
    cli.add_argument("--angstrom-per-unit", type=float)
    cli.add_argument("--method", choices=("hf", "pbe", "pbe0", "b3lyp"), default="hf")
    cli.add_argument("--basis", choices=("sto-3g", "6-31g*", "def2-svp", "cc-pvdz"), default="def2-svp")
    cli.add_argument("--charge", type=int, default=0)
    cli.add_argument("--multiplicity", type=int, default=1)
    if modes:
        cli.add_argument("--modes", action="store_true", help="stationary closed-shell molecules only")
    return cli


def run_cli(command, compute):
    try:
        print(json.dumps(compute(command.parse_args()), indent=2, allow_nan=False))
    except (ImportError, OSError, ValueError, RuntimeError, ArithmeticError) as error:
        command.error(str(error))


if __name__ == "__main__":
    run_cli(parser(), calculate)
