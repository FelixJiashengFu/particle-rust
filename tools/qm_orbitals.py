"""Export density, HOMO and LUMO cubes with an optional interactive 3D viewer."""

from pathlib import Path

import numpy as np

from molecular_qm import geometry, metadata, parser, reference, run_cli, solve, staged_outputs


def fields(mf, size, margin):
    from pyscf.tools.cubegen import Cube

    full = np.flatnonzero(mf.mo_occ > 0)
    empty = np.flatnonzero(mf.mo_occ == 0)
    if not full.size or not empty.size:
        raise ValueError("need both occupied and virtual orbitals, try a larger basis")
    frontier = [full[np.argmax(mf.mo_energy[full])], empty[np.argmin(mf.mo_energy[empty])]]
    cube = Cube(mf.mol, nx=size, ny=size, nz=size, margin=margin)
    points = cube.get_coords()
    dm = mf.make_rdm1()
    coeff = mf.mo_coeff[:, frontier]
    values = np.empty((3, len(points)))
    for start in range(0, len(points), 4096):
        sl = slice(start, start + 4096)
        ao = mf.mol.eval_gto("GTOval_sph", points[sl])
        values[0, sl] = np.einsum("ij,ij->i", ao @ dm, ao)
        values[1:, sl] = (ao @ coeff).T
    if not np.isfinite(values).all():
        raise ValueError("non-finite field value")
    data = dict(zip(("density", "homo", "lumo"), values.reshape(3, size, size, size)))
    orbital = {
        name: dict(index_zero_based=int(idx), energy_eh=float(mf.mo_energy[idx]))
        for name, idx in zip(("homo", "lumo"), frontier)
    }
    return cube, data, orbital


def viewer(cube, data, report):
    import plotly.graph_objects as go
    from pyscf.data.nist import BOHR
    from skimage.measure import marching_cubes

    fig = go.Figure()
    xyz = np.asarray(report["xyz_angstrom"])
    palette = {
        "H": "#e1e8ef",
        "O": "#d9494c",
        "C": "#273947",
        "N": "#334ed5",
        "S": "#d9ad26",
        "Cl": "#56a449",
        "F": "#56a449",
    }
    fig.add_scatter3d(
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
        mode="markers",
        marker=dict(
            size=8,
            color=[palette.get(s, "#7865a8") for s in report["symbols"]],
            line=dict(color="#283949", width=1),
        ),
        text=[f"{s} · ID {i}" for s, i in zip(report["symbols"], report["ids"])],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    )
    spacing = report["spacing_bohr"]
    groups = ["nuclei"]
    labels = {"density": "Density", "homo": "HOMO", "lumo": "LUMO"}
    for name, field in data.items():
        level = report["density_iso"] if name == "density" else report["orbital_iso"]
        for sign, color in [(1, "#087f8c"), (-1, "#df692b")]:
            if not field.min() < sign * level < field.max():
                continue
            verts, faces, _, _ = marching_cubes(field, level=sign * level, spacing=spacing)
            x, y, z = ((verts + cube.boxorig) * BOHR).T
            i, j, k = faces.T
            fig.add_mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                color=color,
                name=f"{labels[name]} {sign * level:+g} a.u.",
                hoverinfo="skip",
                opacity=0.32 if name == "density" else 0.63,
                lighting=dict(ambient=0.52, diffuse=0.85, specular=0.23),
                visible=name == "density",
                showlegend=True,
            )
            groups.append(name)
        if name not in groups:
            raise ValueError(f"{name} surface absent, lower its isovalue or refine the grid")
    buttons = [
        dict(label=label, method="restyle", args=[{"visible": [g in ("nuclei", name) for g in groups]}])
        for name, label in labels.items()
    ]
    axis = dict(visible=False)
    fig.update_layout(
        title=dict(
            text=f"Molecular fields · {report['method'].upper()} / {report['basis']}",
            font=dict(size=18),
            x=0.04,
            y=0.96,
        ),
        margin=dict(l=0, r=0, t=103, b=55),
        paper_bgcolor="#f6f8fa",
        font=dict(color="#243749", family="Arial"),
        scene=dict(
            aspectmode="data",
            uirevision="keep",
            xaxis=axis,
            yaxis=axis,
            zaxis=axis,
            camera=dict(eye=dict(x=0.67, y=1.51, z=0.72)),
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                buttons=buttons,
                x=0.035,
                xanchor="left",
                y=1.08,
                yanchor="top",
            )
        ],
        legend=dict(orientation="h", x=0.04, y=-0.02, yanchor="top"),
    )
    return fig


def calculate(args):
    if args.multiplicity != 1:
        raise ValueError("frontier viewer requires a closed-shell singlet")
    if not 21 <= args.grid <= 129:
        raise ValueError("--grid must be between 21 and 129 samples per axis")
    if not all(np.isfinite(x) and x > 0 for x in (args.margin, args.density_iso, args.orbital_iso)):
        raise ValueError("margin and isovalues must be finite and positive")
    with staged_outputs(out=(args.out, "dir"), message="choose a new output directory") as stage:
        ids, symbols, xyz = geometry(args)
        mf = solve(reference(args, symbols, xyz))
        cube, data, orbital = fields(mf, args.grid, args.margin)
        step = np.diag(cube.box) / (args.grid - 1)
        weights = np.ones(args.grid)
        weights[[0, -1]] = 0.5
        integral = float(np.einsum("ijk,i,j,k", data["density"], weights, weights, weights) * np.prod(step))
        report = metadata(args, ids, mf)
        report.update(
            orbitals=orbital,
            points_per_axis=args.grid,
            spacing_bohr=step.tolist(),
            origin_bohr=cube.boxorig.tolist(),
            density_iso=args.density_iso,
            orbital_iso=args.orbital_iso,
            electron_count=int(mf.mol.nelectron),
            grid_electron_sum=integral,
            grid_error_electrons=integral - mf.mol.nelectron,
            integrated_orbital_norms={
                k: float(np.einsum("ijk,i,j,k", data[k] ** 2, weights, weights, weights) * np.prod(step))
                for k in orbital
            },
        )
        fig = viewer(cube, data, report) if args.html else None
        staging = stage["out"]
        for name, value in data.items():
            cube.write(value, str(staging / f"{name}.cube"), f"{name} in atomic units")
        if fig is not None:
            fig.write_html(
                staging / "viewer.html",
                include_plotlyjs=True,
                config={"displaylogo": False, "responsive": True},
            )
        stage.publish()
    return report


def command():
    cli = parser(__doc__, modes=False)
    cli.add_argument("--out", type=Path, required=True, help="new directory for the fields")
    cli.add_argument("--grid", type=int, default=113, help="number of samples per axis")
    cli.add_argument("--margin", type=float, default=5.0, help="padding in bohr")
    cli.add_argument("--html", action="store_true", help="include an offline isosurface viewer")
    cli.add_argument("--density-iso", type=float, default=0.01, help="electrons per bohr cubed")
    cli.add_argument("--orbital-iso", type=float, default=0.04, help="amplitude in atomic units")
    return cli


if __name__ == "__main__":
    run_cli(command(), calculate)
