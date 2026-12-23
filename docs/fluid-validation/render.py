"""Rebuild validation.png from the tables in this directory. See ../FLUIDS.md."""

import csv
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure

HERE = Path(__file__).parent
SURFACE, INK, SOFT, GRID = "#FFFFFF", "#191919", "#666666", "#E4E4E4"
ISOTHERMS = {0.75: "#257DE0", 1.0: "#F47230", 1.5: "#00B894"}
# Meier, Laesecke and Kabelac (2004), infinite system, with its uncertainty.
REFERENCE, UNCERTAINTY = 3.258, 0.033


def table(name):
    with (HERE / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def style(axes, x, y):
    axes.set_facecolor(SURFACE)
    axes.set_axisbelow(True)
    axes.grid(color=GRID, linewidth=0.8)
    axes.tick_params(colors=SOFT, length=0, labelsize=11)
    axes.set_xlabel(x, color=INK, fontsize=13)
    axes.set_ylabel(y, color=INK, fontsize=13)
    for side, spine in axes.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(GRID)


def equation_of_state(axes):
    rows = [row for row in table("eos.csv") if row["quantity"] == "density"]
    for temperature, color in ISOTHERMS.items():
        points = [row for row in rows if float(row["temperature"]) == temperature]
        pressure = [float(row["pressure"]) for row in points]
        axes.scatter(
            [float(row["reference"]) for row in points],
            pressure,
            s=150,
            facecolors="none",
            edgecolors=SOFT,
            linewidths=1.2,
            label="NIST" if temperature == 0.75 else None,
        )
        axes.scatter([float(row["value"]) for row in points], pressure, s=44, color=color)
        axes.annotate(
            f"T = {temperature:g}",
            (float(points[-1]["value"]), pressure[-1]),
            xytext=(13, -4),
            textcoords="offset points",
            color=INK,
            fontsize=12,
        )
    axes.scatter([], [], s=44, color=INK, label="fluid state")
    axes.set_yscale("log")
    axes.set_xlim(0, 1.09)
    axes.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    axes.minorticks_off()
    axes.legend(frameon=False, loc="upper left", fontsize=11, labelcolor=INK)
    style(axes, "ρ", "P")


def viscosity(axes):
    rows = table("viscosity.csv")
    time, value, error = ([float(row[k]) for row in rows] for k in ("time", "viscosity", "error"))
    low = [v - e for v, e in zip(value, error, strict=True)]
    high = [v + e for v, e in zip(value, error, strict=True)]
    axes.axhspan(REFERENCE - UNCERTAINTY, REFERENCE + UNCERTAINTY, color="#D9D9D9", linewidth=0)
    axes.axhline(REFERENCE, color=SOFT, linewidth=1.5, linestyle=(0, (6, 4)))
    axes.fill_between(time, low, high, color=ISOTHERMS[0.75], alpha=0.16, linewidth=0)
    axes.plot(time, value, color=ISOTHERMS[0.75], linewidth=2)
    axes.text(0.12, REFERENCE + 0.07, f"Meier et al. {REFERENCE:g}", color=INK, fontsize=12)
    end = f"{value[-1]:.2f} ± {error[-1]:.2f}"
    axes.annotate(
        end,
        (time[-1], low[-1]),
        xytext=(0, -20),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=12,
    )
    axes.set_xlim(0, time[-1])
    axes.set_ylim(0, 4)
    style(axes, "t", "η(t)")


def main():
    mpl.rcParams["font.family"] = "DejaVu Sans"
    figure = Figure(figsize=(11, 4.4), facecolor=SURFACE, layout="constrained")
    left, right = figure.subplots(1, 2)
    equation_of_state(left)
    viscosity(right)
    figure.get_layout_engine().set(wspace=0.06, w_pad=0.12, h_pad=0.12)
    figure.savefig(HERE / "validation.png", dpi=180, metadata={"Software": None})


if __name__ == "__main__":
    main()
