"""Rebuild the bilingual README figures from checked inputs. See README.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.io import loadmat

# SHA-256 of each MAT file in the pinned public mirror. Data files stay local.
CELLS = {
    "B0005": ("0eae4585baf3f200c09fe24c5ab884f1889679fc75206ca1aa19da704104f0b0", 168, 101),
    "B0006": ("fa818ab4db5db8ab21e910b6dd6c3e20d3761bb9672089e1a4de8f96074616c5", 168, 61),
    "B0007": ("d022afa086efaf54ab5b63f05220f5be178c8027e2fa8d68589db0e85a441a3b", 168, 124),
    "B0018": ("d1e6c923a43ea1c9666b3a90bbb521757a067fd60b4d17dbfaa49c50b179da69", 132, 75),
}
# Hodges et al. (2022), Table 2. Current density (A/cm²), voltage (V), specific energy (kWh/kg).
TABLE = [(0.294, 1.470, 39.4), (0.500, 1.506, 40.4), (0.800, 1.551, 41.6), (1.000, 1.575, 42.2)]
CUTOFF = {"B0005": 2.7, "B0006": 2.5, "B0007": 2.2, "B0018": 2.5}

PAPER, INK, SOFT = "#FAFBF8", "#132F3A", "#455E68"
TEAL, RUST, BLUE = "#006B62", "#AC451B", "#2B5594"
GRID = "#CCD8DA"
WIDTH = 900


def cell_rows(directory):
    for name, (sha, size, _) in CELLS.items():
        path = directory / f"{name}.mat"
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected contents for {name}")
        records = loadmat(path, simplify_cells=True)[name]["cycle"]
        discharges = [op for op in records if op["type"] == "discharge"]
        assert len(discharges) == size
        times = [list(op["time"]) for op in discharges]
        assert all(a < b for a, b in pairwise(times))
        for i, op in enumerate(discharges, start=1):
            assert op["ambient_temperature"] == 24
            yield dict(
                condition=f"24C_{name}", cell_id=name, cycle=str(i), discharge_ah=str(op["data"]["Capacity"])
            )


def electrolysis_rows():
    # Two reconstructed endpoints, normalized to 1 cm² for one hour. No gas observations.
    for i, (j, v, _) in enumerate(TABLE, start=1):
        for t in [0, 3600]:
            yield dict(
                condition=f"point-{i}",
                run_id="constant-reconstruction",
                time_s=str(t),
                current_a=str(j),
                stack_voltage_v=str(v),
            )


def save_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def label(fig, x, y, text, size=14, color=INK, *, bold=False, align="left"):
    height = fig.get_figheight() * 72
    fig.text(
        x / WIDTH,
        1 - y / height,
        text,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        weight="bold" if bold else "normal",
    )


def rule(fig, x1, x2, y, color=GRID):
    h = 1 - y / (fig.get_figheight() * 72)
    fig.add_artist(Line2D([x1 / WIDTH, x2 / WIDTH], [h, h], lw=1, color=color))


def canvas(height, title, source):
    fig = Figure(figsize=(WIDTH / 72, height / 72), facecolor=PAPER)
    label(fig, 30, 34, title, 24, bold=True)
    label(fig, 870, 35, source, 13, TEAL, bold=True, align="right")
    rule(fig, 30, 870, 90)
    return fig


def detail(fig, cell, zh, height):
    """Show the actual points masked by the first-detection marker at overview scale."""
    points = [p for p in cell["series"] if 98 <= p["cycle"] <= 106]
    x = [p["cycle"] for p in points]
    y = [p["retention_pct"] for p in points]
    label(fig, 31, 554, "B0005 的短暂回升" if zh else "A brief recovery in B0005", 17, INK, bold=True)
    label(
        fig,
        31,
        584,
        "第 101 次放电时，容量保持率首次低于 80%。"
        if zh
        else "Retention first fell below 80% at discharge 101.",
        14,
        SOFT,
    )
    label(
        fig,
        31,
        607,
        "第 103、104 次又升至 80% 以上。" if zh else "It rose above 80% again at 103 and 104.",
        14,
        SOFT,
    )
    ax = fig.add_axes([475 / WIDTH, 43 / height, 380 / WIDTH, 81 / height], facecolor=PAPER)
    ax.set(xlim=(97.85, 106.15), ylim=(78.94, 81.06))
    ax.set_xticks(x)
    ax.set_yticks([79, 80, 81], ["79%", "80%", "81%"])
    ax.tick_params(length=0, colors=SOFT, pad=6, labelsize=12)
    ax.get_yticklabels()[1].set_color(RUST)
    for yref in (79, 81):
        ax.axhline(yref, color=GRID, linewidth=0.8)
    ax.axhline(80, color=RUST, dashes=(4, 4), linewidth=1.1)
    ax.plot(x, y, color=TEAL, linewidth=1.8, marker="o", ms=5.5)
    ax.plot(101, y[3], "o", ms=10, color=RUST, mec=PAPER, mew=1.5)
    ax.get_xticklabels()[3].set_color(RUST)


def cycles(cells, zh):
    height = 662
    fig = canvas(
        height,
        "四只电芯何时降至初始容量的 80%？" if zh else "When did each cell reach 80% capacity?",
        "NASA Ames  /  24 °C",
    )
    label(
        fig,
        30,
        68,
        "容量保持率以各电芯首次放电为基准，圆点标出首次达到或低于阈值的记录。"
        if zh
        else "Capacity is relative to each cell’s first discharge. Orange dots mark the first reading at or below 80%.",
        14,
        SOFT,
    )
    for i, cell in enumerate(cells):
        left, bottom = 77 + (i % 2) * 433, height - 265 - (i // 2) * 198
        ax = fig.add_axes([left / WIDTH, bottom / height, 356 / WIDTH, 139 / height], facecolor=PAPER)
        name, n, first = cell["cell_id"], cell["n_samples"], cell["eol_cycle"]
        assert (n, first) == CELLS[name][1:]
        x = [p["cycle"] for p in cell["series"]]
        y = [p["retention_pct"] for p in cell["series"]]
        if name == "B0005":
            assert [k for k, value in zip(x, y, strict=True) if k > first and value > 80] == [103, 104]
        ax.set(xlim=(0, 170), ylim=(54, 104))
        ax.set_xticks([1, 40, 80, 120, 160])
        ax.set_yticks([60, 80, 100], ["60%", "80%", "100%"])
        ax.tick_params(length=0, colors=SOFT, pad=6, labelsize=12)
        ax.get_yticklabels()[1].set_color(RUST)
        for yref in (60, 100):
            ax.axhline(yref, color=GRID, linewidth=0.8)
        ax.axhline(80, color=RUST, dashes=(4, 4), linewidth=1.1)
        ax.plot(x, y, color=TEAL, linewidth=1.9, solid_joinstyle="round", solid_capstyle="round")
        actual = y[first - 1]
        ax.plot(first, actual, "o", color=RUST, ms=10, mec=PAPER, mew=1.5, zorder=4)
        ax.annotate(
            f"{first}",
            (first, actual),
            xytext=(first, 95),
            ha="center",
            va="center",
            fontsize=15,
            weight="bold",
            color=RUST,
            arrowprops=dict(arrowstyle="-", color=RUST, linewidth=1.2, shrinkA=1, shrinkB=5),
        )
        title_y = height - bottom - 157
        label(fig, left, title_y, name, 16, INK, bold=True)
        label(
            fig,
            left + 356,
            title_y,
            f"{n} 次放电   ·   截止电压 {CUTOFF[name]} V"
            if zh
            else f"{n} discharges   ·   {CUTOFF[name]} V cutoff",
            13,
            SOFT,
            align="right",
        )
    label(fig, 450, 498, "放电序号" if zh else "Discharge number", 14, INK, bold=True, align="center")
    rule(fig, 30, 870, 521)
    detail(fig, next(c for c in cells if c["cell_id"] == "B0005"), zh, height)
    return fig


def specific_energy(runs, zh):
    fig = canvas(
        458,
        "电解水制氢的单位电耗" if zh else "Electricity per kilogram of hydrogen",
        "Hodges et al.  /  2022  /  " + ("表 2" if zh else "Table 2"),
    )
    label(
        fig,
        30,
        68,
        "在四个稳态工作点，按 100% 法拉第效率复算的理想电耗比表中数值低 0.76% 至 0.88%。"
        if zh
        else "At 100% Faradaic efficiency, the calculated values fall 0.76–0.88% below the four reported values.",
        14,
        SOFT,
    )
    label(fig, 74, 114, "电流密度" if zh else "Current density", 13, SOFT, align="center")
    label(fig, 74, 133, "A/cm²", 13, SOFT, align="center")
    label(fig, 168, 114, "槽电压" if zh else "Voltage", 13, SOFT, align="center")
    label(fig, 168, 133, "V", 13, SOFT, align="center")
    label(fig, 844, 114, "相对差异" if zh else "Relative", 13, SOFT, align="center")
    label(fig, 844, 133, "%" if zh else "gap (%)", 13, SOFT, align="center")
    ax = fig.add_axes([221 / WIDTH, 102 / 458, 559 / WIDTH, 219 / 458], facecolor=PAPER)
    ax.set(xlim=(38.5, 42.7), ylim=(-0.5, 3.5))
    ax.set_xticks([39, 40, 41, 42])
    ax.set_yticks([])
    ax.tick_params(length=0, labelsize=13, colors=SOFT, pad=6)
    ax.grid(axis="x", color=GRID, linewidth=0.75)
    ax.set_xlabel(
        "单位电耗（kWh/kg H₂）" if zh else "Specific electricity use (kWh/kg H₂)",
        color=INK,
        fontsize=14,
        weight="bold",
        labelpad=7,
    )
    for i, ((j, v, published), run) in enumerate(zip(TABLE, runs, strict=True)):
        y = 3 - i
        yfig = 137 + (i + 0.5) * 219 / 4
        calc = run["ideal_kwh_per_kg"]
        assert run["measured_h2_mmol"] is None and run["faradaic_efficiency_pct"] is None
        diff = (calc / published - 1) * 100
        label(fig, 74, yfig, f"{j:.3f}", 14, INK, align="center")
        label(fig, 168, yfig, f"{v:.3f}", 14, INK, align="center")
        label(fig, 844, yfig, f"{diff:+.2f}".replace("-", "−"), 14, INK, bold=True, align="center")
        ax.plot([calc, published], [y, y], color=SOFT, lw=1.8)
        ax.plot(calc, y, "o", color=TEAL, ms=10, label="理想复算值" if zh else "Ideal calculation")
        ax.plot(
            published,
            y,
            "s",
            mec=BLUE,
            mew=2.1,
            mfc=PAPER,
            ms=9,
            label="论文表值" if zh else "Published value",
        )
        for value, ha, text, color in [
            (calc, "right", f"{calc:.3f}", TEAL),
            (published, "left", f"{published:.1f}", BLUE),
        ]:
            ax.annotate(
                text,
                (value, y),
                xytext=(-11 if ha == "right" else 11, 0),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=14,
                weight="bold",
                color=color,
                bbox=dict(facecolor=PAPER, edgecolor="none", pad=1.2),
            )
    handles, names = ax.get_legend_handles_labels()
    ax.legend(
        handles[:2],
        names[:2],
        loc="lower center",
        bbox_to_anchor=(0.50, 1.0),
        fontsize=13,
        handlelength=1.1,
        frameon=False,
        ncol=2,
        labelcolor=INK,
    )
    rule(fig, 30, 870, 412)
    label(
        fig,
        30,
        435,
        "由论文中的电压和电流密度重建恒定输入，未使用实测气量。"
        if zh
        else "Constant inputs reconstructed from the table. No gas measurements enter the calculation.",
        13,
        SOFT,
    )
    return fig


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from energy_lab import battery, hydrogen

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mat_directory", type=Path)
    cli.add_argument("out", type=Path, help="New folder for generated figures and reproducible GUI inputs")
    args = cli.parse_args()
    b_rows, h_rows = list(cell_rows(args.mat_directory)), list(electrolysis_rows())
    cells = battery.analyze(b_rows)["cells"]
    runs = hydrogen.analyze(h_rows)["runs"]
    args.out.mkdir(parents=True)
    save_csv(args.out / "battery.csv", b_rows)
    save_csv(args.out / "hydrogen.csv", h_rows)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chinese = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC") if s in fonts), None)
    if not chinese:
        raise RuntimeError(
            "Install Microsoft YaHei, Noto Sans CJK SC or PingFang SC to render Chinese labels"
        )
    latin = "Segoe UI" if "Segoe UI" in fonts else "DejaVu Sans"
    with mpl.rc_context(
        {
            "font.family": [latin, chinese],
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "path.simplify": False,
        }
    ):
        for lang in ("en", "zh"):
            for case, plot, values, source in [
                ("battery", cycles, cells, "NASA Ames Battery Data Set (2007), pinned mirror"),
                (
                    "hydrogen",
                    specific_energy,
                    runs,
                    "Hodges et al. (2022), Table 2, doi:10.1038/s41467-022-28953-x",
                ),
            ]:
                fig = plot(values, lang == "zh")
                fig.savefig(
                    args.out / f"{case}-{lang}.png",
                    dpi=180,
                    facecolor=PAPER,
                    metadata={"Source": source, "Software": f"Matplotlib {mpl.__version__}"},
                )


if __name__ == "__main__":
    main()
