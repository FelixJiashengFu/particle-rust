"""Render an offline, self-contained HTML view of a HIVE research directory."""

import csv
import json
import math
import re
from html import escape
from pathlib import Path

COLORS = ("#006f68", "#a64710", "#5549ad", "#126099", "#9e2866", "#52671b")
WARNINGS = {
    "low_effective_count": "有效样本不足 20 · Fewer than 20 effective samples",
    "extreme_excursion": "存在极端值，检查初态 · Extreme excursion, inspect initial conditions",
    "short_tail": "保留点不足 8 个 · Fewer than 8 retained",
    "constant": "常数序列 · Constant series",
    "flat_second_half": "后半段不变 · Flat second half",
    "identical_series": "副本轨迹重复 · Identical series",
    "zero_within_variance": "组内方差为零 · Zero within-chain variance",
    "check_replica_agreement": "复查副本间差异 · Check replica agreement",
    "short_sk_window": "S(k) 起点超过末帧，已回退至末帧 · S(k) start exceeded last XYZ frame, fell back to latest frame",
    "missing_values": "存在缺失帧 · Missing values in some frames",
}

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f3;color:#132f38;font:16px/1.55 system-ui,
'PingFang SC',sans-serif;font-variant-numeric:tabular-nums}main{max-width:1220px;margin:auto;padding:24px}
header,article,figure{border-radius:16px;background:white;padding:24px;margin:0 0 18px}
header{background:#0b343d;color:white;padding:32px}header b{letter-spacing:.19em;color:#8de2ca;font-size:13px}
h1{font-size:clamp(25px,4vw,40px);margin:6px 0}h2{font-size:21px;margin:0 0 12px}p{margin:8px 0 0}
a{color:#00665e;text-underline-offset:3px}a:focus-visible{outline:3px solid #a64710}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:right;
white-space:nowrap;padding:10px 12px;border-bottom:1px solid #dbe6e2}th{font-weight:600}thead th{background:#edf4f1}
td:first-child,th:first-child,th:last-child{text-align:left}td:last-child{text-align:left;white-space:normal;min-width:170px}
.warn{color:#813c0c;background:#fff3db;padding:9px 12px;border-radius:6px}
.legend{display:flex;flex-wrap:wrap;gap:12px 24px;padding:2px 0 14px;font-weight:650}
.legend svg{vertical-align:middle}.legend label{cursor:pointer}.legend input{vertical-align:middle;accent-color:#006f68;
height:16px;width:16px;margin:0 8px 0 0}.legend label:has(input:not(:checked)){color:#556970}section{display:grid;grid-template-columns:1fr 1fr;gap:0 18px}
figure{min-width:0;padding:18px}figcaption{font-size:17px;font-weight:650}figure p,.note{font-size:14px;color:#455f65}
figure svg{width:100%;display:block;font:14px system-ui;fill:#415961}nav{display:flex;flex-wrap:wrap;gap:10px 20px;
margin:10px 0;font-size:15px}.checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;
list-style:none;padding:0;margin:12px 0 0}.checks li{padding:12px;background:#edf4f1;border-radius:8px}
.checks li.warn{background:#fff3db}.checks b{display:block}.checks a{overflow-wrap:anywhere}
@media(max-width:800px){main{padding:10px}article,header,figure{padding:16px}section{grid-template-columns:1fr}}
@media screen and (max-width:800px){
h1 span{display:block;font-size:20px}h2{font-size:18px}
table,tbody{display:block}thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
tbody tr{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:12px 0;border-bottom:1px solid #c4d8d1}
tbody th,td:last-child{grid-column:1/-1}tbody th,td{padding:3px;border:none;text-align:left}
tbody th::before{content:"种子 / Seed  "}td[data-label]::before{content:attr(data-label);display:block;
font-size:12px;color:#45616a}td:last-child:not(.warn){display:none}tbody td.warn{padding:8px}
}
@media print{body{background:white}header,header b{color:#132f38;background:white}figure,article{break-inside:avoid}
main{padding:0}section{grid-template-columns:1fr 1fr}.scroll{overflow:visible}th,td{font-size:10px;padding:5px}}
"""


def _csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        raise ValueError(f"empty data in {path.name}")
    return rows


def _number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("expected finite report data")
    return x


def _fmt(value):
    return "—" if value is None else f"{_number(value):.4g}"


def _stroke(i):
    pattern = ("none", "8 4", "3 3", "10 3 2 3", "6 2", "12 5")[i % 6]
    return f'stroke="{COLORS[i % len(COLORS)]}" stroke-width="2.3" stroke-dasharray="{pattern}"'


def _figure(title, traces, xkey, ykey, caption):
    series = [
        [(_number(r[xkey]), _number(r[ykey]) if r[ykey] != "" else None) for r in rows] for rows in traces
    ]
    xs = [x for line in series for x, _ in line]
    ys = [y for line in series for _, y in line if y is not None]
    if not ys:
        return (
            f"<figure><figcaption>{title}</figcaption><p>无合格粒子 · No qualifying sites</p>"
            f"<p>{caption}</p></figure>"
        )

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    margin = (ymax - ymin) * 0.055 or max(1, abs(ymax)) * 0.05
    ymin, ymax = ymin - margin, ymax + margin
    svg = [
        f'<svg viewBox="0 0 540 245" role="img" aria-label="{title}">'
        f"<title>{title} · {_fmt(min(ys))} – {_fmt(max(ys))}</title>"
    ]
    for j in range(5):
        y = 18 + j * 45
        tick = ymax - (ymax - ymin) * j / 4
        svg.append(
            f'<path d="M90 {y} H510" stroke="#d7e4df"/>'
            f'<text x="82" y="{y + 5}" text-anchor="end">{tick:.4g}</text>'
        )
        if xmax > xmin or j == 2:
            x = 90 + j * 105
            tick = xmin + (xmax - xmin) * j / 4
            svg.append(f'<text x="{x}" y="222" text-anchor="middle">{tick:.4g}</text>')
    for i, line in enumerate(series):
        points, dots = [], []
        move = True
        for x, y in line:
            if y is None:
                move = True
                continue
            px = 90 + (x - xmin) * 420 / (xmax - xmin) if xmax > xmin else 300
            py = 18 + (ymax - y) * 180 / (ymax - ymin)
            if move or xkey == "k_mean":
                dots.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.7"/>')
            points.append(f"{'M' if move else 'L'}{px:.2f},{py:.2f}")
            move = False
        svg.append(
            f'<g class="curve{i}"><path fill="none" {_stroke(i)} d="{"".join(points)}"/>'
            f'<g fill="{COLORS[i % len(COLORS)]}">{"".join(dots)}</g></g>'
        )
    return f"<figure><figcaption>{title}</figcaption>{''.join(svg)}</svg><p>{caption}</p></figure>"


def _warnings(report):
    return "<br>".join(escape(WARNINGS.get(key, key)) for key in report["warnings"])


def _observable_rows(observables):
    rows = []
    for name, obs in observables.items():
        runs = obs.get("runs") or []
        if not runs:
            continue
        rep = obs.get("replicas")
        if rep is not None:
            start = int(rep["common_start_step"])
            retained = f"{int(rep['common_n'])}/{int(runs[0]['n'])}"
            rhat = _fmt(rep["rhat"])
        else:
            start = int(runs[0]["t0_step"])
            retained = f"{int(runs[0]['retained'])}/{int(runs[0]['n'])}"
            rhat = "—"
        means = [_number(r["mean"]) for r in runs if r.get("mean") is not None]
        mean_val = obs.get("ensemble_mean")
        if mean_val is None and means:
            mean_val = sum(means) / len(means)
        neffs = [_number(r["n_eff"]) for r in runs if r.get("n_eff") is not None]
        sems = [_number(r["sem"]) for r in runs if r.get("sem") is not None]
        sem_val = obs.get("ensemble_sem")
        if sem_val is None and sems:
            sem_val = max(sems)
        warn_keys = []
        for src in [*runs, *([rep] if rep else [])]:
            for key in src.get("warnings") or []:
                if key not in warn_keys:
                    warn_keys.append(key)
        warn_html = _warnings({"warnings": warn_keys})
        rows.append(
            f'<tr><th scope="row">{escape(str(name))}</th>'
            f'<td data-label="起点 Start">{start}</td>'
            f'<td data-label="保留 Retained">{retained}</td>'
            f'<td data-label="均值 Mean">{_fmt(mean_val)}</td>'
            f'<td data-label="N_eff">{_fmt(min(neffs) if neffs else None)}</td>'
            f'<td data-label="SEM">{_fmt(sem_val)}</td>'
            f'<td data-label="R̂">{rhat}</td>'
            f'<td class="{"warn" if warn_keys else ""}">{warn_html or "—"}</td></tr>'
        )
    return "".join(rows)


def _links(names):
    return " ".join(f'<a href="{escape(name, quote=True)}">{escape(name, quote=True)}</a>' for name in names)


def _check(path, seed):
    if not path.is_file():
        return f"<li>Seed {seed} · 未对照 / Not run</li>"
    check = json.loads(path.read_text(encoding="utf-8"))
    force = _number(check["max_abs_force_error"])
    energy = _number(check["max_abs_energy_error"])
    if type(check["passed"]) is not bool or min(force, energy) < 0:
        raise ValueError("invalid OpenMM comparison")
    status, style = ("通过 / PASS", "") if check["passed"] else ("未通过 / FAIL", "warn")
    if check.get("reason") == "no_resolvable_interaction":
        status = "相互作用信号不足 / Inconclusive"
    return (
        f'<li class="{style}"><b>Seed {seed} · {status}</b>'
        f"max |ΔFᵢ| = {_fmt(force)}<br>max |ΔU| = {_fmt(energy)}<br>{_links([path.name])}</li>"
    )


def write_report(directory):
    """Read only generated CSV names and write a new index.html. Return its path."""
    directory = Path(directory)
    data = json.loads((directory / "diagnostics.json").read_text(encoding="utf-8"))
    runs_data = data.get("runs")
    rep = data.get("replicas")
    if not runs_data and isinstance(data.get("conditions"), list) and data["conditions"]:
        first_cond = data["conditions"][0]
        if isinstance(first_cond, dict):
            runs_data = first_cond.get("runs")
            rep = first_cond.get("replicas")
    if not isinstance(data.get("column"), str) or not data["column"] or not runs_data:
        raise ValueError("expected non-empty sampling diagnostics")
    energy, order, spectra, table, legend, links = [], [], [], [], [], []
    toggles, checks = [], []
    for i, run in enumerate(runs_data):
        if not re.fullmatch(r"seed-[0-9]+\.csv", run["file"]):
            raise ValueError("invalid seed CSV name")
        name = run["file"][:-4]
        seed = name[5:]
        checks.append(_check(directory / f"{name}-openmm.json", seed))
        energy.append(_csv(directory / run["file"]))
        order.append(_csv(directory / f"{name}-order.csv"))
        spectra.append(_csv(directory / f"{name}-sk.csv"))
        cells = "".join(
            f'<td data-label="{label}">{_fmt(run[k])}</td>'
            for k, label in zip(("mean", "g", "n_eff", "sem"), ("均值 Mean", "g", "N_eff", "SEM"))
        )
        table.append(
            f'<tr><th scope="row">{seed}</th><td data-label="起点 t₀">{int(run["t0_step"])}</td>'
            f'<td data-label="保留 Retained">{int(run["retained"])}/{int(run["n"])}</td>{cells}'
            f'<td class="{"warn" if run["warnings"] else ""}">{_warnings(run) or "—"}</td></tr>'
        )
        toggles.append(f"main:has(#run{i}:not(:checked)) .curve{i}{{display:none}}")
        legend.append(
            f'<label><input id="run{i}" type="checkbox" checked>'
            f'<svg width="42" height="12" aria-hidden="true">'
            f'<path d="M0 5 H38" {_stroke(i)}/></svg> Seed {seed}</label>'
        )
        files = [name + ext for ext in (".csv", "-order.csv", "-sk.csv", ".xyz.gz", ".gsd", ".json")]
        links.append(f'<nav aria-label="Seed {seed}">{_links(files)}</nav>')

    meta = order[0][0]
    dim = int(meta["dimensions"])
    label, metric = ("⟨|ψ₆|⟩", "mean_abs_psi6") if dim == 2 else ("⟨q₆⟩", "mean_q6")
    fractions = [_number(row["qualified_fraction"]) for trace in order for row in trace]
    rhat = (
        f"R̂ <b>{_fmt(rep['rhat'])}</b> · 共同起点 / Common start {int(rep['common_start_step'])}"
        if rep
        else "R̂ — 单副本 / One run"
    )
    alert = f'<p class="warn">{_warnings(rep)}</p>' if rep and rep["warnings"] else ""
    bundle_alert = f'<p class="warn">{_warnings(data)}</p>' if data.get("warnings") else ""
    window = "自动选窗 / Automatic" if data["detect"] else "指定窗口 / Manual"
    sk_start = data.get("sk_start_step")
    if sk_start is not None:
        sk_mode = data.get("sk_window_mode") or "auto"
        mode_text = "自动 / auto" if sk_mode == "auto" else "手动 / manual"
        frames_text = f" · {int(spectra[0][0]['frames'])} 帧 / frames" if "frames" in spectra[0][0] else ""
        sk_caption = (
            f"k · rad / model length &nbsp; / &nbsp; step ≥ {int(sk_start)} ({mode_text}){frames_text}, k ≠ 0"
        )
    else:
        sk_caption = "k · rad / model length &nbsp; / &nbsp; 全窗平均，排除零波矢 · Full window, k ≠ 0"
    obs_section = ""
    observables = data.get("observables")
    if isinstance(observables, dict) and observables:
        obs_rows = _observable_rows(observables)
        if obs_rows:
            obs_section = (
                "<h3>多观测量汇总 · Multi-observable summary</h3>"
                '<div class="scroll" tabindex="0" role="region" aria-label="多观测量诊断表 / Multi-observable diagnostics">'
                "<table><thead><tr><th>观测量 Observable</th><th>共同起点 Start</th><th>保留 Retained</th>"
                "<th>均值 Mean</th><th>N<sub>eff</sub></th><th>SEM</th><th>R̂</th><th>提示 Notes</th></tr></thead>"
                f"<tbody>{obs_rows}</tbody></table></div>"
            )
    primary_col = escape(data["column"])
    diag_heading = "采样诊断 · Multi-observable diagnostics" if obs_section else f"采样诊断 · {primary_col}"
    figures = [
        _figure(
            "势能 · Potential energy",
            energy,
            "step",
            "potential_energy",
            "模拟步数 · Step &nbsp; / &nbsp; 全时段 · Full run",
        ),
        _figure(
            "势能细节 · Potential energy, second half",
            [r[len(r) // 2 :] for r in energy],
            "step",
            "potential_energy",
            "模拟步数 · Step &nbsp; / &nbsp; 后半段放大 · Independent scale",
        ),
        _figure("静态结构因子 · S(k)", spectra, "k_mean", "s_k", sk_caption),
        _figure(
            f"局部有序 · Local order {label}",
            order,
            "step",
            metric,
            f"步数 · Step &nbsp; / &nbsp; 邻居数 · Neighbors ≥ {int(meta['min_neighbors'])}, "
            f"r &lt; {_fmt(meta['cutoff'])}<br>合格粒子比例 · Eligible fraction "
            f"{min(fractions):.1%} – {max(fractions):.1%}",
        ),
    ]
    common = _links(
        ["config.yml", "diagnostics.json", "manifest.json", "ro-crate-metadata.json", "SHA256SUMS.txt"]
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Particle/Dance · 研究结果 / Research results</title><style>{STYLE}@media screen{{{"".join(toggles)}}}</style>
<main><header><b>Particle/Dance &nbsp; / &nbsp; RESEARCH</b><h1>采样与结构 <span lang="en">Sampling &amp; structure</span></h1>
<p>{dim}D &nbsp; · &nbsp; {int(meta["particles"]):,} 粒子 / Particles &nbsp; · &nbsp; {len(energy)} 副本 / Runs
 &nbsp; · &nbsp; {len(order[0])} 帧 / Frames per run &nbsp; · &nbsp; 模型单位 / Model units</p></header>
<article><h2>{diag_heading}</h2><p>{rhat} &nbsp; · &nbsp; {window}</p>{alert}{bundle_alert}
<div class="scroll" tabindex="0" role="region" aria-label="采样诊断表 / Sampling diagnostics">
<table><thead><tr><th>种子 Seed</th><th>起点 t₀</th><th>保留 Retained</th><th>均值 Mean</th>
<th>g</th><th>N<sub>eff</sub></th><th>SEM</th><th>提示 Notes</th></tr></thead>
<tbody>{"".join(table)}</tbody></table></div>{obs_section}
<p class="note">t₀ 为保留区间起始步。g 为统计低效因子，N<sub>eff</sub> 为有效样本数，SEM 已校正自相关。短轨迹可能低估误差。<br>
<span lang="en">t₀ is the first retained step. g measures statistical inefficiency. SEM uses the effective sample count.
Short runs can understate uncertainty.</span></p></article>
<div class="legend">{"".join(legend)}</div><section aria-label="观测曲线 / Observables">{"".join(figures)}</section>
<article><h2>OpenMM 单点对照 · Snapshot checks</h2>
<p class="note">力分量和总势能的最大绝对差，采用约化单位。仅核对已导出的构型。<br>
<span lang="en">Maximum absolute errors in force components and total potential energy,
in reduced units. Only exported snapshots are checked.</span></p>
<ul class="checks">{"".join(checks)}</ul></article>
<article><h2>数据与复现 · Data &amp; provenance</h2>
<p>局部有序只统计达到邻居数门槛的粒子。曲线不能单独证实平衡或相变。<br>
<span lang="en">Only eligible sites enter local order. These traces alone cannot establish equilibrium or a phase transition.</span></p>
<nav aria-label="实验文件 / Experiment files">{common}</nav>{"".join(links)}</article></main></html>"""
    output = directory / "index.html"
    with output.open("x", encoding="utf-8") as f:
        f.write(html)
    return output
