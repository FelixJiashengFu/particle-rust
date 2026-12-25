"""Render an offline, self-contained HTML view of a HIVE research directory."""

import argparse
import csv
import json
import math
import os
import re
from functools import lru_cache
from html import escape
from importlib import resources
from pathlib import Path
from tempfile import NamedTemporaryFile

from bundle_contract import is_safe_flat_filename
from bundle_runs import run_problems

COLORS = ("#006f68", "#a64710", "#5549ad", "#126099", "#9e2866", "#52671b")
SUPPORTED_LOCALES = ("en", "zh", "uk", "fr", "de")
_LOCALES_DIR = Path(__file__).resolve().parents[1] / "crates" / "hive-app" / "locales"
_LOCALES_PACKAGE = "_hive_report_locales"
_QM_UI: dict[str, dict[str, str]] = {
    "en": {
        "title": "Quantum chemistry checks",
        "note": "Attached hive-qm/1 records sealed in this study bundle with input hashes and solver provenance.",
    },
    "zh": {
        "title": "量子化学核验",
        "note": "已封存于本研究包中的 hive-qm/1 量子化学记录，包含输入哈希与求解器溯源。",
    },
    "uk": {
        "title": "Квантово-хімічні перевірки",
        "note": "Прикріплені записи hive-qm/1, запечатані в цьому пакеті дослідження з хешами вхідних даних.",
    },
    "fr": {
        "title": "Vérifications de chimie quantique",
        "note": "Enregistrements hive-qm/1 joints et scellés dans ce lot d’étude avec empreintes d’entrée et provenance.",
    },
    "de": {
        "title": "Quantenchemische Prüfungen",
        "note": "Angehängte hive-qm/1-Datensätze, versiegelt in diesem Studienpaket mit Eingabe-Hashes und Solver-Herkunft.",
    },
}


def _read_locale_text(filename: str) -> str:
    source_path = _LOCALES_DIR / filename
    if source_path.is_file():
        return source_path.read_text(encoding="utf-8")
    try:
        resource = resources.files(_LOCALES_PACKAGE).joinpath(filename)
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        pass
    raise FileNotFoundError(
        f"locale asset {filename!r} not found in {_LOCALES_DIR} or package {_LOCALES_PACKAGE!r}"
    )


@lru_cache(maxsize=1)
def _raw_report_catalog() -> dict:
    return json.loads(_read_locale_text("reports.json"))


@lru_cache(maxsize=1)
def _report_tokens_css() -> str:
    return _read_locale_text("report_tokens.css").strip()


@lru_cache(maxsize=len(SUPPORTED_LOCALES))
def _studio_catalog(lang: str) -> dict[str, str]:
    return json.loads(_read_locale_text(f"{lang}.json"))


def _resolve_entry(entry: object, lang: str) -> str:
    if isinstance(entry, str):
        if not entry.startswith("@studio:"):
            raise ValueError(f"unsupported catalog reference: {entry!r}")
        studio_key = entry.removeprefix("@studio:")
        return _studio_catalog(lang)[studio_key]
    if isinstance(entry, dict):
        return str(entry[lang])
    raise ValueError(f"invalid catalog entry: {entry!r}")


@lru_cache(maxsize=len(SUPPORTED_LOCALES))
def _load_locale(lang: str) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    if lang not in SUPPORTED_LOCALES:
        raise ValueError(f"unsupported locale {lang!r}; choose from {', '.join(SUPPORTED_LOCALES)}")
    catalog = _raw_report_catalog()
    ui = {k: _resolve_entry(v, lang) for k, v in catalog["research"].items()}
    warnings = {k: _resolve_entry(v, lang) for k, v in catalog["warnings"].items()}
    aliases = dict(catalog["warning_aliases"])
    return ui, warnings, aliases


STYLE = """
*{box-sizing:border-box}body{margin:0;background:var(--hive-bg);color:var(--hive-fg);font:16px/var(--hive-line-height) var(--hive-font-sans);font-variant-numeric:tabular-nums}main{max-width:1220px;margin:auto;padding:0 24px 24px}
header,article,figure{border-radius:var(--hive-radius-md);background:var(--hive-surface);padding:24px;margin:0 0 18px}header{background:var(--hive-header-bg);color:var(--hive-header-fg);padding:32px;max-width:min(1172px,calc(100% - 48px));margin:24px auto 18px}
header b{letter-spacing:.19em;color:var(--hive-header-accent);font-size:13px}h1{font-size:clamp(25px,4vw,40px);margin:6px 0}h2{font-size:21px;margin:0 0 12px}p{margin:8px 0 0}
a{color:var(--hive-accent);text-underline-offset:3px}a:focus-visible,.scroll:focus-visible,.legend input:focus-visible{outline:3px solid var(--hive-focus);outline-offset:2px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}caption{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
th,td{text-align:right;white-space:nowrap;padding:10px 12px;border-bottom:1px solid var(--hive-border)}th{font-weight:600}thead th{background:var(--hive-surface-subtle)}
td:first-child,th:first-child,th:last-child{text-align:left}td:last-child{text-align:left;white-space:normal;min-width:170px}.warn{color:var(--hive-warn-fg);background:var(--hive-warn-bg);padding:9px 12px;border-radius:6px}
.legend{display:flex;flex-wrap:wrap;gap:12px 24px;border:0;margin:0;padding:2px 0 14px;font-weight:650}.legend legend{padding:0;margin:0 0 8px;font-size:14px;font-weight:600;color:var(--hive-muted)}
.legend svg{vertical-align:middle}.legend label{cursor:pointer}.legend input{vertical-align:middle;accent-color:var(--hive-accent);height:16px;width:16px;margin:0 8px 0 0}.legend label:has(input:not(:checked)){color:var(--hive-muted)}section{display:grid;grid-template-columns:1fr 1fr;gap:0 18px}
figure{min-width:0;padding:18px}figcaption{font-size:17px;font-weight:650}figure p,.note{font-size:14px;color:var(--hive-muted)}figure svg{width:100%;display:block;font:14px var(--hive-font-sans);fill:var(--hive-muted)}nav{display:flex;flex-wrap:wrap;gap:10px 20px;margin:10px 0;font-size:15px}
.checks{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px;list-style:none;padding:0;margin:12px 0 0}.checks li{padding:12px;background:var(--hive-surface-subtle);border-radius:var(--hive-radius-sm)}.checks li.warn{background:var(--hive-warn-bg)}.checks b{display:block}.checks a{overflow-wrap:anywhere}
@media(max-width:800px){main{padding:0 10px 10px}header{max-width:calc(100% - 20px);margin:10px auto 18px}article,header,figure{padding:16px}section{grid-template-columns:1fr}}
@media screen and (max-width:800px){h1 span{display:block;font-size:20px}h2{font-size:18px}table,tbody{display:block}thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}tbody tr{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:12px 0;border-bottom:1px solid var(--hive-border-strong)}tbody th,td:last-child{grid-column:1/-1}tbody th,td{padding:3px;border:none;text-align:left}tbody th[data-label]::before{content:attr(data-label) "  ";font-weight:600}td[data-label]::before{content:attr(data-label);display:block;font-size:12px;color:var(--hive-muted)}td:last-child:not(.warn){display:none}tbody td.warn{padding:8px}}
@media print{body{background:white}header,header b{color:var(--hive-fg);background:white}header{max-width:none;margin:0 0 18px}figure,article{break-inside:avoid}main{padding:0}section{grid-template-columns:1fr 1fr}.scroll{overflow:visible}th,td{font-size:10px;padding:5px}}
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


def _figure(title, traces, xkey, ykey, caption, empty_label):
    series = [
        [(_number(r[xkey]), _number(r[ykey]) if r[ykey] != "" else None) for r in rows] for rows in traces
    ]
    xs = [x for line in series for x, _ in line]
    ys = [y for line in series for _, y in line if y is not None]
    if not ys:
        return (
            f"<figure><figcaption>{title}</figcaption><p>{escape(empty_label)}</p><p>{caption}</p></figure>"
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
        for x_val, y_val in line:
            if y_val is None:
                move = True
                continue
            px = 90 + (x_val - xmin) * 420 / (xmax - xmin) if xmax > xmin else 300
            py = 18 + (ymax - y_val) * 180 / (ymax - ymin)
            if move or xkey == "k_mean":
                dots.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.7"/>')
            points.append(f"{'M' if move else 'L'}{px:.2f},{py:.2f}")
            move = False
        svg.append(
            f'<g class="curve{i}"><path fill="none" {_stroke(i)} d="{"".join(points)}"/>'
            f'<g fill="{COLORS[i % len(COLORS)]}">{"".join(dots)}</g></g>'
        )
    return f"<figure><figcaption>{title}</figcaption>{''.join(svg)}</svg><p>{caption}</p></figure>"


def warning_text(code: str, lang: str = "en") -> str:
    """Return the localized warning description for `code`, normalizing aliases."""
    _, warnings, aliases = _load_locale(lang)
    canonical = aliases.get(code, code)
    return warnings.get(canonical, code)


def _lang_en(text: str, lang: str) -> str:
    """HTML-escape `text` and wrap it in `<span lang="en">` when `lang` is not English."""
    escaped = escape(text)
    return escaped if lang == "en" else f'<span lang="en">{escaped}</span>'


def _tag_en_terms(text: str, lang: str) -> str:
    """HTML-escape `text` and tag embedded English brand terms in non-English locales."""
    escaped = escape(text)
    if lang == "en":
        return escaped
    return escaped.replace("OpenMM", '<span lang="en">OpenMM</span>')


def _warnings(report, lang: str = "en"):
    return "<br>".join(escape(warning_text(key, lang)) for key in report["warnings"])


def _observable_ensemble(obs, runs):
    means = [_number(r["mean"]) for r in runs if r.get("mean") is not None]
    if "ensemble_mean" in obs:
        mean_val = obs["ensemble_mean"]
    else:
        mean_val = sum(means) / len(means) if means else None

    if "ensemble_sem" in obs:
        between_sem = obs["ensemble_sem"]
    elif len(means) >= 2:
        avg = sum(means) / len(means)
        var = sum((m - avg) ** 2 for m in means) / (len(means) - 1)
        between_sem = math.sqrt(var / len(means))
    else:
        between_sem = None

    if "within_chain_sem" in obs:
        within_sem = obs["within_chain_sem"]
    elif all(r.get("sem") is not None for r in runs):
        sems = [_number(r["sem"]) for r in runs]
        within_sem = math.hypot(*sems) / len(runs)
    else:
        within_sem = None

    return mean_val, between_sem, within_sem


def _observable_rows(observables, ui: dict[str, str] | None = None, lang: str = "en"):
    if ui is None:
        ui, _, _ = _load_locale(lang)
    rows = []
    obs_label = escape(ui["col_observable"], quote=True)
    start_label = escape(ui["start"], quote=True)
    retained_label = escape(ui["col_retained"], quote=True)
    mean_label = escape(ui["col_mean"], quote=True)
    notes_label = escape(ui["col_notes"], quote=True)
    between_sem_label = escape(ui["col_between_sem"], quote=True)
    within_sem_label = escape(ui["col_within_sem"], quote=True)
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
        mean_val, between_sem, within_sem = _observable_ensemble(obs, runs)
        neffs = [_number(r["n_eff"]) for r in runs if r.get("n_eff") is not None]
        warn_keys = []
        for src in [*runs, *([rep] if rep else [])]:
            for key in src.get("warnings") or []:
                if key not in warn_keys:
                    warn_keys.append(key)
        warn_html = _warnings({"warnings": warn_keys}, lang)
        rows.append(
            f'<tr role="row"><th scope="row" role="rowheader" data-label="{obs_label}">{_lang_en(str(name), lang)}</th>'
            f'<td role="cell" data-label="{start_label}">{start}</td>'
            f'<td role="cell" data-label="{retained_label}">{retained}</td>'
            f'<td role="cell" data-label="{mean_label}">{_fmt(mean_val)}</td>'
            f'<td role="cell" data-label="N_eff">{_fmt(min(neffs) if neffs else None)}</td>'
            f'<td role="cell" data-label="{between_sem_label}">{_fmt(between_sem)}</td>'
            f'<td role="cell" data-label="{within_sem_label}">{_fmt(within_sem)}</td>'
            f'<td role="cell" data-label="R̂">{rhat}</td>'
            f'<td role="cell" data-label="{notes_label}" class="{"warn" if warn_keys else ""}">{warn_html or "—"}</td></tr>'
        )
    return "".join(rows)


def _links(names):
    return " ".join(f'<a href="{escape(name, quote=True)}">{escape(name, quote=True)}</a>' for name in names)


def _check(path, seed, ui: dict[str, str], lang: str):
    seed_word = escape(ui["seed"])
    if not path.is_file():
        return f"<li>{seed_word} {seed} · {escape(ui['openmm_not_run'])}</li>"
    check = json.loads(path.read_text(encoding="utf-8"))
    force = _number(check["max_abs_force_error"])
    energy = _number(check["max_abs_energy_error"])
    if type(check["passed"]) is not bool or min(force, energy) < 0:
        raise ValueError("invalid OpenMM comparison")
    status, style = (ui["openmm_pass"], "") if check["passed"] else (ui["openmm_fail"], "warn")
    if check.get("reason") == "no_resolvable_interaction":
        status = ui["openmm_inconclusive"]
    max_word = _lang_en("max", lang)
    return (
        f'<li class="{style}"><b>{seed_word} {seed} · {escape(status)}</b>'
        f"{max_word} |ΔFᵢ| = {_fmt(force)}<br>{max_word} |ΔU| = {_fmt(energy)}<br>{_links([path.name])}</li>"
    )


def _qm_card(entry: dict, ui: dict[str, str]) -> str:
    fname = entry.get("file")
    if not is_safe_flat_filename(fname):
        raise ValueError(f"unsafe QM artifact filename: {fname!r}")
    tool = escape(str(entry.get("tool") or "qm"))
    method = str(entry.get("method") or "")
    basis = entry.get("basis")
    level = f"{method} / {basis}" if basis else method
    tags = []
    if entry.get("seed") is not None:
        tags.append(f"{escape(ui['seed'])} {int(entry['seed'])}")
    if entry.get("label"):
        tags.append(escape(str(entry["label"])))
    header = " · ".join([tool, *tags]) if tags else tool
    lines = []
    if level:
        lines.append(escape(level))
    summary = entry.get("summary")
    if isinstance(summary, dict):
        for key, value in list(summary.items())[:5]:
            if value is None:
                continue
            formatted = str(value).lower() if type(value) is bool else _fmt(value)
            lines.append(f"{escape(str(key))} = {escape(formatted)}")
    body = "<br>".join([*lines, _links([fname])])
    return f"<li><b>{header}</b>{body}</li>"


def _qm_section(directory: Path, ui: dict[str, str], lang: str) -> str:
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return ""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    qm_entries = manifest.get("qm_results")
    if not isinstance(qm_entries, list) or not qm_entries:
        return ""
    cards = "".join(_qm_card(entry, ui) for entry in qm_entries if isinstance(entry, dict))
    if not cards:
        return ""
    qm_ui = _QM_UI[lang]
    return (
        f"\n<article><h2>{escape(qm_ui['title'])}</h2>\n"
        f'<p class="note">{escape(qm_ui["note"])}</p>\n'
        f'<ul class="checks">{cards}</ul></article>'
    )


def _write_html(directory: Path, html: str, *, overwrite: bool) -> Path:
    output = directory / "index.html"
    if not overwrite:
        with output.open("x", encoding="utf-8") as f:
            f.write(html)
        return output
    if output.is_symlink():
        raise ValueError("refusing to overwrite symlink index.html")
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, prefix=".index-", suffix=".html", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(html)
        os.replace(tmp_path, output)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return output


def write_report(directory, *, lang: str = "en", overwrite: bool = False):
    """Read only generated CSV names and write a new index.html. Return its path."""
    ui, _, _ = _load_locale(lang)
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
    energy, order, spectra, table, legend, links, toggles, checks = [], [], [], [], [], [], [], []
    seed_label = escape(ui["seed"], quote=True)
    start_t0_label = escape(ui["col_start_t0"], quote=True)
    retained_label = escape(ui["col_retained"], quote=True)
    mean_label = escape(ui["col_mean"], quote=True)
    notes_label = escape(ui["col_notes"], quote=True)
    for i, run in enumerate(runs_data):
        if not re.fullmatch(r"seed-[0-9]+\.csv", run["file"]):
            raise ValueError("invalid seed CSV name")
        name, seed = run["file"][:-4], run["file"][5:-4]
        run["warnings"] = [*run["warnings"], *run_problems(directory / f"{name}.json")]
        checks.append(_check(directory / f"{name}-openmm.json", seed, ui, lang))
        energy.append(_csv(directory / run["file"]))
        order.append(_csv(directory / f"{name}-order.csv"))
        spectra.append(_csv(directory / f"{name}-sk.csv"))
        cells = "".join(
            f'<td role="cell" data-label="{label}">{_fmt(run[k])}</td>'
            for k, label in zip(("mean", "g", "n_eff", "sem"), (mean_label, "g", "N_eff", "SEM"))
        )
        table.append(
            f'<tr role="row"><th scope="row" role="rowheader" data-label="{seed_label}">{seed}</th>'
            f'<td role="cell" data-label="{start_t0_label}">{int(run["t0_step"])}</td>'
            f'<td role="cell" data-label="{retained_label}">{int(run["retained"])}/{int(run["n"])}</td>{cells}'
            f'<td role="cell" data-label="{notes_label}" class="{"warn" if run["warnings"] else ""}">{_warnings(run, lang) or "—"}</td></tr>'
        )
        toggles.append(f"main:has(#run{i}:not(:checked)) .curve{i}{{display:none}}")
        legend.append(
            f'<label><input id="run{i}" type="checkbox" checked>'
            f'<svg width="42" height="12" aria-hidden="true">'
            f'<path d="M0 5 H38" {_stroke(i)}/></svg> {escape(ui["seed"])} {seed}</label>'
        )
        files = [name + ext for ext in (".csv", "-order.csv", "-sk.csv", ".xyz.gz", ".gsd", ".json")]
        links.append(f'<nav aria-label="{seed_label} {seed}">{_links(files)}</nav>')

    meta = order[0][0]
    dim = int(meta["dimensions"])
    label, metric = ("⟨|ψ₆|⟩", "mean_abs_psi6") if dim == 2 else ("⟨q₆⟩", "mean_q6")
    fractions = [_number(row["qualified_fraction"]) for trace in order for row in trace]
    rhat = (
        f"R̂ <b>{_fmt(rep['rhat'])}</b> · {escape(ui['common_start'])} {int(rep['common_start_step'])}"
        if rep
        else f"R̂ — {escape(ui['one_run'])}"
    )
    alert = f'<p class="warn">{_warnings(rep, lang)}</p>' if rep and rep["warnings"] else ""
    bundle_alert = f'<p class="warn">{_warnings(data, lang)}</p>' if data.get("warnings") else ""
    window = escape(ui["window_auto"] if data["detect"] else ui["window_manual"])
    sk_start = data.get("sk_start_step")
    sk_unit = _lang_en("rad / model length", lang)
    if sk_start is not None:
        sk_mode = data.get("sk_window_mode") or "auto"
        mode_text = escape(ui["sk_auto"] if sk_mode == "auto" else ui["sk_manual"])
        frames_text = (
            f" · {int(spectra[0][0]['frames'])} {escape(ui['frames'])}" if "frames" in spectra[0][0] else ""
        )
        sk_caption = f"k · {sk_unit} &nbsp; / &nbsp; {_lang_en('step', lang)} ≥ {int(sk_start)} ({mode_text}){frames_text}, k ≠ 0"
    else:
        sk_caption = f"k · {sk_unit} &nbsp; / &nbsp; {escape(ui['sk_caption_full'])}"
    obs_section = ""
    observables = data.get("observables")
    if isinstance(observables, dict) and observables:
        obs_rows = _observable_rows(observables, ui, lang)
        if obs_rows:
            obs_section = (
                f"<h3>{escape(ui['multi_observable_summary'])}</h3>"
                f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(ui["multi_observable_diagnostics"], quote=True)}">'
                f'<table role="table"><caption>{escape(ui["multi_observable_summary"])}</caption>'
                f'<thead role="rowgroup"><tr role="row">'
                f'<th scope="col" role="columnheader">{escape(ui["col_observable"])}</th>'
                f'<th scope="col" role="columnheader">{escape(ui["common_start"])}</th>'
                f'<th scope="col" role="columnheader">{escape(ui["col_retained"])}</th>'
                f'<th scope="col" role="columnheader">{escape(ui["col_mean"])}</th>'
                f'<th scope="col" role="columnheader">N<sub>eff</sub></th>'
                f'<th scope="col" role="columnheader">{escape(ui["col_between_sem"])}</th>'
                f'<th scope="col" role="columnheader">{escape(ui["col_within_sem"])}</th>'
                f'<th scope="col" role="columnheader">R̂</th>'
                f'<th scope="col" role="columnheader">{escape(ui["col_notes"])}</th></tr></thead>'
                f'<tbody role="rowgroup">{obs_rows}</tbody></table></div>'
            )
    primary_col = _lang_en(data["column"], lang)
    diag_heading = (
        escape(ui["multi_observable_diagnostics"])
        if obs_section
        else f"{escape(ui['sampling_diagnostics'])} · {primary_col}"
    )
    step_word = escape(ui["step"])
    figures = [
        _figure(
            escape(ui["potential_energy"]),
            energy,
            "step",
            "potential_energy",
            f"{step_word} &nbsp; / &nbsp; {escape(ui['fig_full_run'])}",
            ui["no_qualifying_sites"],
        ),
        _figure(
            escape(ui["fig_potential_energy_half_title"]),
            [r[len(r) // 2 :] for r in energy],
            "step",
            "potential_energy",
            f"{step_word} &nbsp; / &nbsp; {escape(ui['fig_independent_scale'])}",
            ui["no_qualifying_sites"],
        ),
        _figure(
            escape(ui["fig_sk_title"]),
            spectra,
            "k_mean",
            "s_k",
            sk_caption,
            ui["no_qualifying_sites"],
        ),
        _figure(
            f"{escape(ui['fig_local_order_title'])} {label}",
            order,
            "step",
            metric,
            f"{step_word} &nbsp; / &nbsp; {escape(ui['neighbors'])} ≥ {int(meta['min_neighbors'])}, "
            f"r &lt; {_fmt(meta['cutoff'])}<br>{escape(ui['eligible_fraction'])} "
            f"{min(fractions):.1%} – {max(fractions):.1%}",
            ui["no_qualifying_sites"],
        ),
    ]
    common = _links(
        ["config.yml", "diagnostics.json", "manifest.json", "ro-crate-metadata.json", "SHA256SUMS.txt"]
    )
    qm_section = _qm_section(directory, ui, lang)
    tokens_css = _report_tokens_css()
    html = f"""<!doctype html>
<html lang="{lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Particle/Dance · {escape(ui["page_title"])}</title><style>{tokens_css}{STYLE}@media screen{{{"".join(toggles)}}}</style></head>
<body data-theme="light"><header><b>{_lang_en("Particle/Dance", lang)} &nbsp; / &nbsp; {escape(ui["eyebrow"])}</b><h1>{escape(ui["heading"])}</h1>
<p>{dim}D &nbsp; · &nbsp; {int(meta["particles"]):,} {escape(ui["particles_label"])} &nbsp; · &nbsp; {len(energy)} {escape(ui["runs_label"])}
 &nbsp; · &nbsp; {len(order[0])} {escape(ui["frames_per_run"])} &nbsp; · &nbsp; {escape(ui["model_units"])}</p></header>
<main><article><h2>{diag_heading}</h2><p>{rhat} &nbsp; · &nbsp; {window}</p>{alert}{bundle_alert}
<div class="scroll" tabindex="0" role="region" aria-label="{escape(ui["sampling_diagnostics"], quote=True)}">
<table role="table"><caption>{escape(ui["sampling_diagnostics"])}</caption><thead role="rowgroup"><tr role="row"><th scope="col" role="columnheader">{escape(ui["seed"])}</th><th scope="col" role="columnheader">{escape(ui["col_start_t0"])}</th><th scope="col" role="columnheader">{escape(ui["col_retained"])}</th><th scope="col" role="columnheader">{escape(ui["col_mean"])}</th>
<th scope="col" role="columnheader">g</th><th scope="col" role="columnheader">N<sub>eff</sub></th><th scope="col" role="columnheader">SEM</th><th scope="col" role="columnheader">{escape(ui["col_notes"])}</th></tr></thead>
<tbody role="rowgroup">{"".join(table)}</tbody></table></div>{obs_section}
<p class="note">{escape(ui["diagnostics_note"])}</p></article>
<fieldset class="legend"><legend>{escape(ui["observables_aria"])}</legend>{"".join(legend)}</fieldset><section aria-label="{escape(ui["observables_aria"], quote=True)}">{"".join(figures)}</section>
<article><h2>{_tag_en_terms(ui["openmm_title"], lang)}</h2>
<p class="note">{escape(ui["openmm_note"])}</p>
<ul class="checks">{"".join(checks)}</ul></article>{qm_section}
<article><h2>{escape(ui["provenance_title"])}</h2>
<p>{escape(ui["provenance_note"])}</p>
<nav aria-label="{escape(ui["experiment_files_aria"], quote=True)}">{common}</nav>{"".join(links)}</article></main></body></html>"""
    return _write_html(directory, html, overwrite=overwrite)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="research output directory containing diagnostics.json")
    parser.add_argument(
        "--lang",
        choices=SUPPORTED_LOCALES,
        default="en",
        help="report language (default: en)",
    )
    args = parser.parse_args()
    print(write_report(args.directory, lang=args.lang))


if __name__ == "__main__":
    main()
