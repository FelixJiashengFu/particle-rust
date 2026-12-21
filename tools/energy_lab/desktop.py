"""Local CSV picker and study parameters for the optional Tk desktop interface."""

from __future__ import annotations

import tkinter as tk
import webbrowser
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, font, messagebox, ttk
from typing import Any

from energy_lab.cli import MODES, study

_TABS = {
    "hydrogen": "Electrolysis · 电解制氢",
    "her": "H adsorption · 氢吸附",
    "battery": "Cycle life · 电池寿命",
    "transport": "Transport · 电荷输运",
}


def _suggest(parent: Path, stem: str) -> Path:
    name = f"{stem or 'energy'}-report"
    path = parent / name
    suffix = 2
    while path.exists() or path.is_symlink():
        path = parent / f"{name}-{suffix}"
        suffix += 1
    return path


def _options(mode: str, fields: dict[str, str], project: bool) -> dict[str, Any]:
    try:
        if mode == "hydrogen":
            return {"cells": int(fields["cells"])}
        if mode == "battery":
            return {"eol_pct": float(fields["eol"]), "project": project}
        if mode == "transport":
            return {"start": float(fields["start"]), "stop": float(fields["stop"])}
    except ValueError as exc:
        raise ValueError("Check numeric parameters · 请检查本页数值参数") from exc
    return {}


class _Window:
    def __init__(self, root: tk.Tk, pool: ThreadPoolExecutor) -> None:
        self.root, self.pool = root, pool
        self.root.title("Particle/Dance  ·  Energy Lab")
        self.root.columnconfigure(0, weight=1)
        family = font.nametofont("TkDefaultFont").actual("family")
        banner = tk.Frame(self.root, bg="#123541", padx=22, pady=16)
        banner.grid(sticky="ew")
        tk.Label(banner, text="Energy Lab", font=(family, 18, "bold"), fg="white", bg="#123541").pack(
            side="left"
        )
        tk.Label(banner, text="Particle/Dance   /   离线分析", fg="#a8e3d2", bg="#123541").pack(side="right")
        panel = ttk.Frame(self.root, padding=20)
        panel.grid(sticky="ew")
        panel.columnconfigure(0, weight=1)
        self.tabs = ttk.Notebook(panel)
        self.tabs.grid(sticky="ew", columnspan=2)
        self.fields: dict[str, tk.StringVar] = {}
        self.project = tk.BooleanVar()
        self.synthetic = tk.BooleanVar()
        self.language = tk.StringVar(value="en")
        self.source, self.output, self.status = tk.StringVar(), tk.StringVar(), tk.StringVar()

        self.add_modes()
        for row, (label, var, button, command) in enumerate(
            [
                ("Input CSV · 输入文件", self.source, "Browse 浏览", self.choose_source),
                ("New report folder · 新报告目录", self.output, "Location 位置", self.choose_parent),
            ]
        ):
            ttk.Label(panel, text=label).grid(row=row * 2 + 1, column=0, sticky="w", pady=(14, 4))
            ttk.Entry(panel, textvariable=var, width=56).grid(row=row * 2 + 2, column=0, sticky="ew")
            ttk.Button(panel, text=button, command=command).grid(row=row * 2 + 2, column=1, padx=(8, 0))

        controls = ttk.Frame(panel)
        controls.grid(row=5, columnspan=2, sticky="ew", pady=16)
        ttk.Checkbutton(controls, text="Synthetic data 合成数据", variable=self.synthetic).pack(side="left")
        for text, code in (("中文", "zh"), ("English", "en")):
            ttk.Radiobutton(controls, text=text, value=code, variable=self.language).pack(
                side="right", padx=4
            )
        ttk.Label(controls, text="Report 报告").pack(side="right", padx=10)
        ttk.Separator(panel).grid(row=6, columnspan=2, sticky="ew")
        ttk.Label(panel, textvariable=self.status, wraplength=415).grid(
            row=7, column=0, sticky="w", pady=(14, 0)
        )

        self.run = ttk.Button(panel, text="Analyze  ·  开始分析", command=self.analyze, padding=(12, 7))
        self.run.grid(row=7, column=1, sticky="e", pady=(14, 0))
        self.root.update_idletasks()
        self.root.minsize(self.root.winfo_reqwidth(), self.root.winfo_reqheight())
        self.root.resizable(True, False)

    def field(self, frame: ttk.Frame, key: str, label: str, default: str) -> None:
        self.fields[key] = tk.StringVar(value=default)
        ttk.Label(frame, text=label).pack(side="left")
        ttk.Entry(frame, textvariable=self.fields[key], width=7).pack(side="left", padx=(7, 16))

    def add_modes(self) -> None:
        for mode, title in _TABS.items():
            page = ttk.Frame(self.tabs, padding=12)
            self.tabs.add(page, text=title)
            model = MODES[mode][0]
            info = "CSV  ·  " + ", ".join(model.REQUIRED)
            if model.OPTIONAL:
                info += "\nOptional 可选  ·  " + ", ".join(model.OPTIONAL)
            ttk.Label(page, text=info, wraplength=545, foreground="#315964").pack(anchor="w")
            params = ttk.Frame(page)
            params.pack(anchor="w", pady=(10, 0))
            if mode == "hydrogen":
                self.field(params, "cells", "Cells in series 串联电解槽数", "1")
            elif mode == "battery":
                self.field(params, "eol", "Retention 容量阈值 (%)", "80")
                ttk.Checkbutton(params, text="Linear projection 线性外推", variable=self.project).pack(
                    side="left"
                )
            elif mode == "transport":
                self.field(params, "start", "First lag 起始滞后时间", "")
                self.field(params, "stop", "Last lag 结束滞后时间", "")
            else:
                ttk.Label(params, text="0 V vs RHE  ·  Energies in eV  ·  能量单位 eV").pack()

    def choose_source(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("UTF-8 CSV", "*.csv"), ("All", "*")])
        if path:
            src = Path(path)
            self.source.set(str(src))
            self.output.set(str(_suggest(src.parent, src.stem)))
            self.synthetic.set(False)
            self.status.set("")

    def choose_parent(self) -> None:
        parent = filedialog.askdirectory(
            parent=self.root, mustexist=True, title="Report location · 报告保存位置"
        )
        if parent:
            self.output.set(str(_suggest(Path(parent), Path(self.source.get()).stem)))

    def finish(self, task: Future[dict[str, Any]], out: Path) -> None:
        if not task.done():
            self.root.after(100, self.finish, task, out)
            return
        self.run.state(["!disabled"])
        try:
            task.result()
        except Exception as exc:
            self.status.set("")
            messagebox.showerror("Analysis failed · 分析失败", str(exc), parent=self.root)
            return
        report = out / "index.html"
        self.status.set(f"Saved 已保存  ·  {out.name[:30]} / index.html")
        try:
            opened = webbrowser.open(report.as_uri())
        except (OSError, webbrowser.Error):
            opened = False
        if not opened:
            messagebox.showinfo("Open report · 请手动打开报告", str(report), parent=self.root)

    def analyze(self) -> None:
        try:
            src = Path(self.source.get().strip()).expanduser()
            out = Path(self.output.get().strip()).expanduser().absolute()
            if not src.is_file():
                raise ValueError("Choose an input CSV · 请选择 CSV 文件")
            if out.exists() or out.is_symlink():
                raise ValueError("Choose a new folder · 请指定尚不存在的报告目录")
            mode = tuple(_TABS)[self.tabs.index("current")]
            options = _options(mode, {key: var.get() for key, var in self.fields.items()}, self.project.get())
        except (ValueError, OSError, RuntimeError) as exc:
            messagebox.showerror("Check inputs · 检查输入", str(exc), parent=self.root)
            return
        self.run.state(["disabled"])
        self.status.set("Analyzing locally… 本地分析中…")
        task = self.pool.submit(
            study, mode, src, out, lang=self.language.get(), synthetic=self.synthetic.get(), **options
        )
        self.root.after(100, self.finish, task, out)


def launch() -> None:
    """Open the desktop window. Only a click on Analyze starts a study."""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError(f"Cannot open Tk desktop. Use the command line instead. {exc}") from exc
    with ThreadPoolExecutor(max_workers=1) as pool:
        _Window(root, pool)
        root.mainloop()
