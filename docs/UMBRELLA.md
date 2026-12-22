# 从伞形采样到自由能 · Umbrella sampling and free energy

[二维自由能与代表构象 · 2D landscapes and representative frames](LANDSCAPE.md) · v0.16.0 · MDAnalysis + MDTraj

**问题**　多个谐和约束窗口是否能重建同一温度、同一底层势能下的一维平衡自由能？先看相邻窗口的重叠和低采样区，再比较两种算法以及独立重复。普通无偏轨迹不能靠事后填写弹簧常数变成伞形采样数据。

**Scope.** One nonperiodic collective variable (CV), a common temperature and Hamiltonian, and one static harmonic umbrella per window. The native Rust solver works offline without Python. Optional tools generate and validate examples or read external files. The normal GPU simulator does not apply these restraints. Periodic torsions, time-dependent bias, temperature exchange and multiple simultaneous biased CVs require other estimators.

## Studio · 自由能工作区

Open **Workbench → Presets → Free Energy** or press **Ctrl+Shift+U** (**⇧⌘U** on macOS). Both samples are embedded, with the original OpenMM CSV and matching metadata. Studio reruns WHAM on opening each one. The small UI samples have 2,000 and 1,200 frames per window. The longer validation runs below are separate. Importing a CSV takes a private local snapshot. Export includes that snapshot, its metadata if present, checksums and any completed comparisons. A changed setting disables export until the displayed results match.

在工作台的预设页打开 **自由能**。两个内置示例都不需要 Python。内置数据每个窗口分别有 2,000 和 1,200 个样本，下方的验证实验使用了更长的轨迹。表格中的弹簧常数以 kBT 为能量单位。输入数据没有配套 JSON 时，坐标默认标为约化单位，可切换。选择区间查看自由能差，检查每箱样本和窗口重叠后再导出。界面里的 95% 区间是逐箱区间，改变比较基准不会重新估计区间。

### Optional tools · 可选科研工具

In the extracted release folder or source root, use a dedicated Python 3.12 environment. The installation step needs internet access. Select that environment’s **python.exe** or **bin/python** in **Sampling & validation**, choose **Check environment** and select an output folder. `HIVE_GUI_PYTHON` can prefill the full interpreter path. Studio never installs packages automatically. It runs installed modules in isolated mode when requested. Each analysis uses a fresh folder with a log. Cancelling the Python driver during a study may leave its current native solve to finish.

解压后在发行包根目录选择以下一套命令，安装一次即可。进入“采样与验证”，浏览选择对应的 Python 解释器，检查环境后指定输出目录。所有科研任务均可从下拉菜单启动。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[umbrella]"
```

**macOS / Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install ".[umbrella]"
```

| Task | GUI result |
| --- | --- |
| OpenMM double well / confined LJ pair | Generate 13 windows, including the optional half timestep for the pair. Auto-load the generated CSV. |
| PLUMED | Read a manifest and existing COLVAR files. Check units, time grid and optional bias column. |
| MDAnalysis | Export the minimum-image distance and a validation record for two HIVE particle IDs. |
| PyMBAR | Compare the current CSV and grid. Optional thresholds are evaluated over all occupied bins. Failed comparisons remain visible. |
| Thinning | Estimate g, save thinned CSV and automatically rerun WHAM on that grid. Compare the thinned set separately. |
| Analytic benchmark | Check a matching OpenMM example with its original metadata. This needs the native profile and matching source. |
| Study | Run all four validation cases or one case, optionally using a previous study directory. Inspect each case and load its CSV. |

## 快速开始 · Run from a source checkout

Use Python 3.12 in an activated virtual environment for the optional tools. The current branch adds the `umbrella` subcommand to the source binary. On Windows append `.exe` to the binary path. Choose new output paths for each run.

```sh
cargo build --release --locked -p hive-app
python -m pip install -e ".[umbrella]"
particle-umbrella-study --binary target/release/particle-hive-rs --out study
```

Open `study/well/index.html` and `study/pair/index.html`. The [driver](../tools/umbrella_study.py) also computes a second double-well seed and a matched-duration 1 fs pair simulation. Add `--case well` for one case, or `--saved study --out replay` in place of `--out study` to reuse the original CSVs and sidecars. `study.json` links the run to its executable and data via SHA-256. Inspect the individual reports even when the regression checks pass.

打开离线报告可以切换中英文、查看各箱样本数、比较两点的 ΔF。四组计算包含双阱的两个种子，以及双粒子的两种步长。想用自己的数据，只要准备下述五列 CSV，即可单独运行原生命令。Python 工具安装在可选的 `umbrella` 依赖组里。

### 分步复算 · Individual commands

```sh
particle-windows openmm --seed 1729 --samples 10000 --equil-steps 10000 --stride 100 --output well.csv
target/release/particle-hive-rs umbrella well.csv --min -2 --max 2 --bins 80 --unit nm --bootstrap 200 --block-size 20 --seed 42 --out well
particle-mbar well.csv --min -2 --max 2 --bins 80 --native well/profile.json --max-rmse 0.05 --max-tv 0.02 --output mbar.json
particle-umbrella-benchmark well/profile.json well.csv.json --output analytic.json
```

For the confined pair use `particle-windows dimer --samples 5000 --output pair.csv` and `--min 0.2 --max 1.5 --bins 130` in both analyses. Add `--half-step` to the sampler for 1 fs. The last command above is specific to these OpenMM examples. It checks provenance and applies 32-point Gauss–Legendre quadrature to each bin, splitting integration at the wall when needed.

## 数据格式 · Input contract

```csv
window,step,cv,center,kappa
w00,100,0.337,0.30,400
w00,200,0.344,0.30,400
w01,100,0.343,0.35,400
w01,200,0.372,0.35,400
```

These four illustrative rows show syntax only. Use real production data after equilibration. The reduced bias is **Bᵢ(x) = κᵢ(x − cᵢ)² / 2**. Divide molar spring constants by RT in the matching energy unit before direct CSV input. Coordinates and centers share a unit. For a rescaling x′ = a x, use κ′ = κ/a². `--unit nm|angstrom|1|reduced` labels the coordinate without conversion.

- Plain UTF-8, exact header, no BOM, quoting or blank rows. Use labels matching `[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}`. Windows appear once each in increasing center order. Each needs ≥2 observations on a strictly increasing uniform unsigned step grid. Finite CV and center, constant positive reduced κ.
- Limits are 64 MiB, 1,000,000 observations, 2–256 windows and 2–16,384 equal bins. Specify bounds containing **all** samples. Interior edges go to the bin on their right. The last edge is inclusive.
- A companion `<input>.json`, if present, must match the CSV digest, declared unit and positive temperature. When provided, `kappa_unit` must read `kBT / cv_unit^2`. Generated metadata records seeds, engine, grid or source files. Keep both files together. File identity cannot establish physical provenance.

换算长度单位时要同时调整坐标和弹簧常数。例如把 nm 换成 Å，坐标放大 10 倍，弹簧常数数值应除以 100。导入时拒绝范围外样本、非均匀步长、变化的约束以及断开的窗口组。不要为改善重叠而任意扩大分箱。

### PLUMED COLVAR

Use [PLUMED RESTRAINT](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_s_t_r_a_i_n_t.html) with one scalar ARG, fixed AT and KAPPA, zero SLOPE. Save a [PRINT](https://www.plumed.org/doc-v2.10/user-doc/html/_p_r_i_n_t.html) table with a named time, CV and preferably the single bias energy column. Run `particle-windows plumed manifest.json --output imported.csv`. The importer reads files, without executing PLUMED.

```json
{
  "cv": "d", "cv_unit": "nm", "time_unit": "ps", "dt": 0.002,
  "temperature_k": 300, "energy_unit": "kJ/mol",
  "bias": "restraint.bias", "discard": 50,
  "windows": [
    {"label": "w0", "file": "win0/COLVAR", "center": 0.30, "kappa": 1000},
    {"label": "w1", "file": "win1/COLVAR", "center": 0.35, "kappa": 1000}
  ]
}
```

A header may read `#! FIELDS time d restraint.bias`. Paths must be relative to and inside the manifest directory. `dt` is the MD step in ps or fs, matching the printed time unit. `discard` drops initial **data rows per window**. With a named `bias`, the converter checks the reported energy against the stated spring, allowing six-decimal print rounding. Omit that field only if no check is possible. Choose nm, angstrom or 1 and kJ/mol, kcal/mol or kBT. The converter reduces κ using the stated temperature. Never mix distance units across windows.

### HIVE 轨迹 · Trajectory distance

```sh
particle-distance docs/phase-gallery/frames/silicon-cycle.xyz.gz --ids 1 2 --nm-per-unit 0.1 --ps-per-unit 1 --output COLVAR
```

The scales in this archived three-frame smoke check are illustrative. Supply your actual conversion factors. Fixed orthorhombic HIVE films and bulk cells are supported. IDs follow the particles even if rows move. Minimum-image distances are checked frame by frame against [MDAnalysis calc_bonds](https://docs.mdanalysis.org/stable/documentation_pages/lib/distances.html#MDAnalysis.lib.distances.calc_bonds). `COLVAR` contains time in ps and distance d in nm. `COLVAR.json` records the inferred time step, ID mapping, scale, tolerance and largest discrepancy. Time must agree with Step × dt from origin zero. Use inclusive `--start-step` and `--stop-step` to select uniform frames. This only measures a distance. Only pass actual restrained ensembles to WHAM.

## 判读 · Interpretation

[Native WHAM](../crates/hive-analytics/src/umbrella.rs) iterates in log space using the histogram H, sample counts N, bin centers xⱼ and normalized probability masses P. The fixed point obeys

```text
Pⱼ ∝ Σᵢ Hᵢⱼ / Σᵢ Nᵢ exp(fᵢ − Bᵢ(xⱼ))
fᵢ = −ln Σⱼ Pⱼ exp(−Bᵢ(xⱼ))
Fⱼ / kBT = −ln(Pⱼ / Pmax)
```

- `profile.json`, `profile.csv`, `overlap.csv`, `index.html` and `SHA256SUMS.txt` form the native report. Empty bins have null F. No interpolation spans gaps. Counts are raw samples. Adjacent overlap sums the minima of two normalized histograms. A disconnected graph stops the calculation. Overlap below 0.10, an internal gap, or a minimum supported by fewer than 20 samples or two windows triggers a review flag. These are screening rules.
- The default solver stops at a maximum absolute offset change of 10⁻⁹ within 20,000 iterations. A small residual alone can conceal large errors. Compare bin widths and independent replicas. See [Zhu & Hummer](https://pmc.ncbi.nlm.nih.gov/articles/PMC3271861/) and [GROMACS WHAM guidance](https://manual.gromacs.org/current/onlinehelp/gmx-wham.html).
- Optional bootstrap draws consecutive circular blocks independently within each window, preserving sample counts and solving WHAM again. Use 50–1000 replicates and at least four blocks per window. Choose block length in retained frames above relevant correlation scales and test sensitivity. Align replicate profiles to the original modal bin or, when weak, the highest raw-count bin. The reference is fixed at its original F. Report 2.5% and 97.5% pointwise percentiles only with ≥90% valid replicates for that bin. Selecting a different comparison point changes ΔF alone. These intervals cannot rule out unseen states.
- [PyMBAR](https://pymbar.readthedocs.io/en/stable/mbar.html) evaluates bias energies at sample positions. Only the final display uses bins. The common reduced energy cancels. Comparison requires the identical CSV hash, windows, grid and counts. Global RMSE uses all occupied bins after independently zeroing the minima. Total variation is half the sum of absolute mass differences. The separate Kish ESS ≥20 check aligns offsets and reports retained mass without changing pass/fail. Kish ESS diagnoses weight concentration, not time correlation.
- PyMBAR expects independent samples. For a numerical comparison on the same correlated data, the default omits asymptotic errors. For a thinning check, run `particle-mbar well.csv --min -2 --max 2 --bins 80 --decorrelate thin.csv --output thin.json`. Then rerun native WHAM on `thin.csv` and compare this same thinned file. The stride is ceil(g) per CV trace, requiring ≥8 nonconstant values. Only use `--assume-independent` on independently justified data. Errors assume independent retained samples and use the [MBAR covariance](https://doi.org/10.1063/1.2978177). Windows × retained samples is limited to 8 million.

## 参考实验 · Reference measurements

Windows, OpenMM 8.6.1 [Reference, LangevinMiddleIntegrator](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.LangevinMiddleIntegrator.html), 300 K, PyMBAR 4.0.3. Each run used 13 windows, 200 bootstrap replicates of 20-frame blocks, seed 42. The comparison thresholds are software regression checks. Reported precision reflects this local run.

| System | Samples | Analytic RMSE, kBT | WHAM vs MBAR RMSE, kBT | Total variation | Binned barrier, kBT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Double well, seed 1729 | 130,000 | 0.02516 | 0.02950 | 0.000898 | 2.96567 |
| Double well, seed 7559 | 130,000 | 0.02877 | 0.03986 | 0.001056 | 2.99566 |
| Confined LJ pair, 2 fs | 65,000 | 0.04380 | 0.00766 | 0.000773 | — |
| Confined LJ pair, 1 fs | 65,000 | 0.05259 | 0.00891 | 0.001097 | — |

For x in nm, the double well is 3(x² − 1)² in kBT. The continuous barrier is 3. The bin-integrated comparison averages the nearest bins at 0 and each well, giving **2.98503 kBT**. The pair uses a [custom radial potential](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomBondForce.html) with σ = 0.34 nm, ε = 2 kBT and a shared wall of 500 max(0, r − 1.10)² in kBT for r in nm. The radial free energy includes **−2 ln(r/nm)** from the shell volume. WHAM removes the window springs only. The two timesteps use matched durations and sampling intervals, not independent replicas. Neither case establishes a binding free energy or validates a material.

The analytic comparison fits one additive offset across every core bin (|x| ≤ 1.20 nm or 0.35 ≤ r ≤ 1.10 nm). All core bins must be populated. Limits are 0.25 kBT analytic RMSE and 0.4 kBT barrier error. The all-bin algorithm check uses 0.05 kBT RMSE and 0.02 total variation. Unsupported tails can dominate this second check.

**保留失败对照。** 初版自由双粒子模型在无限空间的无偏径向分布无法归一化。2 fs 测试中，1.315 nm 分箱只有一个样本，WHAM 却给出约 12% 的概率。原始全区间 WHAM 与 MBAR 的 RMSE 为 0.31756 kBT，总变差 0.03909，两项都超限。加共同外壁改变了物理模型，让径向分布可以归一化。新结果只描述受限体系，不可用于推断标准态结合自由能。
