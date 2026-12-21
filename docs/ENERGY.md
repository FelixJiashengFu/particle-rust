# Energy Lab · 制氢与电池研究

Energy Lab reads local CSV files and creates self-contained, bilingual reports. Start with the question and choose the evidence you have. The four modes preserve separate units and assumptions.

用 Python 3.12 或更新版本在仓库根目录运行 `python tools/energy.py gui`，选择 CSV、分析模式和空闲的输出路径。窗口需要 Tk，命令行只用标准库。报告可以离线打开，切换中英文、筛选图中条件、查看采样点。示例均为合成数据。请先复制模板，再填入自己的数据。保留采样顺序、原始单位、测量条件和独立重复编号。

| Question · 研究问题 | Evidence · 输入 | Results · 输出 |
| --- | --- | --- |
| [How much H₂ was recovered? · 电解制氢](energy-hydrogen.md) | [Time, current, total stack voltage, optional collected gas](../tools/examples/energy/hydrogen.csv) | 理论与实测氢量、表观法拉第效率、直流电耗、组间比较。气量缺失时仅报告理论值和电学量。 |
| [Which sites are near thermoneutral? · 析氢位点](energy-her.md) | [External slab, slab + H, H₂ energies and corrections in eV](../tools/examples/energy/her.csv) | 同一参考下估计吸附自由能 ΔG，检查误差范围对位点排序的影响。需自行提供 DFT 数据，不能直接推算速率。 |
| [When did capacity cross a limit? · 电池寿命](energy-battery.md) | [Cell ID, cycle and discharge Ah, optional charge Ah](../tools/examples/energy/battery.csv) | 容量保持率、库仑效率、首次越线、右删失、同组生存曲线。默认阈值为初次记录的 80%，外推默认关闭。 |
| [How robust is a charge-transport fit? · 离子输运](energy-transport.md) | [Native charge-transport CSV](../tools/examples/energy/transport.csv) from [presets 15–16](ELECTROLYTE-PRESETS.md) | 按约化时延拟合集体项与自项，比较截短窗口前后的斜率。示例窗口为 1 到 4。 |

## Run offline

Use Python 3.12+ from a checkout containing these tools. The desktop picker uses Tk. The CLI uses the standard library. The installed Python package also exposes `particle-energy`. Each command writes a **new** directory.

```sh
python tools/energy.py gui
python tools/energy.py hydrogen tools/examples/energy/hydrogen.csv --cells 1 --out out/h2
python tools/energy.py her tools/examples/energy/her.csv --out out/sites
python tools/energy.py battery tools/examples/energy/battery.csv --eol-pct 80 --out out/cycling --lang zh
python tools/energy.py transport tools/examples/energy/transport.csv --start 1 --stop 4 --out out/ions
python tools/energy.py verify out/cycling --source tools/examples/energy/battery.csv
```

Input is UTF-8 CSV (optional BOM), up to 32 MiB and 200,000 observations. Column order is flexible. Duplicate, unknown or missing required headers, incomplete rows and invalid values are rejected. Empty optional fields stay missing. Use `--synthetic` for your own simulated test cases. The unchanged examples are recognized by content.

- Open `index.html` locally. Switch language and chart metrics, filter a condition and hover over observations. Tables retain all conditions. For large comparisons the plot shows the first 32 traces or 24 adsorption sites within the selection.
- `summary.csv` has one row per run, site, cell or fit. `conditions.csv` holds group statistics or single-trajectory metadata. Formula-like labels are prefixed with an apostrophe in the exported spreadsheets.
- `results.json` contains the full numeric series where applicable, the parameters, warnings, input filename and SHA-256. The HTML embeds these results too. Treat both as sensitive if they contain unpublished measurements.
- `SHA256SUMS.txt` covers all four outputs. Keep the original CSV and a trusted copy of the checksums. Verification detects changes relative to those hashes. It does not establish authorship.

## Choosing claims · 结果边界

A collecting vessel, a slab calculation, a battery cycler and a particle simulation measure different things. Report them separately. Cell chemistry, temperature, gas calibration, reference electrodes, force-field suitability and sampling windows need independent checks. A near-zero adsorption energy is a screening descriptor. Reduced bead motion cannot establish a hydrogen generation rate or a cycle count.

固定相互作用的粒子模型适合比较配位与输运。水分解涉及电子转移和成键变化，寿命还受循环工况及多种老化过程影响。不要把某个电解液模型的短时输运斜率当作电池寿命，也不要把理论产氢量标成实测值。若要比较材料，应固定测试协议，记录重复样本，并用独立数据复核。

## Checks beyond the synthetic examples

- **Battery arithmetic.** A retrospective check used 168 discharge records from B0005 in the [NASA Ames collection](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/). The [pinned public mirror](https://github.com/changyeon99/Battery-Data-Set/blob/5301bd7e469dc8a1320b55719629571f2c02b6fc/B0005.mat) was used because the original archive was unavailable. The mirror was not independently matched to the archive. Numbering only discharges from 1, the first capacity was 1.85649 Ah. The first reading at or below 80% of that value was 101. Readings 103 and 104 rose above it. An independent decimal calculation agreed. With only 80 discharges the optional linear projection was withheld for poor fit or backtest performance. This one-cell check establishes no predictive accuracy.
- **Hydrogen conversion.** Reconstructing the four steady electrical points in [Hodges et al., Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924184/#Tab2) as constant endpoints gives ideal specific energy 0.76–0.88% below the rounded published values. At 1.506 V the result is 40.045 kWh/kg versus 40.4 in the table. Using 2.000 in place of 2.01588 g/mol in a sensitivity check reproduces the rounded values. That does not identify the authors’ constants. No synchronized raw gas series was available for this check.
- **Native integration.** CPU runs of presets 15 and 16, seed 42, 1,200 steps and snapshots every 20 steps produced charge-displacement tables from step 600 with 12 lags. A window of 0.12–0.40 model time exercised both fits. These short trajectories test data transfer only.
