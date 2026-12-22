# 二维自由能图 · Two-coordinate free-energy landscapes

**Studio → Workbench → Presets → Free Energy → 2D landscape** · **工作台 → 预设 → 自由能 → 二维自由能图**

![Windows, coupled rotors and two periodic axes](assets/landscape-zh.png)

## 用内置数据试一次 · Offline example

在解压后的程序目录中运行 `./particle-dance gui --landscape`，Windows 用 `.\particle-dance.exe gui --landscape`。也可以按 Ctrl+Shift+U（macOS 为 ⇧⌘U）进入自由能工作区，再选择二维页。查看内置样本、载入成对坐标 CSV 和导出结果均无需 Python。

1. 在热图上点击一个网格，切换自由能、概率和权重有效样本量。边缘曲线为两个一维边际概率。灰格没有正权重。网格以左下角为原点。
2. 图上四角的 A 是跨越两个周期边界的同一区域。分箱编号从 0 开始，包含两端。33 → 2 表示 33、34、35、0、1、2。普通矩形可直接框选，跨边界的范围用数字输入。区域不能重叠。
3. 设置行号区间和网格。更改网格会改变分箱编号对应的坐标范围。重新确认选区并点击“开始分析”。开启 ΔF 区间时，为真实时间序列选择能覆盖相关时间的块长，至少留出四个完整区块。
4. 点击“导出报告”，选择父目录。每次新建目录，保留原始 CSV、配套元数据、单元格表、边际分布、JSON、SHA-256 和离线中英双语 HTML。报告会保留输入文件及其元数据，分享前请检查内容。
5. 用“采样与验证”中的“二维”任务读取真实轨迹、运行独立基准、检查区间覆盖率或导出 A、B 两个代表构象。内置文件选项可直接使用打包的 PDB 与 XTC。

From an extracted archive, use the executable shown below. From source, build with `cargo build --release --locked -p hive-app` and use `target/release/particle-hive-rs`. Choose a new directory for every run.

```sh
./particle-dance landscape --example --out rotors --bootstrap 200 --block-size 1 --seed 42
```

Open `rotors/index.html`. Select a cell by mouse, touch or arrow keys, then change the observable. The chart separates missing support from measured low probability. The example consists of **36,000 independent equilibrium draws** on a pair of coupled torsions. The five sites have fixed 0.154 nm bonds and 112° angles. Carbon labels are placeholders. Frame indices in the XTC do not represent physical time. The example does not model a specific molecule or its kinetics.

## 外部轨迹 · Trajectory bridge

Install the optional Python modules once from the extracted package or repository. Upgrade an existing 0.15 environment too. Python 3.12 is tested. In **Sampling & validation**, choose the absolute path of the environment’s Python, use **Check environment**, then select a destination and task. The environment variable `HIVE_GUI_PYTHON` can prefill the interpreter field. Studio runs a selected task in the background. Cancelling a multi-run study can leave the current native solve finishing.

```sh
python -m pip install ".[umbrella]"
particle-cv --topology model.pdb --trajectory production.xtc --x 1,2,3,4 --y 2,3,4,5 --frame-ps 0.5 --pbc --output paired.csv
./particle-dance landscape paired.csv --bins-x 36 --bins-y 36 --region-a 33,2,33,2 --region-b 21,26,21,26 --out mapped
particle-frames --topology model.pdb --trajectory production.xtc --profile mapped/landscape.json --out representatives
```

Use your own files, spacing and indices in the external example. A region without a positively weighted observation has no representative. `particle-frames` needs both. For a ready-to-run case use `tools/examples/landscape/rotors.pdb` and `rotors.xtc` from the same folder, with interval 1 and **without** `--pbc`.

| Input | Meaning and checks |
| --- | --- |
| PDB + XTC, DCD or TRR | Single-model PDB without alternate locations. Verify atom order manually. Equal atom counts cannot detect all mismatches. |
| X and Y | Provide 2 indices for distance in nm, 3 for angle in degrees or 4 for signed dihedral in [−180°,180°). Indices start at 1 in PDB file order, independent of atom serials. |
| Frame and time | Frame ordinals start at 0. `--start` is inclusive and `--stop` exclusive, before `--stride`. `--frame-ps` is the original spacing between stored frames. Times use the original frame number times this supplied interval. Confirm a uniform clock before use. |
| Boundaries | Use `--pbc` only for periodic orthorhombic cells. Spatial minimum images and torsion wraparound are separate operations. Verify the original coordinates are suitable. |
| Cross-check | [MDAnalysis](https://docs.mdanalysis.org/stable/documentation_pages/lib/distances.html) and [MDTraj](https://mdtraj.readthedocs.io/en/latest/api/generated/mdtraj.compute_dihedrals.html) evaluate the same positions. Conversion and sign checks reject angular errors above 0.03° and distance errors above 0.00001 nm. Periodic angles use the shorter arc. This checks geometry code, not the force field, topology identity or equilibration. |

在 PDB 中按出现顺序从 1 数原子，不依赖文件里的序列号。两项坐标可以分别选择距离、夹角或二面角。时间间隔指**抽稀前相邻保存帧之间的时间**，不是积分步长。使用正交周期盒时开启空间最小镜像。两种开源库共用读取出的坐标，不是两个独立轨迹读取器。

### 已有 CSV · Direct input

Use exactly `frame,time_ps,x,y,weight` as the header. Each row represents one paired observation. Provide finite, uniformly spaced increasing frame indices and timestamps and nonnegative linear relative weights. Use 1 for ordinary equilibrium data. The reader accepts 2–1,000,000 rows and at most 128 MiB. An optional matching `<file>.json` sidecar carries labels, units, angular periodicity, data hash and provenance. Without metadata, the defaults are dimensionless linear coordinates ranging from the observed minimum to maximum. Explicitly set a full period when wrapping a custom coordinate.

```sh
./particle-dance landscape paired.csv --x-range -180 180 --periodic-x --y-range -180 180 --periodic-y --bins-x 36 --bins-y 36 --first-row 0 --last-row 999 --out selected
```

Row limits here are zero-based and **inclusive**. Samples outside a linear axis fail instead of being silently dropped. Equal bins range from 2 to 512 per axis. Internal edges belong to the bin on their right. The upper endpoint is included on linear axes and wraps on periodic axes. Cell ordering in JSON is `iy * bins_x + ix`, with Y increasing upward. Native and GUI exports use the same solver.

## 计算与判读 · Interpretation

The [Rust estimator](../crates/hive-analytics/src/landscape.rs) computes normalized cell mass from positive weights, as in a [weighted histogram](https://www.plumed.org/doc-v2.10/user-doc/html/_h_i_s_t_o_g_r_a_m.html). Within equal-sized cells, relative free energy in kBT is −ln(P / Pmax). Empty or zero-weight cells have null free energy. No smoothing, pseudocount or geometric Jacobian is inserted. The two marginals sum over the other axis. The estimator assumes the supplied weights already describe the target distribution. For static biased windows use [1D WHAM and MBAR](UMBRELLA.md). Do not concatenate biased trajectories as if they were equilibrium frames.

- A and B are disjoint rectangles. Their ΔF/kBT = −ln(PB/PA) compares **integrated populations**. It does not give a transition barrier. A zero-weight region makes this difference undefined. `--region-a` and `--region-b` take inclusive bin indices in order x-start, x-end, y-start, y-end. Reversed ranges require periodicity.
- The [representative](../tools/landscape_frames.py) is a positive observation nearest the center of the region's most probable cell, scaled by bin widths. Ties use row-major cell order then the earliest observation. Frame export verifies topology and trajectory hashes and recomputes region membership. `A.pdb` and `B.pdb` use raw coordinates rounded to 0.001 Å, without alignment or unwrapping. Keep `frames.json` to trace the original indices.
- Kish ESS = (Σw)² / Σw² measures concentration of weights. It does not correct for time correlation. The split total variation distance compares two equal halves, dropping a single middle sample when necessary. Reported components use four neighbors including periodic seams. More than one component, TV above 0.20 or undefined, a single weight above 10%, or over 5% mass in cells with ESS below 5 are screening flags. Fine grids can increase split TV even for stationary data.
- For an optional 95% interval, resample circular blocks within a single series, keeping pairs and weights together. Use 50–1,000 draws. At least 90% must support both regions for a percentile interval. The regions and weights are treated as fixed. This ignores uncertainty from fitting weights, choosing regions after inspecting the map and unobserved slow states.

## 验证记录 · Reference check

```sh
particle-rotors generate --out fresh --seed 1729 --frames 36000
particle-rotors check --profile rotors/landscape.json --output rotor-check.json
particle-coverage --binary ./particle-dance --out coverage --seeds 20 --frames 36000 --bootstrap 200
```

The exact reference is a discrete Boltzmann distribution on 720 × 720 angle pairs at half-degree spacing. The [generator](../tools/landscape_demo.py) uses PCG64. With trigonometric arguments in radians, the reduced energy is

```text
1.2(1 + cos 3x) + 0.9(1 + cos 3y) + 0.85(1 − cos(x − y))
+ 0.4(1 + cos x) + 0.35(1 − sin y).
```

The 36 × 36 benchmark uses A = [150°,180°) ∪ [−180°,−150°) on **both** axes and B = [30°,90°) on both. Its grid is checked against a replay of every sampled torsion and the expected cell masses. The total variation distance at seed 1729 was 0.06075, below the 0.10 full-grid limit. The per-coordinate maximum differences between MDAnalysis and MDTraj were 0.0000103° and 0.0000197°.

| Quantity | Exact discrete reference | Sample, seed 1729 |
| --- | ---: | ---: |
| P(A) | 17.6965% | 17.9583% |
| P(B) | 13.2720% | 12.8917% |
| ΔF / kBT | 0.28771 | 0.33147 |

**第一个种子没有覆盖理论值。** 200 次重采样、块长 1、重采样种子 42 得到区间 [0.29501, 0.37182] kBT。整张图的总变差达标，仍有局部误差。第 26716 帧和第 14894 帧分别代表 A、B 区，帧号从 0 开始。

[20 组逐种子结果](landscape-validation/seeds.csv)包含先前观察过的 1729 及其后的 19 组。每组 36,000 个独立角度样本，采用同一重采样种子。20 组整图均达标，19 组区间覆盖理论 ΔF。平均偏差为 +0.00346 kBT，RMSE 为 0.02287 kBT。覆盖率的 95% Wilson 区间约为 76.4%–99.1%。这只是一次描述性校验，无法证明真实分子轨迹也能达到 95% 覆盖率。

The coverage study uses exact rotor coordinates without a file-format round trip. All seeds 1729–1748 are retained, including the previously examined first seed. Nineteen intervals cover the known ΔF. The 76.4%–99.1% Wilson interval describes uncertainty in coverage, not in ΔF. Block length 1 is appropriate for these independent draws only. Real time series require equilibration and correlation checks.
