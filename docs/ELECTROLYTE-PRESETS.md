# Paired model electrolytes / 配对模型电解液

[15 · Dilute salt / 稀盐](../presets/15_electrolyte_dilute.yml) · [16 · Concentrated salt / 浓盐](../presets/16_electrolyte_concentrated.yml)

In lithium battery electrolytes, increasing salt concentration changes the mix of solvent and anions in a cation’s first coordination shell. These presets isolate composition as a model variable and measure those two neighbor populations. [Giffin, Nature Communications (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9448741/)

真实锂电池电解液中，盐浓度会影响阳离子第一配位壳层内溶剂和阴离子的组成。这里固定力场，只改变模型中的盐占比，再分别统计两类近邻。[研究背景与综述](https://pmc.ncbi.nlm.nih.gov/articles/PMC9448741/)

## What changes / 对照变量

| Preset / 预设 | Cations / 阳离子 | Anions / 阴离子 | Solvent beads / 溶剂珠 | Ion fraction / 离子占比 |
| --- | ---: | ---: | ---: | ---: |
| 15 Dilute / 稀盐 | 16 | 16 | 480 | 6.25% |
| 16 Concentrated / 浓盐 | 64 | 64 | 384 | 25% |

The concentrated case replaces neutral solvent beads with equal numbers of positive and negative ions. Both systems are neutral and start from seeded random placements of 512 unit-mass beads in a periodic $18^3$ box. The number density, masses, force parameters, step size ($0.002$), and BAOAB Langevin friction ($\gamma=1$) are shared. The target is $k_BT=0.5$ in model units, implemented with `targetVelocity: 1.5` because the 3D Langevin kick uses `targetVelocity / 3` as $k_BT$. [CPU integrator](../crates/hive-core/src/cpu_sim/integrator.rs) · [GPU integrator](../crates/hive-gpu/src/shaders/verlet_half.wgsl)

浓盐组以等量的阳离子和阴离子替换一部分中性溶剂珠。两组电中性，512 个单位质量粒子随机初始化于边长 18 的三维周期盒中。数密度、质量、相互作用、步长（0.002）和 BAOAB Langevin 摩擦系数（$\gamma=1$）相同。代码在三维中以 `targetVelocity / 3` 为 Langevin 更新的 $k_BT$，因此用 `targetVelocity: 1.5` 实现约化目标温度 0.5。

WCA repulsion gives each pair an excluded volume. Ion pairs use an energy-shifted Yukawa interaction with strengths $+7.5$ for like charges and $-7.5$ for unlike charges, screening parameter $\kappa=0.8$ and cutoff $4.6$. The solvent is uncharged. Short-ranged Morse attractions couple solvent beads to each ion species with well depths $D_e=0.64$ and $0.49$ for cations and anions, respectively. The visual `Cation-Anion` link uses a separate distance cutoff of $1.95$. [Pair force implementations](../crates/hive-core/src/potentials/pairwise.rs)

各粒子对用 WCA 排斥产生排除体积。离子间使用势能平移后的 Yukawa 势，同号强度为 $+7.5$、异号为 $-7.5$，屏蔽参数 $\kappa=0.8$，截断半径 4.6。中性溶剂珠通过短程 Morse 势吸引阳离子与阴离子，势阱深度分别为 0.64 和 0.49。`Cation-Anion` 连线仅按 1.95 的距离显示邻近离子。

## Comparison / 测量结果

Particle/Dance v0.4.0, Apple M2 GPU (Metal), three independent seeds (42, 113 and 2027) per preset, 6,000 steps, one XYZ frame every 250 steps. Values are the means of the three run-level measurements with sample standard deviations between seeds. Structural averages use the eight frames from step 4,250 through 6,000. The temperature recomputed from the XYZ velocities matched the thermodynamics CSV within $5\times10^{-6}$.

使用 Particle/Dance v0.4.0 在 Apple M2 GPU（Metal）上实测，两组各用 42、113、2027 三个独立随机种子运行 6,000 步，每 250 步导出一帧。表中是三个种子的均值与种子间样本标准差。结构量按第 4,250 至 6,000 步的八帧求平均。用 XYZ 速度重算的温度与热力学 CSV 的差值小于 $5\times10^{-6}$。

| Observable / 观测量 | 15 Dilute / 稀盐 | 16 Concentrated / 浓盐 |
| --- | ---: | ---: |
| Reduced kinetic temperature / 约化动温 | 0.5005 ± 0.0041 | 0.5048 ± 0.0074 |
| Opposite-ion neighbors per ion / 每个离子的异号近邻数 | 0.453 ± 0.064 | 1.051 ± 0.055 |
| Ions with at least one opposite contact / 至少有一个异号近邻的离子 | 39.7% ± 6.5 pp | 72.3% ± 2.4 pp |
| Solvent neighbors around a cation / 阳离子周围溶剂近邻数 | 4.71 ± 0.25 | 4.27 ± 0.27 |
| Solvent neighbors around an anion / 阴离子周围溶剂近邻数 | 4.26 ± 0.30 | 4.07 ± 0.18 |
| Cation MSD at lag 2.0 / 阳离子在时延 2.0 的 MSD | 2.04 ± 0.37 | 1.77 ± 0.12 |
| Anion MSD at lag 2.0 / 阴离子在时延 2.0 的 MSD | 1.88 ± 0.06 | 2.07 ± 0.04 |

Count neighbors with periodic minimum-image distances ($r<1.95$ for unlike ions and $r<2.10$ for ion–solvent neighbors). The unlike coordination is the opposite-ion count averaged over both ion species. The contact fraction counts each ion at most once. Estimate fixed-lag MSD by matching `id` between XYZ frames separated by 1,000 steps and differencing `unwrapped_pos`. Subtract the mean displacement vector of all 512 beads before squaring, then average by species and across origins from steps 2,250 through 5,000.

采用最小镜像距离统计近邻，异号离子的阈值为 $r<1.95$，离子与溶剂珠的阈值为 $r<2.10$。异号配位对两种离子合并取均值，接触比例中每个离子最多计一次。计算定时延 MSD 时，以 `id` 匹配间隔 1,000 步的帧，用 `unwrapped_pos` 求位移，减去全部 512 个粒子的平均位移向量，再按物种对位移平方求平均。时间原点取第 2,250 到 5,000 步的采样帧。

The concentrated trajectory gave more opposite-ion contacts for each seed. The difference survives changing the contact radius to 1.85 (0.430 versus 0.977) or 2.05 (0.479 versus 1.135). The earlier 2,250–4,000-step windows gave 0.315 and 0.867 at the original radius, showing that the short runs still have time-window dependence. Some coordination increase is expected simply because there are more ions per unit volume. The fixed-lag displacements probe motion on the simulated time scale.

三个种子的浓盐组均有更多异号近邻。将统计半径改为 1.85（均值 0.430 对 0.977）或 2.05（0.479 对 1.135），结果方向不变。第 2,250–4,000 步的早期窗口在原半径下得到 0.315 和 0.867，说明短轨迹仍依赖取样窗口。部分配位增加来自单位体积中的离子本来就更多。定时延位移刻画的是本模型在指定时间尺度上的运动。

An independent rerun of seed 42 extended to 18,000 steps. The opposite-ion coordination in windows 14,250–16,000 and 16,250–18,000 was 0.453 → 0.539 (dilute) and 1.467 → 1.672 (concentrated). The composition contrast persists, while both coordination and especially ion–solvent structure remain sensitive to run length. The table describes the stated finite-time protocol.

另以种子 42 独立重跑到 18,000 步。第 14,250–16,000 与第 16,250–18,000 步两个窗口的异号配位为稀盐组 0.453 → 0.539，浓盐组 1.467 → 1.672。两组的差别仍在，配位与离子–溶剂结构也仍受运行时长影响。上表对应注明的有限时长协议。

## Reproduce / 复现

From the repository root, substitute an executable path for `particle-hive-rs` as needed.

在仓库根目录执行。必要时将 `particle-hive-rs` 换为应用的可执行文件路径。

```sh
mkdir -p electrolyte-runs
for model in 15_electrolyte_dilute 16_electrolyte_concentrated; do
  particle-hive-rs validate "presets/${model}.yml"
  for seed in 42 113 2027; do
    particle-hive-rs run "presets/${model}.yml" --backend gpu \
      --seed "$seed" --steps 6000 --xyz-every 250 --thermo-every 250 \
      --out-xyz "electrolyte-runs/${model}-${seed}.xyz" \
      --out-csv "electrolyte-runs/${model}-${seed}.csv"
  done
done
```

For the extended check, rerun both presets with `--seed 42 --steps 18000` and separate output filenames.

延长轨迹时，两组都改用 `--seed 42 --steps 18000`，并使用独立的输出文件名。

Use the first-shell counts and RDFs to examine local structure. Use a range of MSD lags, a longer sampled trajectory and multiple box sizes before extracting a diffusion coefficient. Here the screening length is fixed by construction and the solvent is an isotropic bead model. Absolute concentration, electrolyte conductivity, voltage and capacity require additional physical calibration and, where relevant, charge-transport or electrode models.

可用近邻数和 RDF 比较局部结构。拟合扩散系数前，需比较多个 MSD 时延并延长采样，同时检查盒尺寸。此模型的屏蔽长度固定，溶剂采用各向同性珠粒。若要获得真实浓度、电导率、电压或容量，还需要物理标定及相应的电荷输运或电极模型。

[Energy Lab · 输运拟合](energy-transport.md) fits the native CSV over explicit lag windows. Use [measured cycling records](energy-battery.md) for capacity and lifetime analyses.

## Charge displacement / 电荷位移

Run `particle-hive-rs trajectory charge-transport` from the repository root on
the trajectory generated above. Repeat for preset 16 and the other seeds. The
sample window illustrates the command only.

发行版内置 Rust 实现，以下示例使用原生命令。Python 测试可单独运行。

The native reader accepts up to 256 MiB of decompressed XYZ data and keeps the selected frames in memory.
原生读取器支持解压后最多 256 MiB 的 XYZ 数据，所选帧会保存在内存中。

```sh
particle-hive-rs trajectory charge-transport electrolyte-runs/15_electrolyte_dilute-42.xyz \
  --charge Cation=1 --charge Anion=-1 --charge Solvent=0 --kbt 0.5 \
  --start-step 3000 --max-lag 6 > dilute-charge.csv
python3 -m unittest discover -s tests/python -p 'test_charge_transport.py'
```

Supply each species charge explicitly, including zero. The model charge convention
is a user input. Check it against the YAML. The tool requires neutrality, a fixed
periodic cell and explicit unwrapped positions. See [trajectory checks](../tools/CONTACTS.md).
It retains charged-particle positions and costs O(frames × ions × max lag).

For lag $t>0$, average over all available time origins. With unwrapped displacements
$\Delta r_i$, the CSV gives the following charge-weighted quantities per cell.

* `collective_msd` is $C=\langle |\sum_i q_i\Delta r_i|^2\rangle$.
* `self_msd` is $S=\langle\sum_i q_i^2|\Delta r_i|^2\rangle$.
* `distinct_msd` is $C-S$. A negative value means correlations suppress net
  transport at this lag. `collective_over_self` is blank when $S=0$.
* `sigma_collective_lag` and `sigma_self_lag` divide $C$ and $S$ by
  $2d V k_B T t$. Here $V$ is volume in 3D or area in 2D. The 2D output describes
  a sheet. All units are reduced. Supply thermal energy, not targetVelocity.

A neutral pair translating together has $C=0$ even when $S>0$. For a conductivity
estimate, establish equilibrium and resolve a long-time linear region of $C(t)$,
then assess its slope across fit windows, box sizes and independent seeds.
A short-time quotient can be strongly biased. Overlapping origins are correlated.
[Einstein–Helfand and independent-ion expressions](https://pmc.ncbi.nlm.nih.gov/articles/PMC10448725/).

按物种明确指定电荷，溶剂也要写零。脚本要求体系电中性，使用未折回的坐标。
集体项先将带电位移求和再平方，自项逐粒子平方再求和。两者之差反映离子运动的关联。
正负离子一起平移时，集体项为零，自项仍可为正。最后两列仅是有限时延的约化量，
二维按面积归一。实际估算电导率还需平衡采样、长时间线性区间、独立种子与尺寸检验。
