# Ion trapping at mobile binding sites · 可动结合位点对离子的俘获

How much does site affinity change tracer mobility at fixed composition and bath temperature? This two-dimensional model contains 24 Li-like tracers of mass 1 and 72 binding sites of mass 49 in a periodic 50 × 50 box. Both species move. All pairs have repulsive WCA cores. A Morse attraction acts only between a tracer and a site, with equilibrium separation 2 and inverse range 2. The adjustable well depth $D_e$ defaults to 4. The control $D_e=0$ retains the same repulsive cores, masses, density and thermostat. [Model YAML](../presets/17_dynamic_ion_traps.yml)

在组成和热浴温度固定时，结合位点的亲和力会怎样影响离子的运动？二维周期盒内有 24 个质量为 1 的类锂示踪粒子，以及 72 个质量为 49、可以缓慢移动的位点。所有粒子对都有 WCA 短程排斥，仅示踪粒子与位点之间叠加 Morse 吸引势。平衡间距为 2，逆作用程为 2。可调势阱深度 $D_e$ 默认为 4，设为 0 即得到相同密度和热浴下的纯排斥对照。

## Measured response · 实测结果

Particle/Dance v0.4.0 ran each condition on an Apple M2 GPU with paired seeds 17, 42 and 73. Within each seed the three runs had identical starting positions and velocities. Langevin BAOAB used $k_BT=1$, friction 1 and timestep 0.01. The table gives the mean ± sample standard deviation across the three seeds, using one estimate per run. Times and lengths use reduced units.

每种亲和力均以相同的三个种子独立运行。逐粒子核对表明，同一随机种子下三组的初始位置、速度一致。Langevin 热浴设为 $k_BT=1$，摩擦系数为 1，时间步长为 0.01。下表为三个种子间的均值 ± 样本标准差，每次运行只提供一个估计值，所有数字使用约化单位。

| $D_e$ | Measured $T$ / 实测温度 | Li in contact / 接触占比 | Li MSD, lag 10 / 示踪粒子均方位移 | Site MSD, lag 10 / 位点均方位移 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.009 ± 0.003 | 0.373 ± 0.038 | 24.69 ± 2.32 | 0.690 ± 0.006 |
| 2 | 1.015 ± 0.010 | 0.774 ± 0.027 | 17.07 ± 0.79 | 0.687 ± 0.011 |
| 6 | 1.016 ± 0.015 | 0.992 ± 0.003 | 2.86 ± 0.74 | 0.638 ± 0.012 |

At all three seeds stronger attraction increased the fraction of tracers with a nearby site and reduced their displacement over 10 time units. The heavy sites themselves moved during that interval. A geometric contact can be brief, and one tracer can visit several sites. These finite-lag measurements quantify transport within this mobile-host model. Predicting battery conductivity or a diffusion coefficient in physical units would require charge-current statistics, long-time sampling and a material-specific model.

三个种子均显示，吸引加深时，处于位点附近的示踪粒子比例上升，而 10 个时间单位内的均方位移减小。重位点自身也会移动。几何接触可能很短，同一离子也可能先后接触多个位点。外推到真实电池电导率或带单位的扩散系数，还需要电荷电流统计、长时间采样和针对材料的参数化。

## Reproduce the sweep · 复现参数扫描

From the extracted package or repository root, use the path to the executable for your installation. The following POSIX shell example writes nine trajectories and their temperatures. In Studio, open the YAML and adjust `interactions.morse.Li-Site.De` under Live Params. The displayed cylinders use the same contact cutoff as the analysis.

在仓库或发行包根目录运行，将程序路径改为实际安装位置。以下 POSIX shell 命令生成九条轨迹和对应的温度数据。在 Studio 中打开该 YAML，可在实时参数面板调节同一个势阱深度。画面中的连接线与下面的分析使用同一接触半径。

```sh
app=./particle-hive-rs
cfg=presets/17_dynamic_ion_traps.yml
mkdir -p trap-runs
for seed in 17 42 73; do
  for depth in 0 2 6; do
    stem="trap-runs/d${depth}-s${seed}"
    "$app" run "$cfg" --backend gpu --seed "$seed" --steps 12000 \
      --set "interactions.morse.Li-Site.De=$depth" --xyz-every 100 \
      --thermo-every 100 --out-xyz "$stem.xyz" --out-csv "$stem.csv"
  done
done
```

Keep frames at steps 3000–12000 inclusive, sampled every 100 steps (91 frames). At each frame, count a tracer once if any site is within minimum-image distance 2.6. Compute each species' MSD from unwrapped coordinates over 1000 steps (lag 10), averaging particles and 81 overlapping time origins. Stable particle IDs align the frames. GPU accumulation order can change individual paths between runs.

保留第 3000 至 12000 步，每 100 步取一帧，共 91 帧。一帧中任一位点在最小镜像距离 2.6 内，该示踪粒子即计为接触一次。按稳定粒子 ID 对齐各帧，以未折回周期盒的位置计算跨 1000 步的均方位移，对每种粒子和 81 个重叠时间起点取平均。GPU 的求和顺序可能使重复运行的个别轨迹出现差异。

The following Python + NumPy example reproduces the geometric observables from one trajectory. Read the matching CSV's `temperature` column over the same window for $T$. / 以下 Python + NumPy 示例从一条轨迹重算几何量，温度取同一时间窗内 CSV 的 `temperature` 列均值。

```python
import re
import numpy as np

wrapped, unwrapped = [], []
with open("trap-runs/d6-s42.xyz") as f:
    while n := f.readline():
        step = int(re.search(r"Step=(\d+)", f.readline())[1])
        rows = sorted((f.readline().split() for _ in range(int(n))),
                      key=lambda row: int(row[10]))  # original particle ID
        if step >= 3000:
            li = np.array([row[0] == "Li" for row in rows])
            wrapped.append([row[1:3] for row in rows])
            unwrapped.append([row[12:14] for row in rows])
p, u = np.asarray(wrapped, dtype=float), np.asarray(unwrapped, dtype=float)
dr = p[:, li, None, :] - p[:, None, ~li, :]
dr -= 50 * np.rint(dr / 50)
contact = ((dr**2).sum(axis=-1) <= 2.6**2).any(axis=-1)
d2 = ((u[10:] - u[:-10])**2).sum(axis=-1)
print(contact.mean(), d2[:, li].mean(), d2[:, ~li].mean())
```

## Velocity memory and mobility heterogeneity · 速度记忆与运动异质性

How much of the MSD comes from a few mobile tracers? How quickly do velocities
decorrelate? Save velocities frequently enough to resolve the initial decay.
The original 100-step stride can miss fast changes. Try this short, more densely
sampled run for testing, then repeat at finer cadence and with independent seeds.

Use `particle-hive-rs trajectory tracer-dynamics` in the release binary or `python3 tools/tracer_dynamics.py` with the same arguments.
发行版内置 Rust 实现，以下示例使用原生命令。Python 参考实现和测试可单独运行。

The native reader accepts up to 256 MiB of decompressed XYZ data and keeps the selected frames in memory.
原生读取器支持解压后最多 256 MiB 的 XYZ 数据，所选帧会保存在内存中。

```sh
particle-hive-rs run presets/17_dynamic_ion_traps.yml --backend cpu --seed 42 \
  --steps 4000 --xyz-every 2 --out-xyz dense.xyz
particle-hive-rs trajectory tracer-dynamics dense.xyz --species Li --start-step 3000 \
  --max-lag 100 > li-dynamics.csv
python3 -m unittest discover -s tests/python -p 'test_tracer_dynamics.py'
```

[tracer_dynamics.py](../tools/tracer_dynamics.py) requires Python 3.10+, NumPy
1.24+, explicit velocities and unwrapped positions. See [input checks](../tools/CONTACTS.md).
Change Li to Site for the hosts. CSV averages use every matching particle and every
eligible time origin, with no drift subtraction. Memory scales with selected frames
times selected particles. Work scales with this product times the maximum lag.

* The second and fourth moments of displacement magnitude give
  $\alpha_2=d\langle r^4\rangle/[(d+2)\langle r^2\rangle^2]-1$ in d dimensions.
  An isotropic zero-mean Gaussian has zero population value. A positive value
  indicates a larger fourth moment than that reference at equal MSD. This
  differs from the power-law exponent of the MSD fit.
* The velocity autocorrelation $C(t)=\langle v_i(s)\cdot v_i(s+t)\rangle$
  uses the same particle at both endpoints. The normalized column divides by
  $C(0)$. Negative values can indicate velocity reversal.
* Compare the running trapezoidal integral of $C/d$ with MSD divided by $2dt$.
  They can differ substantially at early times. Undefined ratios are blank.
  Check for drift, stationarity, sampling convergence and a common plateau
  before interpreting diffusion. Overlapping origins are correlated.

对同一物种的粒子和所有可用时间起点取平均。非高斯参数比较同一均方位移下的四阶矩，
可用于检查是否有少数粒子移动特别远。速度自相关为负表示速度倾向反向。
脚本保留整体漂移，分母为零时留空。缩短保存间隔，检查平衡性，并比较不同种子下
速度自相关积分与均方位移估计是否在长时间趋于一致。示例时长只用于验证流程。

[Velocity autocorrelation and Green–Kubo](https://manual.gromacs.org/2024.3/reference-manual/analysis/correlation-function.html)
· [3D non-Gaussian parameter](https://docs.lammps.org/compute_msd_nongauss.html)
