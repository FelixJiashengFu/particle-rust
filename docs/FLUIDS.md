# 恒压模拟与流体性质 · Constant pressure, viscosity and diffusion

**Studio → Workbench → Presets → 31 · Constant-Pressure Fluid** · **工作台 → 预设 → 31 · 恒压流体**

Measure the density a fluid takes at a given pressure, its compressibility, thermal expansion and heat capacity, its shear viscosity and its self-diffusion. Everything runs in the native program on the GPU or the CPU. [Theory](THEORY.md#constant-pressure--恒压) · [Validation](#validation)

测量流体在给定压强下的密度、压缩率、热膨胀和热容，以及剪切黏度和自扩散系数。全部计算由原生程序在 GPU 或 CPU 上完成。[原理](THEORY.md#constant-pressure--恒压) · [验证](#validation)

![Preset 31 with the barostat settings and the density curve](assets/fluid-zh.png)

## 在工作室里试一次 · Try it in Studio

1. Load preset 31. Under **Params**, drag the first slider (squared speed, $3T$) or the second one (pressure). The box outline and the density curve in **Analytics** follow.
2. In your own model, set **Barostat** to **Cell rescaling (NPT)** and enter the **Target pressure**. A note lists what constant pressure needs. Saving the YAML keeps these settings and the current box.

中文步骤：

1. 载入预设 31，在「参数」中拖动第一个滑块（均方速率，即 $3T$）或第二个滑块（压强），盒子边框和「分析」中的密度曲线随之变化。
2. 自己的模型中，把**控压器**设为**盒子缩放 (NPT 恒压)** 并填写**目标压强**，下方说明列出恒压所需条件。保存 YAML 时会保留这些设置和当前盒子。

## 配置 · Settings

```yaml
simulation:
  boundary: periodic
  integrator: langevin        # samples the canonical ensemble
  langevinGamma: 1.0
  targetVelocity: 3.0         # d*T, here T = 1 in 3D
  minGridSize: 2.5            # at least the longest interaction range
  barostat: cellRescale       # none (default) | cellRescale
  targetPressure: 0.9132
  barostatTau: 1.0            # relaxation time of the volume
  compressibility: 0.2        # estimate of kappa_T
  barostatEvery: 10           # steps between volume moves
interactions:
  lennardJones:
    Ar-Ar: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.5 }
```

| Key | Default | Meaning · 含义 |
| --- | ---: | --- |
| `targetPressure` | 0 | Imposed pressure in reduced units, $`\epsilon/\sigma^d`$ for a Lennard-Jones model. Always set it: at zero a fluid evaporates, and the program warns. / 约化单位的设定压强，Lennard-Jones 模型中为 $`\epsilon/\sigma^d`$。请务必设置，为零时流体会蒸发，程序会给出警告。 |
| `barostatTau` | 1 | Relaxation time of the volume, in time units. / 体积弛豫时间。 |
| `compressibility` | 0.1 | Estimate of $\kappa_T$. A liquid has about 0.05–0.3, a dilute gas about $1/P$. / $\kappa_T$ 的估计值。液体约 0.05–0.3，稀薄气体约为 $1/P$。 |
| `barostatEvery` | 10 | Steps between two volume moves. / 两次体积移动之间的步数。 |

The last three set the pace of the box, not the result. If `compressibility` is far too small, the volume crawls and the study reports too few independent samples. If it is too large, many moves are refused. `sweep` accepts `--param simulation.targetPressure=...` and reports `statistics.thermo.density.mean`. The thermodynamics CSV of `run` and `sweep` gains a `volume` column at constant pressure.

后三项只影响盒子变化的快慢，不影响结果。`compressibility` 过小时体积移动缓慢，报告会提示独立样本太少；过大时许多移动被拒绝。`sweep` 支持 `--param simulation.targetPressure=...`，并给出 `statistics.thermo.density.mean`。恒压时，`run` 和 `sweep` 的热力学 CSV 增加 `volume` 列。

## 状态方程与响应函数 · Equation of state

```sh
./particle-dance fluid state presets/31_constant_pressure_fluid.yml \
  --temperature 1.0 --pressure 0.9132 --out out/state
```

Eight independent runs equilibrate for 20,000 steps and are sampled over 100,000 steps each. Change this with `--seeds`, `--equilibrate` and `--steps`. Open `index.html` for the bilingual report. The new directory also holds the exact configuration, every sample, the final frames, a JSON summary, RO-Crate metadata and checksums.

八次独立运行各平衡 20,000 步、采样 100,000 步，可用 `--seeds`、`--equilibrate` 和 `--steps` 调整。`index.html` 为中英双语报告，新目录中还有完整配置、全部样本、末帧、JSON 汇总、RO-Crate 元数据和校验和。

The final frame follows exactly `--steps` production steps. Volume and stress samples fall on absolute step multiples of `--sample-every`. The last sample can precede the final frame. If volume R-hat is unavailable for multiple runs, check whether the volume moved and whether the traces are distinct.

末帧对应走完 `--steps` 个生产步的状态。体积和应力按总步数取样，步号为 `--sample-every` 的整数倍，最后一个样本可能早于末帧。多次运行无法计算体积 R-hat 时，请检查体积是否变化、各条轨迹是否重复。

| Result · 结果 | From · 来源 |
| --- | --- |
| $`\rho,\;U/N,\;H/N`$ | Averages. / 平均值。 |
| $`\kappa_T,\;\alpha_P,\;C_P`$ | Fluctuations of volume and enthalpy. They need far longer runs than averages. / 体积与焓的涨落，所需采样远长于平均值。 |
| $\langle P\rangle$ and kinetic temperature | Checks. The pressure must agree with the imposed value within its error. In a dense fluid the kinetic temperature lies a few tenths of a percent low, about 0.2 % at `dT: 0.004` and falling with its square. The positions are hardly affected. The report warns above 1 %. / 检验项。内压应在误差内与设定值一致。稠密流体的动能温度会略低，`dT: 0.004` 时约低 0.2 %，并随其平方减小，位置分布几乎不受影响。偏差超过 1 % 时报告会警告。 |

Read the warnings first. They cover density drift, runs that disagree, fewer than about 20 independent volumes or four runs, an internal pressure or temperature off target, and refused moves. A state inside the liquid–vapor region has no single density. The runs then disagree or drift.

请先看警告，内容包括密度漂移、各次运行不一致、独立体积样本少于约 20 个、运行少于四次、内压或温度偏离设定值，以及移动被拒绝。气液共存区内没有唯一的密度，此时各次运行会互不一致或持续漂移。

## 黏度与自扩散 · Viscosity and self-diffusion

```sh
./particle-dance fluid viscosity presets/31_constant_pressure_fluid.yml \
  --temperature 1.0 --density 0.7 --out out/viscosity
```

Each run equilibrates with the thermostat, spends half as many steps again on its mean energy, then continues at constant energy, because a thermostat changes the dynamics. The box is fixed, scaled to `--density` if given. To work at a pressure, take the density from `fluid state`. Every cutoff must be shorter than half the box.

每次运行先控温平衡，再用平衡步数的一半测定平均能量，然后转为恒能运行，因为控温器会改变动力学。盒子固定，给出 `--density` 时按该密度缩放。若要指定压强，请先用 `fluid state` 求出密度。每个截断半径都须小于盒子边长的一半。

The summary records the extra steps as `energy_averaging_steps` (half of `--equilibrate`, rounded down). With zero extra steps the current frame supplies the potential energy. Displacement frames remain evenly spaced even if the last production step falls between frames.

汇总中的 `energy_averaging_steps` 记录额外的能量平均步数，取 `--equilibrate` 的一半向下取整。若为零，直接使用当前帧的势能。位移帧保持等间隔，最后一个生产步不一定落在位移帧上。

| Option | Advice · 建议 |
| --- | --- |
| `--window` | Upper limit of the integral, 5 by default. Look at the running integral in the report. It has to level off well before the end. A longer window costs precision. / 积分上限，默认 5。报告中的累积积分应在窗口结束前早已变平，窗口越长误差越大。 |
| `--sample-every` | Steps between stress samples, 5 by default. The stress loses most of its correlation within about 0.1–0.2 time units, so keep several samples in that time. The slow rest still contributes a third of the viscosity near the triple point. / 应力采样间隔，默认 5 步。应力在约 0.1–0.2 个时间单位内失去大部分关联，其间应有数个样本。三相点附近，此后的缓慢部分仍贡献约三分之一的黏度。 |
| `--diffusion-window` | Longest displacement time, a tenth of the sampled time by default. The slope comes from its second half. A gas needs a longer window, because its particles remember their velocity for longer. / 位移曲线的最长时间，默认为采样时间的十分之一，斜率取后半段。气体粒子保持速度的时间更长，需要更长的窗口。 |
| `--seeds`, `--steps` | The error falls with the square root of the total length. Eight runs of 100,000 steps reach about 4 % for a dense Lennard-Jones liquid, and 2.5 % with `--window 2.5`. / 误差随总长度的平方根下降。稠密 Lennard-Jones 液体用八次 100,000 步约达 4 %，设 `--window 2.5` 时约达 2.5 %。 |

Mixtures give one diffusion coefficient per species. Cubic boxes also list the value extrapolated to an infinite system. The report warns when the integral or the slope of the displacements still changes late in its window, when the energy drifts, when an interaction has no cutoff, and in 2D, where the viscosity does not converge.

混合物逐物种给出扩散系数，立方盒还给出外推到无限体系的数值。积分或位移曲线的斜率在窗口后段仍在变化、能量漂移、某种相互作用没有截断，或体系为二维（黏度不收敛）时，报告会给出警告。

## 从保存的帧继续 · Continue from a saved frame

```sh
./particle-dance run out/state/config.yml --steps 0 \
  --start-from out/state/final_seed1.xyz --out-json out/check.json
./particle-dance run out/state/config.yml --steps 50000 --seed 1 \
  --start-from out/state/final_seed1.xyz --out-dir out/longer
```

`--start-from` takes particles, box, velocities, unwrapped positions and step number from an Extended XYZ file, and everything else from the configuration. `--start-frame` picks a frame, the last one by default. The summary records the file hash and the frame. A frame without velocities gets thermal ones, and a frame without a box keeps the configured one. The Nosé–Hoover variable is not stored in the file and starts from zero. To fix the volume, set `barostat: none` in a copy of the configuration. To continue an interrupted run exactly, with its thermostat and samples, use [`--checkpoint` and `--resume`](USER-GUIDE.en.md#run-config_yml) instead.

`--start-from` 从 Extended XYZ 文件读取粒子、盒子、速度、展开坐标和步数，其余设置取自配置。`--start-frame` 选择帧，默认最后一帧。汇总文件记录文件哈希和帧号。没有速度的帧按温度重新抽取速度，没有盒子的帧沿用配置的盒子。文件不含 Nosé–Hoover 变量，继续时从零开始。若要固定体积，请在配置副本中设 `barostat: none`。若要原样继续中断的运行，包括控温器状态和已有样本，请改用 [`--checkpoint` 和 `--resume`](USER-GUIDE.zh-CN.md#run-config_yml-无窗口模拟)。

An explicit all-zero velocity column starts every particle at rest. If an older file used zeros as placeholders, remove the velocity property from the header and its columns from the rows to request thermal initialization.

速度列全为零时，所有粒子从静止开始。如果旧文件用零占位，请同时删除帧头中的速度属性和每行对应的数据列，让程序按温度初始化速度。

<a name="validation"></a>

## 验证 · Validation

![Left, pressure against density with NIST data. Right, running viscosity integral with the published value.](fluid-validation/validation.png)

Left, densities from `fluid state` (dots) inside the NIST values (rings). Right, the running viscosity integral near the triple point with its standard error, and the published value. The curve runs to $t = 5$, while the table below takes its value at $t = 2.5$. [Data and figure script](fluid-validation/)

左图为 `fluid state` 得到的密度（圆点）与 NIST 数据（圆环）。右图为三相点附近的黏度累积积分及标准误，虚线为文献值。曲线画到 $t = 5$，下表取 $t = 2.5$ 处的值。[数据与绘图脚本](fluid-validation/)

### 状态方程 · Equation of state

Lennard-Jones particles with a linear force shift at 2.5σ, compared with the [NIST LAMMPS reference](https://www.nist.gov/mml/csd-mml/informatics/lammps-md-equation-state-pressure-vs-density-linear-force-shifted-potential). Each state imposes the NIST pressure and measures the density. GPU, 2,744 particles, four seeds of 20,000 steps. All densities agree within 0.2 % and all energies within 0.4 %.

The largest deviation in units of its error is the energy at $T = 1.5$, $\rho = 0.9$, 0.15 % or 3.9 standard errors below NIST. At this fixed density the program gives −3.8798 ± 0.0009 with the time step 0.004 and −3.8810 ± 0.0008 with 0.002, so its own time step is not the cause. NIST used a time step of 0.005 with a Nosé–Hoover thermostat. The thermostat then holds the kinetic temperature, and the positions are sampled about 0.3 % hotter, which is enough to explain the difference.

采用在 2.5σ 处线性移力的 Lennard-Jones 势，与 NIST 的 LAMMPS 参考数据比较。每个状态施加 NIST 给出的压强并测量密度。GPU，2,744 个粒子，四个种子各 20,000 步。密度偏差均在 0.2 % 以内，能量偏差均在 0.4 % 以内。

以误差衡量，偏差最大的是 $T = 1.5$ 且 $\rho = 0.9$ 时的能量，比 NIST 低 0.15 %，相当于 3.9 倍标准误。固定该密度时，本程序以 0.004 的时间步得到 −3.8798 ± 0.0009，以 0.002 得到 −3.8810 ± 0.0008，可见原因不在本程序的时间步。NIST 采用 0.005 的时间步和 Nosé–Hoover 控温，控温器控制的是动能温度，而位置分布的温度高出约 0.3 %，足以解释这一差别。

| $T$ | $P$ | NIST $\rho$ | `fluid state` $\rho$ | NIST $U/N$ | `fluid state` $U/N$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.75 | 0.9281 | 0.8 | 0.80034 ± 0.00048 | −4.319 | −4.3216 ± 0.0027 |
| 0.75 | 3.01 | 0.9 | 0.90029 ± 0.00030 | −4.732 | −4.7353 ± 0.0020 |
| 1 | 0.0423 | 0.05 | 0.05009 ± 0.00014 | −0.3344 | −0.3355 ± 0.0018 |
| 1 | 0.9132 | 0.7 | 0.70030 ± 0.00070 | −3.624 | −3.6269 ± 0.0039 |
| 1 | 2.206 | 0.8 | 0.80004 ± 0.00046 | −4.087 | −4.0878 ± 0.0026 |
| 1 | 4.782 | 0.9 | 0.90027 ± 0.00028 | −4.423 | −4.4252 ± 0.0018 |
| 1.5 | 0.1349 | 0.1 | 0.10011 ± 0.00028 | −0.5241 | −0.5256 ± 0.0016 |
| 1.5 | 0.3834 | 0.3 | 0.3001 ± 0.0012 | −1.484 | −1.4846 ± 0.0062 |
| 1.5 | 2.495 | 0.7 | 0.69996 ± 0.00043 | −3.316 | −3.3159 ± 0.0023 |
| 1.5 | 7.886 | 0.9 | 0.90065 ± 0.00032 | −3.876 | −3.8819 ± 0.0014 |

[OpenMM](https://openmm.org) with its own Monte Carlo barostat provides a second, independent check of the same model. Both programs ran 1,000 particles with eight seeds of 40,000 steps. / [OpenMM](https://openmm.org) 用自带的 Monte Carlo 控压器对同一模型作第二项独立检验。两个程序均为 1,000 个粒子，八个种子各 40,000 步。

| $T$ | $P$ |  | OpenMM | `fluid state` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9132 | $\rho$ | 0.69964 ± 0.00040 | 0.70042 ± 0.00033 |
| 1 | 0.9132 | $U/N$ | −3.6229 ± 0.0023 | −3.6276 ± 0.0019 |
| 1.5 | 0.3834 | $\rho$ | 0.29986 ± 0.00079 | 0.29946 ± 0.00052 |
| 1.5 | 0.3834 | $U/N$ | −1.4851 ± 0.0038 | −1.4834 ± 0.0028 |

### 体积涨落 · Volume fluctuations

A barostat can give the right density and still produce wrong fluctuations. For every system size the compressibility from fluctuations, integrated over the pressure, equals $\ln(\rho_2/\rho_1)$ between the two ends. The table gives both sides of this identity as a mean over the range of pressure. CPU, 216 particles, eight seeds of 100,000 steps at three pressures. The barostat time is 0.25, so that 10–40 % of the volume moves are rejected and the acceptance rule is tested as well.

控压器可能给出正确的密度，涨落却是错的。由涨落求得的压缩率对压强积分，应等于两端之间的 $\ln(\rho_2/\rho_1)$，对任何体系大小都成立。下表把等式两边都换算为该压强范围内的平均值。CPU，216 个粒子，三个压强各八个种子、100,000 步。控压时间常数取 0.25，使 10–40 % 的体积移动被拒绝，从而同时检验接受规则。

| $T$ | $P$ | $\kappa_T$ from densities / 由密度 | $\kappa_T$ from fluctuations / 由涨落 |
| ---: | ---: | ---: | ---: |
| 1 | 0.731–1.1 | 0.1771 ± 0.0026 | 0.1733 ± 0.0034 |
| 1.5 | 0.307–0.46 | 2.368 ± 0.022 | 2.396 ± 0.036 |

### 黏度与扩散 · Viscosity and diffusion

Published values use the full potential. A force shift at 5σ stands in for it here, with 1,331 particles, eight seeds of 100,000 steps and integrals up to $t = 2.5$. Values are compared without the size correction, because the reference simulations have a similar size. / 文献采用完整势，此处以 5σ 处移力近似，1,331 个粒子，八个种子各 100,000 步，积分到 $t = 2.5$。文献体系大小相近，因此直接比较未作尺寸修正的扩散系数。

| $T$ | $\rho$ | Published $\eta$ | `fluid viscosity` $\eta$ | Published $D$ | `fluid viscosity` $D$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.722 | 0.8442 | 3.258 ± 0.033 | 3.223 ± 0.079 | 0.0326 | 0.03258 ± 0.00017 |
| 1 | 0.7 | 1.222 ± 0.037 | 1.201 ± 0.032 | 0.11111 | 0.11122 ± 0.00038 |
| 1.2 | 0.9 | 3.63 ± 0.11 | 3.848 ± 0.094 | 0.048709 | 0.04858 ± 0.00014 |

All six values agree within 1.6 combined errors. The published viscosities carry an uncertainty of 1 % at the triple point and 3 % elsewhere. / 六个数值均在 1.6 倍合并误差以内。文献黏度在三相点处的不确定度为 1 %，其余为 3 %。

References: [Meier, Laesecke and Kabelac, 2004](https://doi.org/10.1063/1.1770695) and [Meier's dissertation](https://hsu-hh.de/thermodynamik/wp-content/uploads/sites/741/2017/09/Dissertation-Meier.pdf), tables D.2, D.3 and D.7. For the triple point, [Viscardy, Servantie and Gaspard, 2007](https://doi.org/10.1063/1.2724820) report 3.291 ± 0.057.

### 重复这些检验 · Repeat the checks

```sh
python -m pip install ".[research]"
particle-fluid-benchmark eos response openmm transport --binary ./particle-dance --out checks
```

The command writes one CSV per part. A value fails if it is off by more than four combined errors and more than a small tolerance, or if the errors are too large to prove anything. `openmm` needs OpenMM from the same extra. On a busy Apple M-series laptop `eos` took 30 minutes, `response` 15, `openmm` 20 and `transport` about 90.

命令为每一部分写出一个 CSV。若偏差同时超过四倍合并误差和设定的小容差，或误差过大而无法说明问题，则判为未通过。`openmm` 需要同一扩展依赖中的 OpenMM。在同时运行其他任务的 Apple M 系列笔记本上，`eos` 用时 30 分钟，`response` 15 分钟，`openmm` 20 分钟，`transport` 约 90 分钟。

Unit tests add exact cases. The volumes of an ideal gas and of an elastic box follow their exact distributions for several move sizes, fluctuations equal thermodynamic derivatives, every component of the pressure tensor equals a strain derivative of the energy, and both engines agree.

单元测试另含精确算例：理想气体与弹性盒的体积在不同移动幅度下符合精确分布，涨落等于热力学导数，压强张量的每个分量等于能量对应变的导数，两个引擎结果一致。

## 限制 · Limits

- Boxes change isotropically. Solids under shear stress and membranes need separate control of each edge, which is not available. / 盒子各向同性缩放。受剪切应力的固体和膜需要分别控制各边，目前不支持。
- Every interaction needs a finite range, and each box edge must exceed twice that range. Moves that would break this are refused and counted. / 每种相互作用都要有有限作用距离，盒子各边须大于其两倍。违反条件的移动会被拒绝并计数。
- Standard errors assume that the runs reached the same equilibrium. A supercooled liquid or a glass can pass every check and still depend on its preparation. / 标准误以各次运行达到同一平衡为前提。过冷液体或玻璃即便通过所有检查，结果仍可能依赖制备过程。
- The viscosity does not converge in 2D. Its value then depends on the box and on the window. / 二维体系的黏度不收敛，数值取决于盒子和窗口。
- On the GPU, energies and virials are summed in single precision. For systems of several hundred thousand particles compare with the CPU backend. / GPU 以单精度累加能量和维里。粒子数达数十万时，请用 CPU 后端核对。
- Trajectory readers in the analysis commands expect a fixed box. To analyze structure, continue a saved frame at fixed volume with `--start-from` and `barostat: none`. / 轨迹分析命令要求盒子固定。分析结构时，请设 `barostat: none`，并用 `--start-from` 从保存的帧开始恒容运行。
