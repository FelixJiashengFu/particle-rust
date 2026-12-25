# 可复现的粒子模拟 · Reproducible particle simulations

[大规模实验 · Large studies](STUDIES.md) · v0.18.1 · resume, parts, precision

[恒压模拟与流体性质 · Constant pressure, viscosity and diffusion](FLUIDS.md) · v0.17.0 · NIST + OpenMM

[二维自由能与代表构象 · 2D landscapes and representative frames](LANDSCAPE.md) · v0.16.0 · MDAnalysis + MDTraj

[研究工具选型 · Ecosystem](RESEARCH-ECOSYSTEM.md) · [采样 · Sampling](SAMPLING.md) · [局部有序 · Local order](LOCAL-ORDER.md) · [散射 · Scattering](SCATTERING.md) · [MCP](RESEARCH-MCP.md)

[Energy Lab · 制氢与电池研究](ENERGY.md) connects native charge transport with a fit-window diagnostic and provides separate analysis of electrolysis measurements, hydrogen adsorption calculations and battery cycling data.

[伞形采样与自由能 · Umbrella sampling and free energy](UMBRELLA.md) combines native WHAM, block bootstrap, independent PyMBAR checks, OpenMM reference systems and PLUMED COLVAR import.

## 三种子实验 · Run a study

在解压目录或仓库根目录操作。仅用原生程序即可分析随包提供的轨迹。macOS 和 Linux 使用以下命令。源码构建请先运行 `cargo build --release --locked -p hive-app`，将下面的程序路径换成 `$PWD/target/release/particle-hive-rs`。

Start in the extracted archive. For source builds, substitute the executable in `target/release`. Native scattering works without Python. The following example is a short software check.

```sh
export HIVE_BIN="$PWD/particle-hive-rs"
"$HIVE_BIN" trajectory structure-factor docs/phase-gallery/frames/ionic-film.xyz.gz --k-max 2
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[research]"
python tools/research.py run tools/examples/shifted-lj.yml --out out/lj \
  --seeds 17 42 73 --steps 400 --thermo-every 4 --xyz-every 40 \
  --cutoff 1.7 --k-max 8 --check-lj 1 1 2.5
python tools/research.py verify out/lj
```

Open **out/lj/index.html** locally. Toggle seeds to compare energy and structure. The study is built in `out/lj.partial`. If a later seed fails or you stop it, the finished seeds stay there and the message names the folder. Move or delete it before you start again. `verify` checks every file against its checksum and `config.yml` against the hash in the manifest. For native Windows use `$env:HIVE_BIN = (Resolve-Path .\particle-hive-rs.exe).Path` in PowerShell. The optional research environment targets Python 3.12 on macOS and Linux. For Windows use the Linux build in WSL with a Linux Python environment.

打开 **out/lj/index.html**，勾选不同种子，核对势能和结构曲线。加 `--backend gpu` 可选 GPU。第二次运行要换输出目录。命令只使用指定的本机程序，在 `out/lj.partial` 中工作，成功后才移到目标路径。如果后面的种子失败或中途停止，已完成的种子保留在该文件夹中，错误信息会给出路径。重新开始前请先移走或删除它。若 OpenMM 数值不符，保留失败记录并以非零状态退出。建议先读取报告和诊断，再决定是否延长。

| 问题 · Question | 检查方法 · Check |
| --- | --- |
| 力和能量是否对得上？ | 查看各个 `seed-N-openmm.json`。逐帧对照相同坐标的总势能与每个力分量。未运行时显示未对照。 |
| 能量与热力学有多少独立信息？ | 读 `diagnostics.json` 的多观测量窗口（势能、温度、压强、动能与局部/全局键序）、有效样本数、修正标准误和共同尾段 R̂。也可用 `--start-step` 指定固定后半段复查。 |
| 有序是否只出现在局部？ | 对照 `seed-N-order.csv` 的局部均值、全局序和合格比例，或查看 `diagnostics.json` 中键序的平衡后汇总。用 GSD 查看空间分布。 |
| 哪个尺度的起伏最强？ | 看 `seed-N-sk.csv` 的波数与模式数。研究包在第二阶段按共同平衡起点 `sk_start_step`（或 `--start-step` 指定步数）计算 S(k)，自动排除早期晶格弛豫；用 `--per-mode` 复核方向。 |
| 可以复算吗？ | `config.yml` 为输入原件。每个种子有热力学 CSV、汇总 JSON 和稳定 ID 的 XYZ.gz。清单记录两阶段命令、`sk_start_step`、`sk_window_mode`、种子、步长间隔、运行平台及程序和脚本哈希。 |

**Study limits.** Use 1–64 distinct seeds, fixed composition, orthorhombic periodic boundaries and a constant protocol. Keep steps divisible by both strides and retain at least eight thermodynamic samples. During an OpenMM check the XYZ stride must be a multiple of the thermo stride. Pass `--start-step N` to force a manual `S(k)` start step instead of the automatic post-equilibration `common_start_step`. If automatic detection exceeds the last XYZ frame, the bundle falls back to the latest XYZ frame and records a `short_sk_window` warning. For annealing use the standalone tools over separately identified fixed stages. See [grid and memory limits](SCATTERING.md) before scaling. For longer runs increase the XYZ stride as needed. A `.xyz.gz` output now contains one gzip member per frame and can be read by HIVE or Python gzip.

**先看数据再谈相变。** 短模拟的各个副本从相同晶格出发，速度随机。研究包已自动在第二阶段用共同平衡起点计算 `S(k)` 并在 `diagnostics.json` 中同时诊断势能、温度、压强、动能和键序；但仍应对固定后半段复核，改变盒长和邻域半径，保留未通过的对照。退火过程请分段，整段扫描含变温历史时不应用平衡采样误差。

```sh
python tools/sampling.py out/lj/seed-17.csv out/lj/seed-42.csv out/lj/seed-73.csv \
  --start-step 200 --no-detect --column potential_energy
"$HIVE_BIN" trajectory structure-factor out/lj/seed-17.xyz.gz --start-step 200 --k-max 8 --per-mode
python tools/local_order.py out/lj/seed-17.xyz.gz --start-step 200 --cutoff 1.7
```

## 势函数与独立复算 · Force and energy checks

Each Lennard–Jones pair can opt in with `shiftedForceCutoff`. With $F=-dU/dr$ and $r<r_c$ the CPU and GPU use

$$
U_{sf}(r)=U(r)-U(r_c)+(r-r_c)F(r_c),\qquad F_{sf}(r)=F(r)-F(r_c).
$$

Both vanish for $r\ge r_c$. This follows the [LAMMPS shifted-force convention](https://docs.lammps.org/pair_lj_smooth_linear.html). For this option use a positive σ, nonnegative ε and a cutoff greater than 0.0001, at most `minGridSize` and below half every periodic length. Avoid force and speed clipping. When this parameter is omitted, legacy LJ retains its grid-neighborhood behavior and has no explicit spherical cutoff. Other interactions keep their original conventions.

示例中的 **1.7** 是判定局部近邻的半径，**2.5** 是力场截断，**8** 是最大角波数，三者含义不同。可选 `simulation.initialLattice: true` 把粒子置于等分小格中心。二维要求平方数，三维要求立方数。实际间距由盒长和格点数决定，需要检查与粒子尺寸及势能尺度的匹配。默认随机初始化只能尽量减轻重叠。高密度体系请检查初始势能、最近邻距离及限幅。

```sh
python tools/openmm_check.py out/lj/seed-17.xyz.gz out/lj/seed-17.csv --sigma 1 --epsilon 1 --rc 2.5
```

[OpenMM Reference](https://docs.openmm.org/latest/api-python/generated/openmm.openmm.CustomNonbondedForce.html) differentiates a single-species energy expression. The check accepts explicit σ, ε and cutoff and does not infer a force field from the YAML. Use matching parameters with **only** this force and no external fields. Positions and energies are assigned the numerical values of model coordinates and model energies in OpenMM's nm and kJ/mol convention solely for this calculation. No physical calibration is implied. A 2D film is embedded at z=0, with images beyond the cutoff. No long-range correction is added.

After six-place XYZ rounding and single-precision integration the regression limits are $|\Delta U|\le 0.002+2\times10^{-5}|U_{ref}|$ and $|\Delta F_i|\le 0.002+10^{-4}|F_{i,ref}|$ for every active component. If no frame has a reference potential or force component above the 0.002 absolute floor, an otherwise successful audit is inconclusive and exits nonzero. Investigate failures, including clipped forces, other interactions, coordinate precision and mismatched times. Passing only establishes agreement on the saved snapshots. It cannot validate units, equilibration, dynamics or a material property.

## 复现与 AI 工具 · Reuse and agent access

`manifest.json` uses either `hive-research/1` (single-condition Python research bundles) or the unified `hive-study/2` contract emitted natively by `particle-hive-rs sweep` and `particle-hive-rs lab` (recording `study_kind`, backend, seeds, steps, parameter axes, condition references, artifact pointers, `binary_version`, diagnostics status, and `openmm_passed`). Every bundle includes [RO-Crate 1.2](https://www.researchobject.org/ro-crate/specification/1.2/root-data-entity.html) metadata (`ro-crate-metadata.json`) and `SHA256SUMS.txt` covering payloads and metadata. Verify any `research`, `sweep`, or `lab` bundle with `python tools/research.py verify <dir>` before analysis.

To attach per-condition PyMBAR equilibration and split-chain R̂ convergence diagnostics to a native `sweep` or `lab` bundle (`hive-study/2`) and reseal `ro-crate-metadata.json` and `SHA256SUMS.txt`:

```sh
python tools/research.py diagnose out/sweep-dir
python tools/research.py verify out/sweep-dir
```

三个项目技能位于 `.agents/skills`。在支持 Agent Skills 的客户端里打开仓库或解压目录，示例提示如下。技能会指导分析步骤，运行 Python 计算仍需相应依赖。对已有数据可单独接入[只读 MCP](RESEARCH-MCP.md)，不会自动注册或上传研究包。

- `$hive-ensemble 用三个独立种子跑移力 LJ 示例，核对 OpenMM，比较自动去平衡段和固定后半段，列出所有采样警告。`
- `$hive-structure 比较图库里胶体三个阶段的局部和全局六重序，用方向分辨的 S(k) 复核，说明能否证明相变。`
- `$hive-qm-bridge 检查这个模型能否映射到真实原子，再决定是否适合做周期 xTB 或分子量化。`

The three project skills cover ensemble auditing, structure interpretation and quantum-reference selection. Each can be used independently of the optional local MCP server. The nine read-only MCP tools list studies across research, sweep and lab bundles, compare paired conditions, page through condition summaries, report multi-observable sampling diagnostics, summarize per-seed provenance/caveats/OpenMM errors and post-equilibration order, and page through thermo, order and scattering results.

## 步长减半 · Independent integration check

```sh
python tools/timestep_check.py --out out/nve
```

This controlled test uses the bundled LJ model with velocity Verlet and no thermostat. It runs 125, 250 and 500 updates at Δt = 0.008, 0.004 and 0.002 with the same seed, total duration and **126 shared observation times**. Each condition retains its YAML, native summary and thermo CSV. [physical_validation](https://physical-validation.readthedocs.io/en/stable/examples/integrator_validation.html) compares adjacent total-energy standard deviations against the second-order expectation of four. Read `convergence.json` for the measured ratios and maximum relative deviation. The command reports the result without imposing a universal threshold.

独立的微正则系综检查固定了构型、速度种子和观测时刻。CPU 上种子 42 的两次比值约为 4.02 和 4.10，最大相对偏差约 2.46%。这里只检验所选步长范围内的二阶趋势。若比值异常，应排查势能不连续、限幅、浮点舍入和能量漂移。不能据此推断长时间稳定性或温控系综的正确性。可另选新目录加 `--backend gpu` 复测。

## Native lab and Apple Silicon tests · 原生实验室与 Apple Silicon 测试

Use the [native materials lab](MATERIALS-LAB.md) for interactive paired comparisons, crystal editing and offline reports without a Python environment. The optional Python 3.12 test stack remains useful for the independent scientific checks.

The Apple Silicon test pin uses the [upstream PySCF v2.15.1 commit](https://github.com/pyscf/pyscf/tree/643c127ea6f86811de060a7845184bf51235e5be). The PyPI source distribution tested on arm64 macOS lacked a required libxcfun patch. The pinned repository includes it. Building from source requires developer tools, Git, network access to fetch dependencies and additional build time.

Apple Silicon 上的可选量化测试从 PySCF 官方 v2.15.1 对应提交编译，以补齐已发布源码包缺少的补丁。运行材料实验室本身不需要安装这些 Python 依赖。
