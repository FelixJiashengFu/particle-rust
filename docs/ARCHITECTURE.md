# Architecture Guide / 架构设计文档

> 🌐 [English README](../README.md) | [简体中文 README](../README.zh-CN.md) | **Architecture Guide** | [Theory / 理论](THEORY.md) | [⬇️ Releases](https://github.com/FelixJiashengFu/particle-rust-dance/releases)
>
> **particle-hive-rs** — 基于 Rust (`wgpu 30` + `egui 0.38`) 的新一代 GPU 力场与分子动力学交互式仿真平台。  
> **particle-hive-rs** — A next-generation GPU force-field & molecular dynamics interactive simulator in Rust (`wgpu 30` + `egui 0.38`).

---

## 1. 四 Crate 分层架构 / Four-Crate Workspace Architecture

### 中文说明
整个工作区划分为四个职责正交的 crate，分管仿真模型、分析算法、GPU 计算与渲染、桌面交互界面：

1. **`crates/hive-core`**（纯物理配置、势能真值与 CPU 参考求解器）
   - [config 模块](../crates/hive-core/src/config/mod.rs)：定义 `SimulationConfig`、`SimSettings`、3 种边界条件（`Periodic` / `SoftWall` / `Reflect`）、3 种积分器（`VelocityVerlet` / `Langevin` / `Minimize`）、4 种控温器（`None` / `Berendsen` / `Langevin` / `NoseHoover`）、`RuntimeOverrides`、多阶段退火 `AnnealStage`、化学反应 `ReactionDef`、动态成键规则 `BondRule`，以及将任意 `minGridSize` 自动缩放至 `MAX_GRID_CELLS = 262,144` 以内的 `effective_grid()`。
   - [potentials 模块](../crates/hive-core/src/potentials/mod.rs)：实现 9 种两体势、3 体 `StillingerWeber` 解析梯度及 5 种外力场，采用统一符号约定 $`F(r) = -\mathrm{d}V/\mathrm{d}r`$ （沿着 $`\mathbf{x}_i - \mathbf{x}_j`$ 为正表示排斥）。
   - [gpu_types.rs](../crates/hive-core/src/gpu_types.rs)：定义与 WGSL 逐字节对齐的 `#[repr(C)]` `Pod + Zeroable` GPU 数据结构。
   - [yaml_compat 模块](../crates/hive-core/src/yaml_compat/mod.rs)：支持上游 `0ffz/particle-hive` 的 YAML 配置格式，支持 `!param;min=...;max=...` 标签预处理提取、UTF-8 BOM 与多语言注释、两种 `interactions` 嵌套顺序、`coulomb` 别名及语义校验。
   - [presets.rs](../crates/hive-core/src/presets.rs)：内置 28 个开箱即用的物理与材料仿真预设。
   - [cpu_sim 模块](../crates/hive-core/src/cpu_sim/mod.rs)：基于 Rayon + 空间网格的 CPU 参考引擎 `CpuSimulation`，用于无 GPU 仿真及指定测试场景下的 CPU/GPU 数值对照。并行求和的分块只取决于粒子数（[ordered_sum.rs](../crates/hive-core/src/cpu_sim/ordered_sum.rs)、[scatter.rs](../crates/hive-core/src/cpu_sim/forces/scatter.rs)），因此任意线程数下结果逐位一致。
   - [barostat.rs](../crates/hive-core/src/barostat.rs)：恒压体积移动的提议、接受判据、随机数与盒子下限，两个引擎共用。[stress.rs](../crates/hive-core/src/stress.rs) 定义压强张量 `PressureTensor`。
2. **`crates/hive-analytics`**（实时统计物理与轨迹分析）
   - 提供热力学量（[thermo.rs](../crates/hive-analytics/src/thermo.rs)）、速率分布与麦克斯韦–玻尔兹曼对比（[velocity.rs](../crates/hive-analytics/src/velocity.rs)）、MIC 径向分布函数 $`g(r)`$ （[rdf.rs](../crates/hive-analytics/src/rdf.rs)）、基于 `orig_id` 的均方位移 MSD 与扩散系数（[msd.rs](../crates/hive-analytics/src/msd.rs)）、2D $`\psi_4/\psi_6`$ 与 3D Steinhardt $`q_4/q_6`$ （[order 模块](../crates/hive-analytics/src/order/mod.rs)）、通用空间网格 DBSCAN 聚类（[clustering.rs](../crates/hive-analytics/src/clustering.rs)）、MIC 成键检测（[bonds.rs](../crates/hive-analytics/src/bonds.rs)）、Extended XYZ / CSV / JSON 导出（[export 模块](../crates/hive-analytics/src/export/mod.rs)），以及恒压响应函数、Green–Kubo 黏度与自扩散（[fluid 模块](../crates/hive-analytics/src/fluid/mod.rs)）。
3. **`crates/hive-gpu`**（`wgpu 30` WGSL 计算管线与 3D 离屏光线球渲染器）
   - [compute 模块](../crates/hive-gpu/src/compute/mod.rs) 与 [engine 模块](../crates/hive-gpu/src/engine/mod.rs)：管理双缓冲粒子状态、动态偏置均匀缓冲区环（64 槽位批量步进）、GPU 树形归约、多级 Blelloch 前缀和空间哈希，以及实时着色/成键提取。
   - [prefix_sum.rs](../crates/hive-gpu/src/prefix_sum.rs)：零 CPU 回传的 3 级 Blelloch 排他前缀和管线（三级结构的理论容量为 $`512^3`$，实际受 GPU 缓冲区大小和调度上限限制）。
   - [renderer 模块](../crates/hive-gpu/src/renderer/mod.rs) 与 [camera.rs](../crates/hive-gpu/src/camera.rs)：渲染至自持 `Rgba8Unorm` + `Depth32Float` 离屏纹理，供 `egui_wgpu::CallbackTrait` 与无头 PNG 导出共享完全一致的渲染管线。
4. **`crates/hive-app`**（双模式 CLI + Pro Scientific Studio 桌面前端）
   - 二进制程序 `particle-hive-rs`（[main.rs](../crates/hive-app/src/main.rs)、[cli 模块](../crates/hive-app/src/cli/mod.rs)、[headless 模块](../crates/hive-app/src/headless/mod.rs)、[studio_app.rs](../crates/hive-app/src/studio_app.rs)）同时支持交互式 `eframe`/`egui_plot` 工作室与 20 个 CLI 子命令（`gui` / `run` / `analyze` / `sweep` / `paired-sweep` / `trajectory` / `compare` / `energy` / `fluid` / `umbrella` / `landscape` / `deepmd` / `bench` / `render` / `validate` / `lab` / `zao` / `crystal` / `presets` / `themes`）。

### English Overview
The workspace separates the simulation model, analytics, GPU compute and rendering, and desktop and CLI presentation into four crates:

1. **`crates/hive-core`**: Pure-Rust simulation model (`config/`), implemented force and potential formulas (`potentials/`), shared GPU ABI types (`gpu_types.rs`), `0ffz/particle-hive`-compatible UTF-8-safe YAML parser (`yaml_compat/`), deterministic initializer (`init.rs`), 28 built-in presets (`presets.rs`), the volume moves shared by both engines (`barostat.rs`), and the Rayon spatial-grid reference solver `CpuSimulation` (`cpu_sim/`). The parts of its parallel sums depend only on the number of particles ([`ordered_sum.rs`](../crates/hive-core/src/cpu_sim/ordered_sum.rs), [`scatter.rs`](../crates/hive-core/src/cpu_sim/forces/scatter.rs)), so the results are the same bits with any number of threads.
2. **`crates/hive-analytics`**: Statistical mechanics and structural post-processing (`thermo.rs`, `velocity.rs`, `rdf.rs`, `msd.rs`, `order/`, `clustering.rs`, `bonds.rs`, `export/`), constant-pressure response functions, Green–Kubo viscosity and self-diffusion (`fluid/`), backed by a dense+hash MIC spatial accelerator (`spatial/`).
3. **`crates/hive-gpu`**: `wgpu 30` GPU simulation engine (`GpuSimulation`), multi-level Blelloch prefix sum (`PrefixSumPipeline`), 3D/2D camera & ray-sphere picking (`Camera3D`), and shared offscreen renderer (`SceneRenderer`).
4. **`crates/hive-app`**: Binary `particle-hive-rs` exposing both the `eframe` + `egui` + `egui_plot` Scientific Studio GUI and 20 CLI `Command` subcommands (`gui`, `run`, `analyze`, `sweep`, `paired-sweep`, `trajectory`, `compare`, `energy`, `fluid`, `umbrella`, `landscape`, `deepmd`, `bench`, `render`, `validate`, `lab`, `zao`, `crystal`, `presets`, `themes`).

```mermaid
flowchart LR
    Core["hive-core (Config, Potentials, YAML, CpuSimulation)"]
    Analytics["hive-analytics (Thermo, RDF, MSD, Order, DBSCAN, I/O)"]
    Gpu["hive-gpu (WGSL Compute, Blelloch Scan, SceneRenderer)"]
    App["hive-app (particle-hive-rs CLI + egui Studio)"]

    Core --> Analytics
    Core --> Gpu
    Core --> App
    Analytics --> App
    Gpu --> App
```

---

## 2. GPU 内存布局与存储绑定 / GPU Memory Layout and Storage Bindings

### 中文说明
Rust 的共享结构体在 [gpu_types.rs](../crates/hive-core/src/gpu_types.rs) 与 [types.rs](../crates/hive-gpu/src/types.rs) 中定义。字段通常以 16 字节的四分量向量组织，由 `bytemuck` 做字节上传，[布局测试](../crates/hive-gpu/tests/wgsl_validation/abi_and_uniforms.rs)比对 Rust 字节大小、字段偏移和 WGSL 布局。

| 结构体 | 大小 (Bytes) | 存储位置 / 用途 |
| --- | ---: | --- |
| `ParticleGpu` | 64 | `pos_radius`, `vel_inv_mass`, `force_pot`, `meta [type_id, orig_id, cluster_id, flags]` |
| `AuxParticleGpu` | 16 | `[unwrapped_x, unwrapped_y, unwrapped_z, local_count]`（用于 MSD 与 Tersoff 配位数） |
| `SpeciesGpu` | 144 | 物种颜色、质量/逆质量/半径/电荷、`convertTo` 规则、5 种个体外力参数 |
| `PairInteractionGpu` | 240 | $`N_{\text{sp}} \times N_{\text{sp}}`$ 查表：9 种两体势参数、Stillinger–Weber 参数与成键渲染规则 |
| `SimUniformsGpu` | 160 | 网格维度、步数与该步的随机密钥、积分器/控温器/边界模式、时间步、控温参数、边界参数和鼠标笔刷 |
| `GpuStatsOut` | 16 | GPU 归约输出 `[sum_v2, sum_ke, sum_pe, sum_virial]` |
| `ReactionRuleGpu` | 32 | 临近双分子反应 `[reactant_a, reactant_b, product_a, product_b]` 与 `[cutoff, prob, barrier, 0]` |
| `VisualUniformsGpu` | 144 | 染色模式、科学色表、手动值域、球体缩放、光照、雾化及可见性、色值和空间筛选参数 |
| `CameraUniformsGpu` | 336 | `view`, `proj`, `view_proj`, `inv_proj` 及相机基向量与视口尺寸 |
| `BondInstanceGpu` | 48 | `[pos_a, radius]`, `[pos_b, bitcast(style)]`, `[r, g, b, a]` |
| `DrawIndirectArgsGpu` | 16 | 间接绘制参数（72 顶点的 12 边圆柱，`instance_count` 记录待绘制键数） |
| `ThermoStateGpu` | 32 | Nose–Hoover $`\xi`$ 、控温缩放因子及预留调试字段 |

计算阶段按每阶段最多 8 个存储缓冲区设计。[compute 模块](../crates/hive-gpu/src/compute/mod.rs)（[compute/stages/](../crates/hive-gpu/src/compute/stages/mod.rs)）将整个计算管线拆分为 16 个独立绑定组，每个组绑定数量如下：
- `bgl_spatial_hash`：8 个 Storage Buffer（`particles_src`, `aux_src`, `cell_counts`, `cell_offsets`, `cell_cursor`, `particles_dst`, `aux_dst`, `cell_items`）
- `bgl_verlet`：3 个 Storage Buffer
- `bgl_local_count`：4 个 Storage Buffer
- `bgl_sw_build`：6 个 Storage Buffer（`particles_in`, `cell_offsets`, `cell_counts`, `pair_table`, `sw_bonds`, `sw_counts`）
- `bgl_sw_eval`：8 个 Storage Buffer（`particles_in`, `cell_offsets`, `cell_counts`, `pair_table`, `sw_bonds`, `sw_counts`, `particles_out`, `sw_triplets`）
- `bgl_forces`：8 个 Storage Buffer（`particles_in`, `aux_in`, `particles_out`, `cell_offsets`, `cell_counts`, `species`, `pair_table`, `virial_out`）
- `bgl_reduce`：5 个 Storage Buffer
- `bgl_reactions`：7 个 Storage Buffer
- `bgl_progress`：1 个 Storage Buffer（`progress`）
- `bgl_trail_update`：3 个 Storage Buffer
- `bgl_color`：7 个 Storage Buffer
- `bgl_bonds`：7 个 Storage Buffer（`particles`, `pair_table`, `cell_offsets`, `cell_counts`, `bond_instances`, `bond_indirect`, `particle_colors`）
- `bgl_pick`：3 个 Storage Buffer
- `bgl_stress_pairs`：6 个 Storage Buffer（`particles`, `aux`, `cell_offsets`, `cell_counts`, `pair_table`, `partials`）
- `bgl_stress_three_body`：5 个 Storage Buffer（`particles`, `partials`, `sw_bonds`, `sw_counts`, `sw_triplets`）
- `bgl_stress_reduce`：2 个 Storage Buffer（`partials`, `series`）

### English Summary
Shared Rust/WGSL layouts use mostly four-component, 16-byte field blocks. Layout tests compare sizes and field offsets (`ParticleGpu` 64 B, `AuxParticleGpu` 16 B, `SpeciesGpu` 144 B, `PairInteractionGpu` 240 B, `SimUniformsGpu` 160 B, `GpuStatsOut` 16 B, `ReactionRuleGpu` 32 B, `VisualUniformsGpu` 144 B, `CameraUniformsGpu` 336 B, `BondInstanceGpu` 48 B, `DrawIndirectArgsGpu` 16 B, `ThermoStateGpu` 32 B). Every one of the 16 compute bind-group layouts in [compute/mod.rs](../crates/hive-gpu/src/compute/mod.rs) ([forces.rs](../crates/hive-gpu/src/compute/stages/forces.rs), [visualization.rs](../crates/hive-gpu/src/compute/stages/visualization.rs), [stress.rs](../crates/hive-gpu/src/compute/stages/stress.rs)) uses at most 8 storage buffers (`bgl_sw_eval`/`bgl_forces`/`bgl_spatial_hash` = 8, `bgl_reactions`/`bgl_color`/`bgl_bonds` = 7, `bgl_sw_build`/`bgl_stress_pairs` = 6, `bgl_reduce`/`bgl_stress_three_body` = 5, `bgl_local_count` = 4, `bgl_verlet`/`bgl_trail_update`/`bgl_pick` = 3, `bgl_stress_reduce` = 2, `bgl_progress` = 1).


配置上限为 1,000,000 个粒子、256 个物种、262,144 个模拟网格单元和每帧 200 步。GPU 每批最多 64 个时间步，并校验设备允许的工作组调度维度、缓冲区大小与绑定范围。缓冲区大小与存储绑定的上限取自显卡，其余限制保持 WebGPU 默认值，因此着色器仍可移植。实际可用规模取决于设备限制。

Configuration caps are 1,000,000 particles, 256 species, 262,144 simulation grid cells, and 200 passes per frame. The GPU submits at most 64 steps per batch and validates workgroup counts, buffer sizes and binding ranges against the selected device. The device is created with the buffer and storage binding limits of the adapter and with the WebGPU defaults for everything else, so the shaders stay portable. [Configuration limits](../crates/hive-core/src/config/mod.rs) · [GPU limit checks](../crates/hive-gpu/src/limits.rs)

---

## 3. 每步 WGSL 计算流水线与多级 GPU Blelloch 前缀和 / Per-Step Compute Pipeline & Multi-Level Blelloch Scan

### 中文说明
`GpuSimulation::step(passes)` 通过包含 64 个动态偏置槽位的 `uniform_ring`（[engine/step.rs](../crates/hive-gpu/src/engine/step.rs)）将多达 64 个连续物理步打包进单次 `wgpu::CommandEncoder` 提交，避免 CPU–GPU 频繁同步。最多两批在 GPU 上排队。[engine/pacing.rs](../crates/hive-gpu/src/engine/pacing.rs) 测量每批用时并调整批长，使一批约 0.1 秒（至少 1 步）。批长不影响轨迹。每次提交时间步或力的更新都以 `progress.wgsl` 结束，它在 GPU 上累加完成的次数。总量、整帧、记录序列与压强张量的回读核对该计数，GPU 中途停止命令缓冲时返回错误，而不是错误的数值（检视器的单粒子回读不核对）（[engine/health.rs](../crates/hive-gpu/src/engine/health.rs)）。单步执行顺序如下：

1. **`verlet_half.wgsl`（前半步积分与连续坐标追踪）**：
   - 支持 `VelocityVerlet`（半步踢 + 全步漂移）、`Langevin` BAOAB（`B -> A -> O(PCG+Box-Muller) -> A`）与 `Minimize`（最速下降）。
   - 在周期包裹之前更新 `AuxParticleGpu.unwrapped_local.xyz`，用连续位移累计坐标供周期盒中的 MSD 计算使用。
   - 执行 `Periodic`、`SoftWall`（位置夹紧）或 `Reflect`（位置与速度镜面反射）。
2. **`spatial_hash.wgsl` + `prefix_sum.wgsl`（全 GPU 零回传空间哈希重排）**：
   - `zero_cells` 清零 `cell_counts` 与 `cell_cursor`（网格总单元数经 `effective_grid()` 上限控制在 `262,144` 以内）。
   - `count_cells` 原子累加每个网格单元的粒子计数。
   - [prefix_sum.rs](../crates/hive-gpu/src/prefix_sum.rs) 调度 256 线程/工作组（每组处理 512 元素）的 3 级 **Blelloch 排他前缀和**：
     - 1 级（ $`\le 512`$ 单元）：仅执行 `scan_blocks`。
     - 2 级（ $`\le 262,144 = 512^2`$ 单元）：`scan_blocks(L0) -> scan_blocks(L1 sums) -> add_offsets(L0)`。
     - 3 级（理论容量 $`512^3 = 134,217,728`$ 单元）：递归增加 L2 扫描与 L1 偏置回加。
   - `list_particles` 用 `atomicAdd(&cell_cursor[cid], 1u)` 把每个单元的粒子登记到 `cell_items`，登记顺序取决于线程。`scatter_particles` 再按 `orig_id` 在单元内排序，将 `particles_a` 与 `aux_a` 写入单元连续的 `particles_b` 与 `aux_b`，同时完整保留 `meta.y = orig_id` 与 `meta.z = cluster_id`。邻居求和的顺序因此固定，同一设备上相同种子的结果逐位一致。
3. **`local_count.wgsl`（按需局部配位数）**：
   - 含 `TersoffSimple` 时随物理步运行，检视或邻居着色可另外按需计算。遍历当前格及相邻格，在周期小网格中避免重复枚举同一单元，并将平滑截断权重 $`f_c(r)`$ 累加到 `aux_b.w`。
4. **[`sw_three_body.wgsl`](../crates/hive-gpu/src/shaders/sw_three_body.wgsl)（按需两阶段 Stillinger–Weber 三体计算）**：
   - 启用 3 体 Stillinger–Weber 时先于力场主通道运行：`sw_build_neighbors` 扫描 $`3^d`$ 邻域并缓存每粒子最多 32 条 `SwBondGpu` 邻居记录及总计数 `sw_counts`；`sw_eval_three_body` 分别计算顶点与臂三元组贡献（仅在 `sw_counts > 32` 时回退网格扫描），将三体 `(force.xyz, pe)` 写入 `particles_out[id].force_pot`、三体维里写入 `particles_out[id].pos_radius.x`。
5. **[`forces_and_step.wgsl`](../crates/hive-gpu/src/shaders/forces_and_step.wgsl)（力场计算与后半步积分）**：
   - 启用 3 体 Stillinger–Weber 时先从 `particles_out` 读入 `sw_eval_three_body` 预计算的三体力、势能与维里作为初值，再对 $`3^d`$ 邻域内的非自相互作用粒子累加全部 **9 种两体势**、**5 种个体外力**、**SoftWall WCA 边界力**以及**交互式鼠标笔刷**（`Attract` / `Repel` / `Vortex` / `Heat` / `Freeze`）。
   - 执行力裁剪与后半步速度更新，并将重排后的粒子写入 `particles_a`（同时将更新后的 `aux_b` 拷回 `aux_a`）。
6. **`reduce_stats.wgsl`（树形统计归约与控温器）**：
   - 两级工作组树形归约计算出 `GpuStatsOut = [sum_v2, sum_ke, sum_pe, sum_virial]`。
   - 对 `VelocityVerlet`，Berendsen 和 Nosé–Hoover 使用控温前的归约量计算缩放，Langevin 速度更新直接使用随机项。最后一步按调度归约更新后的状态。
7. **`reactions.wgsl`（周期性反应通道）**：
   - 有反应或转化规则时，按 `conversion_rate` 调度。候选对由下标较小的粒子提出（`propose_reactions`），同一粒子收到的多个提议按哈希值比较强弱，两端都最强的一对才反应（`apply_pair_reactions`），每粒子每步最多反应一次。落选者最多再提 7 轮。结果与线程先后无关。可选能垒使用约化质量下的相对动能 $K_{\rm rel}=\lVert\mathbf v_i-\mathbf v_j\rVert^2/[2(1/m_i+1/m_j)]$。`apply_convert_to` 处理未参与双粒子反应的粒子。
   - 实际物种改变后，GPU 以间接调度刷新力、势能和维里且不再积分速度。CPU 在物种改变后也刷新这些量。位置保持原样，因此已有空间网格仍可使用。下一半步与最终统计采用更新后的状态。

8. **恒压体积移动（[engine/barostat.rs](../crates/hive-gpu/src/engine/barostat.rs)，按 `barostatEvery` 触发）**：
   - 批次在到期步结束并读回统计量，CPU 用与参考引擎相同的公式和随机数提出新盒子。粒子、辅助数据与维里先复制到备份缓冲区，再由 `reduce_stats.wgsl` 的 `barostat_rescale` 缩放位置和速度（系数在 `thermo_params[3]`），随后重建网格、重算力和统计量。
   - 新能量通过 Metropolis–Hastings 判据则保留，否则逐字节恢复备份。最短边不大于最长作用距离两倍的盒子直接拒绝。当前盒子保存在 `effective_config`，`base_config` 仍为配置的盒子。
9. **[`stress.wgsl`](../crates/hive-gpu/src/shaders/stress.wgsl)（按需压强张量）**：
   - 只在黏度测量时运行，管线首次使用才创建。`stress_pairs` 与 `stress_three_body` 按工作组累加动量流和维里，`stress_reduce` 把总和写入与步号对应的槽位，每批最多 64 步只读回一次。
   - 与力场通道共用 [pair_potentials.wgsl](../crates/hive-gpu/src/shaders/common/pair_potentials.wgsl) 和 [stillinger_weber.wgsl](../crates/hive-gpu/src/shaders/common/stillinger_weber.wgsl)。某粒子的 Stillinger–Weber 邻居超过 32 个时返回错误，提示改用 CPU。

### English Pipeline Summary
`GpuSimulation::step` packs up to 64 timesteps per `CommandEncoder` submission via a dynamically offset `uniform_ring` buffer:

```mermaid
flowchart TD
    S0["1. verlet_half.wgsl (Half-kick / BAOAB / Minimize + unwrapped_local + BC)"]
    S1["2. spatial_hash.wgsl (zero_cells -> count_cells)"]
    S2["3. prefix_sum.wgsl (Multi-level Blelloch exclusive scan <= 262,144 cells)"]
    S3["4. spatial_hash.wgsl (list_particles -> scatter_particles, sorted by cell and orig_id)"]
    S4["5. local_count.wgsl (Optional Tersoff / Neighbors coordination sum)"]
    S5["6. sw_three_body.wgsl (Optional sw_build_neighbors -> sw_eval_three_body)"]
    S6["7. forces_and_step.wgsl (Seed 3-body SW output + 9 Pairwise + 5 External + SoftWall + Brush + 2nd kick)"]
    S7["8. reduce_stats.wgsl (Workgroup tree reduction + Optional Berendsen / Langevin / NoseHoover)"]
    S8["9. Optional reactions (pair reactions and convertTo)"]
    S9["10. Force refresh on species change and final stats when due"]

    S10["11. Volume move every barostatEvery steps (copy, barostat_rescale, hash, forces, stats, keep or restore)"]
    S11["12. stress.wgsl when a study records the pressure tensor"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10
    S9 -.-> S11
```

Particle kernels bound the invocation index by the particle count. Grid and reduction kernels use bounds appropriate to their own inputs. Inside a cell the particles are sorted by `orig_id`, so sums over neighbors always add their terms in the same order. A pair reaction is proposed by the particle with the lower index, the strongest of competing proposals wins by a hash, and the losers get up to seven more rounds in the same step. No result depends on the order in which GPU threads run: the same seed gives the same bits on the same device. Another GPU or driver may round differently. Species changes trigger a force-only refresh before the next half-kick. Reaction barriers use relative kinetic energy with the two masses, and the final statistics reflect the changed species. [GPU step scheduling](../crates/hive-gpu/src/engine/step.rs)

At most two batches wait on the GPU. [`engine/pacing.rs`](../crates/hive-gpu/src/engine/pacing.rs) measures how long they take and chooses the next length so that a batch lasts about 0.1 s, but never less than one step. The trajectory does not depend on the length of the batches.

Metal marks a command buffer that it stopped as finished, and wgpu passes that on without an error. Every submission of steps or force updates therefore ends with `progress.wgsl`, which adds them to a counter on the GPU. Readbacks of totals, frames, recorded series and the pressure tensor copy the counter, compare it with the number submitted and fail when some are missing. The single-particle readback of the inspector does not check it. A lost device and uncaptured errors of wgpu also become errors of the next readback. `GpuSimulation::fault()` then holds the first one, and the caller should build a new engine. [`engine/health.rs`](../crates/hive-gpu/src/engine/health.rs)

A constant-pressure run ends its batches at the steps that are due for a volume move. The statistics are read back, the CPU proposes a box with the same formula and random draws as the reference engine, and the GPU copies its state, rescales it with `barostat_rescale`, rebuilds the grid and evaluates forces and totals. A refused move restores the copy byte for byte. The live box is part of `effective_config`, while `base_config` keeps the configured one. The pressure tensor uses three passes of `stress.wgsl`, created on first use, with one result slot per step of a batch and one readback per batch. [Volume moves](../crates/hive-gpu/src/engine/barostat.rs) · [Pressure tensor](../crates/hive-gpu/src/engine/stress.rs)

---

## 4. 3D 光线追踪球替身与间接绘制渲染管线 / Offscreen 3D Ray-Impostor & Indirect Bond Rendering

### 中文说明
[renderer 模块](../crates/hive-gpu/src/renderer/mod.rs) 维护独立的 `Rgba8Unorm` 颜色纹理（`RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`）与 `Depth32Float` 深度纹理，确保硬件深度测试精确，且**桌面实时视口与无头 PNG 导出共用同一套渲染代码**：

1. **GPU 染色与键提取（渲染前计算通道）**：
   - [color_and_bonds.wgsl](../crates/hive-gpu/src/shaders/color_and_bonds.wgsl)：对于标量着色模式（`Speed` / `Force` / `PotentialEnergy` / `Neighbors` / `OrderParam`），先经双级工作组归约自动计算 `[min, max]`，再通过与 CPU 完全一致的 6 档科学色表（`Inferno`, `Viridis`, `Plasma`, `Magma`, `Turbo`, `Coolwarm`）写出 `particle_colors`；`Cluster` 模式采用黄金比 $`\varphi \approx 0.61803399`$ 散列离散簇编号，`Type` 模式直接读取物种 sRGB 颜色。
   - [extract_bonds.wgsl](../crates/hive-gpu/src/shaders/extract_bonds.wgsl)：重置间接绘制参数（72 顶点 12 边形圆柱），遍历邻近单元并**直接对比当前坐标的直接距离（不做最小镜像）**（自然跳过跨越周期边界的成键连线），将键段写入 `bond_instances` 并原子递增 `bond_indirect.instance_count`（上限 `MAX_GPU_BONDS = 262,144`）。
2. **解析光线–球体交点渲染（[impostor_sphere.wgsl](../crates/hive-gpu/src/shaders/impostor_sphere.wgsl)）**：
   - 每个粒子仅实例化一个 6 顶点的视空间扩展四边形；片元着色器在视图空间解析求交视线与球面（支持透视与正交投影），写出精确透视 `frag_depth` 以实现粒子、键与边框的正确遮挡。
   - 光照模型在**线性色彩空间**计算：主/辅双方向 Blinn-Phong 漫反射与高光（48 次幂）+ Fresnel 边缘光 + 半球环境光遮蔽（AO）+ 指数距离雾化，最后转回 sRGB 输出；隐藏虚拟位点（`radius == 0`，如水模型 TIP5P 的孤对电子 `L1`/`L2`）默认丢弃，开启 `show_hidden_sites` 时以半透明青色小点显示。
3. **成键圆柱与辅助线框**：
   - [bonds.wgsl](../crates/hive-gpu/src/shaders/bonds.wgsl) 通过 `draw_indirect` 渲染 12 棱柱 3D 圆柱（支持 `Solid` 实线、`Dashed` 虚线氢键与 `Glow` 发光离子键）；[lines.wgsl](../crates/hive-gpu/src/shaders/lines.wgsl) 绘制模拟盒线框、空间哈希网格、交互笔刷环、选中高亮环与运动轨迹（`N <= 8192`）。
4. **合成输出**：
   - GUI 中通过 `egui_wgpu::CallbackTrait::prepare` 录制成键/渲染指令并在 `paint` 阶段调用 [blit.wgsl](../crates/hive-gpu/src/shaders/blit.wgsl)（自动处理目标 sRGB 表面转换）；无头模式直接 `copy_texture_to_buffer` 导出 PNG。

### English Summary
`SceneRenderer` renders into owned `Rgba8Unorm` + `Depth32Float` offscreen targets shared identically between `egui_wgpu::CallbackTrait` and headless `render_to_png`:
- **Colorizer & Indirect Bond Extraction** (`color_and_bonds.wgsl`, `extract_bonds.wgsl`): Workgroup min/max reduction + 6 scientific colormaps + spatial-grid bond extraction that skips PBC-wrapped edges and writes `DrawIndirectArgs` up to `262,144` 12-sided cylinders.
- **Analytic Ray-Sphere Impostors** (`impostor_sphere.wgsl`): View-space analytic ray-sphere intersection writing exact hardware `frag_depth`, shaded in linear color space with dual-light Blinn-Phong, Fresnel rim, hemisphere AO, and exponential distance fog.
- **Bonds, Overlays & Blit** (`bonds.wgsl`, `lines.wgsl`, `blit.wgsl`): Indirect instanced `Solid`/`Dashed`/`Glow` bonds, wireframe overlays/trails, and fullscreen-triangle sRGB-aware blit.

---

## 5. 分析流水线与持久 ID 设计 / Analytics Pipeline & Persistent `orig_id` Design

### 中文说明
由于 GPU 空间哈希每步会按网格单元重排 `particles` 数组顺序，跨时间步与跨线程的分析必须依赖持久粒子标识 `meta[1] = orig_id`：

- **GPU 回读规范化**：`GpuSimulation::readback_snapshot()`（[engine/readback_ops.rs](../crates/hive-gpu/src/engine/readback_ops.rs)）在回读后会将粒子与辅助数据配对，按 `orig_id` 排序后构建 `ParticleSnapshot`，`MsdTracker`（[msd.rs](../crates/hive-analytics/src/msd.rs)）也显式以 `orig_id` 为哈希键匹配初始未包裹坐标，因此无论粒子如何随单元迁移均不会发生索引错位。
- **GPU 上传逆映射**：`OrderMetrics` 提供 `primary_by_orig_id` / `by_orig_id`（[order 模块](../crates/hive-analytics/src/order/mod.rs)），`dbscan_clusters` 直接输出 `assignments_by_orig_id`（[clustering.rs](../crates/hive-analytics/src/clustering.rs)）；GPU 着色阶段（`color_and_bonds.wgsl`）与 `apply_clusters`（`verlet_half.wgsl`）均通过 `p.p_meta.y`（即 `orig_id`）查表索引，彻底解耦分析顺序与 GPU 空间排序。
- **双后端空间加速器（[spatial 模块](../crates/hive-analytics/src/spatial/mod.rs)）**：分析侧 `SpatialGrid` 在 `Periodic` 模式或包围盒单元数 `<= 262,144` 时使用扁平稠密前缀和数组；当非周期粒子飞散导致范围过大时自动退化为 `HashMap<(i32, i32, i32), Vec<usize>>`，避免内存爆炸。
- **无极点 3D Steinhardt 球谐实现（[order/steinhardt3d.rs](../crates/hive-analytics/src/order/steinhardt3d.rs)）**：`local_steinhardt_q4_q6` 直接递推 $`\tilde{P}_l^m(z) = P_l^m(z)/(1-z^2)^{m/2}`$ 并乘以 $`(x + i y)^m`$ ，避免 $`\sin\theta \to 0`$ 的极点奇异与三角函数开销。

### English Summary
Because GPU spatial hashing reorders particle buffers every step, cross-step tracking relies on persistent `orig_id` (`ParticleGpu::meta[1]`):
- `GpuSimulation::readback_snapshot()` sorts particle and auxiliary-data tuples by `orig_id`, `MsdTracker` maps unwrapped initial positions by `orig_id`, and `dbscan_clusters` / `OrderMetrics::primary_by_orig_id` emit `orig_id`-indexed arrays consumed directly by `apply_clusters` and `color_and_bonds.wgsl`.
- `hive_analytics::SpatialGrid` uses flat dense cell offsets up to `262,144` cells and falls back to sparse coordinate hashing when unbounded non-periodic systems expand.
- 3D Steinhardt $`q_4, q_6`$ evaluates unnormalized $`(x + i y)^m \cdot P_l^m(z)/(1-z^2)^{m/2}`$ recurrences to avoid $`\theta \in \{0, \pi\}`$ pole singularities.

---

## 6. 数值对照与边界检查 / Numerical Cross-Checks and Bounds

### 中文说明

CPU 与 GPU 测试在指定配置和数值容差内对照初态力和势能、两体势、Stillinger–Weber、外力、边界、控温、反应及周期盒展开坐标。特定 NVE 测试把轨迹首尾的相对总能变化限制在 1% 内。限幅、截断、反应和速度依赖力都影响这一结论的适用范围。Buckingham 短距二次保护在拼接处保持势能连续，只有保护力下限未改变原力时导数才连续。恒压测试检验理想气体的精确体积分布、不同移动间隔下结果一致、拒绝后状态逐字节复原，以及 CPU 与 GPU 的压强张量一致。[CPU 测试](../crates/hive-core/tests/physics_and_yaml/main.rs) · [GPU 对照测试](../crates/hive-gpu/tests/gpu_parity_and_render/main.rs) · [理论](THEORY.md)

统计归约在 GPU 完成，可只读回 16 字节的总量。`step_recording_stats`（[engine/stats.rs](../crates/hive-gpu/src/engine/stats.rs)）按给定间隔记录总量，每批只等待 GPU 一次，结果与逐次停下读取逐位相同。轨迹、导出和需要逐粒子数据的分析仍走独立快照读回。小周期网格的邻域遍历对每轴去除重复单元。[GPU 引擎](../crates/hive-gpu/src/engine/mod.rs) · [邻域辅助函数](../crates/hive-gpu/src/shaders/common/grid_neighbors.wgsl)

### English Summary

The CPU/GPU regression suite compares initial force and energy, pair and Stillinger–Weber interactions, external forces, boundaries, thermostats, reactions and periodic unwrapping in specified cases. Selected NVE trajectory tests check that the relative total-energy change between endpoints is below 1%. That tolerance applies to those runs. Cutoffs, clipping, reactions and velocity-dependent forces affect energy behavior. The Buckingham short-range quadratic guard joins continuously in energy and also in force when the force floor is inactive. Constant-pressure tests check the exact volume distribution of an ideal gas, results that do not depend on the interval between moves, byte-exact restoration after a refused move, and equal pressure tensors on both engines. [CPU physics tests](../crates/hive-core/tests/physics_and_yaml/main.rs) · [GPU parity tests](../crates/hive-gpu/tests/gpu_parity_and_render/main.rs) · [Theory](THEORY.md)

On-device reduction allows statistics-only reads of 16 bytes. `step_recording_stats` ([engine/stats.rs](../crates/hive-gpu/src/engine/stats.rs)) records the totals at a given interval with one wait per batch and returns the same bits as stopping at every sample. Trajectory export and per-particle analyses use separate snapshot readback. Neighborhood traversal avoids duplicate cells along short periodic axes. [GPU engine](../crates/hive-gpu/src/engine/mod.rs) · [Neighbor helpers](../crates/hive-gpu/src/shaders/common/grid_neighbors.wgsl)

---

## 7. 液态玻璃合成器 / Liquid Glass Compositor (v0.3.0)

### 中文说明
v0.3.0 起，仿真画面铺满整个窗口，所有界面（Dock、工具栏、侧栏卡片、状态栏、检视卡片、命令面板、通知）都悬浮其上，由 [`glass.rs`](../crates/hive-gpu/src/glass.rs) 中的 `GlassCompositor` 在 GPU 上绘制为液态玻璃。着色器 [`glass.wgsl`](../crates/hive-gpu/src/shaders/glass.wgsl) 移植自 [Liquid Glass UI](https://github.com/bilalgursen/liquid-glass)（MIT）`engine.ts` 中的透镜着色器：

1. **背景 mip 链**：`prepare` 将离屏场景（`Rgba8Unorm`）复制到 `glass_backdrop` 的第 0 级，再由 [`glass_downsample.wgsl`](../crates/hive-gpu/src/shaders/glass_downsample.wgsl)（双滤波：中心 ×4 + 四角双线性）逐级生成至多 8 级 mip，使任意宽度的磨砂采样代价相同。
2. **实例化玻璃**：每帧最多 `MAX_GLASS_SHAPES = 32` 个圆角矩形，打包为 `GlassShapeGpu`（11 × `vec4`，176 B）上传至 uniform 数组；每个形状一个包含投影余量的四边形，整帧只需一次 `draw(0..6, 0..n)`。
3. **着色流程**（设计单位 du：组件库按 120 单位高的透镜设计；`unit` = 较短边 / 120，夹在 16–96 pt）：圆角矩形 SDF → 斜面高度场 `sqrt(1 − (1 − t)²)` 与有限差分法线 → 边缘弯折 `−dir · refract · edge^1.6` 与 RGB 色散 → 中心放大 → 32 采样黄金角高斯磨砂 → 饱和度 → 顶部反射 → 着色覆盖 → 三层内阴影 → 棚拍式边缘光与 `(1 − n_z)^6` 菲涅尔 → 边缘映射周围画面 → 按压高光 → 暖色焦散 → 描边 → 双层投影。全程使用 sRGB 编码值（与组件库一致），sRGB 渲染目标时在输出端转换为线性预乘颜色。
4. **与 egui 的配合**：egui 侧（[`ui/glass/`](../crates/hive-app/src/ui/glass/mod.rs)）的控件把本帧需要的玻璃记录进 `GlassLayer`（以 pt 为单位，透镜 z 序高于面板）；`ScenePaintCallback` 在 `prepare` 中渲染场景并准备玻璃，在 `paint` 中先 blit 场景、再画玻璃——位于所有 egui 图层之下，文字与控件仍由 egui 清晰绘制在上层。
5. **动效**：标签页与工具栏透镜使用组件库的弹簧（`slide` ω = 14、ζ = 0.75；拉伸 `hoverX` ω = 17、ζ = 0.42），按压高光沿用 `LIGHT`（暗色页面强度 0.16 量级）。“减弱动态效果”使所有弹簧直接到位。

### English Summary
From v0.3.0 the scene fills the window and every piece of interface floats over it as liquid glass drawn by `GlassCompositor` ([`glass.rs`](../crates/hive-gpu/src/glass.rs), [`glass.wgsl`](../crates/hive-gpu/src/shaders/glass.wgsl)), a WGSL port of the lens shader of Liquid Glass UI (MIT). Each frame copies the offscreen scene into an 8-level mip chain (dual-filter downsample), uploads up to 32 rounded rectangles as `GlassShapeGpu` (11 × `vec4`, 176 B) and draws them with one instanced call inside the `egui_wgpu` paint callback, under every egui layer. The fragment shader follows the kit: rounded-box SDF, bevel height field and normal, rim bend with RGB split, centre magnify, 32-tap golden-angle frost over the mip chain, saturation, top reflection, tint cover, three inner shading bands, studio rim light with `(1 − n_z)^6` fresnel, rim mirror of the surroundings, press light, warm caustic, rim line and a two-layer drop shadow, all on sRGB-encoded values with a linear-premultiplied conversion for sRGB targets. egui widgets record their glass into a per-frame `GlassLayer` (points, lenses above panels) and keep drawing text and controls on top. Lens motion uses the kit's springs (`slide` ω 14 ζ 0.75, stretch `hoverX` ω 17 ζ 0.42).

```mermaid
flowchart LR
    Scene["render_to_offscreen (Rgba8Unorm)"] --> Copy["copy → glass_backdrop mip 0"]
    Copy --> Down["glass_downsample.wgsl × (mips − 1)"]
    Down --> Paint["paint: blit scene, then glass.wgsl (instanced, ≤ 32 shapes)"]
    Layer["egui widgets → GlassLayer (pt → px)"] --> Paint
    Paint --> Egui["egui meshes: text & controls on top"]
```

Verification: [`tests/wgsl_validation/`](../crates/hive-gpu/tests/wgsl_validation/main.rs) validates every WGSL shader with naga on CPU (run in CI); [`tests/glass_compositor.rs`](../crates/hive-gpu/tests/glass_compositor.rs) renders glass over real simulations and checks that frost lowers luma variance, dark glass stays dark, the shadow darkens what lies below, pixels beyond the shadow are untouched, a press lightens the lens, an opacity of 0 draws nothing and the selection halo appears.

---

## 8. 主题、可停靠面板与统计层 / Themes, Dockable Panels & the Statistics Layer (v0.3.0)

### 中文说明
- **背景着色器**：[`background.wgsl`](../crates/hive-gpu/src/shaders/background.wgsl) 在场景之前绘制全屏背景。`SceneBackground::Styled(BackdropStyle)` 携带三段渐变、柔光（颜色、强度、中心）与 13 种程序化图案之一（PCG 哈希 + 值噪声 fbm：网格、亚麻、纸纹、大理石、木纹、水磨石、炭笔、星空、烛光、雨痕、薄雾、落日、留白）；图案按物理像素尺度（`pattern_scale` = 像素比）绘制，最后加 Bayer 抖动消除色带。`BackgroundUniformsGpu` 共 7 × `vec4`（112 B）。
- **主题与调色板**：[`ui/themes/`](../crates/hive-app/src/ui/themes/mod.rs) 定义 30 款主题（6 款工作室 + 页间 PDF 的 24 款）。每款声明明暗极性；`AppearanceState::palette()` 由极性、强调色与背景中段颜色推导出 `Palette`（文字、强调色、语义色、玻璃着色、弹出层底色）。调色板存于线程局部变量，所有控件通过 `theme::text_primary()` 等函数实时读取；主题变化时 `apply_palette` 一次性重设 egui 的 `Visuals`。玻璃材质 `GlassPrefs::material_in` 依调色板着色：浅色主题使用浅色玻璃与更亮的边缘。单元测试保证每款主题正文对面板对比度 ≥ 7:1、次要文字 ≥ 4.5:1。
- **可停靠面板**：[`ui/panels/`](../crates/hive-app/src/ui/panels/mod.rs) 是纯几何且有单元测试：`DockLayout::compute(screen, prefs, shown, dragging)` 先由左右两列占满高度，再在两列之间排布顶部 / 底部面板；同侧两面板按 `split` 分屏（权重随 `shown` 渐变，因此一侧收起时另一侧平滑占满）；窄窗口按比例压缩以保留至少 280 pt 的场景；悬浮面板夹在窗口内。交互（把手拖动、落点预览、甩动收起、边缘标签、分隔条、边缘调整）在同一模块中，面板矩形由弹簧（ω 19 ζ 0.86）平滑过渡。空闲区域变化时，`Camera3D::reframe_region` 把视图从旧区域搬到新区域（`frame_in_region` 的逆变换后再正变换），保留用户的旋转、缩放与平移。
- **统计层**：[`stats/`](../crates/hive-analytics/src/stats/mod.rs) 在热力学历史上计算标准误差（取块平均与自相关求和两种估计中的较大者，块平均的块数阈值按 32、16、8 回退）、统计低效度、拟合漂移及由趋势周围噪声得到的标准误差、热容（NVT 势能涨落 / NVE Lebowitz 动能涨落），对 MSD 做线性拟合并求双对数斜率 α，从 `g(r)` 找第一峰 / 第一谷并积分配位数，以 Lorch 窗做 3D 正弦变换或 2D 零阶 Bessel 变换求 `S(q)`，并统计分层密度剖面与分离度。测试包括（AR(1) 序列的低效度、理想气体热容、已知 D 与 α、J₀ 数值、理想气体 `S(q) ≡ 1`、完全分离 / 完全混合）。

### English Summary
- **Backdrop shader**: [`background.wgsl`](../crates/hive-gpu/src/shaders/background.wgsl) draws the full-screen backdrop before the scene. `SceneBackground::Styled(BackdropStyle)` carries a three-stop gradient, a glow (colour, strength, centre) and one of 13 procedural patterns built from a PCG hash and value-noise fbm, sized in physical pixels (`pattern_scale` = pixels per point) and Bayer-dithered against banding. `BackgroundUniformsGpu` is 7 × `vec4` (112 B).
- **Themes and palettes**: [`ui/themes/`](../crates/hive-app/src/ui/themes/mod.rs) defines 30 themes (6 studio + Yejian PDF's 24). Each declares a polarity; `AppearanceState::palette()` derives a `Palette` (text, accent, semantic colours, glass tint, popup fill) from the polarity, the accent and the backdrop's middle stop. The palette lives in a thread-local that every widget reads at run time (`theme::text_primary()` and friends); `apply_palette` restyles egui's `Visuals` once per theme change, and `GlassPrefs::material_in` tints the glass to match (light glass with a brighter rim on light themes). A unit test keeps body text ≥ 7:1 and secondary text ≥ 4.5:1 against its panel on every theme.
- **Dockable panels**: [`ui/panels/`](../crates/hive-app/src/ui/panels/mod.rs) is pure, tested geometry: `DockLayout::compute(screen, prefs, shown, dragging)` gives the left and right columns the full height, runs top and bottom panels between them, splits a shared edge by `split` with weights that fade with `shown` (so one panel leaving hands its room to the other smoothly), squeezes everything on narrow windows to keep ≥ 280 pt of scene, and clamps floating panels onto the window. The interaction (grip drag, drop preview, flick-to-hide, peek tabs, divider, edge resize) lives in the same module; panel rects glide on a spring (ω 19, ζ 0.86). When the free region changes, `Camera3D::reframe_region` carries the view from the old region to the new one (the inverse of `frame_in_region`, then the forward map), keeping the user's own orbit, zoom and pan.
- **Statistics layer**: [`stats/`](../crates/hive-analytics/src/stats/mod.rs) computes, on the thermodynamic history, standard errors (the larger one of pairwise blocking, with block-count thresholds of 32, 16 or 8, and of the summed autocorrelation), the statistical inefficiency, the fitted drift and its standard error from the noise around the trend, and the heat capacity (NVT potential-energy or NVE Lebowitz kinetic-energy fluctuations); it fits the MSD and its log–log exponent α, finds the first shell of `g(r)` and integrates the coordination number, transforms `g(r)` into `S(q)` (3D sine transform, 2D zeroth-order Bessel transform, Lorch window) and bins density profiles with a segregation index. Tests cover cases with known or expected results (the inefficiency of an AR(1) series, an ideal-gas heat capacity, known D and α, J₀ values, `S(q) ≡ 1` for an ideal gas, fully separated versus fully mixed species).

---

## 9. Materials Lab, Experiments & ZAO Workbench · 材料实验室、实验编排与 ZAO 工作台

### 中文说明
- **材料实验室（[`crates/hive-app/src/lab/`](../crates/hive-app/src/lab/mod.rs)）**：工作室与 `lab` / `crystal` 命令共用晶胞编辑（[`crystal.rs`](../crates/hive-core/src/crystal.rs)）、积分器与局域结构/散射分析（[`local.rs`](../crates/hive-analytics/src/local.rs)、[`scattering/plane.rs`](../crates/hive-analytics/src/scattering/plane.rs)）。实验室打开期间暂停原有 GPU 模拟，在独立后台任务中以匹配种子运行对照条件，仅保留首个种子的末帧用于空间检查，并通过暂存目录原子导出报告。详见 [材料实验室文档](MATERIALS-LAB.md)。
- **参数扫描与系综对照（[`crates/hive-app/src/experiment/`](../crates/hive-app/src/experiment/mod.rs)）**：驱动 `sweep` 与 `compare` 子命令，执行多条件/多种子参数扫描、系综统计汇总、注意事项（caveat）审计及 `hive.study.v2` 清单封存，保证跨条件对比的可复现性与原子发布。`sweep` 在 `<目录>.partial` 中工作：[plan.rs](../crates/hive-app/src/experiment/sweep/plan.rs) 记录决定结果的全部设置，[progress.rs](../crates/hive-app/src/experiment/sweep/progress.rs) 为每次完成的运行写一行日志及文件校验和，[finish.rs](../crates/hive-app/src/experiment/sweep/finish.rs) 只依据这些文件汇总，因此中断续算、分到多台电脑或一次算完得到相同的研究包。
- **检查点（[`headless/checkpoint.rs`](../crates/hive-app/src/headless/checkpoint.rs)）**：`run --checkpoint` 保存引擎的完整状态和已采集的数据。文件首行含格式版本与 SHA-256。新文件完整写入磁盘后才替换旧文件，旧文件保留为 `.previous`。驱动程序新采集的量必须加入 `RunRecord` 及其读写函数，否则续算后会缺失。
- **ZAO 工作台集成（[`crates/hive-app/src/zao/`](../crates/hive-app/src/zao/mod.rs)）**：通过 `zao` 子命令与工作室视图对接本地 ZAO Workbench，从 SMILES 生成分子构象系综及可选 4D 嵌入，导出 XYZ/SDF/元数据研究包；分子坐标始终以 Å 保存，不覆盖仿真约化单位坐标。

### English Summary
- **Materials lab ([`crates/hive-app/src/lab/`](../crates/hive-app/src/lab/mod.rs))**: The [lab](MATERIALS-LAB.md) shares the model parser, deterministic initialization, periodic cell editing ([`crystal.rs`](../crates/hive-core/src/crystal.rs)), CPU integrator, local affine deformation ([`local.rs`](../crates/hive-analytics/src/local.rs)), and scattering plane ([`scattering/plane.rs`](../crates/hive-analytics/src/scattering/plane.rs)) between Studio and the `lab` / `crystal` CLI subcommands. Studio pauses GPU stepping while the lab is open, runs one active background worker with atomic progress/cancellation, evaluates comparison conditions with matched seeds (retaining only the first seed's final snapshot per condition for spatial inspection), and stages exports into a sibling directory before atomic publish.
- **Experiment sweeps & comparison ([`crates/hive-app/src/experiment/`](../crates/hive-app/src/experiment/mod.rs))**: Powers `sweep` and `compare`, running deterministic multi-seed parameter grids, ensemble summaries, caveat checks, and sealed `hive.study.v2` study manifests. `sweep` works in `<directory>.partial`. [`plan.rs`](../crates/hive-app/src/experiment/sweep/plan.rs) records every setting that decides the outcome, [`progress.rs`](../crates/hive-app/src/experiment/sweep/progress.rs) enters each finished run into a journal with the checksums of its files, and [`finish.rs`](../crates/hive-app/src/experiment/sweep/finish.rs) computes the study from these files alone. A sweep that was interrupted, split over computers or computed in one go gives the same study.
- **Checkpoints ([`headless/checkpoint.rs`](../crates/hive-app/src/headless/checkpoint.rs))**: `run --checkpoint` saves the complete state of the engine and everything sampled so far. The first line of the file has the format version and a SHA-256. A new file replaces the old one only when it is complete on the disk, and the old one stays as `.previous`. Anything new that the driver collects has to be added to `RunRecord` and to the functions that write and read it, or a resumed run lacks it.
- **ZAO Workbench integration ([`crates/hive-app/src/zao/`](../crates/hive-app/src/zao/mod.rs))**: Connects the `zao` CLI subcommand and Studio view to a local ZAO Workbench instance to generate molecular conformer ensembles (XYZ/SDF) and optional 4D embeddings in Å without replacing reduced-unit simulation coordinates.

---

## 10. Python Research & Quantum Chemistry Tools · Python 研究与量子化学工具

### 中文说明
- **[`tools/`](../tools/)**：提供与原生二进制互补的 Python 科学分析、量子化学（PySCF / xTB / ASE）与可复现研究流水线，涵盖增强采样（[SAMPLING.md](SAMPLING.md)）、分子与周期性量子化学（[MOLECULAR-QM.md](MOLECULAR-QM.md)、[PERIODIC-XTB.md](PERIODIC-XTB.md)）、输运与接触寿命分析、RO-Crate 研究包与 MCP 工具服务（[RESEARCH.md](RESEARCH.md)、[RESEARCH-MCP.md](RESEARCH-MCP.md)）。

### English Summary
- **[`tools/`](../tools/)**: Companion Python package (`particle-hive-tools`) providing reproducible research workflows, enhanced sampling ([SAMPLING.md](SAMPLING.md)), molecular and periodic quantum chemistry via PySCF / xTB / ASE ([MOLECULAR-QM.md](MOLECULAR-QM.md), [PERIODIC-XTB.md](PERIODIC-XTB.md)), transport and contact-survival post-processing, RO-Crate provenance bundles, and the research MCP server ([RESEARCH.md](RESEARCH.md), [RESEARCH-MCP.md](RESEARCH-MCP.md)).
