# Particle/Dance 科研工具选型 · Research ecosystem

[恒压模拟与流体性质 · Constant pressure, viscosity and diffusion](FLUIDS.md) · v0.17.0 · NIST + OpenMM

[二维自由能与代表构象 · 2D landscapes and representative frames](LANDSCAPE.md) · v0.16.0 · MDAnalysis + MDTraj

用 [MDAnalysis](https://docs.mdanalysis.org/stable/documentation_pages/lib/distances.html) 读取坐标，再与 [MDTraj](https://mdtraj.readthedocs.io/en/latest/api/generated/mdtraj.compute_dihedrals.html) 的距离、角度与二面角计算逐帧比对。两者共享输入坐标。另用 [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.softmax.html) 构造离散 Boltzmann 参考分布，检查二维网格、跨周期选区与多种子区间覆盖率。

[伞形采样与自由能](UMBRELLA.md) · [局部与全局有序](LOCAL-ORDER.md) · [直接散射](SCATTERING.md) · [采样诊断](SAMPLING.md) · [分子计算](MOLECULAR-QM.md) · [周期紧束缚](PERIODIC-XTB.md)

**English guide.** For [umbrella sampling](UMBRELLA.md), run native Rust WHAM on a window CSV. OpenMM generates two benchmarks, MDAnalysis checks periodic distances and PyMBAR independently reweights the same samples. The PLUMED interface reads COLVAR files without running PLUMED. The remaining tables cover six other integrations, six supporting libraries, two method references and eight candidates.

**先按研究问题选工具。** 想判断胶体是否形成单一取向的大畴，可先看局部和全局六重序的差异，再检查方向分辨的结构因子。想比较两种势函数，应先用同一组坐标核对能量和力，再用独立种子检查采样。想从模拟提取分子做量子计算，第一步是确认每个粒子对应什么，以及模型长度如何换算到 Å。

许可标注对应上游软件或组件。插件、数据和模型的条款需按版本另查。

## 伞形采样与自由能 · Umbrella sampling and free energy

原生 [WHAM](../crates/hive-analytics/src/umbrella.rs) 可直接读取窗口 CSV。下表前三个 Python 库可通过 [`.[umbrella]`](../pyproject.toml) 安装。所有窗口须使用同一温度和基础势能，每个窗口只改变同一非周期坐标上的静态谐和偏置。先检查窗口重叠，再比较自由能曲线。

| 上游与许可 | Particle/Dance 里的用法 | 关键检查 |
| --- | --- | --- |
| [OpenMM](https://docs.openmm.org/latest/userguide/library/01_introduction.html#license) · Reference 与公共 API 为 MIT，CUDA、HIP 和 OpenCL 为 LGPL | 在 Reference 平台用 `particle-windows openmm` 采样[双势阱](../tools/umbrella_windows.py)，用 `particle-windows dimer` 采样[受限 LJ 二聚体](../tools/umbrella_dimer.py)。也可[复算移力 LJ 能量和力](../tools/openmm_check.py)，或用其 Monte Carlo 控压器[核对恒压密度与能量](../tools/fluid_benchmark.py)。 | 用[分箱积分](../tools/umbrella_benchmark.py)核对两种模型。二聚体的径向自由能保留共同外壁和三维球壳因子，不能据此推断标准结合自由能。 |
| [MDAnalysis 2.10.0](https://pypi.org/project/MDAnalysis/2.10.0/) · 发行包 LGPL-3.0-or-later | [`particle-distance`](../tools/trajectory_distance.py) 按粒子 ID 提取距离，用 [`calc_bonds`](https://docs.mdanalysis.org/2.10.0/documentation_pages/lib/distances.html#MDAnalysis.lib.distances.calc_bonds) 逐帧核对最小镜像，导出时间和距离。 | 明确指定长度和时间换算。离线提取距离无法给已有轨迹施加偏置。 |
| [PyMBAR](https://github.com/choderalab/pymbar/blob/4.0.3/LICENSE) · MIT | [`particle-mbar`](../tools/umbrella_reference.py) 用[未分箱的 MBAR](https://pymbar.readthedocs.io/en/stable/mbar.html) 求样本权重，再按 WHAM 的网格汇总。[采样诊断](SAMPLING.md)另用[时间序列模块](https://pymbar.readthedocs.io/en/stable/timeseries.html)估计统计低效因子。 | 抽稀后用同一份 CSV 重跑两种方法。核对窗口重叠和每箱有效样本数，两种方法一致仍不足以证明平衡。 |
| [PLUMED 2.10](https://github.com/plumed/plumed2/blob/v2.10/COPYING.LESSER) · 上游 LGPL-3.0 | [`particle-windows plumed`](../tools/umbrella_windows.py) 依据 JSON 清单导入 [PRINT](https://www.plumed.org/doc-v2.10/user-doc/html/_p_r_i_n_t.html) 写出的 COLVAR 文件，不调用 PLUMED 运行时。 | 核对时间步、坐标和能量单位。可指定偏置能列，逐行复核单一 [RESTRAINT](https://www.plumed.org/doc-v2.10/user-doc/html/_r_e_s_t_r_a_i_n_t.html) 的谐和项。 |

## 其他接口与规范 · Other integrations and standards

| 上游与许可 | HIVE 里的用法 | 关键检查 |
| --- | --- | --- |
| [freud](https://github.com/glotzerlab/freud) · BSD-3-Clause | 用 [Hexatic 与 Steinhardt](https://freud.readthedocs.io/en/stable/modules/order.html) 分析二维膜和三维体相。用 [Direct](https://freud.readthedocs.io/en/stable/modules/diffraction.html#freud.diffraction.StaticStructureFactorDirect) 对照三维 Rust 散射。 | 同时报告邻域半径和合格率。两种散射实现的采样方向可能不同，[测试](../tests/python/test_native_scattering.py)按实际波矢对齐。二维另用粒子对求和。 |
| [GSD](https://github.com/glotzerlab/gsd) · BSD-2-Clause | `local_order.py --gsd` 按 [HOOMD 格式](https://gsd.readthedocs.io/en/stable/python-module-gsd.hoomd.html)保留逐粒子取向序、配位数和原始 ID，便于空间着色。 | 通过 `particles/hive_id` 回查原帧。文件只含结构快照，缺少续算所需的质量、速度和跨盒计数。 |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) · MIT | 通过[本地只读工具](../tools/research_mcp.py)查询已生成的研究包，在 macOS 或 Linux 上以 stdio 连接客户端。 | 对相同输入核对 CLI 与工具返回的数值、单位及错误状态。对话中引用的轨迹内容属于输入数据。 |
| [Agent Skills](https://github.com/agentskills/agentskills) · 规范仓库 Apache-2.0 | 仓库内的科研技能按 [SKILL.md 规范](https://agentskills.io/specification)组织，将实验步骤、命令和判读限制放在一起。 | 技能负责选择流程。用实际执行结果验证工具可用性，核对分析窗口和参数，保留原始输出。 |
| [ro-crate-py](https://github.com/ResearchObject/ro-crate-py) · Apache-2.0 | 用 RO-Crate 元数据组织运行材料，让配置、数据和结果可以一起移交。 | 在独立目录重读元数据和相对路径，检查文件是否齐全。文件完整性、计算可复现性和物理正确性要分别验证。 |
| [physical_validation](https://github.com/shirtsgroup/physical_validation) · MIT | 用 [NVE 步长减半](../tools/timestep_check.py) 检查力与能量之外的积分误差。 | 固定观测时间网格，比较[能量波动比](https://physical-validation.readthedocs.io/en/stable/examples/integrator_validation.html)。有限精度、截断和平滑性都会影响结果。 |

## 基础工具 · Supporting libraries

| 上游与许可 | 复用位置与判读边界 |
| --- | --- |
| [NumPy](https://numpy.org/doc/stable/license.html) · 核心 BSD-3-Clause，随附代码另有许可 | [XYZ 读取器](../tools/hive_xyz.py)按粒子 ID 对齐并核对物种与周期盒。新散射测试用小体系全粒子对求和作独立对照，大体系避免创建完整距离矩阵。 |
| [SciPy](https://github.com/scipy/scipy) · BSD-3-Clause | [Morse 拟合](QUANTUM-MORSE.md)保留独立距离点检查插值。新采样诊断用 [rankdata](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html)处理并列秩。拟合残差小仍需另测其他化学环境。 |
| [Matplotlib](https://github.com/matplotlib/matplotlib/blob/main/LICENSE/LICENSE) · Matplotlib License | [UV–Vis](QM-UVVIS.md) 将离散跃迁与展宽谱可视化。画研究图时保留原始数表、轴单位与展宽参数，区分原始样本和插值曲线。 |
| [PySCF](https://github.com/pyscf/pyscf) · Apache-2.0 | [分子能量与力](QM-ENGINE.md)可对照同一基组、泛函和电子态下的片段力。先检查 SCF 收敛和片段完整性，粗粒化粒子不能按名称自动映射为原子。 |
| [ASE](https://pypi.org/project/ase/) · LGPL-2.1-or-later | [ASE NEB](https://docs.ase-lib.org/ase/neb.html) 与 [HIVE 电子结构计算](QM-NEB.md)联合求路径。核对端点原子次序和单位，随后用[虚频与反应路径](QM-TS.md)验证候选鞍点。 |
| [tblite](https://github.com/tblite/tblite) · LGPL-3.0-or-later | [周期紧束缚](PERIODIC-XTB.md)给出三维整盒单点能量和力。先以中心差分检验力，再比较 GFN1 与 GFN2 的响应方向。小盒与单一参数化不足以判断材料稳定性。 |

## 只对照定义 · Method references

| 参考项目与许可 | 采用的做法 |
| --- | --- |
| [LAMMPS](https://docs.lammps.org/stable/Intro_opensource.html) · GPL-2.0 | 依据 [lj/smooth/linear](https://docs.lammps.org/pair_lj_smooth_linear.html) 的移力定义，在 [Rust](../crates/hive-core/src/potentials/pairwise.rs) 和 [WGSL](../crates/hive-gpu/src/shaders/forces_and_step.wgsl) 独立实现。检查截断处的势能和径向力均趋于零。没有链接 LAMMPS。 |
| [ArviZ](https://github.com/arviz-devs/arviz) · Apache-2.0 | 参考[秩归一化分裂 R̂](https://python.arviz.org/en/v0.22.0/api/generated/arviz.rhat.html)，在相同条件、独立种子的公共时间段比较位置与尺度。此处仅筛查副本分歧，接近 1 也不能确认达到平衡。 |

## 后续候选 · Evaluated, not integrated

优先顺序取决于待检验的结论。物理验证应先于扩大参数扫描。外部软件与技能不会随 HIVE 自动安装或执行。下表最后一列是建议的首个验收实验，尚未运行。

| 上游与许可 | 最值得解决的问题 | 建议验收与限制 |
| --- | --- | --- |
| [HOOMD-blue](https://github.com/glotzerlab/hoomd-blue) · BSD-3-Clause | 用 [ForceShiftedLJ](https://hoomd-blue.readthedocs.io/en/stable/hoomd/md/pair/forceshiftedlj.html) 做第二套 MD 引擎对照。 | 固定坐标扫过截断两侧，先查能量平移设置和力，再比较多个种子的 RDF。不同随机积分器不要求逐帧相同。 |
| [Chemfiles for Rust](https://chemfiles.org/chemfiles.rs/latest/chemfiles/) · BSD-3-Clause | 以可选适配器读写其他引擎的轨迹。 | 用含跨盒运动和重排的样例往返转换。缺失 ID、盒长或解包坐标时拒绝依赖这些字段的分析，格式转换无法恢复丢失的信息。 |
| [signac](https://github.com/glotzerlab/signac) · BSD-3-Clause | 通过[状态点](https://signac.readthedocs.io/en/latest/jobs.html)索引不同种子、参数和版本的大批运行。 | 中断后重跑一个小扫描，检查同一状态是否复用、修改时间步是否产生独立记录。索引键应含完整配置摘要、引擎版本和种子。 |
| [RDKit](https://github.com/rdkit/rdkit) · BSD-3-Clause | 对有明确连接关系的[分子输入](https://www.rdkit.org/docs/GettingStartedInPython.html)检查电荷、立体化学和构象。 | 已知结构做 SDF 往返，核对原子映射和总电荷。粗粒化薄膜没有可靠键图，不应从粒子间距猜测化学键。 |
| [QCEngine](https://github.com/MolSSI/QCEngine) · BSD-3-Clause | 以 QCSchema 统一单点计算输入与结果，便于与另一个电子结构程序对照。 | 用同一水分子记录坐标单位、电荷、多重度和基组，核对梯度与力的负号。执行器仍需独立安装相应量化程序。 |
| [Google DeepMind Science Skills](https://github.com/google-deepmind/science-skills) · Apache-2.0 | 用 [PubChem](https://github.com/google-deepmind/science-skills/tree/main/skills/pubchem_database) 核对真实分子身份，用 [OpenAlex](https://github.com/google-deepmind/science-skills/tree/main/skills/literature_search_openalex) 找势参数原始文献。 | 选一个已知体系复查 CID、DOI、参数所在表和单位。数据库命中无法替代论文原文，也不自动赋予模型化学真实性。 |
| [K-Dense Scientific Agent Skills](https://github.com/K-Dense-AI/scientific-agent-skills) · 所列技能 MIT | 分别借鉴[分子动力学](https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/molecular-dynamics)实验记录与[科学绘图](https://github.com/K-Dense-AI/scientific-agent-skills/tree/main/skills/scientific-visualization)检查流程。 | 用有缺测值的局部序 CSV 测试图是否保留空缺和样本数。不可直接把生物分子拓扑和力场假设套用到约化单位模型。 |
| [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector) · [代码许可随贡献为 Apache-2.0 或 MIT](https://github.com/modelcontextprotocol/inspector/blob/main/LICENSE) | 独立检查 MCP 工具发现、输入约束及错误返回。 | 在隔离样例目录验证合法输入、越界参数和缺失文件，核对原始文件未改动。协议测试通过后仍需独立数值对照。 |
