# Particle/Dance v0.18.2 完整使用指南

[科研流程、独立复算与 AI 工具](RESEARCH.md)

本手册覆盖图形工作室、专用科研工作区与命令行。首次使用请从安装和第一个算例开始。核对结果时请保留输入、程序版本、运行参数和输出。

在解压目录里运行命令。Windows PowerShell 将 `./particle-dance` 换为 `.\particle-dance.exe`。多行 shell 命令用行末反斜杠续行。在 PowerShell 中请删除续行反斜杠并以空格连接各行。若从源码运行，可在仓库根目录将程序名换成 `cargo run --release -p hive-app --`。

发行包保留 `particle-hive-rs` 兼容入口。源码构建的二进制文件仍叫 `particle-hive-rs`。现有 YAML、HIVE 轨迹、`HIVE_BIN`、布局和主题可继续使用。

## 安装与启动

在 [发行页](https://github.com/FelixJiashengFu/particle-rust-dance/releases) 下载适合当前系统和处理器架构的压缩包。解压前，核对压缩包 SHA-256 与同一版本的 `SHA256SUMS.txt` 中对应文件名的记录。完整解压并保留可执行文件、预设、文档和工具的相对位置。核对时在下载目录按系统选用下列命令，将示例文件名替换为实际文件名。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\archive.zip
```

```sh
# macOS
shasum -a 256 archive.tar.gz
# Linux
sha256sum archive.tar.gz
```

在 Linux 或 macOS 上运行 `./particle-dance`，在 Windows PowerShell 中运行 `.\particle-dance.exe`。工作室和 PNG 渲染需要兼容的图形适配器和驱动。macOS 可用 Metal，Windows 可用 DirectX 12 或 Vulkan，Linux 可用 Vulkan。只进行数值计算的 CPU 任务无需显卡。Windows 可执行文件未签名。

源码构建请使用稳定版 Rust 工具链和仓库内的依赖锁文件。先核对[构建依赖](REFERENCE.zh-CN.md#build)，再从仓库根目录执行下列命令。

```sh
cargo build --release --locked -p hive-app
./target/release/particle-hive-rs --help
cargo test --locked --workspace
```

在 Debian 或 Ubuntu 上，下面的依赖用于原生编译和 X11 窗口创建。GPU 集成测试需要可用适配器。Mesa 软件 Vulkan 驱动可用于功能检查，性能较低。

```sh
sudo apt-get update
sudo apt-get install -y pkg-config libfontconfig1-dev \
  libwayland-dev libxkbcommon-dev libxkbcommon-x11-0 \
  libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev
```

macOS 压缩包中有可双击打开的 `Particle-Dance.app` 和独立命令行程序。应用采用临时签名，未经 Apple 公证。

## 第一次完整操作

启动后，点击右上角的 **EN** 即可切换到中文。也可以在启动命令中加入 `--lang zh`。

```sh
./particle-dance presets
./particle-dance validate presets/01_morse_liquids.yml
./particle-dance gui --preset 01_morse_liquids --lang zh --fresh
```

![在左侧选择实验和预设，用顶部工具栏控制播放，右侧打开分析面板。](assets/guide-v016-studio-zh.png)

选择预设，暂停模拟，调节实时参数，单步前进，并点击检查一个粒子。打开“分析”查看采样的热力学与结构指标。需要数值结果和来源信息时导出分析包。需要重建模拟设置时另存 YAML。

可先用 CPU 验证数值计算与导出，无需打开图形窗口。

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --steps 20 --thermo-every 2 \
  --out-dir results/smoke --out-xyz results/smoke.xyz
```

运行后确认 `results/smoke/summary.json` 和 `results/smoke.xyz` 已生成。这里的轨迹文件只含最后一帧。短算例用于确认工作流程，不能据此判断平衡态或物相。

## 图形工作室操作

场景充满窗口。“工作台”包含预设、实时参数、退火和 YAML 页签。“检查器”包含视觉、分析和外观。命令面板 `Ctrl/⌘ K` 可以访问被当前布局隐藏的功能。`F1` 打开当前快捷键帮助。

### 播放、编辑与重置

Space 或播放按钮切换暂停／运行。`.` 前进一步。`R` 根据当前设置重建模拟。每帧迭代次数决定每个显示帧执行多少积分步，不等于积分时间步长。提高它可以加速场景变化，但也可能降低界面响应。

实时参数页提供模拟、物种和力场的数值控制。使用 YAML `!param` 标记的字段会按声明范围生成滑块。时间步长、力／速度上限会影响物理过程，摄像机和颜色只影响显示。部分结构性修改需要重建。应用修改后应查看校验信息和状态提示。

在 YAML 页点击「清空」即可清除草稿并粘贴新配置。「还原」可找回正在使用的 YAML。应用有效草稿后，模拟才会切换配置。保存时，如果编辑器存在未应用修改，保存的是编辑器原文。否则序列化包含当前覆盖值的有效设置。YAML 保存配置，不保存粒子坐标、随机发生器状态及完整恒温器内部状态，不能当作精确续算检查点。

退火阶段在模拟步数上定义目标速度平方的变化。在退火页启用并检查。计划按积分步推进，不按截图帧或录制帧推进。带恒温器或退火的运行不属于 NVE 能量守恒实验。

### 摄像机与八种粒子工具

| 按键 | 工具与交互 |
| --- | --- |
| `1` | 视角工具支持三维拖动旋转，二维拖动平移。 |
| `2` | 点选粒子，查看原始 ID 和属性。 |
| `3` | 吸引笔刷。 |
| `4` | 排斥笔刷。 |
| `5` | 旋涡笔刷。 |
| `6` | 加热笔刷。 |
| `7` | 冻结笔刷。 |
| `8` | 生成所选物种的粒子。 |

在 Mac 触控板上，将指针移到粒子画布内。双指滑动平移，捏合缩放，双指扭转可在屏幕平面内旋转视图。要绕三维模型查看不同侧面，选「视角」后按下触控板并拖动。其他设备的原生手势支持取决于驱动。

使用鼠标时，中键拖动或 Shift 加左键拖动可平移。按住 Alt（Mac 上为 Option）加左键，上下拖动可缩放。同时按住 Shift 和 Alt 加左键，左右拖动可在屏幕平面内旋转。滚轮缩放，右键拖动平移。使用三维笔刷时，右键拖动改为环绕。笔刷模式下，滚轮调整半径，直接按住主按钮施加笔刷。按住生成工具时有生成速率限制。暂停时施加的力笔刷需要积分推进才影响运动，生成则直接改变粒子集合。

`F` 适配场景，`O` 切换正交投影，`+/-` 缩放。方向键在三维环绕、二维平移，Shift+方向键平移。视角按钮或命令面板可选择等轴、XY、XZ、YZ。`A` 切换自动旋转。`N`／Shift+N 向前／后切换所选粒子。`G` 切换跟随所选粒子。

键盘操作笔刷时，先选择笔刷，将焦点移出按钮、滑块和编辑器。此时方向键移动笔刷准星，Enter 施加一次，Shift+Enter 切换力笔刷的持续施加状态。Shift+方向键仍可平移。Alt+Shift+左或右方向键可旋转三维视图的画面。

### 布局、外观与快捷键模式

拖动面板握柄靠近边缘可停靠，移开可悬浮。面向场景的边缘可以调整大小。同一边缘的两个面板共享可移动分隔线。快速向边缘甩动可收起为展开标签。`[`／`]` 切换两个面板。Alt+方向键调整活动面板尺寸。Alt+`,`／Alt+`.` 调整共享分隔比例。布局与面板操作也可从命令面板执行。

外观提供主题、明暗色调（`T`）、强调色、自定义背景、透明度和动效偏好。这些属于界面设置，与模拟 YAML 分开保存。恢复不方便的旧布局时可使用 `--fresh`。命令行帮助和部分底层诊断仍为英文。GUI 嵌入仓库内的 `crates/hive-app/assets/fonts/LXGWWenKai-Regular.ttf`（霞鹜文楷，SIL Open Font License，见同目录 `OFL.txt`）。

每次启动默认显示英文。点击右上角的 **EN**，按 **EN → 中文 → УКР → FR → DE → EN** 循环切换。悬停时，提示始终以 **Switch language** 开头，并列出五种语言的本地名称。如需直接进入法语或德语界面，请使用 `gui --lang fr` 或 `gui --lang de`。

单字符快捷键支持“启用”“需要 Alt”“禁用”三种模式。“需要 Alt”为工具、播放、重置、适配等字符快捷键增加 Alt。逗号回退只在普通“启用”模式有直接键位，因为 Alt+逗号用于调整分隔线。文本框输入期间不触发字符快捷键。`Ctrl/⌘ K`、`Ctrl/⌘ O`、`Ctrl/⌘ S`、`Ctrl/⌘ Shift+S`、`F1` 不受单字符模式影响。`Ctrl/⌘ O` 打开 YAML／轨迹，`Ctrl/⌘ S` 打开 YAML 保存对话框，`Ctrl/⌘ Shift+S` 保存完整工作室截图。

#### 界面字体

在「外观」中选择霞鹜文楷、Noto 黑体、Noto 宋体或站酷小薇。切换后界面立即预览所选风格，再次打开工作室仍会沿用。数学公式采用 STIX Two Math 排印变量、上下标和分式。

### 视觉与联动分析

视觉页控制粒子着色、色图、标量范围、范围锁定／过滤、物种显隐、渲染、键和场景外观。锁定范围便于比较连续图片。不锁定时，颜色变化也可能仅因显示范围改变。聚类色和序参量色需要对应分析结果。键圆柱是几何绘制规则，不会凭空添加作用力或化学键。

分析页包含热力学、速率直方图、RDF、MSD／扩散、序参量、聚类、结构因子和分层密度。根据尺度调整分箱、RDF 最大距离、密度轴和 DBSCAN 半径／最小点数。超过 12,000 粒子时，暂停自动 DBSCAN 聚类，仍可用「计算」手动请求。共享导出流程默认在超过 20,000 粒子时省略 DBSCAN，并在摘要中注明。图表选区可以联动过滤或高亮场景粒子。判断粒子是否物理消失前，先清除选区与过滤。

### 材料形貌

在「分析」页点「材料形貌」，可跳转到同一面板内的「8. 材料形貌」。选择物种 A 和 B、近邻截断距离、剖面方向和分层数。打开「分析」且快照未超出自动分析上限时，工作室会自动刷新形貌，拖动回放时间轴时也会更新。「分析最近快照」可手动请求刷新。

比较结果前请查看「采样步」。修改设置后，旧图会标为「已过期 · 更新中…」，直至匹配新设置的结果返回。「导出 CSV」在结果与当前设置匹配时可用。在组成剖面上水平拖动，可在场景中选择相应的层区间。方向相同的密度图共享该选区。

- **近邻与配位**。异种情况下，一对粒子距离小于截断值便计一次接触。每个 A 的平均 B 近邻数为 $Z_{AB}=n_{AB}/N_A$，反向配位数按 B 的粒子数归一化。周期边界采用最小镜像距离。用预设 18 选择主体与客体，比较改变亲和力前后的客体近邻。
- **团簇**。A 和 B 选择同一物种时，接触相连的粒子组成一个团簇。孤立粒子也计为一个团簇，最大团簇大小以粒子数表示。预设 20 可选两次 Emitter，以截断距离 1.5 比较发光体聚集。
- **界面重叠**。沿所选轴将两种物种分别分到相同的薄层，每种物种的剖面单独归一化。重叠度为 $O=\sum_i\min(p_{A,i},p_{B,i})$。0 表示两种物种没有共同占据的薄层，1 表示沿这条轴的归一化分布相同。比较预设 19 的两层时选 y 方向，并保持分层数相同。该一维投影无法分辨垂直于这条轴的分相。

## 能源实验室

**能源实验室**可分析电解槽运行记录、氢吸附能、电池循环数据和模拟轨迹中的电荷位移。四种模式均由 Rust 在本机计算。先用内置合成示例核对结果，再导入实测数据。

### 用示例核对分析流程

1. 打开 **工作台 → 预设 → 能源实验室**，按 **Ctrl+Shift+E**（macOS 用 **⇧⌘E**），或运行 `./particle-dance gui --energy hydrogen --lang zh`。进入工作区时，工作室会暂停模拟更新，并停止正在进行的录制。
2. 选择分析模式。切换模式会载入对应示例。处理自己的数据后，点击 **载入示例** 可返回示例数据。
3. 展开 **CSV 列名**，与文件表头逐项核对。点击 **导入 CSV**，或将一份文件拖入窗口。导入后程序自动分析。若使用自制模拟数据，请勾选 **标记为合成数据**。
4. 修改 **分析设置** 后点击 **开始分析**。设置尚未应用时，导出按钮不可用。比较结果前先查看 **数据检查** 中的提示。
5. 选择图表指标，在 **全部曲线** 下拉框中单独查看一条曲线或恢复总览。预览最多同时绘制 12 条曲线，表格最多显示 100 行。导出报告保留全部结果。

![能源实验室显示四组合成电解实验及其收集氢量与理论氢量](energy-cases/studio-zh.png)

使用 UTF-8 编码的 CSV，保留一行表头。文件上限为 32 MiB，数据最多 200,000 行。列名须与示例一致，列顺序可以调整。删除空白行、重复列和多余列。数值单元格中不要写单位。可选值缺失时留空。请将原始 CSV 与报告一起归档。

以下命令在解压后的发行包目录中运行。Windows 用户将 `./particle-dance` 换成 `.\particle-dance.exe`，删除续行用的行末反斜杠，将各行用空格连接。每次运行请使用新的输出路径。

### 电解水制氢

1. 选择 **电解水制氢**，打开 [hydrogen.csv](../tools/examples/energy/hydrogen.csv)。将 **串联槽数** 设为 **1**。先选 **收集氢量 (mmol)**，再看 **理论氢量 (mmol)**。
2. 在 **逐项结果** 中找到 S1。通过 600 C 电荷，对应理论氢量 3.10928 mmol。气量计读数增加了 3.00978 mmol，表观法拉第效率（FE）为 96.80%，电堆消耗直流电能 0.31667 Wh。
3. 切换到 **按条件汇总**。以实际收集量折算，每千克氢的平均电耗在 Steady 组为 52.59 kWh，在 Variable 组为 55.72 kWh。示例用于检查计算，不能据此判断波动负载对实际电堆的影响。

```sh
./particle-dance energy hydrogen tools/examples/energy/hydrogen.csv \
  --cells 1 --lang zh --out hydrogen-zh
```

#### 整理电堆记录

用 `condition` 和 `run_id` 区分实验。每次实验至少有两条记录。`time_s` 以秒计，须非负且严格递增。`current_a` 为非负电流，单位 A。`stack_voltage_v` 为电堆总电压，单位 V，有电流时须为正。每份文件只用一种串联槽数，并联支路应分别核算。

程序用梯形法分别对电流和瞬时功率积分。若串联槽数为 N，通过的电荷为 Q 库仑，理论氢气物质的量为 NQ/(2F) mol，其中 F 约为 96,485.33 C/mol。电堆总电压已经包含全部串联槽的电压。

可选列 `cumulative_h2_mmol` 记录所有槽合计收集的累计氢量。每次实验须提供起止两个读数，也可以完全不填气量。程序会减去起始值。仪表清零时应拆成两次实验。没有气量就无法计算 FE。如果 FE 超过 100%，请核对时间同步、气量计校准和串联槽数。[制氢计算说明](energy-hydrogen.md)

### 析氢位点筛选

1. 选择 **析氢位点筛选**，打开 [her.csv](../tools/examples/energy/her.csv)。每一行对应一个 H 在表面位点上的吸附，电位为相对于可逆氢电极（RHE）的 0 V。电子能和修正值由用户提供，各行应采用一致的外部计算方法。
2. 查看 **ΔG (eV)** 图中的点和竖线。Surface A 顶位为 −0.03 ± 0.05 eV，桥位为 +0.06 ± 0.04 eV。在给定误差范围内，两者都有可能最接近零。
3. 切换至 **按条件汇总**，查看按标称值选出的位点。若最小值对应多个位点，位点栏留空。导出表中的 `plausible_closest` 标出在给定范围内可能最接近零的位点。

| 必填字段 | 填写内容 |
| --- | --- |
| `condition`、`site_id`、`reference_id` | 同一条件下位点编号唯一，整份文件采用同一参考体系 |
| `slab_ev`、`slab_h_ev`、`h2_ev` | 裸表面、吸附一个 H 的表面和 H₂ 的能量，单位 eV。同一条件下裸表面能量一致，整份文件的 H₂ 能量一致 |
| `delta_zpe_ev`、`t_delta_s_ev`、`other_ev` | 反应零点能修正、带符号的 TΔS 和其他修正，单位 eV |
| `uncertainty_ev` | 灵敏度分析使用的非负误差界，单位 eV |

先算 ΔE = E(表面 + H) − E(裸表面) − ½E(H₂)，再算 ΔG = ΔE + ΔZPE − TΔS + 其他修正。顶位的计算为 −0.28 + 0.04 − (−0.20) + 0.01 = −0.03 eV。每项修正只计一次。输入的上下界没有对应的置信水平，ΔG 接近零也不足以预测反应速率。[吸附模型假设](energy-her.md)

```sh
./particle-dance energy her tools/examples/energy/her.csv \
  --lang zh --out her-zh
```

### 电池循环寿命

1. 选择 **电池循环寿命**，载入 [battery.csv](../tools/examples/energy/battery.csv)，将 **保持率阈值 (%)** 设为 **80**。每颗电芯以首次记录的放电容量作为 100% 基准。
2. 比较 **首次达阈值** 和 **EOL (interp.)**。B1 在第 350 圈仍高于阈值，到第 400 圈才首次测得保持率不高于 80%。两次测量之间的线性插值给出第 354.05 圈。B2 首次达阈值为第 350 圈。
3. 选择 **按条件汇总**。A 组两颗电芯在第 400 圈仍高于阈值，均记为 **右删失**，之后能使用多久仍未知。同组至少两颗电芯且检查时间表对齐时，**KM 50%** 显示 Kaplan–Meier 估计的首次检出中位圈数。未达到中位数时留空。
4. 勾选 **尝试线性外推与回测**，重新分析。A1 的外推结果约为第 606 圈，前提是衰减趋势保持不变。汇报时须与实测检出圈数分开。

```sh
./particle-dance energy battery tools/examples/energy/battery.csv \
  --eol-pct 80 --project --lang zh --out battery-zh
```

每个 `cell_id` 只对应一个 `condition`。至少记录两个严格递增的非负整数循环序号 `cycle`。放电容量 `discharge_ah` 以 Ah 计，首次放电容量须为正。将 mAh 除以 1,000 即可换算成 Ah。可选列 `charge_ah` 填写该次放电前的充电容量，数值须为正。**CE (%)** 等于放电容量除以充电容量再乘以 100。

若外推值留空，请查看 `projection_status`。只有至少八条记录的右删失电芯才进入外推。训练段和全数据的拟合斜率都须为负，全数据 R² 至少为 0.95，末四分之一留出数据的平均绝对误差须不超过一个百分点。外推范围从末次测量起最多再延长一个已观测的循环跨度。[循环寿命分析方法](energy-battery.md)

### 电荷输运

1. 选择 **电荷输运**，打开 [transport.csv](../tools/examples/energy/transport.csv)。将 **起始时延** 设为 **1**，**结束时延** 设为 **4**。窗口包含两个端点，共七个时延采样点。拟合至少需要四个点。
2. 对照 **MSD** 和 **σ(t)**。在 **拟合** 表中，集体项和自项的斜率分别为 12 和 24。分别除以 2 × 空间维数 × 模拟盒面积或体积 × kBT，得到约化电导率 0.4 和 0.8。由于截距不为零，时延为 1 时直接相除得到的数值为 0.5 和 1.0。
3. 查看 **敏感度 (%)**。程序分别去掉窗口最前或最后四分之一的时延点，再与完整窗口比较。变化超过 20%、拟合较差或可用时间起点很少时，应先复查曲线。

```sh
./particle-dance energy transport tools/examples/energy/transport.csv \
  --start 1 --stop 4 --lang zh --out transport-zh
```

#### 从电解液轨迹生成拟合数据

使用单条轨迹导出的原始电荷位移 CSV。体系须电中性、周期盒固定，并保留跨边界展开后的坐标。下面用预设 15 做一次 CPU 短程检查。第一条命令每 20 步保存坐标，第二条从第 600 步开始分析，第三条在约化时间窗口中选择八个时延点。

```sh
./particle-dance run presets/15_electrolyte_dilute.yml \
  --backend cpu --seed 42 --steps 1200 --xyz-every 20 \
  --thermo-every 20 --out-xyz dilute.xyz
./particle-dance trajectory charge-transport dilute.xyz \
  --charge Cation=1 --charge Anion=-1 --charge Solvent=0 \
  --kbt 0.5 --start-step 600 --max-lag 12 --out dilute-charge.csv
./particle-dance energy transport dilute-charge.csv \
  --start 0.12 --stop 0.40 --lang zh --out dilute-fit
```

保留预设、随机种子、电荷赋值和轨迹。重叠的时间起点之间存在相关性。请用独立种子、更大盒子和更长轨迹复查是否进入扩散区间。仅凭约化电导率无法确定国际单位制下的电导率或电池寿命。[输运检查说明](energy-transport.md)

### 保存并核验报告

点击 **导出报告**，选择父目录。工作室会新建名为 `energy-hydrogen` 等的子目录，必要时追加序号。点击 **复制路径** 可复制报告位置。按 **Esc** 或点击 **返回工作室** 可退出。

| 文件 | 用途 |
| --- | --- |
| `index.html` | 离线打开交互报告。分享前先检查是否含有未公开测量数据 |
| `summary.csv`、`conditions.csv` | 查看逐项结果及分组统计，或查看输运拟合的体系参数 |
| `results.json` | 核对参数、提示、数据序列和源文件 SHA-256 |
| `SHA256SUMS.txt` | 核对上述四份文件的哈希值 |

如果安装了 Python 3.12 或更新版本，可核验电池命令生成的报告及原始输入。成功时显示 `Checksums verified`。能源分析命令加上 `--lang zh` 后，HTML 报告默认以中文打开。

```sh
python tools/energy.py verify battery-zh \
  --source tools/examples/energy/battery.csv
```

## 神经网络势模拟环己烷

观察一个中性、孤立的 C₆H₁₂ 分子在椅式构象附近的运动。Particle/Dance 在 CPU 上调用内置 DeepPot-SE 模型，无需下载模型、安装 Python 或连接网络。

![环己烷椅式构象、轨迹步数和能量变化。](assets/guide-v016-deepmd-zh.png)

### 从单步观察到轨迹回放

1. 打开 **工作台 → 预设 → DeePMD · 环己烷**，按 **Ctrl+Shift+D**（macOS 用 **⇧⌘D**），或运行 `./particle-dance gui --deepmd --lang zh`。初始温度为 300 K，打开后自动运行。先点 **暂停**，再点 **重新开始** 回到第零步。
2. 点击 **侧视**，取消勾选 **氢原子**，观察六元碳环的椅式形状。拖动旋转，滚轮缩放。勾选 **受力箭头** 查看力在屏幕上的投影。隐藏氢原子只会改变显示。
3. 在 50 至 450 K 范围内调节 **初始温度 (K)**。修改温度会清除原轨迹并暂停。点击 **单步** 推进 0.5 fs，点击 **运行** 继续。下方曲线记录六根环上碳碳键的 **平均 C–C 键长**。
4. 暂停后拖动 **轨迹步数**，检查已保存的帧。**总能量变化** 以第零步为基准，单位为 meV。退回较早的帧后继续运行，程序先回放已有轨迹，再积分新步数。
5. 点击 **导出 XYZ 和 CSV**，选择父目录。新建的 `cyclohexane-deepmd` 文件夹可能附带数字后缀，内容从第零步到当前所选帧。要导出完整轨迹，先将滑块移到末尾。

### 复现 500 fs 的分子运动

```sh
./particle-dance deepmd --temperature 300 --steps 1000 \
  --out chair-run
```

程序使用速度 Verlet 积分，步长为 0.5 fs。初始温度按 48 个内部自由度设定动能，对一组固定初速度做统一缩放。之后按 NVE 条件积分，不使用恒温器，瞬时温度会波动。重复相同初始条件不能得到独立样本。

| 文件 | 核对内容 |
| --- | --- |
| `cyclohexane.xyz` | Extended XYZ 每帧包含 18 个原子的坐标（Å）和受力（eV/Å） |
| `observables.csv` | 含第零步共 1,001 行数据，末帧为 500 fs。势能、动能和总能量的单位为 eV |
| `metadata.json` | 模型 SHA-256、参考方法、适用范围、单位、步长和帧数 |

在一次 v0.16.0 CPU 复算中，末帧平均 C–C 键长约为 1.55772 Å，总能量变化为 −1.7573 meV。整段轨迹的总能量变化绝对值最大为 2.5074 meV。检查漂移时要看整条曲线。能量守恒情况可用于检查积分，无法证明模型与电子结构计算一致。

### 对一个 XYZ 构型做单点计算

先从内置椅式结构导出一帧有效输入，再用其坐标做单点计算。输出目录必须是已有父目录下的新目录。

```sh
./particle-dance deepmd --steps 0 --out chair-zero
./particle-dance deepmd --xyz chair-zero/cyclohexane.xyz \
  --out chair-sp
```

1. 对照两次输出的 `potential_eV`，均约为 −6403.993039 eV。微小差别来自坐标输出时的舍入。第二次计算会重新求力。
2. 自备 XYZ 文件只能包含一帧，最大 64 KiB。第一行写 `18`，第二行为注释。先沿碳环顺序写六个 C，再依次写连接到 C1 的两个 H、连接到 C2 的两个 H，依此类推。每行以 `C` 或 `H` 开头，随后是三个以 Å 计的笛卡尔坐标。
3. 使用 `--xyz` 时可以加 `--out`，不要同时指定 `--steps` 或 `--temperature`。单点计算未采样速度。导出文件中动能相关字段为零，不能据此解释体系的热状态。

### 模型适用范围与提前停止

内置模型有 42,882 个参数，运行时仅做推理。训练先使用 576 个带 DPA 标签的构型，随后使用 464 个由 PySCF DF-RKS PBE/def2-SVP 标注能量和力的构型。另用 64 帧进行模型选择。调节温度不会重新训练模型。

| 留出的椅式测试帧 | 相对能量 RMSE（meV/原子） | 力分量 RMSE（eV/Å） |
| --- | --- | --- |
| 同一轨迹后段的 32 帧 | 0.953 | 0.0734 |
| 初始温度 450 K 的独立轨迹 40 帧 | 1.957 | 0.0942 |

运行到 **4,000 步** 时达到 2 ps 上限。如果更早出现几何范围提示，工作室会停在最后一个有效步。请先核对原子顺序和 Å 单位。程序检查环的起伏程度、环上 C–C 距离是否在 1.31 至 1.77 Å、C–H 距离是否在 0.90 至 1.28 Å，以及其余原子对距离是否至少为 1.32 Å。通过检查并不保证误差上限。模型不适用于扭船式构象、溶剂效应或化学反应，不能用于推断翻环能垒、速率或平衡布居。[模型训练、来源和验证](deepmd-cyclohexane.md)

## 自由能

用**WHAM 自由能曲线**分析带静态谐和约束的多个采样窗口，重建一个集体变量（CV）的自由能。用**二维自由能图**分析同一平衡样本上的两个坐标，比较不同区域的占比。两个页面都能离线分析内置数据和 CSV。安装可选 Python 环境后，**采样与验证**另提供 8 项一维任务和 5 项二维任务。

### 比较两个分箱的自由能

1. 打开**工作台 → 预设 → 自由能**，或按 **Ctrl+Shift+U**（macOS 为 **⇧⌘U**）。也可运行 `./particle-dance gui --umbrella`。程序自动分析**双势阱**示例。它包含 13 个窗口，每个窗口有 2,000 个样本。
2. 在**分析设置**中保留**下界** −2、**上界** 2、**分箱数** 80 和**坐标单位** nm。切换到**自由能**，点击 −1 nm 附近的分箱，再点**设为基准**。选取靠近 0 nm 的分箱。此时 ΔF 等于所选分箱的自由能减去基准分箱的自由能。点击基准数值可返回该位置。
3. 在曲线上拖动或调节**分箱**滑块，查看箱中心、自由能、概率质量、原始样本数 N 和贡献窗口数。切换到**概率质量**查看落在每个分箱内的概率。展开**所选位置附近的分箱**比较相邻数值。曲线断开表示没有观测。
4. 切换到**受限 LJ 双粒子**查看径向分布。每个窗口有 1,200 个样本，范围为 0.2–1.5 nm，分成 130 箱。1.10 nm 处的共同外壁和三维球壳体积因素都保留在结果中。这条曲线描述该受限体系的粒子间距分布。

![原生 WHAM 曲线、原始样本数、比较基准和窗口重叠度](assets/umbrella-zh.png)

加权直方图分析法（WHAM）去除各窗口的偏置，估计每个等宽分箱的概率质量 P。图中 F / kBT = −ln(P / Pmax)，每条曲线单独设零点。要换成温度 T 下的摩尔能量差，将无量纲自由能差乘以 RT。两势阱之间峰值的大小取决于坐标选择和箱宽。

### 导入自己的伞形采样数据

各窗口应采用同一温度、同一底层势能和一个非周期 CV。生产段必须在所填约束下实际采样。先剔除非平衡段。常规粒子模拟器不会施加这里的伞形约束。含时偏置、周期二面角和多个同时施加的约束超出该求解器的适用范围。

1. 准备纯 UTF-8 CSV。表头必须完全一致，不带字节顺序标记、引号或空行。下列四行仅展示格式。

```csv
window,step,cv,center,kappa
w00,100,0.337,0.30,400
w00,200,0.344,0.30,400
w01,100,0.343,0.35,400
w01,200,0.372,0.35,400
```

2. 按窗口中心递增排列，同一窗口的记录连续存放。窗口名不能重复，长度为 1–64 个字符。可用英文字母、数字、下划线、点和连字符，首字符限英文字母、数字或下划线。每个窗口至少两行，步数为严格递增、等间隔的非负整数。窗口内的中心和正弹簧常数保持不变。
3. `cv` 与 `center` 使用同一单位。约化偏置为 κ(x − center)² / 2。填写 `kappa` 前，将摩尔弹簧常数除以能量单位相同的 RT。300 K 时，1,000 kJ mol⁻¹ nm⁻² 约为 401 kBT nm⁻²。由 nm 改为 Å 时，两个坐标数值均乘以 10，κ 数值除以 100。
4. 在**WHAM 自由能曲线**中选择**导入 CSV**，或拖入单个 CSV。若工具生成了 `windows.csv.json`，将它放在 `windows.csv` 旁边。程序会保存输入快照。原文件有变动时请重新导入。没有配套元数据时，按需把默认的 `reduced` 改为 `nm`、`angstrom` 或 `1`。更改标签不会换算数据。
5. 上下界必须覆盖全部样本，可设 2–16,384 个等宽分箱。内部边界上的数值归入右侧箱，最末一箱包含上界。输入上限为 64 MiB、100 万条观测，窗口数为 2–256。修改后点击**开始分析**。**重置参数**会恢复该输入的初始设置。

配套 JSON 中的 CSV SHA-256 摘要和 CV 单位必须与输入一致，温度必须为正。若包含 `kappa_unit`，其值应为 `kBT / cv_unit^2`。编辑 CSV 会使原元数据失效，应从源数据重新生成这两个文件。

### 判断曲线是否可信

1. 展开**窗口重叠度**。对当前窗口和下一窗口的归一化直方图，逐箱取较小的概率再求和，即得重叠度。低于 0.10 时应检查数据。彼此断开的窗口组无法确定相对偏移量。应补采缺失区域或增加中间窗口，并比较几种箱宽的结果。
2. 若最低点来自不足 20 个样本或仅一个窗口，应检查尾部权重。极少数观测也可能决定整条曲线的零点。**求解设置**默认以窗口偏移量的最大变化小于等于 10⁻⁹ 为准，最多迭代 20,000 次。残差小只能说明数值收敛。
3. 勾选 **95% 分块重采样**。示例可用 200 次重采样、每块 20 个样本、随机种子 42，再点**开始分析**。实际数据应按保留帧数估计相关时间，块长应超过相关尺度，每个窗口至少留出四个完整块。比较不同块长与独立重复实验。
4. 通过 **95%** 开关显示区间。求解器在各窗口内独立抽取首尾相接的连续块，重新计算 WHAM，并按原最低点对齐。最低点支持不足时改用原始样本数最多的箱。可选 50–1,000 次重采样，每箱至少要有 90% 的有效副本，才显示第 2.5 和 97.5 百分位数。**设为基准**只改变 ΔF。逐箱区间不能直接作为任意两箱之差的置信区间。
5. 点**导出报告**并选择父目录。打开 `free-energy-001/index.html` 或后续编号的目录。里面有 `windows.csv`、配套元数据（如有）、`profile.csv`、`overlap.csv`、`profile.json`、`SHA256SUMS.txt`，以及已附加的 `mbar.json` 或 `analytic.json`。切换数据或重新计算前先导出。分享前请检查其中的输入文件。

### 配置采样与验证环境

在解压后的发行包或对应源码中，进入含 `pyproject.toml` 的目录打开终端。安装需要联网。已验证的版本为 Python 3.12。**已有 0.15 环境时**跳过创建步骤，把第二条命令的解释器路径改为原环境路径。请在新版本目录中安装，补齐轨迹和二维分析模块。

#### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade ".[umbrella]"
.\.venv\Scripts\python.exe -m pip show particle-hive-tools
```

#### macOS 和 Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade ".[umbrella]"
.venv/bin/python -m pip show particle-hive-tools
```

1. 打开**采样与验证**，在**可信的 Python 3.12+ 解释器**旁浏览，选择 `.venv\Scripts\python.exe` 或 `.venv/bin/python` 的完整路径。启动程序前也可通过环境变量 `HIVE_GUI_PYTHON` 预填路径。
2. 点**检查环境**，核对解释器、`particle-hive-tools` 版本与发行版一致，以及 OpenMM、PyMBAR、MDAnalysis、MDTraj、NumPy、SciPy 和科研模块是否都能导入。程序在隔离模式下运行已安装模块。缺少模块时，用这里选择的解释器重新执行安装命令。展开**安装可选工具**可复制命令。
3. 选择已存在的**输出目录**，再从**科研任务**下拉框选择任务。设好参数后点**运行工具**。每次运行都会新建含 `run.log` 的子目录。用**复制路径**定位结果，用**运行日志**排查错误。**取消**会停止 Python，多组实验中正在运行的原生计算可能继续到结束。取消后的文件可能不完整。

安装可选工具后，`particle-energy` 提供 Python 能源分析与校验入口。`particle-distance` 可从 HIVE 周期轨迹提取一对粒子的距离。通过 `--help` 查看每个命令的参数。以下两条命令只显示帮助。

```sh
particle-energy --help
particle-distance --help
```

### 使用八项一维任务

#### 生成或转换采样窗口

| 科研任务 | 如何设置 | 结果 |
| --- | --- | --- |
| **OpenMM · 双势阱** | 起始种子 1729，每窗口采样 2,000 次，平衡 2,500 步，每 100 步采样。 | 300 K 下共 13 个窗口，步长 4 fs。 |
| **OpenMM · 受限 LJ 二聚体** | 种子 4739，每窗口采样 1,200 次，平衡 5,000 步，每 250 步采样。选 1 fs 会把两项步数加倍。 | 13 个窗口。2 fs 与 1 fs 的总时长相同。 |
| **PLUMED · 导入 COLVAR** | 选择窗口清单 JSON，可先展开**清单示例**并点**复制 JSON**。 | 读取现有 PRINT 文件，将 κ 换算为约化值。 |
| **MDAnalysis · 粒子间距离** | 选择 HIVE XYZ 或 XYZ.gz，指定两个不同的持久 ID、每单位对应的 nm 和 ps，以及含两端的步数范围。 | `COLVAR` 保存时间（ps）和距离（nm），`COLVAR.json` 保存核验记录。 |

前三项任务生成 `windows.csv` 和配套 JSON，并自动载入 WHAM。距离工具适用于固定正交周期盒中的二维薄膜或三维体相。核对单位和时间原点，时间应满足 Time = Step × dt。事后测量距离不能给已有轨迹补加约束。

PLUMED 输入应只含一个标量上的固定谐和 RESTRAINT，斜率为零。若文件表头为 `#! FIELDS time d restraint.bias`，可按下列方式编写清单。

```json
{
  "cv": "d", "cv_unit": "nm", "time_unit": "ps", "dt": 0.002,
  "temperature_k": 300, "energy_unit": "kJ/mol",
  "bias": "restraint.bias", "discard": 50,
  "windows": [
    {"label":"w0","file":"A/COLVAR","center":0.30,"kappa":1000},
    {"label":"w1","file":"B/COLVAR","center":0.35,"kappa":1000}
  ]
}
```

使用清单目录下的相对路径。`dt` 为积分步长，与时间列同用 ps 或 fs。`discard` 是每个窗口开头要舍弃的数据行数。CV 单位可选 nm、angstrom 或 1，能量单位可选 kJ/mol、kcal/mol 或 kBT。可选的 `bias` 字段用于按弹簧参数核对偏置能，建议至少输出六位小数。导入器仅读取文件，无需执行 PLUMED。

#### 比较算法和重复实验

| 科研任务 | 操作与判读 |
| --- | --- |
| **PyMBAR · 重加权** | 先运行 WHAM，再用完全相同的 CSV 和网格比较。可选 RMSE 和总变差（TV）阈值。仅在确有独立性依据时勾选计算标准误。`mbar.json` 中的结果会叠加到曲线上。 |
| **PyMBAR · 窗口抽稀** | 各窗口至少含 8 个非常数样本。按统计低效因子 g 向上取整，每隔 ceil(g) 个样本保留一个。程序用原网格载入 `thinned.csv`，关闭分块重采样。请在抽稀文件上重新比较，原元数据只与原 CSV 配套。 |
| **解析基准比较** | 选带原始元数据的 OpenMM 示例，查看叠图和 `benchmark.json`。核心区间每箱都要有样本。默认允许的核心区 RMSE 为 0.25 kBT，双势阱势垒误差为 0.4 kBT。 |
| **验证研究 · 四组实验** | 选择全部四组，或单选 `well`、`well-replica`、`pair`、`pair-half`。勾选**复算已保存的窗口**时，选取含各组 CSV 和元数据的旧 `study` 目录。查看 `study/study.json` 和各组报告，可点**载入 CSV**。 |

PyMBAR 在每个观测位置计算偏置能。两条曲线分别将最低点设为零，再比较所有有样本的箱。TV 等于逐箱概率之差的绝对值之和的一半。四组实验采用 RMSE ≤0.05 kBT、TV ≤0.02。另列的 Kish ESS ≥20 区域会重新对齐常数偏移，便于判断尾部影响。局部一致不会改变全局未通过的判定。窗口数乘以保留样本总数不得超过 800 万。

解析核验按箱积分，在核心区间内拟合一个常数偏移。双势阱的范围为 |x| ≤1.20 nm，双粒子为 0.35–1.10 nm。双势阱连续模型的势垒为 3 kBT。用 80 个有限宽度的箱平均后，参考值为 2.98503 kBT。这些算例及其数值测试不能确定标准态结合自由能。

### 在终端复算一维分析

macOS/Linux 用 `source .venv/bin/activate` 激活环境，PowerShell 用 `.\.venv\Scripts\Activate.ps1`。以下命令用反斜杠续行。PowerShell 中请移除行尾反斜杠，把续行合并到上一行，并将 `./particle-dance` 换成 `.\particle-dance.exe`。重复运行时使用新的输出名称。

```sh
particle-windows openmm --seed 1729 --samples 10000 \
  --equil-steps 10000 --stride 100 --output well.csv
./particle-dance umbrella well.csv --min -2 --max 2 --bins 80 \
  --unit nm --bootstrap 200 --block-size 20 --seed 42 --out well
particle-mbar well.csv --min -2 --max 2 --bins 80 \
  --native well/profile.json --max-rmse 0.05 --max-tv 0.02 \
  --output mbar.json
particle-umbrella-benchmark well/profile.json well.csv.json \
  --output analytic.json
```

下列第一条命令会运行四组较长的实验。完成后打开 `study/well/index.html`。第二条命令复用已保存的双粒子采样窗口。

```sh
particle-umbrella-study --binary ./particle-dance --out study
particle-umbrella-study --binary ./particle-dance \
  --saved study --case pair --out replay
```

## 二维自由能图

二维图显示两个坐标同时出现的频率。打开**工作台 → 预设 → 自由能 → 二维自由能图**，或运行 `./particle-dance gui --landscape`。**双转子算例**含 36,000 个独立抽取的五位点构象，键长固定为 0.154 nm，键角为 112°。两个二面角都是周期变量。帧号只标识样本，不代表物理时间。

![转子周期自由能图的四个角同属区域 A](assets/landscape-zh.png)

### 比较两个构象区域

1. 选择**查看**，点击网格或修改 X、Y 分箱编号。在**自由能**、**概率**和**权重 ESS**之间切换。灰格没有正权重样本。上方和右侧的曲线是对另一坐标求和得到的边际概率。
2. 展开**网格与采样区间**。两轴各设 36 个分箱，范围为 −180° 至 180°，均启用周期。**行号 · 从 0 开始**的范围包含两端。本例保留第 0–35,999 行。
3. 启用**比较 A、B 两个区域**。普通矩形可用**框选 A** 或**框选 B** 拖出。跨越周期边界时直接输入分箱编号。将 A 的 X、Y 范围均设为 33 → 2，每轴包含 33、34、35、0、1、2。图上四角同属一个区域。将 B 的两轴均设为 21 → 26。两个区域不能重叠。
4. 勾选 **ΔF 的 95% 区间**。本例为独立抽样，可设重采样 200 次、块长 1、种子 42。点击**开始分析**。新计算完成前画面仍显示上次结果。修改分箱数后要复核选区。**恢复初始设置**可重置参数。
5. 查看**区域占比**。ΔF / kBT = −ln[P(B) / P(A)] 比较两个区域的总概率。正值表示 B 出现得较少。这个差值不能当作过渡势垒。任一区域没有正权重时，ΔF 无定义。

| 观测量 | 已知平衡值 | 种子 1729 |
| --- | ---: | ---: |
| P(A) | 17.6965% | 17.9583% |
| P(B) | 13.2720% | 12.8917% |
| ΔF / kBT | 0.28771 | 0.33147 |

本次区间 [0.29501, 0.37182] kBT 没有覆盖理论值，但全图 TV 为 0.06075，低于 0.10 的阈值。全图检查可能漏掉局部偏差。解释较小的差异前应进行独立重复实验。

### 导入成对坐标 CSV

选择**导入 CSV**，或把单个文件拖到二维页面上。每行的两个坐标必须来自同一帧。使用下列精确表头，示例数据采用等权重。

```csv
frame,time_ps,x,y,weight
0,0,-165.0,172.0,1
1,0.5,65.0,54.0,1
2,1.0,61.0,70.0,1
```

- 提供 2–100 万条记录，文件不超过 128 MiB。非负整数帧号与有限时间戳都要严格递增、各自等间隔。使用非负且有限的线性相对权重，至少有一条权重大于零。普通平衡样本填 1。有偏数据应在导入前完成有依据的重加权。
- 把配套的 `paired.csv.json` 保存在 `paired.csv` 旁。它通过摘要将 CSV 与坐标名称、单位和周期性关联。缺少元数据时，两轴默认为无量纲线性坐标。有符号二面角应在相应轴上勾选**周期**并输入一个完整周期。元数据存在时周期设置锁定。
- 每轴可设 2–512 个等宽分箱。线性轴上界归入最后一箱，周期轴上界回到最小值。线性观测越界时分析会失败。JSON 从左下角起按 Y 编号 × X 箱数 + X 编号排列网格。

### 使用五项二维任务

#### 任务 9 · 二维 · 导入外部轨迹

1. 点击**从轨迹提取坐标…**，或在**采样与验证**中选择该任务。练习时勾选**使用内置转子 PDB 和 XTC**。处理自己的数据时取消勾选，选择单模型 PDB 与匹配的 XTC、DCD 或 TRR。先处理原子备选位置，核对原子顺序。原子数相同不足以证明顺序匹配。
2. 按原子在 PDB 中出现的先后顺序从 1 编号，用英文逗号分隔，忽略 PDB 中的原始序列号。输入两个编号计算距离（nm），三个计算夹角（度），四个计算有符号二面角 [−180°, 180°)。内置示例的 X、Y 分别为 `1,2,3,4` 和 `2,3,4,5`。
3. 外部轨迹的**原轨迹帧间隔（ps）**指抽稀前相邻保存帧之间的时间。起始帧从 0 计且包含在内，结束帧不含。帧间隔步数为 2 时每两帧取一帧。时间等于原帧号乘以所填间隔。
4. 仅在周期盒有效且正交时勾选**周期边界 · 正交盒最小镜像**。空间最小镜像与角度周期回绕相互独立。内置轨迹的样本序号间隔为 1，不用空间周期边界。
5. 点击**运行工具**。MDAnalysis 与 MDTraj 计算同一组坐标。距离差超过 0.00001 nm 或角度差超过 0.03° 时停止转换。此时请检查原子排序、单位、周期盒和共线的扭转角定义。成功后会自动载入 `coordinates.csv` 和配套元数据。

#### 任务 10–13 · 生成、核验和导出

| 科研任务 | 操作与输出 |
| --- | --- |
| **二维 · 耦合转子** | 设种子 1729、构型数 36,000 后运行。`rotors` 子目录含 PDB、XTC、CSV 和 JSON。程序载入 CSV 并记住生成的文件。 |
| **二维 · 转子基准核验** | 对完整示例点**转子解析验证…**，保留 TV ≤0.10。工具重放每个分箱计数，与 720 × 720 的离散玻尔兹曼分布比较。查看 `benchmark.json`、未采样理论概率和理论 ΔF。若分箱边界穿过离散状态，恢复默认网格。 |
| **二维 · 导出代表构型 PDB** | 比较两个有样本的区域后点**导出 A/B 构象…**，选择原始配套文件或内置文件。在 `representatives` 中查看 `A.pdb`、`B.pdb` 和 `frames.json`。 |
| **二维 · 置信区间覆盖率** | 使用 20 个独立种子、每组 36,000 个构型、200 次重采样。`coverage` 子目录含 `protocol.json`、`seeds.csv` 和 `coverage.json`。此任务直接抽取转子坐标。 |

代表构象取自区域内概率最高的网格，选择按箱宽归一化后最靠近格中心的正权重观测。网格并列时按行优先顺序取第一个，观测并列时取最早一行。示例返回从 0 开始编号的第 26,716 和 14,894 帧。工具核对文件摘要、帧号映射和区域归属，按 0.001 Å 精度输出原始坐标，不做对齐或跨盒展开。单独一份任意 CSV 不能定位原始构象。

### 检查采样并保存分析

在**采样诊断**中查看连通区域数、前后半段总变差和最大权重占比。Kish ESS = (Σw)² / Σw² 衡量权重集中程度，不能校正时间相关性。前后半段 TV 超过 0.20 或无定义、四邻域连通区域超过一个、单个权重占比超过 10%，或 ESS 低于 5 的网格合计概率超过 5% 时，都应复查。加密网格本身也可能提高前后半段 TV。

处理时间序列时，先舍弃非平衡段，再选择超过相关尺度的块长，至少保留四个块。循环重采样会将两个坐标和权重一起抽取。50–1,000 次重采样中至少 90% 必须同时覆盖两个选区。区间以既定选区和权重为前提，无法反映从未采到的状态。

种子 1729–1748 中，有 19 组区间覆盖已知差值，已查看过的第一组也保留在统计中。95% Wilson 区间 76.4%–99.1% 描述覆盖率本身的不确定性。真实轨迹的覆盖率可能不同。

点击**导出报告**，选择父目录并打开 `landscape-001/index.html`。目录含 `paired.csv`、配套元数据（如有）、`cells.csv`、`marginals.csv`、`landscape.json`、已附加的基准结果和 `SHA256SUMS.txt`。代表构象和覆盖率实验保存在各自的任务目录。

### 复现转子实验

在解压后的发行包目录中激活可选环境。第一条命令无需 Python。用内置 PDB 和 XTC 可提取两个代表构象。

```sh
./particle-dance landscape --example --out rotors \
  --bootstrap 200 --block-size 1 --seed 42
particle-rotors check --profile rotors/landscape.json \
  --output rotor-check.json
particle-frames --topology tools/examples/landscape/rotors.pdb \
  --trajectory tools/examples/landscape/rotors.xtc \
  --profile rotors/landscape.json --out representatives
particle-coverage --binary ./particle-dance --out coverage \
  --seeds 20 --frames 36000 --bootstrap 200
```

若要验证写入和读回文件的全过程，可先生成一组新构象，再提取两个二面角。外部轨迹要改用对应的路径、原子编号和时间间隔，仅在周期盒兼容时添加 `--pbc`。

```sh
particle-rotors generate --out fresh --seed 1729 --frames 36000
particle-cv --topology fresh/rotors.pdb --trajectory fresh/rotors.xtc \
  --x 1,2,3,4 --y 2,3,4,5 --frame-ps 1 --output paired.csv
./particle-dance landscape paired.csv --out mapped \
  --region-a 33,2,33,2 --region-b 21,26,21,26
```

## 分子工作台与 ZAO

在「工作台 → 预设」中点击 **ZAO Workbench · 分子工作台**，按 Ctrl+Shift+Z（macOS 为 ⇧⌘Z），或运行 `./particle-dance gui --zao --lang zh`。进入时原模拟暂停。先从内置阿司匹林示例中选择一个构象。拖动旋转，右键拖动平移，滚轮缩放。悬停查看坐标，依次点选两个、三个或四个位点，分别测量距离、夹角或二面角。距离单位为 Å。

![ZAO 工作台的离线阿司匹林示例。](assets/guide-v016-zao-zh.png)

**离线检查**　用「打开数据包」重新打开已导出的 ZAO 目录，或用「打开 SDF/XYZ」读取本地坐标。V2000 SDF 文件上限为 4 MiB，XYZ 上限为 2 MiB，均最多读取 64 个构象。比较前核对原子顺序，检查从 XYZ 坐标推断的连接关系。分子 XYZ 使用 Å。需要回放周期性 HIVE 轨迹时，请直接在工作室打开文件。

```sh
./particle-dance gui --zao-bundle molecule.sdf --lang zh
```

**构象比较**　「研究架」保留本次会话中打开或生成的多组结构。选择构象并开启「叠加参考构象」。Kabsch RMSD 按原子顺序与首个构象对齐比较。能量可用时，**Boltz %** 根据以 kcal/mol 表示的相对能量，计算 298.15 K 下各候选构象的相对权重。这些百分比只描述给定候选集。遗漏的构象、熵及溶剂效应都可能改变实际布居。

**本机生成**　从分子字符串生成新构象时，需要连接独立的 Workbench 程序。

1. 打开本机 [ZAO Workbench](https://github.com/FelixJiashengFu/zao-workbench)。安装在 macOS 应用程序目录时可直接点击面板里的启动按钮。默认地址为 `127.0.0.1:8765`，只连接本机。自定义端口可用 `gui --zao --zao-port N` 或 `zao --port N`。
2. 输入一个单组分 SMILES，选择 1 到 8 个候选，点击「生成 3D 构象」。也可用 `gui --zao --zao-smiles CCCC` 直接请求。Workbench 用 RDKit 生成构象，去除相似候选并用 MMFF94s 或 UFF 优化。返回个数可能少于请求数。比较能量前检查是否收敛，并留意未指定的手性中心。ΔE 以本组最低值为基准。
3. 按需点击「编码此分子」。工作台会记录本地任务和 SMILES，使用独立采样的构象生成整分子的 2048 维向量。编码需要单独取得 ZAO 模型访问权限，首次运行可能下载权重。模型会过滤部分结构，例如丁烷可以生成三维坐标，但不满足当前模型的分子量要求。编码失败仍可导出已有结构。
4. 「复制 XYZ」复制当前构象。「导出数据包」在所选目录下新建子目录，包含逐构象 XYZ、保留键的 SDF、能量表、元数据和 SHA-256 校验文件。完成编码后还会写入 `embedding.csv`。分子坐标以 Å 表示，可供 [分子量化计算](MOLECULAR-QM.md) 使用。请先确认电荷和自旋多重度。模拟的约化长度需要另行标定，向量也不能当作力场。

```sh
./particle-dance zao --smiles CCO --out ethanol
./particle-dance zao --smiles 'CC(=O)Oc1ccccc1C(=O)O' --count 6 \
  --encode --out aspirin
```

命令行的 `--out` 要求新目录。指定 `--encode` 时必须获得完整且有限的向量才会发布数据包。只需要结构时省略该选项。

## 材料实验室

按 ⌘ L（Windows / Linux 用 Ctrl L），或在「预设」中点击「材料实验室」。工作室原有的模拟停在进入时的画面。「返回工作室」可继续原模拟。退出实验室或换模型前，请先导出要保留的结果。

![石墨烯预设的实空间结构与倒空间截面。](assets/guide-v016-lab-zh.png)

```sh
./particle-dance gui --lab --preset 21 --lang zh
```

### 结构探针与量尺

先在预设 21 上试验。左边的实空间投影显示 392 个碳位点。点击两点读距离，再点击第三点读夹角，第二个点是顶点。点空白位置清除。距离使用原始坐标和周期最近镜像，3D 测量会保留垂直屏幕的分量。位点重叠时可换 XZ 或 YZ 面并再次预览。跨越周期边界的近邻仍参与计数，图中省去横穿盒子的连线。

「近邻筛选」按物种和距离判定近邻，严格使用小于截断半径的条件。偏离率是配位数不同于目标的中心粒子比例。设定目标 0 关闭标记。角度读数是相对参考角的均方根偏差。更换物种后请相应调整距离、目标和参考角。红圈只能指出几何环境不同，真实缺陷需进一步核查。

右侧倒空间图按单位权重计算 S(k)，省略原点，显示正负波矢。输入预设 30，设阶数 12、预演步数 0，在 XY 面比较全部位点和仅 Ni。盒子模式 (6, 0) 的强度从约零变为 216。全物种的 (12, 0) 强度为 432。这展示了子晶格的相消。真实衍射强度还需要散射因子等实验信息。

### 空位、替换和应变

```sh
./particle-dance crystal --preset 22 --tiles 2,1,1 --strain=2,-1,0 \
  --from S --edits 10 --seed 73 --out mos2-vac.yml
./particle-dance gui mos2-vac.yml --lab --lang zh
./particle-dance crystal --preset 24 --from Cr --to Ni --edits 12 \
  --out substituted.yml
```

第一组样品沿 x 扩为两倍，再加 2% 拉伸和 1% 的 y 向压缩，移除 10 个硫。第 0 步以 Mo 为中心、S 为近邻、半径取 2.22，有 173 个六配位、24 个五配位和 3 个四配位 Mo，平均配位数 5.85。第二个模型把 12 个 Cr 换成 Ni。替换会沿用已有力场，不自动加入新相互作用、电荷补偿或晶格弛豫。

晶胞编辑要求正交周期盒与 `initialCell`。各方向扩胞倍数 1–12，应变在 ±15% 内。二维 z 倍数固定为 1，应变为 0。编辑空位或替换前至多 4,096 个位点。显式占位保存后，改变动力学种子不会重新选择空位。「保存模型 YAML」只保存配置。「载入模拟」启动新的 GPU 模拟，未保存的 YAML 草稿会阻止替换。

### 对照实验与报告

```sh
./particle-dance lab --preset 21 --values 4,28,65 --seeds 17,42,73 \
  --steps 3000 --discard 1000 --samples 8 --out graphene-lab
```

在「对照实验」选择一个开放参数和取值区间，设置条件数、种子、总步数、舍弃步数和帧数。GUI 按等间距取值。CLI 支持自定值序列。存在多个滑块时，使用 `--param` 指定完整路径。上例从第 1,250 步起每 250 步取一帧，每个设定值独立计算 3 次。每条轨迹先求时间均值，再对种子取平均。相对首组的变化按相同种子求差。误差线为种子间标准误，单种子或缺失数据用空白表示。

结果页选择条件可查看逐帧数据。「首个种子 · 末帧」显示该条件的一个实际快照。预演和对照实验的局部形变以第 0 步为参考。非仿射残差 D²min 对同一组原始近邻拟合局部线性变换，再对残差平方求和。近邻不足或共线等退化环境不参与拟合。单独读取工作室画面时没有参考帧，时间相关量会留空。

实验室最多分析 8,192 个粒子，同种子对照限物种固定的体系。命令行至多 12 组条件，GUI 至多 9 组。支持 16 个种子，每次至多 64 个采样帧和 100,000 步，总计不超过 5 亿粒子步。单点近邻最多 96 个。周期体系的截断半径必须小于最短有效盒长的一半。大体系或反应体系可使用原有 `run` 和 `sweep` 命令。

导出后双击 `index.html` 切换观测量、条件和着色方式。逐条件的 `condition-*.yml` 可重跑。`summary.csv` 给出组间比较，`samples.csv` 记录每个时间点，`sites.csv` 与 `modes.csv` 对应示例帧。`study.json` 保存全部设置和读数。读取不同条件前，先检查近邻数和温度。预设 28 在角度强度 8 下可能失去四配位，不能把角度变化全部解释为小振动。

### 晶体扫描与指定帧导出

对支持晶胞编辑的模型，使用 `lab --sweep` 扫描 `strain-x`、`strain-y`、`strain-z`、`strain-iso` 或 `defect-count`。扫描模型滑块时改用 `--param`。缺陷数量扫描需用 `--from` 指定原物种。加 `--to` 做替换，省略则生成空位。固定 `--edit-seed` 控制缺陷位置，用 `--seeds` 指定各副本速度种子。下例测试三种应变百分比和两个种子，每次运行保留三帧。

```sh
./particle-dance lab --preset 21 --sweep strain-x \
  --values=0,1,2 --baseline 0 --seeds 17,42 \
  --steps 24 --discard 12 --samples 3 \
  --export-seed 42 --export-step 20 --out strain-test
```

采样步为 16、20 和 24。`--baseline 0` 指定首个条件作为配对基线。`--export-seed` 和 `--export-step` 从已采样的帧中选择一帧写入 `sites.csv` 和 `modes.csv`。用 `--center`、`--neighbor`、`--cutoff`、`--target` 和 `--angle` 定义近邻条件。用 `--plane`、`--order` 和 `--scatter-species` 指定倒空间截面。运行 `gui --bundle strain-test` 可重新打开研究包。

## 多组分接触与混合度

打开「分析 → 材料形貌」，设置接触半径并计算。在多组分体系中可查看全部物种的异类接触占比、随机参考、最大同类畴和指定物种对的富集倍数。点击「复制所有物种对 CSV」可得到同类和异类接触的完整表格。修改条件后重新计算。

周期轨迹使用最小镜像。严格小于截断半径的无序粒子对各计一次，截断半径最多为最短周期边长的一半。随机参考固定粒子位置和各物种数目，再随机分配标签。若有 N 个粒子，物种 i 和 j 的异类接触期望占比为 `2 nᵢ nⱼ / [N (N−1)]`。实测占比除以期望值即富集倍数。横线表示无接触或分母为零。同类畴只连接同物种邻居，孤立粒子单独成畴。

```sh
./particle-dance trajectory mixing \
  docs/phase-gallery/frames/colloid-demixing.xyz.gz \
  --cutoff 3.6 --format html --out mixing.html
```

在浏览器中离线打开报告，拖动滑杆或点击曲线，切换统计指标和语言。示例在第 0、2000、12000 步的异类接触占比分别为 49.155%、12.669%、0.927%。接触减少本身不能证明相分离。改变截断半径、初始种子并结合空间分布复核。

默认输出逐帧 CSV，`--pairs` 输出逐物种对 CSV，`--format json` 含完整结果。`--start-step` 和 `--stop-step` 均含端点，`--every K` 从筛选后的第一帧起每隔 K 帧取一次样。`--out` 仅写新文件。

## 恒压、黏度与扩散

本章用于求流体在给定压强下的密度、压缩率和热容，以及剪切黏度和自扩散系数。方法、与文献数据的比较和适用范围见[流体指南](FLUIDS.md)。

![工作室中的预设 31。左侧为控压器设置，右侧为运行中流体的密度曲线。](assets/fluid-zh.png)

1. 载入预设 31，打开**参数**。第一个滑块为均方速率，等于温度的三倍，第二个滑块为压强。观察盒子边框，以及**分析**中的密度曲线。
2. 自己的模型中选择**控压器 → 盒子缩放 (NPT 恒压)** 并填写**目标压强**。恒压要求周期边界、有效的控温器，以及每种相互作用都有有限截断。`validate` 会说明缺少的条件。
3. **压缩率估计值**应接近真实值。约化单位下液体约 0.05–0.3，稀薄气体约为 1/P。该值与**控压时间常数**只改变盒子变化的快慢，不影响平均值。

### 用 `fluid state` 求状态方程

```sh
./particle-dance fluid state --preset 31 --backend cpu \
  --temperature 1.0 --pressure 0.9132 --seeds 1,2,3,4 \
  --equilibrate 5000 --steps 20000 --out results/state
```

打开 `results/state/index.html`，可见密度、能量、焓、压缩率、热膨胀系数、热容，以及内压和动能温度两个检验项。`samples.csv` 保存全部样本，`final_seed1.xyz` 为第一次运行的末帧。先看警告再读数值。由涨落求得的量所需采样远长于密度。

### 用 `fluid viscosity` 求黏度

```sh
./particle-dance fluid viscosity --preset 31 --backend cpu \
  --temperature 1.0 --density 0.7 --seeds 1,2,3,4 \
  --equilibrate 5000 --steps 20000 --window 3 --out results/viscosity
```

运行先控温平衡，再在固定盒子中恒能推进。报告里的累积积分应在窗口结束前早已变平。`viscosity.csv` 与 `displacement.csv` 保存曲线。自扩散系数逐物种列出，立方盒另给出外推到无限体系的数值。此短例的误差约 10%，正式结果请用默认的八个种子和 100,000 步。

## 统计与科学解释

热力学图表包括动能、势能、总能量、温度、均方速度和压力。摘要记录分析参数、有效配置与来源信息。统计卡片显示样本数、均值、标准差／分块估计、漂移诊断，以及与系综有关的热容等指标。相邻步样本往往相关，样本多不等于独立信息多。

默认丢弃开头 20% 热力学样本作为平衡化部分。应结合物理理由与漂移检查调整。MSD 使用连续展开坐标处理周期边界穿越。扩散系数由后期线性拟合结合维数因子得到，默认跳过前 30% 时间跨度。解释扩散前应检查斜率、拟合质量和反常扩散指数。过短轨迹、弹道运动、受限运动、粒子数变化及强驱动都可能使结果失去意义。

二维使用 $\psi_4$ 和 $\psi_6$，三维使用 Steinhardt $q_4$ 和 $q_6$。取向不同的晶粒可有很高局部序，但全局序较低。邻居截断也会改变结果。RDF 壳层与配位数受分箱和截断影响，结构因子反映采样构型。DBSCAN 是几何分组，带有噪声标签，不等于化学物种识别。

数值单位由配置定义。程序不会根据 water、NaCl 等名字自动转换 SI 单位。定量使用前请阅读 [公式与约定](REFERENCE.zh-CN.md#equations) 和 [架构说明](ARCHITECTURE.md)。

## 回退、轨迹、保存与导出

实时历史默认每 50 个模拟步捕获快照，使用 256 MiB 环形内存预算。旧帧会被淘汰，不会无限记录每个积分步。逗号回退，时间轴定位历史帧。回放模式播放时约每秒推进 30 个缓冲帧。返回／恢复实时可还原实时末端。查看历史不会把回放帧追加到实时热力学／MSD 序列。

打开或拖入 `.xyz`、`.extxyz`、`.xyz.gz` 或 `.extxyz.gz` 即可回放。工作室会读取文件包含的 Extended XYZ 字段，例如展开坐标、局部邻居数、团簇 ID、物种质量和半径，以及内嵌序参量。载入时填充热力学和 MSD 历史。若轨迹带有序参量，也会填充相应历史，回退时间轴时会保留该序列。

**导入轨迹的压力只含动能项。** XYZ 帧缺少相互作用维里项。热力学页及导出来源信息会标明受影响的导入样本。需要包含相互作用的压力时，应使用原始运行的热力学导出。请保留原始 YAML 和来源信息，坐标无法重建原始完整力场、随机状态和积分器状态。

压缩文件本身和解压后的轨迹分别受 256 MiB 加载上限限制，内存历史预算还可能限制时间轴可浏览的帧数。

| 保存／导出类型 | 保留的内容 |
| --- | --- |
| YAML | 模型与参数。有未应用编辑时优先保存编辑器原文。 |
| Extended XYZ 快照 | 当前坐标、ID／物种与支持的粒子属性。已有可选分析列在大小限制内按导出坐标重算。 |
| Extended XYZ 轨迹 | 当前可用的缓冲／已载入帧，不含已淘汰或从未记录的步。 |
| 热力学 CSV | 已采样时间序列。 |
| 独立分析 CSV | 相应已计算曲线或分配。先计算／刷新再导出。 |
| JSON 摘要 | 配置、来源信息、当前指标与已有历史统计。 |
| 分析包 | `manifest.json`、`summary.json` 和可用 CSV。查看清单与警告确认缺失项。 |
| 场景 PNG | 离屏粒子场景。GUI“保存 PNG”通常输出 `1920 × 1080`。 |
| 工作室截图 | 包括面板的完整界面。 |
| PNG 录制 | 场景图片序列，不是编码视频，也不是续算文件。 |

**导出范围**。选择「当前筛选选区」可导出 Extended XYZ 快照、轨迹、JSON 摘要和分析包。轨迹逐帧筛选，摘要和分析包只统计当前帧的选中粒子。压力只含动能项，按整个模拟盒的体积计算。势能为选中粒子已有势能贡献之和，可能包含与周围粒子的相互作用。选区不沿用全系统的均方位移历史和扩散拟合。有序度和 DBSCAN 筛选每帧最多支持 20,000 个输入粒子。更大的系统可按物种、位置或速度筛选，也可选择「全部粒子」。

选择「全部粒子」时，摘要和分析包的历史记录截至当前显示帧，导出后仍可回放后续帧。聚类 CSV 按原始编号排序，每个粒子一行，包括噪声粒子。

GUI 分析包／JSON 导出会在大小保护允许时刷新缺失或过期指标，即便分析页没有打开。独立 CSV 导出当前已计算曲线。快照指标与历史统计覆盖时间不同，应查看来源信息和样本数。

PNG 录制先选择目录，再开始播放，默认每两个绘制帧捕获一次，最多接受 600 帧。后台编码队列最多六帧，积压时跳过捕获。停止时清空待写队列并报告完成或磁盘错误。暂停模拟也暂停录制。请使用空目录，文件从 `frame_00000.png` 起命名，可能覆盖上次同名文件。相邻图片之间不保证相同模拟时间。需要固定积分间隔时，改用 `run --xyz-every`。

## 命令行完整参考

运行 `./particle-dance --version` 核对程序版本。在命令或子命令后附加 `--help` 查看参数，例如 `trajectory mixing --help`。不写子命令时启动工作室。预设可按 ID、短名称、数字前缀或子串查询。子串会选择第一个匹配项，建议脚本使用完整 ID。启动模拟时，在 YAML 文件和 `--preset` 之间任选一种。

### `gui [FILE]` 工作室启动方式

`FILE` 可为 YAML 模型、扩展 XYZ 轨迹或研究包目录。回放轨迹时，如有原始 YAML 或预设，可一起指定。若因不匹配而失败，检查物种和几何信息。

| 选项 | 含义 |
| --- | --- |
| `--preset ID` | 初始内置预设，默认为 `01_morse_liquids`。 |
| `--config PATH` | 指定 YAML 模型，可与轨迹文件配合。与 `--preset` 或位置参数中的 YAML 文件互斥。 |
| `--bundle DIR` | 打开包含 `manifest.json` 的 `hive-study/2` 研究包目录。 |
| `--landscape` | 在自由能工作区直接打开二维自由能图。 |
| `--umbrella` | 在自由能工作区打开一维 WHAM 页面。 |
| `--deepmd` | 打开内置环己烷工作区。 |
| `--energy [MODE]` | 打开能源实验室，可选 `hydrogen`（默认）、`her`、`battery` 或 `transport`。 |
| `--energy-csv PATH` | 启动时载入 CSV，须配合 `--energy`。 |
| `--zao` | 打开 ZAO 工作台。本机请求可附加 `--zao-smiles TEXT` 或 `--zao-port N`。 |
| `--zao-bundle PATH` | 离线打开已导出的 ZAO 目录或本地分子文件。 |
| `--lab` | 打开材料实验室，无模型时默认载入 21 石墨烯。 |
| `--lang en\|zh\|uk\|fr\|de` | 为本次会话选择英文、中文、乌克兰语、法语或德语。默认英文。 |
| `--fresh` | 忽略已保存的界面偏好，并且不覆盖它们。 |
| `--theme ID` | 启动主题。用 `themes` 列出。GUI 遇到未知主题会记录警告。 |
| `--layout NAME` | `classic`、`mirrored`、`bottom-drawer`、`stacked-right`、`floating`、`focus`。 |
| `--exit-after-frames N` | 绘制 N 帧后退出。每帧推进的积分步数可能不同。 |
| `--screenshot PATH` | 自动退出前保存窗口截图。需要与 `--exit-after-frames` 一起使用。 |

```sh
./particle-dance presets/07_ionic_nacl_crystal.yml --lang zh
./particle-dance gui --preset 18_oled_host_guest \
  --theme rice_paper --layout bottom-drawer
./particle-dance gui --fresh --exit-after-frames 30 \
  --screenshot studio.png
./particle-dance gui --lang uk
```

每次只选择一个启动工作区。用 `gui --landscape`、`gui --umbrella` 或 `gui --deepmd` 启动时，不要同时传入工作室模型或文件。切换工作区时先返回工作室，再打开「工作台 → 预设」。进入工作区会结束当前 PNG 录制。

自动退出模式按界面绘制帧计数，不保存偏好，可请求完整窗口 PNG。窗口捕获失败时，工作室可能只保存场景图，使用前应检查文件。供界面检查的隐藏参数 `--ui-demo` 支持 `palette`、`help`、`analytics`、`brush`、`inspect`、`appearance`、`stats`、`materials`、`lab-scan` 和 `params`。

### `run [CONFIG_YML]` 无窗口模拟

必须提供配置文件或 `--preset ID`。默认 GPU 后端，随机种子 `42`，运行 `1000` 步。

| 选项 | 含义 |
| --- | --- |
| `--backend cpu\|gpu` | 数值模拟后端。 |
| `--steps N`、`--seed N` | 积分步数与确定性随机种子。 |
| `--start-from PATH` | 从保存的 Extended XYZ 帧开始。粒子、盒子、速度、展开坐标和步数取自文件。显式零速度表示静止，只有缺少速度列时才按温度抽样。由帧决定的量不能用 `--set` 修改。 |
| `--start-frame INDEX\|last` | 选择该文件中的帧，默认为 `last`。 |
| `--checkpoint PATH` | 在开始时、之后约每 5 分钟以及结束时保存整个运行。 |
| `--checkpoint-every K` | 改为每 K 步保存一次。 |
| `--resume` | 从检查点继续，还没有检查点时从头开始。 |
| `--overwrite` | 覆盖已有的轨迹或检查点。 |
| `--set PATH=VALUE` | 数值参数覆盖，可重复。 |
| `--out-xyz PATH` | 最终 Extended XYZ 快照。配合 `--xyz-every K` 导出轨迹。 |
| `--xyz-every K` | K 为正时保存初始帧、每 K 步及最后一帧。省略时只保存最后一帧。 |
| `--xyz-include-analytics` | 定期导出 XYZ 时附上逐粒子有序度和聚类字段，会增加计算量和磁盘占用。 |
| `--out-csv PATH` | 热力学时间序列。 |
| `--thermo-every K` | 采样间隔。默认约 400 个采样间隔，零值使用自动间隔。 |
| `--order-every K` | 每 K 步记录一次有序度历史。自动设置以约 64 个间隔为目标，并与热力学采样对齐。 |
| `--out-json PATH` | 运行摘要与统计。 |
| `--out-speeds PATH` | 速率直方图与 Maxwell–Boltzmann 参考分布。 |
| `--out-rdf PATH` | 总体和分物种对的径向分布函数。 |
| `--out-msd PATH` | 均方位移随时间变化。 |
| `--out-clusters PATH` | 按原始粒子 ID 索引的 DBSCAN 聚类分配。 |
| `--out-sq PATH` | 静态结构因子。 |
| `--out-density PATH` | 密度剖面。 |
| `--out-materials PATH` | 材料形貌 CSV，包含近邻对数、配位数、团簇或重叠度及分层剖面。 |
| `--out-mixing PATH` | 按物种对输出末态的接触混合度 CSV。 |
| `--out-dir DIR` | 完整分析包，包括清单、摘要与可用的曲线 CSV。 |
| `--include-curves` | 在摘要 JSON 内嵌入原始曲线数组。 |
| `--equilibration-discard FRAC` | 丢弃开头热力学样本的比例，默认 `0.2`，范围 `0..=0.9`。别名 `--stats-discard`。 |
| `--msd-fit-skip FRAC` | MSD 拟合跳过的前期时间跨度比例，默认 `0.3`，范围 `0..=0.9`。 |
| `--render-png PATH` | 渲染最终状态。即便 CPU 积分也需要 GPU。 |
| `--width W`、`--height H` | 最终图片尺寸，默认 `1280 × 720`。每维 `1..=16384`，还受适配器限制。 |

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=128 --set simulation.targetVelocity=1.5 \
  --steps 1000 --seed 7 --thermo-every 10 --xyz-every 100 \
  --out-xyz results/liquid.xyz --out-dir results/liquid --include-curves
```

程序崩溃、断电或作业超时后，长时间运行可以继续。请指定检查点，并且每次都带上 `--resume` 启动。

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu --steps 20000 \
  --thermo-every 50 --order-every 500 --checkpoint results/long.ckpt --resume \
  --out-dir results/long
```

除实际耗时 `wall_seconds` 外，续算写出的文件与未中断的运行相同。配置、种子、后端、采样设置或程序版本不同的检查点会被拒绝，提示会指出差异。更换硬件后可以继续，但会给出警告。增大 `--steps` 可以延长运行，此时请写明 `--thermo-every` 和 `--order-every`，因为它们的默认值取决于总步数。各项输出请使用不同文件，续写轨迹时保持原压缩格式。同一个检查点同时只能由一个进程使用。`--start-from` 的作用不同：它从某一帧开始新的运行，不保留 Nosé–Hoover 控温器的状态。

程序在第一步之前检查所有输出路径。已有的轨迹只有加上 `--overwrite` 才会被覆盖。结束时若某项导出失败，其余结果仍会写出，退出码不为零。超过五秒的运行会在标准错误输出中显示进度。

结束时，如果体系发散或平均温度偏离设定值，`run` 会给出警告。[判断方法](STUDIES.md)

模拟时间由积分时间步长累积，不是现实中的运行秒数。XYZ 与热力学采样间隔独立。`--steps 0` 导出初始状态。单个状态不能给出有意义的扩散拟合或时间序列误差。

### `fluid state` 与 `fluid viscosity`

两者都接受 YAML 文件或 `--preset ID`，并写入 `--out` 指定的新目录，内容包括双语报告、数据表、JSON、完整配置、RO-Crate 元数据和校验和。

| 选项 | 默认值与含义 |
| --- | --- |
| `--temperature T` | 温度。省略时取配置中的 `targetVelocity`/d。 |
| `--seeds S1,S2,...` | `1,2,3,4,5,6,7,8`，每个种子独立运行一次。 |
| `--equilibrate N`、`--steps N` | `20000` 与 `100000`，即每次运行的平衡步数和采样步数。`viscosity` 在采样前另加平衡步数的一半，用于测定平均能量。 |
| `--backend gpu\|cpu`、`--set PATH=VALUE` | 与 `run` 相同。 |
| `--pressure P` | 仅用于 `state`。设定压强，配置中没有 `targetPressure` 时必填。 |
| `--density RHO` | 仅用于 `viscosity`。把盒子缩放到该数密度，恒压配置必填。 |
| `--sample-every N` | 采样间隔步数，`state` 为 `20`，`viscosity` 为 `5`。 |
| `--window TIME` | 仅用于 `viscosity`，默认 `5`。Green–Kubo 积分上限。 |
| `--diffusion-window TIME` | 仅用于 `viscosity`。位移曲线的最长时间，默认为采样时间的十分之一。 |

`particle-fluid-benchmark --binary ./particle-dance --out checks` 可重复与 NIST 参考数据的比较。其他检验请把名称写在选项之前：`response` 检验体积涨落，`openmm` 与 OpenMM 比较，`transport` 与文献黏度比较。

### `analyze TRAJECTORY_XYZ` 离线轨迹分析

用 CPU 直接分析已保存的轨迹，无需重跑动力学。原来的 `trajectory bundle` 已由此命令取代。下例使用上一节生成的 `results/liquid.xyz`。

```sh
./particle-dance analyze results/liquid.xyz \
  --preset 01_morse_liquids --start-step 200 --stop-step 800 \
  --frame 3 --out-dir results/replay \
  --out-mixing results/mixing.csv
./particle-dance gui results/liquid.xyz --preset 01_morse_liquids
```

1. 指定与轨迹匹配的 `--config PATH` 或 `--preset ID`。两者都省略时，读取器会从文件构建最简模型。显式指定的模型不匹配时，程序可中止导入。用 `--seed` 记录原始种子，用 `--set` 补充运行时的数值覆盖。两者都不会改动已保存的坐标。
2. `--start-step` 与 `--stop-step` 均包含端点。`--frame` 在**筛选后**从零开始计数。这里每隔 100 步保存一帧，因此索引 3 选中第 500 步。静态量对应第 500 步，历史统计覆盖第 200–500 步。使用 `--frame last` 可分析全部保留帧。
3. 选择与 `run` 相同的数值 CSV、JSON 或目录输出选项。检查 `summary.json` 中的实际参数、历史长度及警告。XYZ 缺少相互作用维里项，导入后的压力只含动能项。

### 通用测量参数

`run`、`analyze` 与 `sweep` 都支持以下选项。做组间比较时保持测量设置一致。

| 选项 | 检查要点 |
| --- | --- |
| `--rdf-r-max R`、`--rdf-bins N` | 径向分布统计半径为正，分箱数为 8–2,000。 |
| `--sq-q-points N` | S(q) 取 16–2,000 个波数点。方向分辨结果用 `trajectory structure-factor`。 |
| `--density-axis AXIS`、`--density-bins N` | 方向取 x、y、z 或 0、1、2。二维薄膜选 x 或 y。分层数为 4–400。 |
| `--velocity-bins N` | 速率直方图分箱数为 8–512。 |
| `--dbscan-radius R`、`--dbscan-min-points N` | 邻域半径为正，核心邻域最少点数须大于等于 1。 |
| `--dbscan-species LIST`、`--order-species LIST` | 分别限定聚类或有序度的物种。可用名称或从零开始的索引，多个值用逗号分隔，也可重复选项。 |
| `--order-min-neighbors N` | 位点至少有 N 个近邻才计入有序度，N 需为正。 |
| `--max-heavy-particles N` | 控制导出时高开销分析的粒子数上限。提高上限会增加内存与计算时间。 |

改变径向分布分箱、聚类参数或有序度选区时，保留原始轨迹，重新分析并写入独立目录。这样便于判断结果对测量设置的敏感性。

### `run`、`analyze` 和 `sweep` 的材料形貌选项

| 选项 | 含义 |
| --- | --- |
| `--materials-species-a NAME`、`--materials-species-b NAME` | 物种名称或 YAML `particles` 列表中从零开始的索引。统计团簇时两项选择同一物种。 |
| `--materials-cutoff D` | 正且有限的近邻截断距离，使用模拟长度单位。 |
| `--materials-axis x\|y\|z` | 剖面方向，也可写作 `0`、`1`、`2`。二维模拟可选 x 或 y。 |
| `--materials-slabs N` | 分层数，范围为 2 到 400。别名为 `--materials-bins`。 |

```sh
./particle-dance run --preset 18_oled_host_guest --backend cpu \
  --steps 100 --materials-species-a Host --materials-species-b Guest \
  --materials-axis y --materials-slabs 32 --out-dir results/host-guest
```

形貌结果可用时，分析包会包含 `materials.csv`，在清单中列出该文件，并在 `summary.json` 中写入 `materials` 部分。用 `run --out-materials PATH` 可单独输出 CSV。结果被省略时，可在摘要中查看原因。

### `sweep [CONFIG_YML]` 参数扫描与多种子实验

对数值参数取值和种子运行笛卡尔积。必须提供配置文件或预设，以及 `--out-dir DIR`。默认 CPU 后端，每次 `1000` 步，默认种子 `42`。

| 选项 | 含义 |
| --- | --- |
| `--param PATH=V1,V2,...` | 显式扫描轴，可重复。 |
| `--linspace PATH=START:END:N` | 等距扫描轴，包含两端，可重复。`N=1` 使用 START。 |
| `--set PATH=VALUE` | 固定参数覆盖。同一路径的扫描轴优先。 |
| `--seeds S1,S2,...` | 显式指定互不重复的种子。 |
| `--seed-count N --seed-start S` | 从 S 起连续 N 个种子，默认起点 `1`。与 `--seeds` 冲突。 |
| `--sizes N1,N2,...` | 恒定密度下的粒子数，盒子随粒子数放大。 |
| `--steps N --backend cpu\|gpu` | 每次运行的长度与后端。 |
| `--time T` | 用模拟时间代替步数，便于比较不同的时间步。与 `--steps` 冲突。 |
| `--out-dir DIR` | 各运行 JSON、`sweep_summary.json`、`sweep_table.csv` 的目录。计算期间使用 `DIR.partial`。 |
| `--resume` | 继续中断的扫描，没有可继续的内容时从头开始。继续时可以增加种子。 |
| `--allow-failures` | 有运行失败时仍生成研究包，不含失败运行所在的条件。 |
| `--jobs N` | CPU 后端同时进行的运行数，默认每个核心一次。 |
| `--shard K/N` | 只计算 N 份中的第 K 份。 |
| `--reuse DIR...` | 采用已有扫描、分份结果或 `.partial` 目录中匹配的运行，只补算缺少的部分。 |
| `--target METRIC=X --max-seeds N` | 增加种子，直到 95 % 置信区间半宽不超过 X（可写作百分比）或达到 N 个种子。 |
| `--out-materials` | 为每个具有形貌结果的运行写入 `*_materials.csv`。整个扫描使用相同的形貌设置。 |
| `--out-bundles` | 为每次运行另存含清单和 CSV 的分析目录。 |
| `--out-xyz`、`--xyz-every K` | 每次运行保存 `run_cXXX_sY.xyz.gz`。扫描中的 `--out-xyz` 无需路径。需要时间序列时请指定正采样间隔。 |
| `--xyz-include-analytics` | 定期保存时包含有序度与聚类字段。 |
| `--include-curves` | 在各次运行的摘要中嵌入曲线。 |
| `--thermo-every`、`--order-every` | 与 `run` 一样，分别设置热力学与有序度采样间隔。 |
| `--equilibration-discard`、`--msd-fit-skip` | 为全部扫描条件统一设置初期舍弃比例和扩散拟合跳过比例。 |

```sh
./particle-dance sweep --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --param simulation.targetVelocity=1,2 \
  --seed-count 3 --seed-start 1 --steps 100 \
  --out-xyz --xyz-every 10 --out-dir results/sweep
```

此例产生六次运行。CPU 作业并行，GPU 作业串行。中断后续算、分到多台电脑、追加种子以及按精度停止，见[大规模实验](STUDIES.md)。每个轴最多 10,000 个值，最多 10,000 个种子，总共最多 100,000 次运行。不超过三种粒子时最多 10,000 个条件，粒子种类更多时上限更低。重复轴路径、重复种子、零种子数量或超出种子整数范围的序列会被拒绝。每个组合必须通过校验。请使用新目录或空目录。扫描命令会拒绝非空输出目录。无扫描轴时也可运行多种子集合。

结束时，程序会列出结果还不能直接采用的条件（最多 20 个，报告中会全部标出）：运行发散、平均温度偏离设定值、样本太少而无法检验漂移，或某些物理量的独立样本不足。请增大 `--steps`；若体系仍在弛豫，再增大 `--equilibration-discard`。表格和报告中也有同样的标记，并给出每个平均值的 95 % 置信区间。

### 在工作室重新打开研究包

用浏览器离线查看 `results/sweep/index.html`，或运行 `./particle-dance gui --bundle results/sweep`。在「分析」中先选条件，再选种子，核对载入的参数、帧范围和「诊断」。保存了轨迹的运行可回放粒子画面。仅有摘要或热力学 CSV 时，可以查看已有数据，无法回放粒子运动。

保留完整 `hive-study/2` 目录，包括 `manifest.json`、`diagnostics.json`、`SHA256SUMS.txt`、各运行文件及轨迹。材料实验室和 ZAO 研究包会分派到对应工作区。单次 `run --out-dir` 或 `analyze --out-dir` 的分析包使用另一种清单格式。如需回放，直接打开另存的 XYZ 文件。

### `compare BASELINE_PATH... --against CANDIDATE_PATH...` 比较集合

每侧可指定运行摘要 JSON 文件或目录。扫描目录中的 `sweep_summary.json` 列出了各条件对应的运行文件。若目录含多个条件，用 `--baseline-condition INDEX` 或 `--against-condition INDEX` 分别选择基线组和候选组。只有需要合并多个条件时才使用 `--pool-conditions`。编号对应清单中的 `condition_index`。可用下列命令比较上例扫描的两组条件。

```sh
./particle-dance compare results/sweep --baseline-condition 0 \
  --against results/sweep --against-condition 1 \
  --out-json results/comparison.json --out-csv results/comparison.csv
```

报告汇总热力学、有序度、聚类和材料形貌等观测量，并分别标明两组标准误的来源。有两次或更多运行提供该指标时，标准误反映运行间差异。只有一次运行时，热力学均值可采用该次运行记录的分块标准误。缺失的不确定度保留为不可用，只有合并标准误为正数时才计算 z 分数。两侧应使用不同的运行，并保持单位、采样和分析窗口可比。

对单个扫描目录指定 `--all-conditions`，即可将其余条件与基线逐一比较，默认基线编号为 0。`--filter` 接受不区分大小写的子串或通配模式，多个过滤条件满足其一即可。`--sort-by` 可选 `name`、`abs-z`、`abs-delta` 或 `abs-rel-delta`。`--top N` 同时限制**显示和导出**的行数。遇到兼容性、漂移或非正则警告，或者运行不稳定、温度偏离、未检验漂移、结果未收敛时，`--strict` 返回失败状态。下表用于初筛，种子配对分析请使用 `paired-sweep`。

```sh
./particle-dance compare results/sweep --all-conditions \
  --filter '*temperature*' --sort-by abs-z --top 5 \
  --out-md results/effects.md
```

### `bench` 吞吐性能测试

`--backend gpu|cpu` 默认为 GPU。`--counts N1,N2,...` 默认为 `1000,10000,50000,100000`。`--steps` 默认 `300`。`--seed` 默认 `42`。`--preset ID` 默认 `10_benchmark_100k`。盒子尺寸随粒子数缩放以大致保持密度，但受最小盒子尺寸约束。计时前先预热，输出总毫秒数、每步毫秒数和每秒百万粒子步。GPU 计时会等待计算完成。小系统也会计入任务派发开销。

```sh
./particle-dance bench --backend cpu --counts 64,128 --steps 10
```

### `render [CONFIG_YML]` 离屏图片

使用 GPU 渲染。先模拟再绘图时，任选位置参数 YAML、`--config PATH` 或 `--preset ID`。直接渲染已保存的轨迹时使用 `--from-xyz`。两种方式均需指定 `--out PATH`。

| 选项 | 默认值或取值 |
| --- | --- |
| `--steps N`、`--seed N` | `500`、`42`。 |
| `--from-xyz PATH` | 载入保存的坐标，跳过积分。省略 `--steps`、`--seed` 和 `--set`。 |
| `--frame INDEX` | 配合 `--from-xyz` 选择从零开始的帧号，默认取 `last`。 |
| `--width W --height H` | `1440 × 900`。每维 `1..=16384`，适配器限制也适用。 |
| `--color-mode MODE` | `type`（默认）、`speed`、`force`、`energy`、`neighbors`、`cluster`、`order`。 |
| `--colormap MAP` | `inferno`（默认）、`viridis`、`plasma`、`magma`、`turbo`、`coolwarm`。 |
| `--bonds` | 绘制配置的动态键圆柱。 |
| `--camera VIEW` | `iso`、`xy`、`xz`、`yz`。未指定时根据维数选择。 |
| `--backdrop MODE` | `solid`（默认）或 `gradient`。 |
| `--theme ID` | 指定主题背景。用 `themes` 列出。 |
| `--set PATH=VALUE` | 数值参数覆盖，可重复。 |

```sh
./particle-dance render --preset 20_oled_emitter_aggregation --steps 100 \
  --bonds --camera xy --theme nebula \
  --width 1280 --height 800 --out results/oled-emitters.png
./particle-dance render --from-xyz results/liquid.xyz \
  --frame 3 --camera xy --out results/frame-3.png
```

### `validate`、`presets`、`themes` 检查与发现

`validate FILE...` 解析并验证一个或多个 UTF-8 YAML，报告错误与警告。它不进行模拟，也不保证数值稳定。`presets` 列出预设 ID、维数、粒子数、边界和简介。`themes` 列出内置界面主题。长时间计算前，建议先运行这些检查命令。

### `trajectory` 轨迹分析

使用包含粒子 ID、物种、时间和盒参数的周期性 HIVE 扩展 XYZ 文件，支持 gzip。副本之间应保持组成、盒参数和采样网格一致。`--start-step` 和 `--stop-step` 包含两端。滞后分析需要等间隔采样。若最后一步落在两个定期保存点之间，设置 `--stop-step` 截至最后一个规则采样点。

| 分析 | 输入要求与读数 |
| --- | --- |
| `mixing` | 指定 `--cutoff`，检查物种数目、接触富集与同类畴。 |
| `contact-survival` | 指定 `--tracer`、`--site` 和 `--cutoff`。中途断开、终点重建的接触不计入连续存活。 |
| `tracer-dynamics` | 用 `--species` 选择物种。速度相关和位移矩需要速度与展开坐标。 |
| `charge-transport` | 为每个物种指定 `--charge Species=Q`，中性物种也要写出。需要总电荷为零、展开坐标和以模型单位表示的正数 `--kbt`。 |
| `structure-factor` | `--k-max` 和 `--bins` 控制径向 S(k)，`--per-mode` 输出每对 ±k 模式。指定 `--species` 时按选中粒子归一化。 |
| `silicon-order` | 在三维中检查配位、四面体有序度和近邻变化。默认物种 Si、截断 2.8。`--per-site` 输出各位点数据。 |

接触存活、示踪动力学和电荷输运的 `--max-lag` 以已保存帧数计。`--with-provenance` 在 CSV 中加入来源注释，`--format json` 输出副本统计与来源。`--omit-curves` 可缩小 JSON 文件。混合度还支持 HTML。以下短算例仅测试文件与单位流程，不能据此测定驻留时间或长时电导率。

```sh
./particle-dance run --preset 17 --backend cpu --steps 40 \
  --xyz-every 4 --out-xyz results/ions.xyz
./particle-dance trajectory contact-survival results/ions.xyz \
  --tracer Li --site Site --cutoff 2 --max-lag 4 \
  --out results/contact.csv
./particle-dance trajectory tracer-dynamics results/ions.xyz \
  --species Li --max-lag 4 --out results/tracer.csv
./particle-dance run --preset 15 --backend cpu --steps 40 \
  --xyz-every 4 --out-xyz results/salt.xyz
./particle-dance trajectory charge-transport results/salt.xyz \
  --charge Cation=1 --charge Anion=-1 --charge Solvent=0 \
  --kbt 0.5 --max-lag 4 --out results/charge.csv
```

```sh
./particle-dance trajectory structure-factor \
  docs/phase-gallery/frames/ionic-film.xyz.gz \
  --k-max 2 --per-mode --out results/ionic.csv
./particle-dance trajectory silicon-order \
  docs/phase-gallery/frames/silicon-cycle.xyz.gz \
  --format json --out results/si.json
```

### `paired-sweep` 同种子配对比较

在已有扫描目录内按随机种子匹配基线和候选条件。使用 `--baseline INDEX`，再重复指定 `--candidate INDEX`，或使用 `--all-conditions`。可重复给出 `--metric` 路径，也可用 `--all-metrics` 自动寻找各运行共同具备的有限数值指标，部分可用的指标会列在 `skipped_metrics` 中。

要比较轨迹指标，先在扫描时指定 `--out-xyz --xyz-every K`。`--sweep-dir` 读取已记录的轨迹并**原地更新研究包**。如需保留原件，请先复制目录。此步省略位置参数中的轨迹路径和 `--out`。以下命令向前文的六次运行添加 S(k) 峰值，再比较两个条件。

```sh
./particle-dance trajectory structure-factor \
  --sweep-dir results/sweep --k-max 2
./particle-dance paired-sweep results/sweep \
  --baseline 0 --candidate 1 \
  --metric trajectory.structure_factor.s_k_peak \
  --out results/sq.json --out-csv results/sq.csv \
  --out-md results/sq.md
```

- 先看 `power` 和 `caveats`。种子少于六个时会标记 `low_seed_power`。此处三个种子仅用来演示配对。
- 第 2 版 JSON 报告包含基线参数、候选条件、指标、比较次数及观测量类别。在可计算时，每项比较给出配对差值、95% 区间、Student t 统计量、自由度、t 检验 p 值和精确符号检验 p 值。
- 默认 `--p-adjust holm` 控制族错误率。`--p-adjust bh` 采用 Benjamini–Hochberg 方法控制错误发现率。两种检验均报告校正结果。
- 指定 `--fail-on-caveats` 后，程序先写出所选报告。若有不稳定的运行、温度偏离设定值、显著或未检验的漂移、未收敛的物理量、非正则涨落、指标被省略、警告记录缺失或分析设置不一致，再返回失败状态。

## 28 个内置预设

| ID | 用途 |
| --- | --- |
| `01_morse_liquids` | 二维 Morse 液体与双物种混合。 |
| `05_tersoff_covalent` | 二维简化 Tersoff 配位网络。 |
| `06_stillinger_weber_3d` | 三维带角度的四面体相互作用。 |
| `07_ionic_nacl_crystal` | 三维屏蔽离子作用与有序化。 |
| `08_gravity_sedimentation` | 二维重轻物种在重力下沉降。 |
| `09_catalytic_reaction` | 二维邻近反应与自发转化。 |
| `10_benchmark_100k` | 大规模二维 Morse 吞吐测试。 |
| `11_ionic_film` | 离子薄膜冷却时先成链，再形成局部方形有序畴。 |
| `12_silicon_cycle` | 对 Stillinger–Weber 硅网络升温、淬冷，比较局部四面体有序度。 |
| `13_colloid_demixing` | 观察二元胶体分相，追踪同类畴和局部六重有序。 |
| `14_argon_film` | 比较类氩薄膜冷却成团和复热分散时的近邻数。 |
| `15_electrolyte_dilute` | 在较低盐占比下测量阳离子周围的阴离子及溶剂近邻数。 |
| `16_electrolyte_concentrated` | 保持盒子和热浴不变，提高盐占比后重复同一配位实验。 |
| `17_dynamic_ion_traps` | 改变结合强度，比较示踪离子与可动位点的接触比例和给定时间间隔内的位移。 |
| `18_oled_host_guest` | 三维周期发光层，含 200 个主体和 16 个客体粒子。 |
| `19_oled_bilayer_interface` | 三维受限双层界面，含 120 个 HTL 和 120 个 ETL 粒子。 |
| `20_oled_emitter_aggregation` | 二维周期薄膜，含 192 个主体和 64 个发光体粒子。 |
| [`21_graphene`](../presets/21_graphene.yml) | 调节蜂窝碳网的键角强度，观察六元环形变。 |
| [`22_mos2`](../presets/22_mos2.yml) | 旋转观察夹住钼原子面的两层硫原子。 |
| [`23_cspbbr3`](../presets/23_cspbbr3.yml) | 在共顶点的 PbBr₆ 八面体骨架中调节 Cs–Br 刚度。 |
| [`24_cantor_alloy`](../presets/24_cantor_alloy.yml) | 在等原子比的五元面心立方固溶体中比较 Cr–Ni 间距。 |
| [`25_cof_pores`](../presets/25_cof_pores.yml) | 观察橙色客体在方孔内运动，比较不同亲和力下的接触数。 |
| [`26_kagome`](../presets/26_kagome.yml) | 调节弹簧刚度，比较共顶点三角形的边长波动。 |
| [`27_hbn_sheet`](../presets/27_hbn_sheet.yml) | 调节交替硼氮蜂窝晶格的 B–N 刚度。 |
| [`28_diamond`](../presets/28_diamond.yml) | 测量四面体碳网键角及偏离四配位的比例。 |
| [`29_fluorite`](../presets/29_fluorite.yml) | 切换中心物种，比较 Ca 的八配位和 F 的四配位。 |
| [`30_nial_b2`](../presets/30_nial_b2.yml) | 比较镍子晶格和全部位点的倒空间截面。 |
| [`31_constant_pressure_fluid`](../presets/31_constant_pressure_fluid.yml) | 拖动压强或温度，观察 Lennard-Jones 流体自动达到新的密度。 |

在「预设 → 前沿材料」中选择 21–30，再打开「参数」调节滑块。也可以运行 `particle-dance gui --lang zh --preset 21`。这些模型通过 `simulation.initialCell` 定义晶格。[实测图、晶胞写法和调参实验](advanced-materials/README.md)

打开工作室的「预设」面板，按编号载入卡片。命令行也可用 `particle-dance gui --preset 15_electrolyte_dilute` 直接打开。比较 15 和 16 时采用相同的随机种子。加载 17 后，可在「参数」中调节 Li–Site 的 Morse 势阱深度。[图库与轨迹快照](phase-gallery/README.md) · [电解液实验](ELECTROLYTE-PRESETS.md) · [离子捕获实验](ION-TRAPS.md)

预设名描述模型意图。看到有序图像或使用某个预设，不足以证明热力学物相或复现某篇论文。同一种子下 CPU 与 GPU 轨迹也可能由于数值差异逐渐分离。

### OLED 薄膜形貌

- **18 · 主客体分散**　调节主客体之间的 Morse 势阱深度 `De`（默认 1.2，范围 0–2.5），在相同客体掺杂比例下比较主–客和客–客两条径向分布函数。可在「分析」页勾选「显示分对曲线」，点击「计算径向分布」。
- **19 · 双层界面**　空穴传输层（HTL）和电子传输层（ETL）的粒子从混合状态开始，在受限盒中受到沿 **y 轴**、方向相反的外力作用。这些机械力用于制备界面。将两个物种的重力项都设为零，并用相同随机种子重启，可得到无外力对照。打开工作室「分析」中的密度剖面，选择 **y** 轴，比较两个物种的分布和重叠区域。在 `run` 命令后加 `--density-axis y --density-bins 32 --out-density density.csv` 导出 y 向密度。组成重叠度方向需另设 `--materials-axis y`。
- **20 · 发光体聚集**　保持发光体数目分数为 25%，改变发光体间 Morse 势阱深度 `De`（默认 3.0，范围 0–5），比较发光体–发光体径向分布函数。也可用周期边界下的最小镜像距离，统计 XYZ 快照中相距小于 1.5 的发光体对。界面中的连线表示这种近邻接触。将势阱深度调到零，可保留 WCA 排斥核作对照。

这三个模型使用约化单位，以中性、各向同性的粗粒化粒子描述薄膜的堆积与混合。模型未计算电子态、载流子或激子输运、发射光谱和器件效率。

## YAML 配置与参数路径

先复制内置预设。修改下列 YAML 配置组后，验证副本。

- `simulation` 设置 `count`、`dT`、`size`、`threeDimensions`、`passesPerFrame`、边界、积分器、恒温目标及力与速度上限。`initialCell` 可指定周期晶格。
- `particles` 定义物种名称、颜色、半径、质量、电荷、分布及可选的自发转化 `convertTo`。
- `interactions` 定义二体势与外力。二体势支持 Lennard-Jones 及其移力形式、Morse、简化 Tersoff、Yukawa／Coulomb、WCA、Buckingham、Harmonic、Mie 和 Gaussian。Stillinger–Weber 加入三体角作用。外力包括重力、电场、磁场、旋涡与谐振子阱。
- `annealing` 定义分阶段退火，字段有 `duration_steps`、`start_target_v2`、`end_target_v2` 和 `strength`。
- `reactions` 指定反应物、产物、截断距离、概率和能垒。
- `bond_rules` 指定显示的物种对、截断距离及圆柱样式、颜色和半径。

边界选择 `periodic`、`softWall`、`reflect`。积分器为 `velocityVerlet`、`langevin`、`minimize`。恒温器为 `none`、`berendsen`、`langevin`、`noseHoover`。控压器为 `none`、`cellRescale`，相关参数有 `targetPressure`、`barostatTau`、`compressibility` 和 `barostatEvery`。Minimize 用于能量弛豫，不能把最小化步数当作热运动时间解释扩散。

命令行数值覆盖使用规范的点分参数路径。

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu --steps 10 \
  --set simulation.count=32 --set simulation.dT=0.002 \
  --set particles.ligand.mass=2 \
  --set interactions.morse.ligand-monomer.De=8
```

`--set` 只接受数值。边界、恒温器等字符串／枚举设置请在 YAML 或 GUI 修改。路径或文件名带 shell 特殊字符时应加引号。`!param;min=0.1;max=15.0 2.5` 将数值字段声明为有上下限、默认值 2.5 的实时滑块。实时修改 `particles.<Species>.mass` 和 `particles.<Species>.radius` 会更新已有粒子，保留位置、速度、步数与模拟时间。实际用于计算的质量下限为 `0.0001`。若要解释跨越修改前后的统计结果，应记录修改时刻。滑块范围不保证任意参数组合都稳定。完整配置参见预设和 [YAML 示例](REFERENCE.zh-CN.md#yaml)。

## 真实限制与排错

- 本源码限制包括一百万粒子、256 物种、一 MiB YAML、每帧 200 步，以及 GPU 空间网格容量校验。适配器内存、纹理与存储限制可能使更小规模也失败。校验消息会解释尺寸、物种引用和参数组合问题。
- 超过 12,000 粒子时，周期自动重分析受保护。完整导出默认超过 20,000 粒子时省略重指标。缺失值表示不可用，不应当作零。明确触发的独立分析与导出行为可能与分析包的保护不同。
- 不保证 GPU 失败后自动回退 CPU。适配器创建失败时检查驱动与 Metal／Vulkan／DX12。数值计算可使用 `run --backend cpu`，无 GPU 环境不要同时要求 PNG 渲染。
- 界面隐藏或布局不方便时，用 `gui --fresh --layout classic` 重启。字符快捷键被禁用或输入焦点冲突时，用 `F1` 与命令面板访问功能。
- GPU 锁或读取失败时工作室会暂停并显示故障。保存有用配置、检查驱动后重置／重启。读取失败不能算成功导出。
- YAML 失败时运行 `validate FILE`，检查 UTF-8、缩进、力名称、物种对拼写。超出大小限制会拒绝载入。通过校验后的警告也值得检查。
- 能量爆炸、速度持续触顶或不稳定构型，应检查更小时间步、较温和作用力、初始化与恒温器设置。力／速度裁剪会改变动力学，也可能掩盖设置问题。
- 历史过短或大系统指标被省略时，不能据此作误差或扩散结论。延长运行，检查平衡化、漂移与拟合诊断。
- 相对输出路径以工作目录为基准。使用可写目录，每次实验单独保存。CLI 可能覆盖已有文件，但 `run` 的轨迹只有加上 `--overwrite` 才会被覆盖。失败可能留下部分结果。请核对状态、清单与文件内容。
- 后台分析失败时，工作室会清除对应的等待状态并报告错误。若分析线程已断开，可以重置模拟后重试。
- macOS/Linux 可用 `RUST_LOG=info ./particle-dance ...` 开启日志。PowerShell 先设置 `$env:RUST_LOG='info'`。报告问题时附命令、YAML、后端、适配器、种子和完整错误信息。

### 科研工作区常见问题

| 现象 | 检查和处理 |
| --- | --- |
| 找不到新版工作区 | 在解压目录运行 `./particle-dance --version`，检查旧快捷方式指向的程序。打开“工作台 → 预设”，也可以使用目录页上的快捷键。 |
| 能源实验室拒绝 CSV | 先选对模式，再对照示例检查列名和每个数值字段。按示例将单位写入表头，输出使用新目录。 |
| 环己烷停止播放 | 检查步数上限与几何警告。单点输入需按规定顺序提供 18 个原子。扭船式构象超出当前验证范围。 |
| Python 找不到模块 | 在“采样与验证”中核对解释器绝对路径。进入解压目录，使用该解释器执行 `-m pip install --upgrade ".[umbrella]"`，再点“检查环境”。 |
| WHAM 报告窗口不连通 | 检查首末样本，有重叠表时核对相邻窗口。复查 CV 和弹簧常数的单位。缺少覆盖区间时，补采中间窗口。 |
| 修改后无法复算 | 先重新运行原生分析。两种算法必须使用相同的 CSV 和坐标范围。输入变化后重新生成元数据。抽稀结果只与同一批抽稀样本比较。 |
| 热图上存在灰格 | 灰格缺少正权重样本。先检查计数、时间范围和覆盖情况，再决定是否细化网格。不能跨过空白区域插值估算势垒。 |
| 无法导出代表构象 | 应用两个选区，检查区内计数，提供原先配套的 PDB 与轨迹。内置示例可勾选使用随包文件。 |
| 取消后目录中仍有文件 | 检查日志和任务状态。多组研究中的单次原生计算可能在取消后才结束，残留文件与完整研究包应分开保存。 |

### 保存科研结果时保留哪些材料

保留程序版本、原始输入和元数据、坐标单位、帧间隔、随机种子以及全部分析设置。导出的 HTML 报告应和对应的 CSV、JSON、校验文件放在一起。换电脑后先离线打开报告，核对一项关键数值与原记录一致，再开始新的实验。
