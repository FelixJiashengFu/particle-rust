# Particle/Dance v0.16.0 完整使用指南

[科研流程、独立复算与 AI 工具](RESEARCH.md)

本指南对应 `crates/hive-app` 中实现的原生程序 `particle-dance`。下文命令使用当前目录里的可执行文件；Windows 用户将 `./particle-dance` 换为 `.\particle-dance.exe`。从源码使用时，可将这个前缀换为 `cargo run --release -p hive-app --`。请在发行包目录或仓库根目录运行，让预设文件的相对路径能够正确解析。多行示例使用 POSIX shell 的反斜杠续行；PowerShell 请合并成一行，或将行末反斜杠改为 PowerShell 的反引号。

发行包同时提供 `particle-dance` 和旧命令 `particle-hive-rs`，两者运行同一版本。源码构建的二进制名仍为 `particle-hive-rs`，已有的 YAML、HIVE 轨迹、`HIVE_BIN` 和外观及布局设置继续可用。

## 二维自由能图

在 **工作台 → 预设 → 自由能** 选择 **二维自由能图**，或运行 `./particle-dance gui --landscape`。默认算例是 36,000 个独立的五位点转子构象。这里的帧号是样本序号，不能推断动力学。

1. 在图上点击网格查看概率、权重有效样本数和相对自由能。上方和右侧是边际概率。灰格没有正权重。
2. 开启区域比较，选择“框选 A”或“框选 B”，拖动选区。跨周期边界时直接编辑分箱编号，例如 33 到 2。修改后点击“开始分析”。右侧显示区域概率、ΔF 和代表帧编号。可选开启分块重采样区间。
3. 在“采样与验证”页导入外部轨迹、核验耦合转子模型，或用相同拓扑和轨迹导出 A.pdb、B.pdb。升级用户也需要更新 `.[umbrella]` 环境。
4. “导出报告”将保存输入快照、网格、边际分布、校验和和中英双语交互图。

[二维分析、输入格式与 20 组覆盖率实验](LANDSCAPE.md)

## 自由能

选择 **工作台 → 预设 → 自由能**，按 **Ctrl+Shift+U**（macOS 为 **⇧⌘U**），或运行 `./particle-dance gui --umbrella`。打开时程序会用内置的双势阱数据运行 WHAM。

1. 选择双势阱、受限 LJ 双粒子，或拖入单个窗口 CSV。确认单位、上下界和分箱数。按需启用 95% 分块重采样，点击“开始分析”。
2. 在自由能和概率质量之间切换。点击或拖动选取分箱，设为基准后可比较 ΔF。通过窗口重叠度和样本数检查覆盖范围。
3. 在“采样与验证”页选择已安装 `.[umbrella]` 的 Python 解释器，检查环境，选择输出目录，再执行科研任务。新窗口会自动载入。PyMBAR 和解析对照会叠加到当前剖面。
4. 点击“导出报告”，选择父目录。新建的目录内有 index.html、窗口 CSV、结果表、JSON 和校验和。更改参数后先重新分析再导出。

[输入格式、可选工具和科学限制](UMBRELLA.md)

## 神经网络势模拟环己烷

打开 **工作台 → 预设 → DeePMD · 环己烷**，或按 **Ctrl+Shift+D**（macOS 为 **⇧⌘D**）。切换到侧视并隐藏氢原子，观察椅式构象。调节初始动能温度，运行或逐步推进，导出 XYZ 和 CSV。也可以用 `./particle-dance deepmd --steps 1000 --temperature 300 --out chair-run` 在新目录中保存 500 fs 的轨迹。仅适用于孤立、中性环己烷的椅式附近振动。[模型范围与验证](deepmd-cyclohexane.md)。

## 能源实验室

在工作台的「预设」页打开「能源实验室」，或按 Ctrl+Shift+E（macOS 为 ⇧⌘E）。选择电解水制氢、析氢位点筛选、电池循环寿命或电荷输运。导入或拖入 CSV 后可修改参数、重新分析并导出离线报告。进入工作区时模拟暂停推进，正在进行的录制会结束。按 Esc 或点击「返回工作室」即可回到原来的模拟。[字段、原生命令与解读](ENERGY.md) · [研究案例](energy-cases/README.md)

## 安装与启动

从项目的 [Releases](https://github.com/FelixJiashengFu/particle-rust/releases) 下载与你的操作系统和处理器架构匹配的压缩包，完整解压，保留预设与文档。运行前，将下载文件的 SHA-256 与该版本的 `SHA256SUMS.txt` 核对。macOS 使用 Metal，Windows 使用 DirectX 12 或 Vulkan，Linux 使用 Vulkan。GUI 与离屏绘图需要兼容的显卡和驱动；只进行数值计算的 CPU 命令不需要 GPU，但同时要求导出渲染图片时仍需要 GPU。

macOS/Linux 运行 `./particle-dance`；Windows 运行 `particle-dance.exe`。若 macOS 拦截未签名下载，请核实来源与校验和，再使用系统的“打开”或“隐私与安全性”明确放行流程。成功下载并不代表应用经过了签名认证。

从源码构建，需要安装与工作区依赖兼容的 Rust 工具链；仓库 README 记录的最低要求为 Rust 1.95+：

```sh
cargo build --release -p hive-app
./target/release/particle-hive-rs --help
cargo test --workspace
```

Debian/Ubuntu 的原生 GUI 构建还需要 `pkg-config libfontconfig1-dev libwayland-dev libxkbcommon-dev libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev`。GPU 集成测试需要可用的图形适配器；Mesa Vulkan 软件驱动可用于功能检查，但运行速度会明显下降。 精简 Ubuntu X11 运行环境还需要 `libxkbcommon-x11-0`（原生窗口启动测试已确认）：

```sh
sudo apt-get update
sudo apt-get install -y libxkbcommon-x11-0
```

macOS 压缩包中有可双击打开的 `Particle-Dance.app` 和独立命令行程序。应用采用临时签名，未经 Apple 公证。

## 第一次完整操作

启动后，点击右上角的 **EN** 即可切换到中文。也可以在启动命令中加入 `--lang zh`。

```sh
./particle-dance presets
./particle-dance validate presets/01_morse_liquids.yml
./particle-dance gui --preset 01_morse_liquids --lang zh --fresh
```

选择预设，暂停模拟，调节实时参数，单步前进，并点击检查一个粒子。打开“分析”查看采样的热力学与结构指标。需要数值结果和来源信息时导出分析包；需要重建模拟设置时另存 YAML。

无需 GPU 的数值冒烟测试：

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --steps 20 --thermo-every 2 \
  --out-dir results/smoke --out-xyz results/smoke.xyz
```

这个短算例用于确认运行与导出流程，不足以判断平衡态或物相。

## 分子工作台与 ZAO

在「预设」点击 **ZAO Workbench · 分子工作台**，或运行 `./particle-dance gui --zao --lang zh`。进入时暂停原模拟，点击「返回工作室」即可继续。内置的阿司匹林示例可离线旋转。点击构象编号切换，悬停在原子上读坐标。左上标尺以 Å 为单位。

1. 打开本机 [ZAO Workbench](https://github.com/FelixJiashengFu/zao-workbench)（已验证 v0.9.0）。安装在 macOS 应用程序目录时可直接点击面板里的启动按钮。默认地址为 `127.0.0.1:8765`，只连接本机。自定义端口可用 `gui --zao --zao-port N` 或 `zao --port N`。
2. 输入一个单组分 SMILES，选择 1 到 8 个候选，点击「生成 3D 构象」。也可用 `gui --zao --zao-smiles CCCC` 直接请求。Workbench 用 RDKit 生成构象，去除相似候选并用 MMFF94s 或 UFF 优化。返回个数可能少于请求数。比较能量前检查是否收敛，并留意未指定的手性中心。ΔE 以本组最低值为基准。
3. 按需点击「编码此分子」。工作台会记录本地任务和 SMILES，使用独立采样的构象生成整分子的 2048 维向量。编码需要单独取得 ZAO 模型访问权限，首次运行可能下载权重。模型会过滤部分结构，例如丁烷可以生成三维坐标，但不满足当前模型的分子量要求。编码失败仍可导出已有结构。
4. 「复制 XYZ」复制当前构象。「导出数据包」在所选目录下新建子目录，包含逐构象 XYZ、保留键的 SDF、能量表、元数据和 SHA-256 校验文件。完成编码后还会写入 `embedding.csv`。分子坐标以 Å 表示，可供 [分子量化计算](MOLECULAR-QM.md) 使用。请先确认电荷和自旋多重度。模拟的约化长度需要另行标定，向量也不能当作力场。

```sh
./particle-dance zao --smiles CCO --out ethanol
./particle-dance zao --smiles 'CC(=O)Oc1ccccc1C(=O)O' --count 6 \
  --encode --out aspirin
```

命令行的 `--out` 要求新目录。指定 `--encode` 时必须获得完整且有限的向量才会发布数据包。只需要结构时省略该选项。

## 多组分接触与混合度

打开「分析 → 材料形貌」，设置接触半径并计算。在多组分体系中可查看全部物种的异类接触占比、随机参考、最大同类畴和指定物种对的富集倍数。点击「复制所有物种对 CSV」可得到同类和异类接触的完整表格。修改条件后重新计算。

周期轨迹使用最小镜像。严格小于截断半径的无序粒子对各计一次，截断半径最多为最短周期边长的一半。随机参考固定粒子位置和各物种数目，再随机分配标签。若有 N 个粒子，物种 i 和 j 的异类接触期望占比为 `2 nᵢ nⱼ / [N (N−1)]`。实测占比除以期望值即富集倍数。横线表示无接触或分母为零。同类畴只连接同物种邻居，孤立粒子单独成畴。

```sh
./particle-dance trajectory mixing docs/phase-gallery/frames/colloid-demixing.xyz.gz \
  --cutoff 3.6 --format html --out mixing.html
```

在浏览器中离线打开报告，拖动滑杆或点击曲线，切换统计指标和语言。示例在第 0、2000、12000 步的异类接触占比分别为 49.155%、12.669%、0.927%。接触减少本身不能证明相分离。改变截断半径、初始种子并结合空间分布复核。

默认输出逐帧 CSV，`--pairs` 输出逐物种对 CSV，`--format json` 含完整结果。`--start-step` 和 `--stop-step` 均含端点，`--every K` 从筛选后的第一帧起每隔 K 帧取一次样。`--out` 仅写新文件。

## 材料实验室

按 ⌘ L（Windows / Linux 用 Ctrl L），或在「预设」中点击「材料实验室」。工作室原有的模拟停在进入时的画面。「返回工作室」可继续原模拟。退出实验室或换模型前，请先导出要保留的结果。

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

## 命令行完整参考

顶层支持 `--help`、`--version`，各子命令也支持 `--help`。不写子命令时启动 GUI；直接提供一个 YAML 文件名也会启动 GUI。内置预设支持完整 ID、短名称、数字前缀和子串查询；脚本中建议写完整 ID，因为子串查询会选择第一个匹配项。同时给文件与预设时，文件优先。

### `gui [FILE_YML]`：交互工作室

| 选项 | 含义 |
| --- | --- |
| `--preset ID` | 初始内置预设，默认为 `01_morse_liquids`。 |
| `--lab` | 打开材料实验室，无模型时默认载入 21 石墨烯。 |
| `--lang en\|zh\|uk\|fr\|de` | 为本次会话选择英文、中文、乌克兰语、法语或德语。默认英文。 |
| `--fresh` | 忽略已保存的界面偏好，并且不覆盖它们。 |
| `--theme ID` | 启动主题；用 `themes` 列出。GUI 遇到未知主题会记录警告。 |
| `--layout NAME` | `classic`、`mirrored`、`bottom-drawer`、`stacked-right`、`floating`、`focus`。 |
| `--exit-after-frames N` | 自动检查模式：显示指定数量的 GUI 帧后退出。这里是绘制帧数，不是积分步数。 |
| `--screenshot PATH` | 自动退出前保存窗口截图；需要与 `--exit-after-frames` 一起使用。 |

```sh
./particle-dance presets/07_ionic_nacl_crystal.yml --lang zh
./particle-dance gui --preset 18_oled_host_guest --theme rice_paper --layout bottom-drawer
./particle-dance gui --fresh --exit-after-frames 30 --screenshot results/studio.png
./particle-dance gui --lang uk
```

自动退出会话不保存界面偏好。若原生窗口截图不可用，自动检查流程在宽限帧后可能退回仅场景的 PNG；应检查实际图片，确认它是否包含完整界面。隐藏的 `--ui-demo` 参数供检查使用，可打开 `palette`、`help`、`analytics`、`brush`、`inspect`、`appearance`、`stats`，普通用户无需使用。

### `run [CONFIG_YML]`：无窗口模拟

必须提供配置文件或 `--preset ID`。默认 GPU 后端，随机种子 `42`，运行 `1000` 步。

| 选项 | 含义 |
| --- | --- |
| `--backend cpu\|gpu` | 数值模拟后端。 |
| `--steps N`、`--seed N` | 积分步数与确定性随机种子。 |
| `--set PATH=VALUE` | 数值参数覆盖，可重复。 |
| `--out-xyz PATH` | 最终 Extended XYZ 快照；配合 `--xyz-every K` 导出轨迹。 |
| `--xyz-every K` | 保存初始帧、每 K 步以及最终帧。零值表示只导出最终帧。 |
| `--out-csv PATH` | 热力学时间序列。 |
| `--thermo-every K` | 采样间隔；默认约 400 个采样间隔，零值使用自动间隔。 |
| `--out-json PATH` | 运行摘要与统计。 |
| `--out-speeds PATH` | 速率直方图与 Maxwell–Boltzmann 参考分布。 |
| `--out-rdf PATH` | 总体和分物种对的径向分布函数。 |
| `--out-msd PATH` | 均方位移随时间变化。 |
| `--out-clusters PATH` | 按原始粒子 ID 索引的 DBSCAN 聚类分配。 |
| `--out-sq PATH` | 静态结构因子。 |
| `--out-density PATH` | 密度剖面。 |
| `--out-materials PATH` | 材料形貌 CSV，包含近邻对数、配位数、团簇或重叠度及分层剖面。 |
| `--out-dir DIR` | 完整分析包，包括清单、摘要与可用的曲线 CSV。 |
| `--include-curves` | 在摘要 JSON 内嵌入原始曲线数组。 |
| `--equilibration-discard FRAC` | 丢弃开头热力学样本的比例，默认 `0.2`，范围 `0..=0.9`；别名 `--stats-discard`。 |
| `--msd-fit-skip FRAC` | MSD 拟合跳过的前期时间跨度比例，默认 `0.3`，范围 `0..=0.9`。 |
| `--render-png PATH` | 渲染最终状态；即便 CPU 积分也需要 GPU。 |
| `--width W`、`--height H` | 最终图片尺寸，默认 `1280 × 720`；每维 `1..=16384`，还受适配器限制。 |

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu \
  --set simulation.count=128 --set simulation.targetVelocity=1.5 \
  --steps 1000 --seed 7 --thermo-every 10 --xyz-every 100 \
  --out-xyz results/liquid.xyz --out-dir results/liquid --include-curves
```

模拟时间由积分时间步长累积，不是现实中的运行秒数。XYZ 与热力学采样间隔独立。`--steps 0` 导出初始状态；单个状态不能给出有意义的扩散拟合或时间序列误差。

### `run` 和 `sweep` 的材料形貌选项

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

### `sweep [CONFIG_YML]`：参数扫描与多种子实验

对数值参数取值和种子运行笛卡尔积。必须提供配置文件或预设，以及 `--out-dir DIR`。默认 CPU 后端，每次 `1000` 步，默认种子 `42`。

| 选项 | 含义 |
| --- | --- |
| `--param PATH=V1,V2,...` | 显式扫描轴，可重复。 |
| `--linspace PATH=START:END:N` | 等距扫描轴，包含两端，可重复；`N=1` 使用 START。 |
| `--set PATH=VALUE` | 固定参数覆盖；同一路径的扫描轴优先。 |
| `--seeds S1,S2,...` | 显式指定互不重复的种子。 |
| `--seed-count N --seed-start S` | 从 S 起连续 N 个种子，默认起点 `1`；与 `--seeds` 冲突。 |
| `--steps N --backend cpu\|gpu` | 每次运行的长度与后端。 |
| `--out-dir DIR` | 各运行 JSON、`sweep_summary.json`、`sweep_table.csv` 的目录。 |
| `--out-materials` | 为每个具有形貌结果的运行写入 `*_materials.csv`。整个扫描使用相同的形貌设置。 |

```sh
./particle-dance sweep --preset 01_morse_liquids --backend cpu \
  --set simulation.count=64 --param simulation.targetVelocity=1,2 \
  --seed-count 3 --seed-start 1 --steps 100 --out-dir results/sweep
```

此例产生六次运行。CPU 作业使用 Rayon 并行，GPU 作业串行。每个轴最多 10,000 个值，最多 10,000 个种子，总作业数最多 100,000。重复轴路径、重复种子、零种子数量或超出种子整数范围的序列会被拒绝。每个组合必须通过校验。某个作业失败时，先前的输出可能已经写入，因此每次实验应使用新目录。重用目录可能覆盖同名运行文件，并留下旧实验的其他文件。无扫描轴时也可运行多种子集合。

### `compare BASELINE_PATH... --against CANDIDATE_PATH...`：比较集合

每侧可指定运行摘要 JSON 文件或目录。扫描目录中的 `sweep_summary.json` 列出了各条件对应的运行文件。若目录含多个条件，用 `--baseline-condition INDEX` 或 `--against-condition INDEX` 分别选择基线组和候选组。只有需要合并多个条件时才使用 `--pool-conditions`。编号对应清单中的 `condition_index`。可用下列命令比较上例扫描的两组条件。

```sh
./particle-dance compare results/sweep --baseline-condition 0 \
  --against results/sweep --against-condition 1 \
  --out-json results/comparison.json --out-csv results/comparison.csv
```

报告汇总热力学、有序度、聚类和材料形貌等观测量，并分别标明两组标准误的来源。有两次或更多运行提供该指标时，标准误反映运行间差异。只有一次运行时，热力学均值可采用该次运行记录的分块标准误。缺失的不确定度保留为不可用，只有合并标准误为正数时才计算 z 分数。两侧应使用不同的运行，并保持单位、采样和分析窗口可比。

### `bench`：吞吐性能测试

`--backend gpu|cpu` 默认为 GPU。`--counts N1,N2,...` 默认为 `1000,10000,50000,100000`；`--steps` 默认 `300`；`--seed` 默认 `42`；`--preset ID` 默认 `10_benchmark_100k`。盒子尺寸随粒子数缩放以大致保持密度，但受最小盒子尺寸约束。计时前先预热，输出总毫秒数、每步毫秒数和每秒百万粒子步。GPU 计时会等待计算完成。小系统也会计入任务派发开销。

```sh
./particle-dance bench --backend cpu --counts 64,128 --steps 10
```

### `render [CONFIG_YML]`：离屏图片

使用 GPU 模拟后离屏输出 PNG。必须提供文件或 `--preset ID`，以及 `--out PATH`。本命令没有 CPU 后端选项。

| 选项 | 默认值或取值 |
| --- | --- |
| `--steps N`、`--seed N` | `500`、`42`。 |
| `--width W --height H` | `1440 × 900`；每维 `1..=16384`，适配器限制也适用。 |
| `--color-mode MODE` | `type`（默认）、`speed`、`force`、`energy`、`neighbors`、`cluster`、`order`。 |
| `--colormap MAP` | `inferno`（默认）、`viridis`、`plasma`、`magma`、`turbo`、`coolwarm`。 |
| `--bonds` | 绘制配置的动态键圆柱。 |
| `--camera VIEW` | `iso`、`xy`、`xz`、`yz`；未指定时根据维数选择。 |
| `--backdrop MODE` | `solid`（默认）或 `gradient`。 |
| `--theme ID` | 指定主题背景；用 `themes` 列出。 |
| `--set PATH=VALUE` | 数值参数覆盖，可重复。 |

```sh
./particle-dance render --preset 20_oled_emitter_aggregation --steps 100 \
  --bonds --camera xy --theme nebula \
  --width 1280 --height 800 --out results/oled-emitters.png
```

### `validate`、`presets`、`themes`：检查与发现

`validate FILE...` 解析并验证一个或多个 UTF-8 YAML，报告错误与警告；它不进行模拟，也不保证数值稳定。`presets` 列出预设 ID、维数、粒子数、边界和简介。`themes` 列出内置界面主题。长时间计算前，建议先运行这些检查命令。

### `trajectory` 和 `paired-sweep`

`trajectory` 读取一个或多个带有粒子 ID、时间和周期盒信息的 HIVE 扩展 XYZ（支持 gzip）。提供 `mixing`、`contact-survival`、`charge-transport`、`tracer-dynamics`、`structure-factor` 和 `silicon-order`。添加 `--with-provenance` 可在 CSV 表头前写入 `# ` 溯源注释；传入 `--format json --out summary.json` 和多个重复轨迹文件可输出完整溯源、派生标量以及跨种子均值、标准差和标准误。直接 S(k) 保留倒空间方向信息，用 `--per-mode` 输出每个模式。

`paired-sweep` 使用已有 `sweep` 的输出目录。基线和候选条件的种子必须匹配。支持可重复的 `--metric` 或 `--all-metrics`（自动发现所有运行共有的有限数值观测量，并将仅部分运行可用的指标记录在 `skipped_metrics` 中），并可搭配 `--candidate` 或 `--all-conditions`。单条件与批量调用均输出统一的 `schema_version: 2` JSON 结构，顶层包含 `steps`、`baseline_condition`、`baseline_params`、`metrics`、`candidate_conditions`、`comparison_count`、`p_adjust_method`、`power`（种子数小于 6 时标记 `low_seed_power`）、`caveats`、`skipped_metrics` 和 `comparisons`（每条比较包含 `observable_tier`、配对 95% 置信区间 `ci95`、Student-t 统计量 `t_stat`/`t_df`/`t_test_p`、精确符号检验 `sign_test_p`，以及两者的 Holm-Bonferroni / Benjamini-Hochberg 多重检验校正 p 值）。支持 `--out report.json`、`--out-csv report.csv` 和 `--out-md report.md` 一次导出 JSON、CSV 与 GitHub 风格 Markdown 表格；启用 `--fail-on-caveats` 时会在写出所有请求文件后，若任一运行存在非正则涨落、显著漂移、省略观测量、缺失 `caveats` 元数据（`missing_caveats`）或 `analytics_params` 不一致，返回非零退出码。实验室导出的 `summary.csv` 已包含同种子差异。

```sh
./particle-dance trajectory structure-factor \
  docs/phase-gallery/frames/ionic-film.xyz.gz --k-max 2 --per-mode
./particle-dance trajectory silicon-order \
  seed1.xyz.gz seed2.xyz.gz --format json --out silicon-summary.json
./particle-dance paired-sweep --help
```

## 27 个内置预设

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

在「预设 → 前沿材料」中选择 21–30，再打开「参数」调节滑块。也可以运行 `particle-dance gui --lang zh --preset 21`。这些模型依赖 `simulation.initialCell`。v0.9.0 发布包不支持该字段，请使用包含新预设的构建。[实测图、晶胞写法和调参实验](advanced-materials/README.md)

打开工作室的「预设」面板，按编号载入卡片。命令行也可用 `particle-dance gui --preset 15_electrolyte_dilute` 直接打开。比较 15 和 16 时采用相同的随机种子。加载 17 后，可在「参数」中调节 Li–Site 的 Morse 势阱深度。[图库与轨迹快照](phase-gallery/README.md) · [电解液实验](ELECTROLYTE-PRESETS.md) · [离子捕获实验](ION-TRAPS.md)

预设名描述模型意图。看到有序图像或使用某个预设，不足以证明热力学物相或复现某篇论文。同一种子下 CPU 与 GPU 轨迹也可能由于数值差异逐渐分离。

### OLED 薄膜形貌

- **18 · 主客体分散**　调节主客体之间的 Morse 势阱深度 `De`（默认 1.2，范围 0–2.5），在相同客体掺杂比例下比较主–客和客–客两条径向分布函数。可在「分析」页勾选「显示分对曲线」，点击「计算径向分布」。
- **19 · 双层界面**　空穴传输层（HTL）和电子传输层（ETL）的粒子从混合状态开始，在受限盒中受到沿 **y 轴**、方向相反的外力作用。这些机械力用于制备界面。将两个物种的重力项都设为零，并用相同随机种子重启，可得到无外力对照。打开工作室「分析」中的密度剖面，选择 **y** 轴，比较两个物种的分布和重叠区域。命令行导出的密度 CSV 默认沿 x 轴分箱。要查看 y 方向，可按物种和 y 坐标统计 Extended XYZ 快照。
- **20 · 发光体聚集**　保持发光体数目分数为 25%，改变发光体间 Morse 势阱深度 `De`（默认 3.0，范围 0–5），比较发光体–发光体径向分布函数。也可用周期边界下的最小镜像距离，统计 XYZ 快照中相距小于 1.5 的发光体对。界面中的连线表示这种近邻接触。将势阱深度调到零，可保留 WCA 排斥核作对照。

这三个模型使用约化单位，以中性、各向同性的粗粒化粒子描述薄膜的堆积与混合。模型未计算电子态、载流子或激子输运、发射光谱和器件效率。

## 图形工作室操作

场景充满窗口。“工作台”包含预设、实时参数、退火和 YAML 页签；“检查器”包含视觉、分析和外观。命令面板 `Ctrl/⌘ K` 可以访问被当前布局隐藏的功能。`F1` 打开当前快捷键帮助。

### 播放、编辑与重置

Space 或播放按钮切换暂停／运行；`.` 前进一步；`R` 根据当前设置重建模拟。每帧迭代次数决定每个显示帧执行多少积分步，不等于积分时间步长。提高它可以加速场景变化，但也可能降低界面响应。

实时参数页提供模拟、物种和力场的数值控制；使用 YAML `!param` 标记的字段会按声明范围生成滑块。时间步长、力／速度上限会影响物理过程，摄像机和颜色只影响显示。部分结构性修改需要重建。应用修改后应查看校验信息和状态提示。

在 YAML 页点击「清空」即可清除草稿并粘贴新配置。「还原」可找回正在使用的 YAML。应用有效草稿后，模拟才会切换配置。保存时，如果编辑器存在未应用修改，保存的是编辑器原文；否则序列化包含当前覆盖值的有效设置。YAML 保存配置，不保存粒子坐标、随机发生器状态及完整恒温器内部状态，不能当作精确续算检查点。

退火阶段在模拟步数上定义目标速度平方的变化；在退火页启用并检查。计划按积分步推进，不按截图帧或录制帧推进。带恒温器或退火的运行不属于 NVE 能量守恒实验。

### 摄像机与八种粒子工具

| 按键 | 工具与交互 |
| --- | --- |
| `1` | 视角：三维拖动旋转，二维拖动平移。 |
| `2` | 点选：点击粒子查看原始 ID 和属性。 |
| `3` | 吸引笔刷。 |
| `4` | 排斥笔刷。 |
| `5` | 旋涡笔刷。 |
| `6` | 加热笔刷。 |
| `7` | 冻结笔刷。 |
| `8` | 生成所选物种的粒子。 |

在 Mac 触控板上，将指针移到粒子画布内。双指滑动平移，捏合缩放，双指扭转可在屏幕平面内旋转视图。要绕三维模型查看不同侧面，选「视角」后按下触控板并拖动。其他设备的原生手势支持取决于驱动。

使用鼠标时，中键拖动或 Shift 加左键拖动可平移。按住 Alt（Mac 上为 Option）加左键，上下拖动可缩放。同时按住 Shift 和 Alt 加左键，左右拖动可在屏幕平面内旋转。滚轮缩放，右键拖动平移。使用三维笔刷时，右键拖动改为环绕。笔刷模式下，滚轮调整半径，直接按住主按钮施加笔刷。按住生成工具时有生成速率限制。暂停时施加的力笔刷需要积分推进才影响运动，生成则直接改变粒子集合。

`F` 适配场景，`O` 切换正交投影，`+/-` 缩放；方向键在三维环绕、二维平移，Shift+方向键平移。视角按钮或命令面板可选择等轴、XY、XZ、YZ。`A` 切换自动旋转；`N`／Shift+N 向前／后切换所选粒子；`G` 切换跟随所选粒子。

### 布局、外观与快捷键模式

拖动面板握柄靠近边缘可停靠，移开可悬浮；面向场景的边缘可以调整大小。同一边缘的两个面板共享可移动分隔线。快速向边缘甩动可收起为展开标签。`[`／`]` 切换两个面板；Alt+方向键调整活动面板尺寸；Alt+`,`／Alt+`.` 调整共享分隔比例。布局与面板操作也可从命令面板执行。

外观提供主题、明暗色调（`T`）、强调色、自定义背景、透明度和动效偏好。这些属于界面设置，与模拟 YAML 分开保存。恢复不方便的旧布局时可使用 `--fresh`。命令行帮助和部分底层诊断仍为英文。GUI 嵌入仓库内的 `crates/hive-app/assets/fonts/LXGWWenKai-Regular.ttf`（霞鹜文楷，SIL Open Font License，见同目录 `OFL.txt`）。

每次启动默认显示英文。点击右上角的 **EN**，按 **EN → 中文 → УКР → FR → DE → EN** 循环切换。悬停时，提示始终以 **Switch language** 开头，并列出五种语言的本地名称。如需直接进入法语或德语界面，请使用 `gui --lang fr` 或 `gui --lang de`。

单字符快捷键支持“启用”“需要 Alt”“禁用”三种模式。“需要 Alt”为工具、播放、重置、适配等字符快捷键增加 Alt；逗号回退只在普通“启用”模式有直接键位，因为 Alt+逗号用于调整分隔线。文本框输入期间不触发字符快捷键。`Ctrl/⌘ K`、`Ctrl/⌘ O`、`Ctrl/⌘ S`、`Ctrl/⌘ Shift+S`、`F1` 不受单字符模式影响。`Ctrl/⌘ O` 打开 YAML／轨迹，`Ctrl/⌘ S` 打开 YAML 保存对话框，`Ctrl/⌘ Shift+S` 保存完整工作室截图。

#### 界面字体

在「外观」中选择霞鹜文楷、Noto 黑体、Noto 宋体或站酷小薇。切换后界面立即预览所选风格，再次打开工作室仍会沿用。数学公式采用 STIX Two Math 排印变量、上下标和分式。

### 视觉与联动分析

视觉页控制粒子着色、色图、标量范围、范围锁定／过滤、物种显隐、渲染、键和场景外观。锁定范围便于比较连续图片；不锁定时，颜色变化也可能仅因显示范围改变。聚类色和序参量色需要对应分析结果。键圆柱是几何绘制规则，不会凭空添加作用力或化学键。

分析页包含热力学、速率直方图、RDF、MSD／扩散、序参量、聚类、结构因子和分层密度。根据尺度调整分箱、RDF 最大距离、密度轴和 DBSCAN 半径／最小点数。超过 12,000 粒子时，暂停自动 DBSCAN 聚类，仍可用「计算」手动请求。共享导出流程默认在超过 20,000 粒子时省略 DBSCAN，并在摘要中注明。图表选区可以联动过滤或高亮场景粒子；判断粒子是否物理消失前，先清除选区与过滤。

### 材料形貌

在「分析」页点「材料形貌」，可跳转到同一面板内的「8. 材料形貌」。选择物种 A 和 B、近邻截断距离、剖面方向和分层数。打开「分析」且快照未超出自动分析上限时，工作室会自动刷新形貌，拖动回放时间轴时也会更新。「分析最近快照」可手动请求刷新。

比较结果前请查看「采样步」。修改设置后，旧图会标为「已过期 · 更新中…」，直至匹配新设置的结果返回。「导出 CSV」在结果与当前设置匹配时可用。在组成剖面上水平拖动，可在场景中选择相应的层区间。方向相同的密度图共享该选区。

- **近邻与配位**。异种情况下，一对粒子距离小于截断值便计一次接触。每个 A 的平均 B 近邻数为 $Z_{AB}=n_{AB}/N_A$，反向配位数按 B 的粒子数归一化。周期边界采用最小镜像距离。用预设 18 选择主体与客体，比较改变亲和力前后的客体近邻。
- **团簇**。A 和 B 选择同一物种时，接触相连的粒子组成一个团簇。孤立粒子也计为一个团簇，最大团簇大小以粒子数表示。预设 20 可选两次 Emitter，以截断距离 1.5 比较发光体聚集。
- **界面重叠**。沿所选轴将两种物种分别分到相同的薄层，每种物种的剖面单独归一化。重叠度为 $O=\sum_i\min(p_{A,i},p_{B,i})$。0 表示两种物种没有共同占据的薄层，1 表示沿这条轴的归一化分布相同。比较预设 19 的两层时选 y 方向，并保持分层数相同。该一维投影无法分辨垂直于这条轴的分相。

## 统计与科学解释

热力学图表包括动能、势能、总能量、温度、均方速度和压力。摘要记录分析参数、有效配置与来源信息。统计卡片显示样本数、均值、标准差／分块估计、漂移诊断，以及与系综有关的热容等指标。相邻步样本往往相关，样本多不等于独立信息多。

默认丢弃开头 20% 热力学样本作为平衡化部分；应结合物理理由与漂移检查调整。MSD 使用连续展开坐标处理周期边界穿越；扩散系数由后期线性拟合结合维数因子得到，默认跳过前 30% 时间跨度。解释扩散前应检查斜率、拟合质量和反常扩散指数。过短轨迹、弹道运动、受限运动、粒子数变化及强驱动都可能使结果失去意义。

二维使用 $\psi_4$ 和 $\psi_6$，三维使用 Steinhardt $q_4$ 和 $q_6$。局部和全局序参量回答不同问题：取向不同的晶粒可有很高局部序，但全局序较低；邻居截断也会改变结果。RDF 壳层与配位数受分箱和截断影响，结构因子反映采样构型。DBSCAN 是几何分组，带有噪声标签，不等于化学物种识别。

数值单位由配置定义。程序不会根据 water、NaCl 等名字自动转换 SI 单位。定量使用前请阅读 [公式与约定](REFERENCE.zh-CN.md#equations) 和 [架构说明](ARCHITECTURE.md)。

## 回退、轨迹、保存与导出

实时历史默认每 50 个模拟步捕获快照，使用 256 MiB 环形内存预算。旧帧会被淘汰，不会无限记录每个积分步。逗号回退，时间轴定位历史帧；回放模式播放时约每秒推进 30 个缓冲帧。返回／恢复实时可还原实时末端。查看历史不会把回放帧追加到实时热力学／MSD 序列。

打开或拖入 `.xyz`、`.extxyz`、`.xyz.gz` 或 `.extxyz.gz` 即可回放。工作室会读取文件包含的 Extended XYZ 字段，例如展开坐标、局部邻居数、团簇 ID、物种质量和半径，以及内嵌序参量。载入时填充热力学和 MSD 历史。若轨迹带有序参量，也会填充相应历史，回退时间轴时会保留该序列。

**导入轨迹的压力只含动能项。** XYZ 帧缺少相互作用维里项。热力学页及导出来源信息会标明受影响的导入样本。需要包含相互作用的压力时，应使用原始运行的热力学导出。请保留原始 YAML 和来源信息，坐标无法重建原始完整力场、随机状态和积分器状态。

压缩文件本身和解压后的轨迹分别受 256 MiB 加载上限限制，内存历史预算还可能限制时间轴可浏览的帧数。

| 保存／导出类型 | 保留的内容 |
| --- | --- |
| YAML | 模型与参数；有未应用编辑时优先保存编辑器原文。 |
| Extended XYZ 快照 | 当前坐标、ID／物种与支持的粒子属性；已有可选分析列在大小限制内按导出坐标重算。 |
| Extended XYZ 轨迹 | 当前可用的缓冲／已载入帧，不含已淘汰或从未记录的步。 |
| 热力学 CSV | 已采样时间序列。 |
| 独立分析 CSV | 相应已计算曲线或分配；先计算／刷新再导出。 |
| JSON 摘要 | 配置、来源信息、当前指标与已有历史统计。 |
| 分析包 | `manifest.json`、`summary.json` 和可用 CSV；查看清单与警告确认缺失项。 |
| 场景 PNG | 离屏粒子场景；GUI“保存 PNG”通常输出 `1920 × 1080`。 |
| 工作室截图 | 包括面板的完整界面。 |
| PNG 录制 | 场景图片序列，不是编码视频，也不是续算文件。 |

**导出范围**。选择「当前筛选选区」可导出 Extended XYZ 快照、轨迹、JSON 摘要和分析包。轨迹逐帧筛选，摘要和分析包只统计当前帧的选中粒子。压力只含动能项，按整个模拟盒的体积计算。势能为选中粒子已有势能贡献之和，可能包含与周围粒子的相互作用。选区不沿用全系统的均方位移历史和扩散拟合。有序度和 DBSCAN 筛选每帧最多支持 20,000 个输入粒子。更大的系统可按物种、位置或速度筛选，也可选择「全部粒子」。

选择「全部粒子」时，摘要和分析包的历史记录截至当前显示帧，导出后仍可回放后续帧。聚类 CSV 按原始编号排序，每个粒子一行，包括噪声粒子。

GUI 分析包／JSON 导出会在大小保护允许时刷新缺失或过期指标，即便分析页没有打开；独立 CSV 导出当前已计算曲线。快照指标与历史统计覆盖时间不同，应查看来源信息和样本数。

PNG 录制先选择目录，再开始播放，默认每两个绘制帧捕获一次，最多接受 600 帧。后台编码队列最多六帧，积压时跳过捕获；停止时清空待写队列并报告完成或磁盘错误。暂停模拟也暂停录制。请使用空目录：文件从 `frame_00000.png` 起命名，可能覆盖上次同名文件。相邻图片之间不保证相同模拟时间；需要固定积分间隔时，改用 `run --xyz-every`。

## YAML 配置与参数路径

建议复制已带预设再修改，并验证副本。主要配置组：

- `simulation`：`count`、`dT`、`size`、`threeDimensions`、`passesPerFrame`、边界、积分器、恒温器、力／速度上限与目标速度。
- `particles`：物种名称、颜色、半径、质量、电荷、分布，以及可选自发 `convertTo`。
- `interactions`：二体势与外力。二体势支持 Lennard-Jones、Morse、简化 Tersoff、Yukawa／Coulomb、WCA、Buckingham、Harmonic、Mie、Gaussian；Stillinger–Weber 加入三体角作用。外力包括重力、电／磁场、旋涡与谐振子阱。
- `annealing`：包含 `duration_steps`、`start_target_v2`、`end_target_v2`、`strength` 的命名阶段。
- `reactions`：反应物／产物、截断、概率、能垒。
- `bond_rules`：物种对、截断及显示圆柱的样式／颜色／半径。

边界选择 `periodic`、`softWall`、`reflect`；积分器为 `velocityVerlet`、`langevin`、`minimize`；恒温器为 `none`、`berendsen`、`langevin`、`noseHoover`。Minimize 用于能量弛豫，不能把最小化步数当作热运动时间解释扩散。

数值 CLI 覆盖使用规范点分路径，例如：

```sh
./particle-dance run --preset 01_morse_liquids --backend cpu --steps 10 \
  --set simulation.count=32 --set simulation.dT=0.002 \
  --set particles.ligand.mass=2 \
  --set interactions.morse.ligand-monomer.De=8
```

`--set` 只接受数值；边界、恒温器等字符串／枚举设置请在 YAML 或 GUI 修改。路径或文件名带 shell 特殊字符时应加引号。`!param;min=0.1;max=15.0 2.5` 将数值字段声明为有上下限、默认值 2.5 的实时滑块。实时修改 `particles.<Species>.mass` 和 `particles.<Species>.radius` 会更新已有粒子，保留位置、速度、步数与模拟时间。实际用于计算的质量下限为 `0.0001`。若要解释跨越修改前后的统计结果，应记录修改时刻。滑块范围不保证任意参数组合都稳定。完整配置参见预设和 [YAML 示例](REFERENCE.zh-CN.md#yaml)。

## 真实限制与排错

- 本源码限制包括一百万粒子、256 物种、一 MiB YAML、每帧 200 步，以及 GPU 空间网格容量校验。适配器内存、纹理与存储限制可能使更小规模也失败。校验消息会解释尺寸、物种引用和参数组合问题。
- 超过 12,000 粒子时，周期自动重分析受保护；完整导出默认超过 20,000 粒子时省略重指标。缺失值表示不可用，不应当作零。明确触发的独立分析与导出行为可能与分析包的保护不同。
- 不保证 GPU 失败后自动回退 CPU。适配器创建失败时检查驱动与 Metal／Vulkan／DX12；数值计算可使用 `run --backend cpu`，无 GPU 环境不要同时要求 PNG 渲染。
- 界面隐藏或布局不方便时，用 `gui --fresh --layout classic` 重启。字符快捷键被禁用或输入焦点冲突时，用 `F1` 与命令面板访问功能。
- GPU 锁或读取失败时工作室会暂停并显示故障。保存有用配置、检查驱动后重置／重启。读取失败不能算成功导出。
- YAML 失败时运行 `validate FILE`，检查 UTF-8、缩进、力名称、物种对拼写；超出大小限制会拒绝载入。通过校验后的警告也值得检查。
- 能量爆炸、速度持续触顶或不稳定构型，应检查更小时间步、较温和作用力、初始化与恒温器设置。力／速度裁剪会改变动力学，也可能掩盖设置问题。
- 历史过短或大系统指标被省略时，不能据此作误差或扩散结论。延长运行，检查平衡化、漂移与拟合诊断。
- 相对输出路径以工作目录为基准。使用可写目录，每次实验单独保存。CLI 可能覆盖已有文件，失败可能留下部分结果；请核对状态、清单与文件内容。
- 后台分析失败时，工作室会清除对应的等待状态并报告错误。若分析线程已断开，可以重置模拟后重试。
- macOS/Linux 可用 `RUST_LOG=info ./particle-dance ...` 开启日志；PowerShell 先设置 `$env:RUST_LOG='info'`。报告问题时附命令、YAML、后端、适配器、种子和完整错误信息。
