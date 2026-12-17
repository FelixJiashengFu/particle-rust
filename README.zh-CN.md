# Particle/Dance

[English](README.md) · **简体中文** · [下载 v0.12.1](https://github.com/FelixJiashengFu/particle-rust/releases/tag/v0.12.1) · [使用手册 PDF](docs/Particle-Dance-User-Guide.pdf)

## v0.12.1 · 选区与回放导出

工作室支持按当前选区导出，回放统计截至画面所示帧。聚类表保留实际粒子编号，编号有间隔时也不会多出记录。[版本说明](docs/release-notes/v0.12.1.md)

## v0.12.0 · 新增法语和德语

每次启动默认显示英文。点击右上角的 **EN**，按 **EN → 中文 → УКР → FR → DE → EN** 循环切换。悬停时，提示始终以 **Switch language** 开头，并列出五种语言的本地名称。材料实验室、分子工作台和两种离线交互报告也支持五种语言。[版本说明](docs/release-notes/v0.12.0.md)

## 分子构象与混合度分析

**Particle HIVE 现更名为 Particle/Dance。** 原有的模拟、材料实验室、轨迹和科研工具继续可用。发行包提供 `particle-dance`，同时保留 `particle-hive-rs`、`HIVE_BIN` 和已保存的设置。

从「预设」进入 **ZAO Workbench · 分子工作台**，旋转离线阿司匹林示例。启动本机 [ZAO Workbench](https://github.com/FelixJiashengFu/zao-workbench) 后，可输入 SMILES，比较 RDKit 三维构象和相对能量，导出 XYZ、SDF，或单独请求 ZAO 2048 维分子向量。编码需要模型权限，权重另行获取。坐标单位为 Å，模拟继续采用约化单位。

![Particle/Dance 中的分子工作台与阿司匹林示例](docs/assets/zao-zh.webp)

在「分析 → 材料形貌」比较不同物种的接触富集和同类连通畴。下面的命令可从示例轨迹生成离线交互报告。[使用指南](docs/USER-GUIDE.zh-CN.md) · [版本说明](docs/release-notes/v0.12.1.md)

```sh
./particle-dance gui --zao
./particle-dance trajectory mixing docs/phase-gallery/frames/colloid-demixing.xyz.gz \
  --cutoff 3.6 --format html --out mixing.html
```

## 材料实验室

在「预设」打开 **材料实验室**，或按 **⌘ L / Ctrl L**。在实空间点选两个位点测距离，三个测夹角。切换物种观察倒空间峰，再用相同种子比较参数。新版内置 **27 个预设**，其中 **21–30** 为前沿材料。

![MoS₂ 空位样品的近邻与倒空间截面](docs/lab/zh-22-vac-nebula.webp)

这张图里的样品缺少 10 个硫原子。200 个钼位点中有 27 个偏离六配位，平均配位数为 5.85。[复现实验](docs/MATERIALS-LAB.md) · [十种材料](docs/advanced-materials/README.md) · [版本说明](docs/release-notes/v0.12.1.md)

```sh
./particle-hive-rs gui --lab --preset 21 --lang zh
./particle-hive-rs lab --preset 21 --values 4,28,65 --seeds 17,42,73 --out graphene-lab
```

用浏览器打开 `graphene-lab/index.html` 可离线比较，文件夹同时包含逐条件 YAML、逐帧和逐位点 CSV、倒空间模式与完整 JSON。无需 Python。以上为约化单位模型，尚未按真实材料标定。

## 粒子怎样成序，又怎样散开？

<picture>
  <source media="(max-width: 600px)" srcset="docs/phase-gallery/images/cover-zh-mobile.webp">
  <img src="docs/phase-gallery/images/cover-zh.webp" alt="Particle/Dance 图库封面，包含星空下的离子薄膜与二元胶体、落日背景中的硅网络与类氩薄膜">
</picture>

星空下，离子先连成链，再排成方格。红蓝胶体则各自聚成有序畴。落日背景中，硅在淬冷后恢复局部四面体有序，类氩薄膜的冷凝团簇在复热后散开。封面取自四张模拟截图的局部，下方每组三帧均来自同一条 GPU 轨迹。[完整图库、测量方法与复现命令](docs/phase-gallery/README.md)

| 实验 | 图中各帧的观测依据 | 配置 |
| --- | --- | --- |
| 二维离子薄膜 | 每个离子的异类邻居均值由 0.85 升至 2.21，再到 3.31。末帧约 37% 的位点满足局部方形有序判据。 | [YAML](presets/11_ionic_film.yml) |
| 三维硅网络 | 平均四面体序参量在升温时从 0.693 降至 0.436，淬冷后回升至 0.746。 | [YAML](presets/12_silicon_cycle.yml) |
| 二维二元胶体 | 异类邻居对占比由 49.2% 降至 12.7%，再到 0.9%。局部六重序参量由 0.454 升至 0.679，再到 0.964。 | [YAML](presets/13_colloid_demixing.yml) |
| 二维类氩薄膜 | 平均近邻数从高温时的 1.30 升至冷却后的 4.25，复热后降回 1.44。 | [YAML](presets/14_argon_film.yml) |

在「预设」面板中，11–14 可直接加载上方四组模型。输入 **OLED** 可找到三个薄膜形貌示例（18–20）。输入「电池」可找到 15–17。15 和 16 用不同的盐占比比较电解液配位，17 用可调结合强度研究示踪离子的捕获和释放。[电解液对照实验](docs/ELECTROLYTE-PRESETS.md) · [动态捕获实验](docs/ION-TRAPS.md) · [接触存活与重返分析](tools/CONTACTS.md)

**[科研实验入门](docs/RESEARCH.md)** · [25 项开源工具选型](docs/RESEARCH-ECOSYSTEM.md) · [只读 MCP](docs/RESEARCH-MCP.md) · [发布说明](docs/release-notes/v0.12.1.md)

用三个独立种子跑同一份 YAML，核对 OpenMM 力和势能，再查看离线报告里的采样误差、局部有序与散射曲线。原生 [S(k)](docs/SCATTERING.md) 可直接运行。完整流程另需 Python 3.12，附三个项目技能和可复算的 [LJ 示例](tools/examples/shifted-lj.yml)。

<details>
<summary>展开四组实验的三帧图</summary>

**离子薄膜 · 高温分散 → 链状团簇 → 局部方形有序域**

![离子薄膜从高温分散到链状团簇，再到局部方形有序域的三个阶段](docs/phase-gallery/images/ionic-film.webp)

**硅网络 · 升温前的网络 → 高温下局部有序度降低 → 淬冷后的网络**

![Stillinger–Weber 硅网络在升温前、高温和淬冷后的三个阶段](docs/phase-gallery/images/silicon-cycle.webp)

**二元胶体 · 混合 → 有序域长大 → 局部六方有序**

![二元胶体的混合、相分离与局部有序域形成过程](docs/phase-gallery/images/colloid-demixing.webp)

**类氩薄膜 · 高温分散 → 冷凝团簇 → 复热分散**

![类氩薄膜先分散、冷却时成团、复热后再分散的三个阶段](docs/phase-gallery/images/argon-film.webp)

</details>

[![GitHub Release](https://img.shields.io/github/v/release/FelixJiashengFu/particle-rust?label=Release&color=10b981)](https://github.com/FelixJiashengFu/particle-rust/releases/latest)
[![CI](https://github.com/FelixJiashengFu/particle-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/particle-rust/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Particle/Dance 用 Rust 实现二维和三维粒子模拟。可在原生工作室中观察粒子、调节势函数和查看曲线，也可用同一份 YAML 在命令行进行 CPU 或 GPU 模拟、扫描参数、比较多次独立运行。

从命令行启动时，可用 `gui --lang en`、`zh`、`uk`、`fr` 或 `de` 指定本次会话的语言。中文界面、图表和 YAML 编辑器使用霞鹜文楷。命令行帮助与部分底层诊断沿用英文。

[中文操作手册](docs/USER-GUIDE.zh-CN.md) · [English user guide](docs/USER-GUIDE.en.md) · [双语理论推导](docs/THEORY.md) · [架构与着色器](docs/ARCHITECTURE.md)

---

## ⬇️ Release 下载与快速启动

下载对应平台的压缩包即可获得可执行文件、全部 27 个 YAML 预设、研究工具、示例输入、中英文使用说明书及许可声明。[v0.12.1 发布页](https://github.com/FelixJiashengFu/particle-rust/releases/tag/v0.12.1)

macOS 压缩包中有可双击打开的 `Particle-Dance.app` 和独立命令行程序。应用采用临时签名，未经 Apple 公证。

| 平台 | 架构 / GPU 后端 | 下载归档 |
| --- | --- | --- |
| **Windows** | `x86_64` (Vulkan / DirectX 12) | [`Particle-Dance-v0.12.1-windows-x86_64.zip`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-windows-x86_64.zip) |
| **macOS** | Apple Silicon `aarch64` (Metal) | [`Particle-Dance-v0.12.1-macos-aarch64.tar.gz`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-macos-aarch64.tar.gz) |
| **macOS** | Intel `x86_64` (Metal) | [`Particle-Dance-v0.12.1-macos-x86_64.tar.gz`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-macos-x86_64.tar.gz) |
| **Linux** | `x86_64` (Vulkan)，glibc ≥ 2.39（Ubuntu 24.04 及以上） | [`Particle-Dance-v0.12.1-linux-x86_64.tar.gz`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/Particle-Dance-v0.12.1-linux-x86_64.tar.gz) |
| **校验文件** | SHA-256 校验和 | [`SHA256SUMS.txt`](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.12.1/SHA256SUMS.txt) |

在 Debian 或 Ubuntu 上使用 X11 图形界面时，程序需要运行库 `libxkbcommon-x11-0`。精简桌面环境可先运行 `sudo apt-get install libxkbcommon-x11-0`，再打开工作室。

**解压与启动**

```powershell
# Windows (PowerShell)
Expand-Archive .\Particle-Dance-v0.12.1-windows-x86_64.zip -DestinationPath .
cd .\Particle-Dance-v0.12.1-windows-x86_64
.\particle-dance.exe
```

```bash
# Apple Silicon macOS（Intel 和 Linux 请使用上表对应文件名）
tar -xzf Particle-Dance-v0.12.1-macos-aarch64.tar.gz
cd Particle-Dance-v0.12.1-macos-aarch64
./particle-dance
```


## 项目原理树

树中每条边表示功能归属。一次运行由 `hive-app` 载入 YAML，交给 `hive-core` 校验并初始化。CPU 直接推进粒子状态；GPU 路径把参数打包后交给 `hive-gpu`。`hive-analytics` 从快照、稳定粒子 ID 或统计量计算观测值，供工作室和命令行导出使用。

```mermaid
flowchart LR
    A["Particle/Dance"]
    A --> B["输入与配置"]
    B --> C["YAML、!param、内置预设<br/>解析、校验、应用参数覆盖"]
    B --> D["按种子初始化<br/>粒子状态与稳定 ID"]
    A --> E["推进模拟"]
    E --> F["CPU 参考实现 · Rayon<br/>网格、力、积分、反应"]
    E --> G["GPU 计算 · WGSL<br/>网格计数、扫描、重排、邻域求力<br/>更新状态并归约统计量"]
    A --> H["物理量观测"]
    H --> I["统计量与快照<br/>动能、势能、维里量"]
    H --> J["结构与输运<br/>径向分布、序参量、MSD、聚类和密度"]
    A --> K["交互与输出"]
    K --> L["原生工作室 · egui 与 wgpu<br/>相机、画刷、回放、曲线"]
    K --> M["命令行与导出<br/>模拟、参数扫描、比较、基准测试<br/>XYZ、CSV、JSON、PNG"]
```

[配置与物理](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-core/src/lib.rs) · [GPU 调度](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-gpu/src/engine.rs) · [分析流水线](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/pipeline.rs) · [程序入口](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-app/src/main.rs)


## 展示画廊

| 中文 · 霞鹜文楷外观页 | Українська · 分析页 |
| --- | --- |
| ![中文](docs/assets/studio-v040-zh.jpg) | ![Українська](docs/assets/studio-v040-uk.jpg) |


### 液态玻璃工作室（v0.3.0）

![particle-hive-rs 中文液态玻璃工作室](docs/assets/studio_gui_zh.png)

*仿真画面铺满整个窗口；顶部 Dock、工具栏、面板、相机胶囊与状态栏都以磨砂玻璃悬浮其上，折射并映出下方与周围的粒子（`--lang zh`，右侧为分析页的统计摘要：块平均误差、漂移检验与热容）。本节截图在 Mesa 软件光栅器（`llvmpipe`）上录制，因此帧率读数只有个位数；实际帧率取决于设备、场景和每帧模拟步数。*

#### 30 款主题，浅色深色皆可

![30 款主题中的 6 款](docs/assets/studio_themes_grid.png)

*30 款主题中的 6 款（`gui --theme <id>`，或在检视器的“外观”页切换；`particle-hive-rs themes` 列出全部）。主题沿用页间 PDF 的四类阅读背景——素色、渐变、纹理（亚麻、纸纹、大理石、木桌、水磨石、炭黑）与氛围（星空、烛光、雨窗、苔原、落日、留白）——另有六款为粒子而设的工作室主题。浅色主题配浅色玻璃、墨色文字与加深的强调色，对比度经单元测试检查（正文对面板 ≥ 7:1）。*

<details>
<summary><b>“外观”页：色卡、分组筛选、强调色与自定义背景（<code>--theme rice_paper</code>）</b></summary>

![宣纸主题下的外观页](docs/assets/studio_themes.png)

</details>

#### 面板随处停靠

![工作台在左、检视器作为底部抽屉（亚麻主题）](docs/assets/studio_drawer.png)

*按住面板顶端的把手拖动：靠近边缘即吸附停靠（有落点预览），其余位置则悬浮。同一边的两个面板以分隔条分屏；朝向场景的一边可拖拽调整大小；快速甩向边缘即可收起，边缘留下小标签，点击或向内拉即可展开。相机会平滑移动，让场景始终居中于剩余空间。预设布局：`--layout classic | mirrored | bottom-drawer | stacked-right | floating | focus`，或顶栏 ▦ 布局菜单、命令面板。*

<details>
<summary><b>英文界面与命令面板（<code>--lang en</code>，<code>Ctrl/⌘ K</code>）</b></summary>

![particle-hive-rs English Liquid Glass Studio](docs/assets/studio_gui.png)

</details>

<details>
<summary><b>粒子检视卡片、画刷浮层</b></summary>

![检视卡片](docs/assets/studio_inspect.png)

![画刷浮层](docs/assets/studio_brush.png)

</details>

### 量子化学工具

用氢分子的全组态相互作用计算或外部势能数据[拟合 Morse 势](docs/QUANTUM-MORSE.md)。可选 Python 工具会报告留出误差并将参数换算为模型单位。另见基于轨迹快照的[分子 HF 与 DFT 计算](docs/MOLECULAR-QM.md)和[周期性紧束缚计算](docs/PERIODIC-XTB.md)。

### v0.8.0 新功能

直接用 Rust 命令 `paired-sweep` 进行[同种子配对比较](docs/THEORY.md#matched-seeds-in-a-parameter-sweep--同种子配对比较)。`trajectory` 可计算接触存活率、电荷输运、示踪粒子动力学和硅的四面体有序度。这五项分析只需发行包中的可执行文件。

在解压目录运行以下示例。量子化学工具另需安装对应的 Python 依赖。[分子计算与光谱](docs/MOLECULAR-QM.md) · [CUDA 配置](docs/QM-ENGINE.md) · [发布说明](docs/release-notes/v0.8.0.md)

```sh
particle-hive-rs trajectory silicon-order docs/phase-gallery/frames/silicon-cycle.xyz.gz
particle-hive-rs trajectory --help
```

### v0.6.0 工作室截图

| 热力学读数与热容 | 材料形貌测量 |
| :---: | :---: |
| ![教科书式数学排版的热力学面板](docs/assets/studio-v060-analytics.webp) | ![OLED 界面的接触数、配位数和逐层组分曲线](docs/assets/studio-v060-materials.webp) |

[查看字体选择器](docs/assets/studio-v060-appearance.webp)

### 前沿材料

点击「预设」搜索框下方的「前沿材料」，再按编号或材料名搜索。点击「全部」可显示其他组。下面是 Apple M2 GPU 在种子 42、第 260 步的实测画面。模型采用约化单位，适合比较结构变化。[参数对照与模型限制](docs/advanced-materials/README.md)

| 21 · 石墨烯 | 22 · 单层二硫化钼 | 23 · CsPbBr₃ 钙钛矿 |
| :---: | :---: | :---: |
| [![石墨烯](docs/advanced-materials/21.webp)](presets/21_graphene.yml) | [![单层二硫化钼](docs/advanced-materials/22.webp)](presets/22_mos2.yml) | [![CsPbBr₃ 钙钛矿](docs/advanced-materials/23.webp)](presets/23_cspbbr3.yml) |

| 24 · 五元高熵合金 | 25 · 方孔共价有机框架 | 26 · Kagome 超材料 |
| :---: | :---: | :---: |
| [![五元高熵合金](docs/advanced-materials/24.webp)](presets/24_cantor_alloy.yml) | [![方孔共价有机框架](docs/advanced-materials/25.webp)](presets/25_cof_pores.yml) | [![Kagome 超材料](docs/advanced-materials/26.webp)](presets/26_kagome.yml) |

| 27 · 六方氮化硼 | 28 · 金刚石 | 29 · 萤石型 CaF₂ | 30 · B2 型镍铝合金 |
| :---: | :---: | :---: | :---: |
| [![六方氮化硼](docs/advanced-materials/27.webp)](presets/27_hbn_sheet.yml) | [![金刚石](docs/advanced-materials/28.webp)](presets/28_diamond.yml) | [![萤石型 CaF₂](docs/advanced-materials/29.webp)](presets/29_fluorite.yml) | [![B2 型镍铝合金](docs/advanced-materials/30.webp)](presets/30_nial_b2.yml) |

### OLED 薄膜形貌

「分析」面板中的材料形貌区会在物种或分析设置变化后刷新，显示指定物种的接触对数、平均配位数、同种粒子的连通团簇，以及沿所选方向的组成剖面重叠度。每份结果均记录采样步，可直接导出 CSV。[操作手册](docs/USER-GUIDE.zh-CN.md#材料形貌)

「外观」可切换霞鹜文楷、Noto 黑体、Noto 宋体和站酷小薇。科学读数使用 STIX Two Math，变量、上下标和分式按教科书样式排印。

在工作室的预设面板搜索 **OLED**，可找到三个采用约化单位的粗粒化模型。每个粒子代表一种材料组分，模拟输出可用于观察空间分布和近邻接触。亮度和器件效率需要电子与光学模型另行计算。

| 18 · 主体与客体发光层 | 19 · 传输层界面 | 20 · 发光体聚集 |
| :---: | :---: | :---: |
| ![发光层主体与客体粒子的分布](docs/assets/oled_host_guest.webp) | ![形成界面后的两种传输材料](docs/assets/oled_bilayer_interface.webp) | ![主体材料中发光体的近邻接触](docs/assets/oled_emitter_aggregation.webp) |
| 观察稀释的客体在主体基质中的分布。[YAML](presets/18_oled_host_guest.yml) | 从混合态出发，对两类粒子施加方向相反的制备力，观察它们在受限薄膜中分层。[YAML](presets/19_oled_bilayer_interface.yml) | 调节发光体之间的吸引强度，比较近邻接触。[YAML](presets/20_oled_emitter_aggregation.yml) |

三图均取自 Apple M2 GPU 上种子为 42 的第 2,000 步。颜色区分粒子种类，预设 20 中的线表示相距小于 1.5 个约化长度单位的发光体。关于真实薄膜中的客体聚集，可参阅[磷光 OLED 客体材料实验](https://pubmed.ncbi.nlm.nih.gov/35119829/)。

用 CPU 和相同种子 42 推进 2,400 步，预设 19 中 ETL 与 HTL 的平均 y 坐标之差为 4.53 个约化长度单位。把两个制备力都设为零，对照值为 0.12。采样前请先让随机初始构型弛豫。

<details>
<summary>预设 07 的 NaCl 离子晶体</summary>

![预设 07 的 NaCl 离子晶体](docs/assets/ionic_nacl.png)

[预设 07](presets/07_ionic_nacl_crystal.yml)，RTX 2080 上推进 1,500 步。

</details>

---

## 功能范围

| 部分 | 实现与适用范围 |
| --- | --- |
| 力场 | 九种径向作用，含依赖配位数的简化 Tersoff，另有 Stillinger–Weber 三体角项和五种外场。数学章节给出导数、截断与限幅。 |
| 时间推进 | 速度 Verlet、Langevin BAOAB、能量最小化。支持周期、反射、软墙边界，以及分段退火、与质量有关的反应能垒和物种转化。 |
| 后端 | 工作室在支持计算着色器的 GPU 上推进模拟。命令行和参数扫描可选 Rayon CPU 参考实现；基准命令按后端和粒子数报告速率。 |
| 渲染 | 解析球面替身、动态键圆柱、三种键样式、七种着色模式、六种色图、截面和物种可见性。显示的键按 YAML 距离规则绘制。 |
| 观测 | 能量、温度、维里压强、速度分布、径向分布、MSD、键取向序参量、DBSCAN 聚类、结构因子和密度剖面。 |
| 实验记录 | 支持种子复现、参数扫描、集合比较、Extended XYZ 轨迹、曲线 CSV、汇总 JSON、离屏 PNG 和工作室帧序列。 |

## 项目历史性能记录（RTX 2080 与 Rayon CPU）

以下数据全部来自发行版二进制 `target\release\particle-hive-rs.exe bench` 在 `10_benchmark_100k` 场景（恒定粒子数密度 2D Morse 氩流体，盒子边长按 $`\sqrt{N}`$ 缩放）上的真实计时输出。测试硬件：**NVIDIA GeForce RTX 2080** GPU 对比 **AMD Ryzen 9 9950X3D（16 核 / 32 线程）** Rayon CPU。

| 粒子数 $`N`$ | 后端 | 步数 | 总耗时 (ms) | 单步耗时 (ms/step) | 吞吐量 (M particle-steps/s) | 同规模 GPU 加速比 |
| ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `1,000` | GPU (RTX 2080) | 300 | `73.70` | `0.2457` | `4.07` | `0.97×` *（调度开销主导）* |
| `1,000` | CPU (Rayon 32T) | 100 | `23.73` | `0.2373` | `4.21` | `1.00×` |
| `10,000` | GPU (RTX 2080) | 300 | `83.53` | `0.2784` | `35.91` | **`5.30×`** |
| `10,000` | CPU (Rayon 32T) | 100 | `147.50` | `1.4750` | `6.78` | `1.00×` |
| `50,000` | GPU (RTX 2080) | 300 | `245.24` | `0.8175` | `61.17` | — |
| `100,000` | GPU (RTX 2080) | 300 | `422.45` | `1.4082` | **`71.01`** | — |

---

## 数学模型与物理方程

下列公式采用约化 MD 单位，概括引擎实际实现的模型。[双语理论与源码对照](docs/THEORY.md) 补充推导、CPU 与 WGSL 的对应关系，以及数值保护和统计量的适用范围。

### 1. 符号与最小镜像约定

对于粒子 $`i`$ 与 $`j`$ ，定义分离向量 $`\mathbf{r}_{ij} = \mathbf{x}_i - \mathbf{x}_j`$ ；在 `Periodic` 边界下沿各激活轴施加最小镜像约定（MIC）：

```math
\Delta x_\alpha \leftarrow \Delta x_\alpha - L_\alpha \mathrm{round}\left(\frac{\Delta x_\alpha}{L_\alpha}\right), \qquad r = \|\mathbf{r}_{ij}\|, \qquad \hat{\mathbf{r}}_{ij} = \frac{\mathbf{r}_{ij}}{r}
```

标量力 $`F(r) \gt 0`$ 表示**排斥**（沿 $`+\hat{\mathbf{r}}_{ij}`$ 推开 $`i`$ ）， $`F(r) \lt 0`$ 表示**吸引**：

```math
F(r) = -\frac{\mathrm{d}V(r)}{\mathrm{d}r}, \qquad \mathbf{F}_{ij} = F(r)\,\hat{\mathbf{r}}_{ij}, \qquad U_i \mathrel{+}= \frac{1}{2}V(r), \qquad W_i \mathrel{+}= \frac{1}{2}r F(r)
```

对径向势，链式法则给出 $\nabla_i V=(dV/dr)\hat{\mathbf r}_{ij}$。两个 $1/2$ 系数使同一对称粒子对在势能与维里求和中只计一次。力通道搜索当前格及相邻格，因此 Lennard–Jones 等无界势的实际计算范围受网格影响。有限径向截断应不大于有效轴的最短格宽。距离和指数保护及力限幅生效时，施加的力与记录的势能之间的导数关系可能改变。

### 2. 九种两体势能

1. **Lennard-Jones (12-6)**（`lennardJones`）：

```math
V_{\text{LJ}}(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right], \qquad F_{\text{LJ}}(r) = \frac{24\varepsilon}{r}\left[2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right]
```

两套后端都将计算半径限制为 $r\ge10^{-4}$，同时将 $\sigma/r$ 限制在 20 以内。

2. **Morse**（`morse`，以 $`-D_e`$ 平移使 $`V(\infty) = 0`$ 且 $`V(r_e) = -D_e`$ ）：

```math
V_{\text{Morse}}(r) = D_e\left[\left(1 - e^{-a(r - r_e)}\right)^2 - 1\right], \qquad F_{\text{Morse}}(r) = -2 a D_e e^{-a(r - r_e)}\left(1 - e^{-a(r - r_e)}\right)
```

3. **Simplified Bond-Order Tersoff**（`tersoff_simple`）：  
   平滑截断函数 $`f_c(r)`$ （参数 `cutoffR` $`= R`$ ，`cutoffD` $`= D`$ ）：

```math
f_c(r) = \begin{cases} 1, & r \le R - D \\ \dfrac{1}{2} - \dfrac{1}{2}\sin\left(\dfrac{\pi}{2}\dfrac{r - R}{D}\right), & R - D < r < R + D \\ 0, & r \ge R + D \end{cases}
```

   局部配位数 $`z_i = \sum_{j \ne i} f_c(r_{ij})`$ 与键序因子 $`b_{ij}(z_i) = \left(1 + (\beta z_i)^n\right)^{-1/(2n)}`$ ：

```math
V_{\text{Tersoff}}(r, z_i) = f_c(r)\left(A e^{-\lambda_1 r} - b_{ij}(z_i) B e^{-\lambda_2 r}\right), \qquad F_{\text{Tersoff}}(r, z_i) = -\left.\frac{\partial V_{\text{Tersoff}}}{\partial r}\right|_{z_i}
```

   配位和使用全局截断参数，单个势项可使用自己的截断参数。求导时固定 $z_i$，因而省略配位数本身的链式求导项。若 $z_i\ne z_j$，两个方向的力模长可能不同。

4. **Screened Coulomb / Yukawa**（`yukawa` / `coulomb`）：  
   若 YAML 使用 `coulomb: { k }` 而未显式给定 `strength`，则自动取 $`S = k q_a q_b`$ 与 $`\kappa = 0`$ 。

```math
V_{\text{Yukawa}}(r) = \begin{cases} S\dfrac{e^{-\kappa r}}{r} - V_{\text{shift}}, & r < r_{\text{cut}} \text{ 或 } r_{\text{cut}} \le 0 \\ 0, & r \ge r_{\text{cut}} > 0 \end{cases}, \qquad F_{\text{Yukawa}}(r) = S\frac{e^{-\kappa r}}{r}\left(\frac{1}{r} + \kappa\right)
```

   其中当 $`r_{\text{cut}} \gt 0`$ 时 $`V_{\text{shift}} = S e^{-\kappa r_{\text{cut}}} / r_{\text{cut}}`$ ，否则为 $`0`$ 。

5. **Weeks–Chandler–Andersen (WCA)**（`wca`）：

```math
r_{\text{cut}} = 2^{1/6}\sigma, \qquad V_{\text{WCA}}(r) = \begin{cases} V_{\text{LJ}}(r) + \varepsilon, & r < r_{\text{cut}} \\ 0, & r \ge r_{\text{cut}} \end{cases}, \qquad F_{\text{WCA}}(r) = \begin{cases} F_{\text{LJ}}(r), & r < r_{\text{cut}} \\ 0, & r \ge r_{\text{cut}} \end{cases}
```

6. **Buckingham (exp-6) 含短距防塌缩软墙**（`buckingham`）：  
   在 $`r \ge r_{\min}`$ 区间为标准 Buckingham 势：

```math
V_{\text{Buck}}(r) = A e^{-Br} - \frac{C}{r^6}, \qquad F_{\text{Buck}}(r) = A B e^{-Br} - \frac{6C}{r^7}
```

   在正的保护半径 $r_{\min}$ 内，二次排斥墙使用 $F_0=\max(F_{\rm Buck}(r_{\min}),10)$。拼接处势能连续。当 $F_{\rm Buck}(r_{\min})\ge10$ 时，导数也连续。

```math
V_{\text{wall}}(r) = V_{\text{Buck}}(r_{\min}) + F_0(r_{\min} - r) + 250(r_{\min} - r)^2, \qquad F_{\text{wall}}(r) = F_0 + 500(r_{\min} - r)
```

7. **Harmonic Spring**（`harmonic`，在 $`r \lt r_{\text{cut}}`$ 或 $`r_{\text{cut}} \le 0`$ 时生效）：

```math
V_{\text{Harm}}(r) = \frac{1}{2}k(r - r_0)^2, \qquad F_{\text{Harm}}(r) = -k(r - r_0)
```

8. **Generalized Mie** $`(n, m)`$（`mie`，若 $`n, m \le 0`$ 或 $`|n - m| \lt 10^{-3}`$ 则回退为 $`(12, 6)`$ ）：

```math
C(n, m) = \frac{n}{n - m}\left(\frac{n}{m}\right)^{\frac{m}{n - m}}, \qquad V_{\text{Mie}}(r) = C\varepsilon\left[\left(\frac{\sigma}{r}\right)^n - \left(\frac{\sigma}{r}\right)^m\right], \qquad F_{\text{Mie}}(r) = \frac{C\varepsilon}{r}\left[n\left(\frac{\sigma}{r}\right)^n - m\left(\frac{\sigma}{r}\right)^m\right]
```

9. **Gaussian Core / Well**（`gaussian`）：

```math
V_{\text{Gauss}}(r) = A \exp\left(-\frac{(r - r_0)^2}{2\sigma^2}\right), \qquad F_{\text{Gauss}}(r) = A \frac{r - r_0}{\sigma^2} \exp\left(-\frac{(r - r_0)^2}{2\sigma^2}\right)
```

### 3. 真三体角势 Stillinger–Weber（`stillinger_weber`）

在截断半径 $`r_{\text{cut}} = a\sigma`$ 内，Stillinger–Weber 同时累加两体项 $`V_2(r)`$ 与顶点 $`i`$ – 邻臂 $`(j, k)`$ 的三体角项 $`V_3(\mathbf{u}, \mathbf{v})`$ （其中 $`\mathbf{u} = \mathbf{x}_j - \mathbf{x}_i`$ 、 $`\mathbf{v} = \mathbf{x}_k - \mathbf{x}_i`$ 、 $`\cos\theta_{jik} = \hat{\mathbf{u}}\cdot\hat{\mathbf{v}}`$ ）：

```math
V_2(r) = \varepsilon A \left[B\left(\frac{r}{\sigma}\right)^{-p} - \left(\frac{r}{\sigma}\right)^{-q}\right]\exp\left(\frac{\sigma}{r - a\sigma}\right)
```

```math
V_3(\mathbf{u}, \mathbf{v}) = \varepsilon \lambda \exp\left(\frac{\gamma\sigma}{r_{ij} - a\sigma} + \frac{\gamma\sigma}{r_{ik} - a\sigma}\right)\left(\cos\theta_{jik} - \cos\theta_0\right)^2
```

设 $`c=\hat{\mathbf u}\cdot\hat{\mathbf v}`$，$`r_u=\lVert\mathbf u\rVert`$，$`r_c=a\sigma`$，并把 $`V_3`$ 写成 $`C(c-\cos\theta_0)^2`$。由 $`\nabla_{\mathbf u}c=(\hat{\mathbf v}-c\hat{\mathbf u})/r_u`$ 及乘积法则可得

```math
\nabla_{\mathbf u} V_3 =
- V_3\frac{\gamma\sigma}{(r_u-r_c)^2}\hat{\mathbf u}
+2C(c-\cos\theta_0)\frac{\hat{\mathbf v}-c\hat{\mathbf u}}{r_u}.
```

交换两条臂可得另一梯度。限幅前，顶点受力是两臂受力之和的相反数。维里为 $W_3=\mathbf u\cdot\mathbf F_j+\mathbf v\cdot\mathbf F_k$，每个粒子分得势能 $V_3/3$。使用一套全局参数可在两套后端得到同一模型。混合物种规则按前两个名称打包，因此无法为任意三元组独立设定参数。CPU 测试把力与有限差分梯度对照，并对特定 NVE 轨迹检验 0.3% 的漂移容差。[物理测试](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-core/tests/physics_and_yaml.rs)

### 4. 五种个体外力

1. **Gravity**（`gravity`）： $`\mathbf{F} = m\mathbf{g}`$ ， $`V = -m\mathbf{g}\cdot\mathbf{x}`$ （若仅指定标量 `force`，默认沿 $`Y`$ 轴作用以兼容上游 `ConstantForce`）。
2. **Electric Field**（`electric_field`）： $`\mathbf{F} = q_{\text{eff}}\mathbf{E}`$ ， $`V = -q_{\text{eff}}\mathbf{E}\cdot\mathbf{x}`$ ，其中当 $`|q| \gt 10^{-6}`$ 时 $`q_{\text{eff}} = q`$ ，否则取 $`1`$ 。
3. **磁场**（`magnetic_field`）施加 $\mathbf F=q_{\rm eff}(\mathbf v\times\mathbf B)$，记录的势能为零。连续运动方程中磁力不做功，显式时间步仍可能改变离散动能。
4. **Vortex**（`vortex`）：绕过中心 $`\mathbf{c}`$ 的 $`Z`$ 轴旋转，令 $`\mathbf{d}_{xy} = (x - c_x, y - c_y, 0)`$ 且 $`\rho = \sqrt{\max(\|\mathbf{d}_{xy}\|^2, 1)}`$ ：

```math
\mathbf{F}_{\text{vortex}} = s_{\text{tang}}\frac{(-d_y, d_x, 0)}{\rho} - s_{\text{inward}}\frac{\mathbf{d}_{xy}}{\rho}
```

5. **Harmonic Trap**（`harmonic_trap`）： $`\mathbf{F} = -k(\mathbf{x} - \mathbf{c})`$ ， $`V = \frac{1}{2}k\|\mathbf{x} - \mathbf{c}\|^2`$ （2D 模式下 $`z`$ 分量置零）。

### 5. 积分器与控温器

取 $`k_B=1`$，$`d\in\{2,3\}`$。`targetVelocity` 在 Berendsen 控温中指不按质量加权的目标均方速率。BAOAB 和 Nosé–Hoover 用同一参数定义温度 $`T_*=\texttt{targetVelocity}/d`$。在此温度下，质量为 $`m`$ 的物种的理论均方速率为 $`dT_*/m`$。

- **`VelocityVerlet`** 依次执行半步速度更新、整步位置更新，再用新位置的力完成第二个半步速度更新。在力为仅依赖位置的保守力且数值保护未触发时，这就是标准的二阶辛积分。
- **`Langevin` (BAOAB)**：按 $`\text{B}(\Delta t/2) \to \text{A}(\Delta t/2) \to \text{O} \to \text{A}(\Delta t/2) \to \text{B}(\Delta t/2)`$ 分裂，其中 O 步执行精确 Ornstein–Uhlenbeck 随机更新：

```math
c_1 = e^{-\mathrm{clamp}(\gamma \Delta t,0,40)}, \qquad \mathbf{v} \leftarrow c_1\mathbf{v} + \sqrt{(1 - c_1^2)\frac{T_*}{m}}\,\boldsymbol{\eta}, \qquad \boldsymbol{\eta} \sim \mathcal{N}(0, I_d)
```

- **`Minimize`** 沿 $\Delta t\mathbf F/m$ 更新位置，将位移模长限制为 $\min(v_{\max}\Delta t,\texttt{minGridSize}/4)$，并令 $\mathbf v=\mathbf 0$。
- **控温器**（在 `VelocityVerlet` 下生效）：
  - **Berendsen**：

```math
\lambda = \sqrt{\max\left(1 + \Delta t \cdot s_{\text{couple}}\left(\frac{v_{\text{target}}^2}{\max(\langle v^2 \rangle, 0.1)} - 1\right),\, 0.01\right)}, \qquad \mathbf{v} \leftarrow \lambda\mathbf{v}
```

  - **Nose–Hoover**：

```math
Q = \max\left(d N \max(T_*, 0.05)\cdot 10,\, 1\right), \qquad \dot{\xi} = \frac{2K - d N T_*}{Q}, \qquad \xi \leftarrow \mathrm{clamp}(\xi + \Delta t\,\dot{\xi}, -10, 10)
```

```math
\mathbf{v} \leftarrow \exp\left(\mathrm{clamp}(-\xi\Delta t, -0.5, 0.5)\right)\mathbf{v}
```

  - **Langevin**：在 Verlet 步末施加 OU 速度控温更新。

粒子对反应的能垒与相对运动动能比较。令约化质量 $\mu=(1/m_i+1/m_j)^{-1}$，则 $K_{\rm rel}=\mu\lVert\mathbf v_i-\mathbf v_j\rVert^2/2$。回归测试令质量分别为 2 和 8 的粒子在反应范围内以相对速率 2 运动。能垒为 2 时能反应，能垒为 4 时物种保持原样，与 $K_{\rm rel}=3.2$ 一致。[CPU 回归测试](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-core/tests/physics_and_yaml.rs#L2179)

### 6. 统计物理与结构分析

- **热力学与维里压强**（[thermo.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/thermo.rs)）：

```math
K = \frac{1}{2}\sum_{i=1}^N m_i \|\mathbf{v}_i\|^2, \qquad T = \frac{2K}{d N}, \qquad P = \frac{2K + W}{d V}
```

  这里的 $W$ 为粒子对和角势的维里，未计入壁面应力或外场贡献。自由度取 $dN$，保留质心运动贡献。

- **麦克斯韦–玻尔兹曼速率分布**（[velocity.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/velocity.rs)）：对质量为 $`m_s`$ 的物种（ $`T_{\text{eff}} = T / m_s`$ ）：

```math
f_{\text{2D}}(v) = \frac{v}{T_{\text{eff}}} \exp\left(-\frac{v^2}{2 T_{\text{eff}}}\right), \qquad f_{\text{3D}}(v) = \sqrt{\frac{2}{\pi}}\frac{v^2}{T_{\text{eff}}^{3/2}} \exp\left(-\frac{v^2}{2 T_{\text{eff}}}\right)
```

- **径向分布函数 $`g(r)`$**（[rdf.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/rdf.rs)）：基于 MIC 空间网格直方图，按精确 2D 圆环 $`2\pi r_{\text{mid}}\Delta r`$ 或 3D 球壳 $`\frac{4}{3}\pi(r_{\text{hi}}^3 - r_{\text{lo}}^3)`$ 体积归一化（当 $`N \gt 8,000`$ 时均匀采样 `8,000` 个参考中心）。 归一化时把有向粒子对计数除以参考中心数、整体数密度和壳体测度三者的乘积。对周期盒，半径不超过最短边的一半时壳完整，非周期盒没有边缘校正。
- **均方位移与扩散系数**（[msd.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/msd.rs)）：按持久 `orig_id` 追踪连续未包裹位移：

```math
\mathrm{MSD}(t) = \frac{1}{N}\sum_{i=1}^N \|\mathbf{x}_i^{\text{unwrapped}}(t) - \mathbf{x}_i^{\text{unwrapped}}(t_0)\|^2, \qquad D_{\rm ratio}(t) = \frac{\mathrm{MSD}(t)}{2 d (t - t_0)}
```

- **取向序参量**（[order.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/order.rs)）：自动估算第一配位壳截断半径 $`r_c = 1.30 \cdot \mathrm{median}(d_{\min})`$ ：

```math
\psi_m(i) = \left|\frac{1}{N_b(i)}\sum_{j \in \mathcal{N}(i)} e^{i m \theta_{ij}}\right| \;(m \in \{4,6\}), \qquad q_l(i) = \sqrt{\frac{4\pi}{2l+1}\sum_{m=-l}^{l}\left|\frac{1}{N_b(i)}\sum_{j \in \mathcal{N}(i)} Y_{lm}(\hat{\mathbf{r}}_{ij})\right|^2} \;(l \in \{4,6\})
```

- **相关样本与漂移**。对相邻样本递归地两两平均，在满足块数条件的各层中取最大的标准误，并以独立样本公式给出的标准误为下限。统计低效因子为 $`(\mathrm{SEM}/\mathrm{SEM}_{\rm naive})^2`$。最小二乘斜率超过经验误差 $`\mathrm{SEM}\sqrt{12}/\Delta t_{\rm span}`$ 的三倍时标记漂移。默认丢弃开头 20% 的有限值样本。[统计实现](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/stats.rs)
- **由涨落求热容**。第一式来自正则系综平均能量对温度的导数，第二式来自微正则 Lebowitz–Percus–Verlet 动能涨落关系。解读估计值时要满足相应系综假设。导出会标记 Berendsen 控温、退火、最小化和零摩擦 Langevin 等配置。

```math
\frac{C_V}{N k_B}\Big|_{NVT} = \frac{\langle \delta E^2 \rangle}{N k_B^2 T^2}, \qquad \frac{C_V}{N k_B}\Big|_{NVE} = \frac{d/2}{1 - \dfrac{2\langle \delta K^2 \rangle}{d N k_B^2 T^2}}
```

- **由 MSD 斜率求扩散系数**：在长时间线性段拟合 $`\mathrm{MSD} = 2dDt`$`（跳过弹道段），给出 `$`R^2`$` 与反常指数 `$`\alpha`$`（`$`\mathrm{MSD} \propto t^\alpha`$：≈2 弹道、1 扩散、<1 笼蔽）。
- **配位壳、配位数与结构因子**：$`g(r)`$ 的第一峰与第一谷、配位数 $`n_c = 4\pi\rho\int_0^{r_{\min}} g(r) r^2\,dr`$（2D 为 $`2\pi\rho\int g\,r\,dr`$），以及由 $`g(r)`$ 经 Lorch 窗傅里叶变换得到的 $`S(q)`$ 和主峰 $`q^*`$。

```math
S_{\text{3D}}(q) = 1 + 4\pi\rho\int_0^{R} r^2\,[g(r)-1]\,\frac{\sin qr}{qr}\,w(r)\,dr, \qquad S_{\text{2D}}(q) = 1 + 2\pi\rho\int_0^{R} r\,[g(r)-1]\,J_0(qr)\,w(r)\,dr
```

- **密度剖面**：沿 $`x`$ / $`y`$ / $`z`$ 分层统计各物种数密度，并给出分离度（0 为均匀混合，1 为完全分相）。全局 $`\psi_6`$ / $`q_6`$ 的时间序列可用于跟踪退火过程中取向有序度的变化。汇总 JSON 中的 `density_profile` 和 `order_history` 分别记录密度剖面和有序度摘要。添加 `--include-curves` 可在 `curves` 中导出采样值。
- **通用 DBSCAN 聚类**（[clustering.rs](https://github.com/FelixJiashengFu/particle-rust/blob/v0.4.0/crates/hive-analytics/src/clustering.rs)）：MIC 空间网格加速的 DBSCAN，支持 `species_filter: None`（全物种）或指定物种，返回按簇大小降序编号（`0` 为最大簇，`-1` 为噪声）以及簇尺寸直方图。

---

## 从源码构建

### 环境要求
- **Rust 工具链**：**Rust 1.95+**（由 `eframe`/`egui 0.38` 与 `egui_plot 0.39` 依赖要求；本版在 `rustc 1.100.1` 上构建），需包含 `rustfmt` 与 `clippy`。
- **GPU**：支持 Vulkan、DirectX 12 或 Metal 的显卡（用于 `hive-gpu` 与图形界面；`hive-core` 与 `hive-analytics` 亦可在无 GPU 环境中独立编译与运行）。
- **Linux 桌面编译依赖（Ubuntu / Debian）**：
  ```bash
  sudo apt-get update && sudo apt-get install -y --no-install-recommends \
    pkg-config libfontconfig1-dev libwayland-dev libxkbcommon-dev libxkbcommon-x11-0 \
    libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev
  ```

### 编译与测试

```bash
git clone https://github.com/FelixJiashengFu/particle-rust.git
cd particle-rust

# 编译发行版二进制文件
cargo build --locked --release -p hive-app

# 运行全工作区测试（hive-gpu 集成测试需要 GPU 适配器；Mesa lavapipe 亦可：
# sudo apt-get install mesa-vulkan-drivers）
cargo test --locked --workspace

# 无需 GPU、CI 在 Linux/Windows/macOS 均运行的检查：WGSL 着色器校验与全部 hive-gpu CPU 单元测试
cargo test -p hive-gpu --test wgsl_validation
cargo test -p hive-gpu --lib

# GPU 集成测试套件（CI 在 Ubuntu 24.04 上通过 Mesa lavapipe 运行）
cargo test -p hive-gpu --test gpu_parity_and_render --test glass_compositor --test prefix_sum
```

---

## CLI 与 GUI 使用指南

### 1. 交互式科学工作室 (GUI)

```bash
# 默认启动（打开 01_morse_liquids 预设）
./target/release/particle-hive-rs

# 启动时直接加载指定预设或外部 YAML 文件
./target/release/particle-hive-rs gui --preset 21_graphene
./target/release/particle-hive-rs path/to/config.yml

# 指定本次会话的界面语言，省略时使用英文
./target/release/particle-hive-rs gui --preset 21_graphene --lang zh
./target/release/particle-hive-rs gui --preset 21_graphene --lang en
./target/release/particle-hive-rs gui --preset 21_graphene --lang uk
./target/release/particle-hive-rs gui --preset 21_graphene --lang fr
./target/release/particle-hive-rs gui --preset 21_graphene --lang de

# 自动化截图并优雅退出（用于无人工值守 / QA 验收）
./target/release/particle-hive-rs gui --preset 21_graphene --exit-after-frames 20 --screenshot studio.png

# 忽略（并保留）之前会话保存的界面偏好
./target/release/particle-hive-rs gui --fresh

# 指定主题与面板布局启动（`particle-hive-rs themes` 列出 30 款主题）
./target/release/particle-hive-rs gui --theme rice_paper --layout bottom-drawer
```

**快捷键与视口交互**（在工作室中按 `F1` 即可查看）：
- `Space` 运行 / 暂停 · `.` 单步 · `R` 重置 · `Esc` 取消选中或关闭浮层。
- `1`–`8` 切换工具（`1` Orbit、`2` Inspect、`3` Attract、`4` Repel、`5` Vortex、`6` Heat、`7` Freeze、`8` Spawn），也可在玻璃工具栏上点选。
- `Ctrl/⌘ K` 命令面板——中英文模糊搜索预设、工具、着色模式与各项操作。
- `F` 将相机取景到面板之间的空白区域 · `A` 自动旋转（转台） · `G` 相机跟随选中粒子 · `[` / `]` 隐藏或显示工作台 / 检视器 · `T` 切换浅色 / 深色面板。
- `Ctrl/⌘ O` 打开 YAML · `Ctrl/⌘ S` 保存 YAML · `Ctrl/⌘ Shift S` 保存含玻璃界面的整窗截图。
- **触控板**：在支持原生手势的设备上，双指滑动平移、捏合缩放、扭转可在屏幕平面内旋转。选「视角」后按下并拖动，可从不同角度查看三维模型。
- **鼠标**：中键拖动或 Shift 加左键拖动平移；Alt（Mac 上为 Option）加左键上下拖动缩放；Shift 和 Alt 加左键左右拖动可在屏幕平面内旋转。滚轮缩放，使用笔刷时调整半径。右键拖动平移，使用三维笔刷时改为环绕。
- **YAML 编辑器**：「清空」清除草稿，方便粘贴新配置；「还原」找回当前配置。点击「热重载」可应用有效草稿。
- **面板**可停靠到任意边缘或悬浮：拖动顶端把手（双击在悬浮与停靠间切换，右键弹出菜单），拖动同侧两面板间的分隔条，从朝向场景的一边调整大小，把面板甩向边缘即收起、拉动边缘小标签即展开。顶栏 ▦ 按钮提供预设布局与工具栏位置。布局、主题、颜色与玻璃设置在会话之间自动保存（`--fresh` 忽略）。
- **主题**：顶栏 ◐ 按钮打开“外观”页——30 款主题色卡（可按分组筛选）、8 种强调色、浅色 / 深色面板、纹理与柔光强度、可自定义三段渐变与 13 种图案的背景，以及玻璃参数。
- **录制**：点击 Dock 中的 ● 按钮，将场景 PNG 帧序列写入所选文件夹；可用 `ffmpeg -framerate 30 -i frame_%05d.png -vf "pad=ceil(iw/2)*2:ceil(ih/2)*2" -pix_fmt yuv420p out.mp4` 合成视频。
- **拖拽热加载**：将任意 `.yml` / `.yaml` 文件拖入窗口即可立即加载。
- **界面语言**。用顶部按钮在 English、中文、Українська、Français 和 Deutsch 之间切换。重新启动时恢复英文，主题和布局照常保存。

### 2. 无头命令行模式 (CLI)

```bash
# 列出当前构建的全部内置预设
particle-hive-rs presets

# 校验 YAML 配置文件（兼容 0ffz/particle-hive 配置、UTF-8 BOM 与中文注释）
particle-hive-rs validate presets/*.yml custom.yml

# 无头运行并导出 Extended XYZ (OVITO)、热力学 CSV、汇总 JSON 与最终 PNG
particle-hive-rs run presets/18_oled_host_guest.yml \
  --steps 1500 --backend gpu --seed 42 \
  --out-xyz oled.xyz --xyz-every 100 \
  --out-csv thermo.csv --out-json summary.json \
  --render-png oled.png --width 1440 --height 900

# 渲染高分辨率 PNG（支持自定义着色模式与科学色表）
particle-hive-rs render --preset 07_ionic_nacl_crystal \
  --steps 1500 --bonds --color-mode type --colormap inferno \
  --width 1440 --height 900 --out nacl.png

# 以任一主题的背景渲染
particle-hive-rs render --preset 07_ionic_nacl_crystal --steps 1500 --theme starry_sky --out nacl_stars.png

# 列出 30 款主题
particle-hive-rs themes

# 运行 GPU vs CPU 性能基准测试
particle-hive-rs bench --counts 1000,10000,50000,100000 --steps 300 --backend gpu
particle-hive-rs bench --counts 1000,10000 --steps 100 --backend cpu
```

---

## 27 个内置科学预设

| ID | 维度 | 默认 $`N`$ | 物理机制与亮点 |
| --- | :---: | ---: | --- |
| `01_morse_liquids` | 2D | 2,048 | 配体–单体双组分 Morse 液体混合 + `!param` 实时滑块 + 成键渲染 |
| `05_tersoff_covalent` | 2D | 800 | 键序简化 Tersoff 共价网络，支持 $`\beta, n, A, B`$ 实时调参 |
| `06_stillinger_weber_3d` | 3D | 512 | 真三体角势 Stillinger–Weber 驱动 3D 四面体网络自组装 |
| `07_ionic_nacl_crystal` | 3D | 512 | Na⁺/Cl⁻ 离子 WCA 硬核 + 屏蔽 Yukawa 静电结晶 + 发光键 |
| `08_gravity_sedimentation` | 2D | 1,500 | 软墙盒子内重/轻双物种在向下重力下的沉降分层 (`BAOAB`) |
| `09_catalytic_reaction` | 2D | 900 | 临近催化反应 `A + C → B + C` 与自发 `B → A` 再生循环 |
| `10_benchmark_100k` | 2D | 100,000 | 10 万粒子氩 Morse 流体 GPU 空间哈希高吞吐基准 |
| [11_ionic_film](presets/11_ionic_film.yml) | 2D | 288 | 离子薄膜冷却时先成链，再形成局部方形有序畴。 |
| [12_silicon_cycle](presets/12_silicon_cycle.yml) | 3D | 512 | 对 Stillinger–Weber 硅网络升温、淬冷，比较局部四面体有序度。 |
| [13_colloid_demixing](presets/13_colloid_demixing.yml) | 2D | 512 | 观察二元胶体分相，追踪同类畴和局部六重有序。 |
| [14_argon_film](presets/14_argon_film.yml) | 2D | 1,024 | 比较类氩薄膜冷却成团和复热分散时的近邻数。 |
| [15_electrolyte_dilute](presets/15_electrolyte_dilute.yml) | 3D | 512 | 在较低盐占比下测量阳离子周围的阴离子及溶剂近邻数。 |
| [16_electrolyte_concentrated](presets/16_electrolyte_concentrated.yml) | 3D | 512 | 保持盒子和热浴不变，提高盐占比后重复同一配位实验。 |
| [17_dynamic_ion_traps](presets/17_dynamic_ion_traps.yml) | 2D | 96 | 改变结合强度，比较示踪离子与可动位点的接触比例和给定时间间隔内的位移。 |
| [18_oled_host_guest](presets/18_oled_host_guest.yml) | 3D | 216 | 调节主体与客体之间的亲和力，观察 16 个客体周围的近邻。 |
| [19_oled_bilayer_interface](presets/19_oled_bilayer_interface.yml) | 3D | 240 | 用沿 y 方向的反向制备力，让 120 个 HTL 粒子和 120 个 ETL 粒子形成界面。 |
| [20_oled_emitter_aggregation](presets/20_oled_emitter_aggregation.yml) | 2D | 256 | 保持发光体粒子数占比为 25%，比较不同吸引强度下的发光体接触。 |
| [21_graphene](presets/21_graphene.yml) | 2D | 392 | 调节蜂窝碳网的键角强度，观察六元环形变。 |
| [22_mos2](presets/22_mos2.yml) | 3D | 300 | 旋转观察夹住钼原子面的两层硫原子。 |
| [23_cspbbr3](presets/23_cspbbr3.yml) | 3D | 320 | 在共顶点的 PbBr₆ 八面体骨架中调节 Cs–Br 刚度。 |
| [24_cantor_alloy](presets/24_cantor_alloy.yml) | 3D | 500 | 在等原子比的五元面心立方固溶体中比较 Cr–Ni 间距。 |
| [25_cof_pores](presets/25_cof_pores.yml) | 2D | 256 | 观察橙色客体在方孔内运动，比较不同亲和力下的接触数。 |
| [26_kagome](presets/26_kagome.yml) | 2D | 300 | 调节弹簧刚度，比较共顶点三角形的边长波动。 |
| [27_hbn_sheet](presets/27_hbn_sheet.yml) | 2D | 336 | 调节交替硼氮蜂窝晶格的 B–N 刚度。 |
| [28_diamond](presets/28_diamond.yml) | 3D | 512 | 测量四面体碳网键角及偏离四配位的比例。 |
| [29_fluorite](presets/29_fluorite.yml) | 3D | 324 | 切换中心物种，比较 Ca 的八配位和 F 的四配位。 |
| [30_nial_b2](presets/30_nial_b2.yml) | 3D | 432 | 比较镍子晶格和全部位点的倒空间截面。 |

---

## YAML 配置指南（`!param`、退火、反应与成键）

`particle-hive-rs` 支持以下 `0ffz/particle-hive` YAML 约定（同时支持 `interactions -> force -> pair` 与 `interactions -> pair -> force` 两种嵌套写法、`coulomb` 别名、十六进制颜色以及 UTF-8 BOM / 中文注释），并扩展支持多阶段退火、双分子反应与动态成键规则：

```yaml
# 支持 UTF-8 BOM 与中文注释 / Supports UTF-8 BOM & multilingual comments
name: "自定义反应晶体 (Custom Reactive Crystal)"
simulation:
  count: 512
  minGridSize: 10.0
  dT: 0.0025
  conversionRate: 50
  maxVelocity: 10.0
  maxForce: 5000.0
  targetVelocity: !param;min=0.5;max=14.0 4.2   # 自动在 Live Params 中生成滑块
  targetVelocityStrength: 3.0
  threeDimensions: false
  boundary: periodic         # periodic | softWall | reflect
  integrator: velocityVerlet # velocityVerlet | langevin | minimize
  thermostat: berendsen      # none | berendsen | langevin | noseHoover
  size: { width: 80, height: 80, depth: 80 }

particles:
  A: { color: "ff4444", radius: 1.3, distribution: 1, mass: 1.0, charge: 1.0 }
  B:
    color: "4499ff"
    radius: 1.3
    distribution: 1
    convertTo: { type: A, chance: 0.01 }

interactions:
  morse:
    A-B: { De: !param;min=1.0;max=30.0 10.0, a: 8.0, re: 2.65 }
  gravity:
    global: { fx: 0.0, fy: -0.05, fz: 0.0 }

annealing:
  - name: "降温结晶 / Cool to Ordered Phase"
    duration_steps: 650
    start_target_v2: 8.0
    end_target_v2: 2.6
    strength: 3.5

reactions:
  - reactants: ["A", "A"]
    products: ["A", "B"]
    cutoff: 3.2
    probability: 0.5
    energy_barrier: 0.0

bond_rules:
  - pair: "A-B"
    cutoff: 3.05
    style: solid             # solid | dashed | glow
    color: "#94a3b8"
    radius: 0.22
```

---

## v0.3.0 更新说明

**液态玻璃界面。** `hive-gpu` 新增 `GlassCompositor`（`glass.rs`、`shaders/glass.wgsl`、`shaders/glass_downsample.wgsl`）：先把场景复制进 8 级 mip 链，再在 `egui_wgpu` 绘制回调中以一次实例化绘制画出本帧全部玻璃（最多 32 个圆角矩形），位于所有 egui 图层之下。着色流程沿用 Liquid Glass UI 的 `engine.ts`：圆角矩形 SDF、斜面高度场与法线、边缘弯折与 RGB 色散、中心放大、32 采样黄金角磨砂、顶部反射、三层内阴影、棚拍式边缘光与菲涅尔、暖色焦散、边缘描线、边缘映射周围画面、双层投影与按压高光。文字与控件仍由 egui 绘制在玻璃之上，保持清晰。弹簧参数取自该组件库（`slide` ω 14 ζ 0.75，`hoverX` ω 17 ζ 0.42）。

**新功能。** 命令面板（`Ctrl/⌘ K`）· 快捷键一览（`F1`）· 玻璃通知取代状态胶囊 · 透镜标签页与玻璃工具栏（附画刷浮层）· 带“跟随”按钮的粒子检视卡片 · 相机自动旋转（`A`）、跟随粒子（`G`），预设视角平滑过渡并自动取景到空白区域 · 实时色标图例（“物种类型”模式下列出物种，其余模式显示真实数据范围）及“锁定色标范围” · 可编辑颜色的渐变场景背景（亦可 `render --backdrop gradient`）· PNG 帧序列录制 · 状态栏 NVE 能量漂移读数 · 可调宽侧栏卡片 · 界面偏好跨会话保存（`--fresh` 忽略）· 玻璃设置：磨砂、着色浓度、折射、边缘映射、磨砂采样数、降低透明度、减弱动态效果 · 新快捷键 `Ctrl/⌘ O`、`Ctrl/⌘ S`、`Ctrl/⌘ Shift S`、`F`、`[`、`]`。

**主题、停靠与统计。** `hive-gpu` 的背景通道新增 `SceneBackground::Styled`：三段渐变、柔光与 13 种程序化图案（网格、亚麻、纸纹、大理石、木纹、水磨石、炭笔、星空、烛光、雨痕、薄雾、落日、留白），并加抖动去色带。`hive-app` 新增 30 款主题（`ui/themes.rs`）及运行时读取的浅色 / 深色调色板、随主题着色的玻璃材质、外观页（`ui/appearance_tab.rs`）、停靠几何与交互（`ui/panels.rs`：四边停靠或悬浮、同侧分屏、边缘调整、落点预览、甩动收起、边缘标签、预设布局），以及空闲区域之间的相机重取景（`Camera3D::reframe_region`）。`hive-analytics` 新增 `stats.rs`：块平均标准误差、漂移检验、热容、MSD 拟合与反常指数、`g(r)` 配位壳与配位数、`S(q)`、密度剖面与分离度。分析页新增统计摘要卡片（可复制为 Markdown 表格）、拟合线与配位壳标记、`S(q)`、密度剖面、$`\psi_6`$/$`q_6`$ 时间曲线与快速跳转标签。命令行：`gui --theme / --layout`、`render --theme`、`themes`。

**问题修复。**
- *Linux 安装包需要 glibc 2.43*（由最新的构建机编译），在 Ubuntu 24.04 LTS 等当前主流发行版上无法启动；现改在 Ubuntu 24.04 上编译（glibc ≥ 2.39），发布工作流会自动检查这一要求。
- *`--fresh` 并不“干净”：* 即使加了 `--fresh`，eframe 仍会恢复 egui 自身保存的记忆（滚动位置、弹出层），自动化运行还会覆盖它；现在全新与自动化会话既不读取也不写入。
- *导出的场景 PNG 与录制帧偏离中心：* 相机取景在面板留出的空白区域内，而没有面板的图片并不需要这样；导出时现在会重新居中。
- *短历史中启动瞬变仍压扁热力学曲线*（瞬变样本超过 2% 时）；稳健纵轴现在在前 1/4 样本远离其余样本时将其忽略。
- *GPU 回读失败会直接崩溃*（例如设备丢失后）；现在记录日志，生成粒子时若扩容回读失败则跳过，而不是丢失全部粒子。
- *初始重叠：* 初始化器的防重叠检查只用了新粒子自身的半径，小粒子可能生成在先前放置的大粒子内部；现改用两者中较大的半径（回归测试 `hive-core/tests/init_overlap.rs`）。因此相同随机种子得到的初始构型与 v0.2 不同。
- *逐帧 GPU 阻塞：* 选中粒子后，渲染器为画选中圆环每帧回读整个粒子缓冲；现在光环由球体着色器在 GPU 上直接绘制，轨迹快照仅在步数变化时回读，检视卡片以 20 Hz 轮询而非每帧回读。
- *热力学曲线被首个样本压扁：* 随机初始构型中的粒子重叠可能产生很大的势能尖峰，导致之后的曲线全被压平；现在纵轴忽略此类启动尖峰（可关闭）。
- *检视卡片序参量：* 之前按快照下标查询旧快照上计算的序参量，生成新粒子后会错位；现改为按 `orig_id` 查询。
- *色标图例：* 之前始终显示 `min (0.0) / max (1.0)`；现显示实时数据范围（“物种类型”模式下显示物种列表）。
- *重置：* 重置时同步刷新速率直方图与序参量，暂停状态下重置不再显示过期分布。
- *空格键：* 按钮获得键盘焦点时不再重复切换播放状态。
- CI 新增无需 GPU 的着色器校验（naga）与玻璃/相机单元测试。

---

## 开源许可与致敬

- OpenAI Codex 参与了 v0.4.0 的乌克兰语本地化、中文楷体集成、模拟引擎修复及中英文使用说明书编写。[贡献记录 PR #64](https://github.com/FelixJiashengFu/particle-rust/pull/64)
- 本项目基于 **MIT License** 开源，详见 [LICENSE](LICENSE)（Copyright © 2026 FelixJiashengFu）。
- 液态玻璃着色移植自 Bilal Abdullah Gürşen 的 [Liquid Glass UI](https://github.com/bilalgursen/liquid-glass)（MIT，[文档](https://liquidglass.onemorethink.dev/docs)），详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 致敬 [0ffz/particle-hive](https://github.com/0ffz/particle-hive) 开创性的 YAML 驱动力场沙盒架构与丰富物理场景生态；本项目在支持上述 YAML 写法的基础上，使用纯 Rust、`wgpu 30`、`egui 0.38` 与多级 WGSL 计算管线对其物理引擎、真三体相互作用、3D 光线追踪渲染及科研统计分析进行了全面重构与拓展。
