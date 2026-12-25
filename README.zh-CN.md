# Particle/Dance

[English](README.md) · **简体中文** · [下载 v0.18.1](https://github.com/FelixJiashengFu/particle-rust/releases/tag/v0.18.1) · [中英文双语 PDF 使用手册](https://github.com/FelixJiashengFu/particle-rust/releases/latest/download/Particle-Dance-User-Guide.pdf) · [使用指南](docs/USER-GUIDE.zh-CN.md) · [技术参考](docs/REFERENCE.zh-CN.md)

Particle/Dance 是一款在本机运行的**分子动力学与电化学研究软件**。你可以在 GPU 上模拟粒子运动、回放轨迹，也可以直接在工作室的**能源实验室（Energy Lab）**里分析电解水制氢、电池容量衰减和电荷输运。

![GPU 模拟的四种微观结构，包括离子有序排列、硅网络、胶体分相和类氩团簇](docs/phase-gallery/images/cover-zh.webp)

**v0.18.1 支持更大规模的实验，结果更可靠**　`sweep` 可在中断后续算，可分到多台电脑，也可不断增加种子直到误差足够小。长时间运行可保存检查点。相同种子得到逐位相同的结果，在 CPU 上与线程数无关，在 GPU 上适用于同一块显卡。`run` 和 `sweep` 会指出发散或偏离设定温度的运行。[大规模实验](docs/STUDIES.md) · [发布说明](docs/release-notes/v0.18.1.md)

**恒压模拟与流体性质**　载入预设 **31 · 恒压流体**，拖动压强或温度，盒子会自动达到新的密度。`particle-dance fluid state` 测量密度、压缩率、热膨胀和热容，`particle-dance fluid viscosity` 测量剪切黏度和自扩散系数。两者都生成带标准误的离线双语报告。

![恒压下的 Lennard-Jones 流体、压强控件与密度曲线](docs/assets/fluid-zh.png)

密度与 NIST 参考数据相差不超过 0.2 %，三相点附近的黏度为 3.22 ± 0.08，文献值为 3.26 ± 0.03。[指南与验证](docs/FLUIDS.md) · [二维自由能图](docs/LANDSCAPE.md) · [一维 WHAM](docs/UMBRELLA.md) · [DeePMD 环己烷](docs/deepmd-cyclohexane.md)

## 从一份数据开始

[下载对应平台的压缩包](#下载与安装)，完整解压后打开程序。进入左侧**工作台 → 预设 → 能源实验室**，也可以按 **Ctrl + Shift + E**。macOS 快捷键为 **⇧⌘E**。四种模式都自带标明来源的合成示例，无需安装 Python。

1. **选数据。** 点击「导入 CSV」，或将一份 UTF-8 CSV 拖到工作区。展开「CSV 列名」可以查看所需字段。
2. **看曲线。** 核对单位与参数，修改后点击「开始分析」。可以单独查看一条曲线，也可以切换到「按条件汇总」比较重复实验。
3. **留记录。** 点击「导出报告」并选择保存位置。程序会新建目录，写入离线交互网页、CSV 表、完整 JSON 结果和 SHA-256 校验文件。点「返回工作室」可继续原来的模拟。

![能源实验室原生界面。四条合成电池曲线中，两条已触及 80% 阈值，另外两条在记录结束时仍高于阈值。](docs/energy-cases/studio-zh.png)

| 想研究的问题 | 数据模板 | 能得到什么 |
| --- | --- | --- |
| 相同电量下能收集到多少氢气？ | [电解水记录](tools/examples/energy/hydrogen.csv) | [理论与实测产量、表观法拉第效率、单位氢气直流电耗](docs/energy-hydrogen.md) |
| 哪个表面位点的氢吸附自由能最接近零？ | [外部计算能量](tools/examples/energy/her.csv) | [单个氢原子在 0 V vs RHE 下的吸附自由能及误差敏感性](docs/energy-her.md) |
| 电芯什么时候首次降到指定容量？ | [电池循环记录](tools/examples/energy/battery.csv) | [容量保持率、库仑效率、右删失、分组生存曲线和可选外推](docs/energy-battery.md) |
| 换一个拟合区间，输运结果还稳定吗？ | [电荷位移表](tools/examples/energy/transport.csv) | [约化单位下的集体项、自项与窗口敏感性](docs/energy-transport.md) |

## 案例一 · 电解水制取一公斤氢气需要多少电？

[Hodges 等人的论文表 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924184/#Tab2) 给出了毛细供液电解槽的四个稳态工作点。其中一个工作点的电压为 1.506 V，电流密度为 0.5 A/cm²，论文报告的电耗为 **40.4 kWh/kg H₂**。按法拉第效率 100% 复算，理想直流电耗为 **40.045 kWh/kg H₂**。

![四个工作点的理想直流电耗与论文表值逐一对照，复算结果比论文表值低 0.76% 至 0.88%。](docs/energy-cases/hydrogen-zh.png)

**在软件里复算。** 选择「电解水制氢」，导入[根据论文工作点重建的 CSV](docs/energy-cases/hodges-2022.csv)，串联槽数保持为 1，勾选「标记为合成数据」，点击「开始分析」。查看表格的 **kWh/kg (FE 100%)** 一列。

每生成一个 H₂ 分子需要两个电子。程序按氢气摩尔质量 2.01588 g/mol 计算，四个复算值比论文保留一位小数的表值低 0.76%–0.88%。把摩尔质量近似为 2.000 g/mol 后可复现表中舍入值，作者实际使用的常数仍无法据此确定。[查看逐点计算与假设](docs/energy-cases/README.md#hydrogen)

这份输入用恒定电压和电流重建了起止两个端点，缺少同步实测气量，因此收集氢量和表观法拉第效率留空。分析自己的设备时，请填写同一时间段、同一电堆的累计收集气量。直流电耗不包含辅助设备用电。

## 案例二 · 容量第一次降到 80%，电池就失效了吗？

B0005 的第一次放电容量为 1.85649 Ah。以该值的 80% 为阈值，电芯在第 **101** 次放电时首次越线，第 **103、104** 次又回到阈值以上。如果采用原研究的 1.4 Ah 终点，首次达到终点的记录则是第 **125** 次。报告寿命时，需要同时说明基准容量、阈值和判定方式。

![四只电芯分别在第 101、61、124 和 75 次放电时首次达到或低于初始容量的 80%，局部放大图显示 B0005 的短暂回升。](docs/energy-cases/battery-zh.png)

图中保留了 [NASA Ames 电池老化数据集](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets)四只电芯的 **636 次放电记录**，数据来自[固定版本的公开镜像](https://github.com/changyeon99/Battery-Data-Set/tree/5301bd7e469dc8a1320b55719629571f2c02b6fc)。各自以首次放电为基准。由于放电截止电压不同，不宜把四条曲线直接当作同一协议下的寿命排名。

**试试只使用早期数据。** 按[复算说明](docs/energy-cases/README.md#rebuild)生成 `battery.csv`，导入「电池循环寿命」。再单独保留 B0005 前 80 次放电，勾选「尝试线性外推与回测」。用前 60 次拟合、后 20 次回测，平均绝对误差为 **4.54 个百分点**。程序保留「右删失」状态，不输出外推圈数。这项回顾性核对只能验证计算流程。

## 从粒子模拟看离子输运

加载[稀盐预设 15](presets/15_electrolyte_dilute.yml)和[浓盐预设 16](presets/16_electrolyte_concentrated.yml)，先比较阳离子周围的溶剂与阴离子数量。导出未折回坐标，用 `trajectory charge-transport` 计算电荷位移，再将 CSV 导入「电荷输运」，改变起止时延并检查斜率。[模拟条件与复现命令](docs/ELECTROLYTE-PRESETS.md) · [拟合方法](docs/energy-transport.md)

短时斜率会受采样窗口和模型参数影响，不能直接换算成电池循环寿命。「析氢位点筛选」同样需要外部能量输入，仅凭吸附自由能无法给出反应速率。

## 下载与安装

| 平台 | 压缩包 | 启动入口 |
| --- | --- | --- |
| Windows x86-64 | [ZIP](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-windows-x86_64.zip) | `particle-dance.exe` |
| macOS Apple Silicon | [TAR.GZ](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-macos-aarch64.tar.gz) | `Particle-Dance.app` |
| macOS Intel | [TAR.GZ](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-macos-x86_64.tar.gz) | `Particle-Dance.app` |
| Linux x86-64 · glibc 2.39+ | [TAR.GZ](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/Particle-Dance-v0.18.1-linux-x86_64.tar.gz) | `./particle-dance` |

运行前请核对 [SHA-256 校验值](https://github.com/FelixJiashengFu/particle-rust/releases/download/v0.18.1/SHA256SUMS.txt)。Windows 程序未签名，macOS 应用使用临时签名，未经 Apple 公证。图形界面需要兼容的显卡和驱动，精简版 Ubuntu 桌面可能还需安装 `libxkbcommon-x11-0`。

## 用命令行复现

在解压目录执行，Windows 用户请把 `./particle-dance` 换成 `.\particle-dance.exe`。下列 `energy` 命令不需要图形界面、GPU 或 Python。每次分析请使用新的输出目录。

```sh
./particle-dance gui --energy battery --lang zh
./particle-dance energy hydrogen docs/energy-cases/hodges-2022.csv --cells 1 --synthetic --lang zh --out out/h2
./particle-dance energy battery tools/examples/energy/battery.csv --eol-pct 80 --lang zh --out out/cells
./particle-dance energy her tools/examples/energy/her.csv --lang zh --out out/sites
./particle-dance energy transport tools/examples/energy/transport.csv --start 1 --stop 4 --lang zh --out out/ions
```

从源码构建请运行 `cargo build --release --locked -p hive-app`，生成的二进制为 `target/release/particle-hive-rs`。[构建依赖](docs/REFERENCE.zh-CN.md#build) · [Python 分析与报告校验](docs/ENERGY.md) · [新版说明](docs/release-notes/v0.18.1.md)

## 更多模拟与分析工具

- **工作室**　[28 个内置预设](docs/REFERENCE.zh-CN.md#presets) · [模拟图集](docs/phase-gallery/README.md) · [快捷键](docs/REFERENCE.zh-CN.md#commands) · [YAML 示例](docs/REFERENCE.zh-CN.md#yaml)
- **模型检查**　[力场与公式](docs/REFERENCE.zh-CN.md#equations) · [采样诊断](docs/SAMPLING.md) · [散射](docs/SCATTERING.md) · [多种子实验与 OpenMM 复核](docs/RESEARCH.md)
- **大规模实验**　[断点续算、多台电脑、追加种子、按精度停止](docs/STUDIES.md)
- **流体**　[恒压、压缩率、黏度与扩散](docs/FLUIDS.md)
- **材料与分子**　[晶体缺陷](docs/MATERIALS-LAB.md) · [分子量子化学](docs/MOLECULAR-QM.md) · [周期性紧束缚](docs/PERIODIC-XTB.md) · [接触与返回](tools/CONTACTS.md)
- **自动化**　[只读科研 MCP](docs/RESEARCH-MCP.md) · [研究工具索引](docs/RESEARCH-ECOSYSTEM.md) · [完整技术参考](docs/REFERENCE.zh-CN.md)

仅限非商业用途，采用 [PolyForm Noncommercial 1.0.0 许可证](LICENSE) · [许可说明](docs/LICENSING.md) · [第三方声明](THIRD_PARTY_NOTICES.md) · [案例数据与来源](docs/energy-cases/README.md)
