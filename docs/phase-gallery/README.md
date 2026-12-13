# Thermal protocols, domains and local order · 热循环、团簇与局部有序

Follow each sequence from left to right. Every image has a matching particle snapshot. All four runs use periodic boundaries, velocity Verlet integration, a Berendsen thermostat and reduced model units. The ionic, silicon and colloid runs use seed 42. The argon-like film uses seed 37. [Measurements](measurements.csv) · [Model YAMLs](../../presets/) · [Particle coordinates and velocities](frames/)

每组三联图从左到右记录同一次模拟，画面和粒子快照逐帧对应。四组模拟均使用周期边界、速度 Verlet 积分、Berendsen 恒温器和模型约化单位。离子、硅和胶体使用随机种子 42，类氩薄膜使用 37。[测量数据](measurements.csv) · [模型 YAML](../../presets/) · [粒子坐标与速度](frames/)

## Ionic chains and square domains · 离子链与方形晶畴

![Ionic film: hot mixture, aggregation, ordered domains](images/ionic-film.webp)

288 sites (144 Na-like purple sites, 144 Cl-like green sites), box 90 × 62, dt=0.009. Screened Yukawa attraction between unlike sites and repulsion between like sites act alongside WCA cores. Cooling first makes chains, then a more connected network with locally square domains, defects and strands. The measurements track growing local square coordination in a 2D ionic analogue.

288 个位点（144 个紫色 Na 类位点、144 个绿色 Cl 类位点），盒子 90 × 62，dt=0.009。异类屏蔽 Yukawa 吸引、同类排斥和 WCA 短程核共同作用。降温先形成链，再形成含局部方形有序区域、缺陷和细链的网络。测量追踪二维离子类比模型中局部方形配位的增长。

| Stage / 阶段 | Step | Measured T / 实测温度 | Unlike contacts / 异类接触对 | Mean unlike coordination / 平均异类配位 | Local square sites / 局部方形位点 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hot mixture / 热混合物 | 500 | 12.13419248 | 123 | 0.854167 | 0.00% |
| Aggregation / 聚集 | 4,000 | 0.11809244 | 318 | 2.208333 | 0.35% |
| Ordered domains / 有序区域 | 50,000 | 0.11028572 | 476 | 3.305556 | 37.15% |

Count each unlike pair once when its minimum-image separation satisfies **r ≤ 2.7**. The mean unlike coordination is twice this count divided by the particle count. A site qualifies as square-ordered when it has exactly four unlike neighbors and the magnitude of the mean of exp(4iθ) over their directions is at least 0.8.

在最小镜像距离 **r ≤ 2.7** 内，每对异类粒子只计一次。平均异类配位数等于接触对数的两倍除以粒子总数。局部方形有序判据要求恰有四个异类近邻，且四条近邻方向上 exp(4iθ) 的均值模长至少为 0.8。

[Configuration / 配置](../../presets/11_ionic_film.yml) · [Three exact frames / 三帧精确坐标](frames/ionic-film.xyz.gz)

## Silicon through a thermal cycle · 硅的热循环

![Silicon: low-temperature network, heated state, quenched network](images/silicon-cycle.webp)

512 unit-mass Si-like particles, 22³ box, dt=0.003, with the three-body Stillinger–Weber potential. A low-temperature network is heated and then quenched. The hot frame has lower tetrahedral order and fewer four-neighbor sites. both measures rise after quenching. The quenched network retains defects.

512 个单位质量 Si 类粒子，22³ 盒子，dt=0.003，使用含三体项的 Stillinger–Weber 势。低温网络经升温后再淬冷。高温帧的四面体序和四配位比例较低，淬冷后两项回升，但网络仍有缺陷。

| Stage / 阶段 | Step | Measured T / 实测温度 | Potential energy/N / 每粒子势能 | Mean tetrahedral q / 平均四面体序 | Exactly four neighbors / 恰有四邻居 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Preheat network / 升温前网络 | 2,000 | 0.11144810 | −3.708843 | 0.692952 | 54.88% |
| After heating / 升温后 | 4,000 | 1.97506663 | −2.301492 | 0.435999 | 29.49% |
| Quenched network / 淬冷网络 | 6,000 | 0.04535334 | −3.843477 | 0.745597 | 58.79% |

Coordination counts neighbors at **r < 2.8**. For each site, take its four nearest neighbors and the six angles between their directions. The tetrahedral parameter is $q=1-\frac{3}{8}\sum_{j<k}(\cos\theta_{jk}+1/3)^2$. A regular tetrahedron gives q = 1. The table averages q over all sites.

配位数统计 **r < 2.8** 的邻居。计算四面体序参量 q 时，对每个位点取距离最近的四个邻居，代入六对邻居方向之间的夹角。正四面体的 q 等于 1。表中给出全部位点的 q 均值。

[Configuration / 配置](../../presets/12_silicon_cycle.yml) · [Three exact frames / 三帧精确坐标](frames/silicon-cycle.xyz.gz)

#### Which sites changed neighbors? · 哪些粒子更换了邻居？

From the repository root, use Python 3.10+ with NumPy 1.24+. No simulator build
is needed to reanalyze these frames. [Script](../../tools/silicon_order.py) ·
[Trajectory requirements](../../tools/CONTACTS.md)

Use `particle-hive-rs trajectory silicon-order` in the release binary or `python3 tools/silicon_order.py` with the same arguments.
发行版内置 Rust 实现，以下示例使用原生命令。Python 参考实现和测试可单独运行。

The native reader accepts up to 256 MiB of decompressed XYZ data and keeps the selected frames in memory.
原生读取器支持解压后最多 256 MiB 的 XYZ 数据，所选帧会保存在内存中。

```sh
particle-hive-rs trajectory silicon-order docs/phase-gallery/frames/silicon-cycle.xyz.gz
particle-hive-rs trajectory silicon-order docs/phase-gallery/frames/silicon-cycle.xyz.gz \
  --per-site > silicon-sites.csv
python3 -m unittest discover -s tools -p 'test_silicon_order.py'
```

The default summary reproduces the three mean q values and resolves sites below,
at and above four neighbors. In the quenched frame, 63 of 512 sites have fewer
than four neighbors, 301 have four and 148 have more. Thus the higher mean q
coexists with a substantial overcoordinated population.

With `--per-site`, join the CSV to the XYZ by Step and id. For each selected
atom, q uses the nearest four atoms of the same species regardless of cutoff.
Equal-distance ties use the lower id first. Compare `fourth_distance` with
`--cutoff` (default 2.8). The coordination and neighbor sets use a strict
distance less than the cutoff. `gained` and `lost` count differences from the
previous selected frame and are empty for the first. A pair can leave and return
between snapshots. These are changes in geometric membership, not reaction rates.
The Rust command searches neighboring periodic cells for sites within the cutoff.
If fewer than four neighbors lie inside the cutoff, it expands the search radius before falling back to a full scan.
The Python reference sorts distances in O(N² log N) time per frame.

在仓库根目录运行以上命令。淬火后，512 个位点中有 63 个欠配位、301 个四配位、
148 个过配位。四面体序升高时，过配位仍可能很常见。逐粒子模式按步数和粒子 ID
关联轨迹。四面体序始终取最近四个同种邻居，配位数仅计入距离严格小于截断值的邻居。
新增与丢失的邻居按相邻选中帧比较，无法识别两帧之间发生的短暂离开与返回。

## Demixing in a binary colloid · 二元胶体的分相

![Binary colloid: prepared mixture, growing domains, locally hexagonal domains](images/colloid-demixing.webp)

512 particles, equal A/B populations, 78 × 78 box, dt=0.003. Like species attract through Morse interactions, unlike species repel through WCA, and like-species WCA cores limit collapse. The cooling protocol grows same-color domains and local sixfold order.

512 粒子、等比例 A/B、78 × 78 盒子、dt=0.003。同类 Morse 吸引、异类 WCA 排斥，同类另有 WCA 短程核。降温使同色团簇长大、局部六角有序增强。

| Stage / 阶段 | Step | Measured T / 实测温度 | Unlike neighbor fraction / 异类邻居比例 | Local ψ6 / 局部六角序 | Qualified sites / 合格位点 | Largest same-species domain / 最大同类区域 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prepared mixture / 准备的混合初态 | 0 | 1.91080675 | 49.155% | 0.453837 | 63.28% | 25 |
| Growing domains / 团簇长大 | 2,000 | 1.98878984 | 12.669% | 0.678874 | 84.38% | 74 |
| Ordered domains / 有序团簇 | 12,000 | 0.19097159 | 0.927% | 0.963877 | 95.90% | 163 |

Use a fixed cutoff of **r < 3.6**. The unlike fraction is the share of unique neighbor pairs that are A–B. At each site with at least three neighbors, evaluate the magnitude of the mean of exp(6iθ) over all its neighbor directions. The table reports its average over qualifying sites and the fraction that qualify. Same-species domains are connected components after retaining only like-species contacts. The final local sixfold order is 0.964, while the global value is 0.369 because the domains have different orientations.

邻域统一取 **r < 3.6**。异类接触占比为 A–B 接触对占全部独立邻居对的比例。在至少有三个邻居的位点，对全部近邻方向计算 exp(6iθ) 的均值模长。表中列出合格位点占比及其局部六重序均值。只保留同类接触后，每个连通分量构成一个同类畴。末帧局部六重序为 0.964，全局值为 0.369，反映各畴取向不同。

[Configuration / 配置](../../presets/13_colloid_demixing.yml) · [Three exact frames / 三帧精确坐标](frames/colloid-demixing.xyz.gz)

## An argon-like film on cooling and reheating · 类氩薄膜的冷却与复热

![Argon analogue: hot, cold and reheated Lennard-Jones film](images/argon-film.webp)

1024 unit-mass particles, 64 × 64 box, dt=0.004, monatomic Lennard–Jones interactions (σ=ε=1). The temperature protocol includes a hot hold, a cooling ramp, a cold hold and reheating.

1024 个单位质量粒子、64 × 64 盒子、dt=0.004，单原子 Lennard–Jones 势（σ=ε=1）。协议依次为高温保温、降温及低温保温、复热及再次高温保温。冷帧配位上升、复热后下降，量化了约化二维模型的聚集与重新分散。

| Stage / 阶段 | Step | Measured T from pictured XYZ / 画面坐标实测温度 | Mean coordination r<1.45 / 平均配位 | Unique neighbor pairs / 独立邻居对 |
| --- | ---: | ---: | ---: | ---: |
| Hot / 高温 | 1,200 | 1.99606527 | 1.302734375 | 667 |
| Cold / 低温 | 9,500 | 0.08386987 | 4.248046875 | 2,175 |
| Reheated / 复热 | 13,100 | 1.99188307 | 1.437500000 | 736 |

Unique neighbor pairs satisfy **r < 1.45** under periodic minimum-image distances. The mean neighbor count is twice the number of pairs divided by 1,024. The cold film contains dense islands. On reheating, the mean count falls close to its initial value.

按周期边界下的最小镜像距离统计 **r < 1.45** 的独立邻居对。平均近邻数等于对数乘以二，再除以 1,024。冷却后形成致密团簇，复热后平均近邻数回落到接近初始值。

[Configuration / 配置](../../presets/14_argon_film.yml) · [Three exact frames / 三帧精确坐标](frames/argon-film.xyz.gz)

## Studio presentation / 工作室展示

![Fresh Studio with Starry Sky theme](images/studio-starry.webp)

![Fresh Studio with Sunset theme](images/studio-sunset.webp)

The Studio captures above show the ionic film under Starry Sky and silicon under Sunset. Each capture comes from a separate live session.

以上两张工作室截图分别展示星空背景的离子薄膜和落日背景的硅，均来自另行启动的实时模拟。

## Shared measurement and presentation methods / 统一测量与展示方法

For every frame, calculate kinetic temperature from the archived velocities and YAML masses as $T=\sum_i m_i|\mathbf{v}_i|^2/(dN)$ with $k_B=1$. Use d = 2 for the films and d = 3 for silicon. This follows the application's convention with all dN velocity components. The ionic masses are 1 and 1.5. The other models use unit masses. The thermostat targets mean squared speed.

每帧温度均由归档速度和 YAML 中的粒子质量计算。上式中薄膜取 d = 2，硅取 d = 3，采用程序的全部 dN 个速度分量。两类离子的质量分别是 1 和 1.5，其余模型均取单位质量。恒温器的控制目标是均方速率。

The CSV uses minimum-image distances, excludes self-pairs and records the cutoff comparison as `le` (≤) or `lt` (<). Fractions range from 0 to 1. Blank cells mark observables that do not apply to that model. The potential energy per particle is the mean of the per-particle values in the snapshot.

CSV 使用最小镜像距离并排除自配对。邻域边界记作 `le`（≤）或 `lt`（<），比例取 0 到 1。留空的指标不适用于该模型。表中每粒子势能取快照内全部粒子势能的均值。

On Apple M2 with Metal, the v0.4.0 release ran the ionic, silicon and colloid trajectories. Their selected states were replayed with the native renderer. For argon, a capture hook in the v0.4.0 source exported the current state immediately before rendering each selected step. Camera, scale, colors and bond settings stayed fixed within each sequence. Displayed bonds omit segments crossing a box boundary. Periodic neighbors still enter the measurements.

离子、硅与胶体轨迹由 v0.4.0 发行程序在 Apple M2 的 Metal 后端运行，再用原生渲染器重放选定帧。类氩模型在 v0.4.0 源码中加入了截图记录，每到选定步数即导出状态并渲染。同一序列内的视角、比例、颜色和连线设置固定。画面省略跨盒边界的连线，配位分析仍计入周期近邻。

Each model contributes a single finite trajectory. Floating-point accumulation on the GPU can change a fresh trajectory even with the same seed. The archived frames preserve the states used here. Locating an equilibrium phase boundary would require additional sampling over system sizes and thermodynamic conditions.

每个模型各取一条有限轨迹。GPU 浮点累加顺序可能使同种子的独立运行出现差异，归档帧保存了本文测量的实际状态。若要确定平衡相边界，还需在多个体系尺寸与热力学条件下采样。

## Run the protocols / 运行协议

The commands below assume this directory is the working directory and the release executable is on PATH. In PowerShell, use `particle-hive-rs.exe` and join each backslash-continued command onto one line.

以下命令从本目录运行，发行版可执行文件应位于 PATH 中。在 PowerShell 内可用 `particle-hive-rs.exe`，并将反斜杠续行的命令合并为一行。

```sh
particle-hive-rs validate ../../presets/11_ionic_film.yml ../../presets/12_silicon_cycle.yml \
  ../../presets/13_colloid_demixing.yml ../../presets/14_argon_film.yml

particle-hive-rs run ../../presets/11_ionic_film.yml --backend gpu --seed 42 --steps 50000 \
  --xyz-every 500 --thermo-every 500 --out-xyz ionic-run.xyz --out-csv ionic-run.csv

particle-hive-rs run ../../presets/12_silicon_cycle.yml --backend gpu --seed 42 --steps 6000 \
  --xyz-every 2000 --thermo-every 100 --out-xyz silicon-run.xyz --out-csv silicon-run.csv

particle-hive-rs run ../../presets/13_colloid_demixing.yml --backend gpu --seed 42 --steps 12000 \
  --xyz-every 1000 --thermo-every 100 --out-xyz colloid-run.xyz --out-csv colloid-run.csv

particle-hive-rs run ../../presets/14_argon_film.yml --backend gpu --seed 37 --steps 13100 \
  --xyz-every 100 --thermo-every 100 --out-xyz argon-run.xyz --out-csv argon-run.csv

# Fresh interface demonstrations / 全新界面演示
particle-hive-rs gui ../../presets/11_ionic_film.yml --fresh --theme starry_sky --lang zh
particle-hive-rs gui ../../presets/12_silicon_cycle.yml --fresh --theme sunset --lang en
```

To inspect the archived states in Studio, decompress an XYZ archive, drop the resulting `.xyz` file onto the window and move the timeline through the three frames. The YAML defines the force field and thermal protocol. The `render` example below starts a fresh simulation.

在工作室查看原始三帧时，先解压 XYZ 归档，再把 `.xyz` 文件拖入窗口，移动时间轴即可逐帧查看。YAML 保存对应的力场和温控设置。下面的 `render` 命令会重新运行一次模拟并输出图片。

```sh
gzip -dk frames/colloid-demixing.xyz.gz
particle-hive-rs render ../../presets/13_colloid_demixing.yml --seed 42 --steps 12000 \
  --theme starry_sky --color-mode type --width 1800 --height 1800 --out new-colloid.png
```
