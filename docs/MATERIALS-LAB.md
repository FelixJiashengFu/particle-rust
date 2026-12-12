# 材料实验室 · Materials lab

从「预设」点击 **材料实验室**，或按 **⌘ L / Ctrl L**。实验室保持原模拟的当前帧。可检查工作室快照，或按指定种子从初态另做 CPU 预演。**返回工作室**保留原模拟。**载入模拟**会用选中的配置重新初始化 GPU。请先导出需要保留的实验，切换模型或退出实验室将清空本次结果。

Open **Materials lab** from **Presets** or use **⌘ L / Ctrl L**. Studio holds its frame while the lab is open. Inspect that frame or run a separate CPU preview from the initial conditions. **Back to Studio** leaves the original simulation intact. **Load into Studio** starts a fresh GPU run from the selected configuration. Export results before changing models or leaving the lab.

```sh
./particle-hive-rs gui --lab --preset 21 --lang zh
```

![Graphene sheet and its reciprocal section at step zero](lab/zh-21-lab-nebula.webp)

## 1. 找到异常配位 · Inspect a local environment

选择 21。结构探针左侧用目标配位数 3 标记偏离位点，右侧显示等权倒空间截面。将「修改位点数」设为 1，选 C 和「空位」，预演步数保持 0，点击「预览结构」。原来的 392 个碳位点剩下 391 个。缺口旁有三个从三配位变成二配位的碳。在图中依次点 A、B、C 读出 AB、BC 和夹角 ABC，顶点是 B。点击空白清除。

Start with preset 21. Remove one C site, keep **Preview steps** at zero and click **Preview**. Three neighbors of the missing site now have degree two. Click two sites to measure distance and a third to measure the angle at the middle site. Distances use the full 2D or 3D minimum-image vector. In projections, several atoms can coincide. Change the section and preview again to separate layers.

- **目标配位数**设为 0 可关闭偏离计数。参考角度为 0 时界面关闭角度统计。切换中心和近邻物种后，按新几何结构重设目标。
- The probe includes neighbors strictly inside the cutoff. Set the target to zero to disable mismatch counts. When changing species, choose a new target and cutoff appropriate for that pair.
- 红圈表示近邻数与指定目标不同。距离截断、表面、热振动及模型变形都可能产生标记。Rings are a geometric screen. Surfaces, thermal motion and cutoff choice all affect the counts.
- 单帧快照没有参考帧，位移和局部拟合会留空。预演以独立运行的第 0 步为参考。For local deformation, use a preview with positive step count or a study. An isolated Studio capture has no displacement reference.

## 2. 造空位、替换原子与拉伸 · Build a sample

```sh
./particle-hive-rs crystal --preset 22 --tiles 2,1,1 --strain=2,-1,0 \
  --from S --edits 10 --seed 73 --out mos2-vac.yml
./particle-hive-rs gui mos2-vac.yml --lab
./particle-hive-rs crystal --preset 24 --from Cr --to Ni --edits 12 \
  --seed 42 --out alloy-substitution.yml
```

![The prepared 590-site MoS2 sample](lab/zh-22-vac-nebula.webp)

第一条命令把 MoS₂ 沿 x 扩为两倍，再施加 x 方向 +2%、y 方向 −1% 的工程应变。删除 10 个 S 后，保留 200 个 Mo 和 390 个 S。种子 73、初始帧、截断半径 2.22 下，173 个 Mo 有 6 个 S 近邻，24 个有 5 个，3 个有 4 个。总共少了 30 个 Mo–S 接触。由此得到平均配位数 5.85 和偏离率 13.5%。

The first command doubles the cell along x, applies +2% and −1% engineering strain along x and y, and removes ten sulfur sites. At step zero, 173 Mo sites retain six sulfur neighbors, 24 retain five and three retain four. With a 2.22 cutoff the mean is 5.85 and 27 of 200 centers are off target. The second edit replaces 12 Cr sites with Ni while retaining all 500 sites.

**编辑限制 / Limits.** Orthorhombic periodic `initialCell` models only. Tile multipliers are 1–12 per axis. Strain is limited to ±15% per active axis. Keep z at multiplier 1 and strain 0 for films. Defect placement materializes a single labelled basis, limited to 4,096 original sites and the 1 MiB YAML cap. Labelled occupancies remain fixed across velocity seeds. Substitution reuses existing interaction rules. The editor adds no missing force parameters, charge compensation, cell relaxation or chemistry.

只支持正交周期盒中的 `initialCell`。单轴扩胞 1–12 倍，应变范围 ±15%。二维 z 倍数固定为 1，应变为 0。空位或替换前至多 4,096 个位点。编辑种子固定空位位置和替换占位，后续动力学种子控制速度等随机量。替换沿用已有相互作用，需自行核对力场、化学计量和电荷。

## 3. 选择子晶格 · Resolve reciprocal peaks

选择预设 30，预演步数为 0，在 XY 面把倒空间阶数设成 12。先观察所有粒子，再切换为 Ni，分别点击预览。盒子沿 x 重复六个 B2 晶胞，所以盒子模式 (6, 0) 对应单胞的 (1, 0)。两种粒子按相同权重求和时，这个峰相消。单选 Ni 时，其强度为 216。对所有位点求和时 (12, 0) 峰强度为 432。

For preset 30 at step zero, compare all sites with Ni alone. The two equal-weight sublattices cancel at box index (6, 0). Selecting the 216 Ni sites restores the peak. For all sites (12, 0) has intensity 432. Each selected site contributes unit amplitude. Intensities use the selected population as denominator. Real diffraction depends on scattering factors, instrument geometry and other effects absent here. [Definitions](SCATTERING.md)

## 4. 同种子对照 · Matched comparisons

![Graphene response with three seed-level means per setting](lab/zh-21-scan-nebula.webp)

在「对照实验」选择可调参数、扫描区间、条件数和种子。各条件都从配置重新开始，使用相同的种子列表。图上的误差线是跨种子的标准误。点击曲线或表格某个值，查看该条件的逐帧数据。选择「首个种子 · 末帧」检查对应快照。后台计算可以取消。

Choose one exposed `!param` and a range in **Experiments**. The native scan uses equally spaced values. In the CLI you can supply arbitrary distinct values in the desired order. Select a condition to inspect the sampled values. **First seed · last frame** shows a real snapshot. **Load into Studio** starts a new run using the selected condition and first seed.

```sh
./particle-hive-rs lab --preset 21 --values 4,28,65 --seeds 17,42,73 \
  --steps 3000 --discard 1000 --samples 8 --out graphene-lab
./particle-hive-rs lab --preset 23 --values 2,7,24 --center Cs --neighbor Br \
  --target 12 --cutoff 2.85 --scatter-species Cs --out cs-cage
```

The first command samples steps 1,250 through 3,000 every 250 steps. For settings 4 and 65, the angular RMS deviations are about 5.94° and 1.78°. For a pair, subtract the baseline from each matched seed before computing its mean and SEM. A single seed has no estimated SEM. Missing measurements stay absent. Short runs cannot establish equilibration. [Reference measurements](advanced-materials/measurements.csv)

第一条命令从 1,250 步开始每 250 步取一次样，直到 3,000 步。角度项强度从 4 改为 65 时，键角相对 120° 的均方根偏差从约 5.94° 降至 1.78°。各列先按单条轨迹求平均，再按种子求平均。相对首组的变化先在同种子内求差。单种子不报告标准误。短轨迹需另行检查平衡和采样充分性。

**计算范围 / Scope** · CPU studies accept up to 8,192 sites, 12 conditions (9 in Studio), 16 seeds, 64 retained frames per run, 100,000 steps and 500 million total particle steps. The neighborhood limit is 96 per center. Half the shortest periodic length is an exclusive cutoff bound. The lab uses fixed species for comparisons. Use `run` and `sweep` for large systems, reactions or GPU batches. Use a new output directory.

## 5. 导出 · Export

| 文件 / File | 内容 / Contents |
| --- | --- |
| `index.html` | 单文件离线交互报告，含可下载 YAML。Offline report with a condition selector, plots and embedded YAML. |
| `summary.csv` | 各条件均值、标准误、相对首组配对变化。Condition means and paired effects. |
| `samples.csv` | 每个时间点的读数与有效拟合数。Retained frame measurements by seed. |
| `sites.csv` | 首个种子末帧的逐粒子量。Site IDs, coordinates and local metrics for the first seed at the final step. |
| `modes.csv` | 同一帧中每对 ±k 的一个代表。One representative per ±k pair for the same example. |
| `condition-*.yml` | 每个条件的初态配置。Re-runnable setup for each condition. |
| `study.json` | 参数、种子、读数、物种索引和示例图数据。Machine-readable plan, measurements, species ordering and example maps. |
| `manifest.json` | 统一的 `hive-study/2` 清单（`study_kind: "lab"`），供 `research.py verify`、`diagnose` 与只读 MCP 识别。Unified `hive-study/2` manifest for integrity checks and MCP querying. |
| `ro-crate-metadata.json` | RO-Crate 1.2 元数据。Minimal RO-Crate 1.2 dataset metadata emitted natively without Python. |
| `SHA256SUMS.txt` | 全部导出文件的 SHA-256 校验和。SHA-256 digests verified with `python tools/research.py verify <dir>`. |

Verify any exported Materials Lab study with `python tools/research.py verify <dir>`, optionally attach PyMBAR/R̂ convergence checks with `python tools/research.py diagnose <dir>`, or place it under the `--root` directory served by [Read-only MCP](RESEARCH-MCP.md) to query conditions and matched-seed deltas alongside `sweep` and `hive-research/1` studies. Only the first seed's final frame is included in the maps. Save full trajectories with `run --out-xyz ... --xyz-every ...`. For model assumptions and local residuals see [Theory](THEORY.md).

## 6. 复算数据 · Reproduction data

[90 条逐种子读数 / 90 per-seed results](lab/measurements.csv) · [金刚石角度项对照 / Extended diamond control](lab/diamond-control.csv)

For the ten model runs, use `--seeds 17,42,73 --steps 3000 --discard 1000 --samples 8`. Each row records the parameter path, value, seed, metric and mean over eight frames. Preset 23 uses the Cs probe above. For 28 the additional control uses 6,000 steps, discards 1,200 and keeps 12 frames. [Control settings and interpretation](advanced-materials/README.md)

十个模型各运行三个参数值和三个种子，每条轨迹保留八个时间点。23 采用前文的 Cs 探针。28 另有 6,000 步对照。以上数据用于复现短轨迹，应与配位数、温度及采样窗口一起解读。
