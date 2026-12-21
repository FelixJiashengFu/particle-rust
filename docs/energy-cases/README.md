# Energy Lab figure data · 研究图表与复算

[English README](../../README.md) · [中文首页](../../README.zh-CN.md) · [Energy Lab](../ENERGY.md) · [Figure script](render.py)

## First capacity crossing · 电池容量首次越线

[English figure](battery-en.png) · [中文图](battery-zh.png)

The four panels show 636 discharges from B. Saha and K. Goebel’s [NASA Ames Battery Data Set (2007), item 5](https://www.nasa.gov/ames/intelligent-systems/pcoe/datasets/). The [pinned mirror](https://github.com/changyeon99/Battery-Data-Set/tree/5301bd7e469dc8a1320b55719629571f2c02b6fc) supplied the MAT files because the official download was unavailable. Their SHA-256 hashes are checked by the script. They have not been compared byte for byte with NASA’s archive.

每个面板显示一只电芯在 24 °C 下的全部放电记录。取原始 `Capacity` 值，以该电芯首次放电容量为 100%。横轴从 1 开始，只计放电，不计充电或阻抗测量。保留原始波动，不平滑、不插补。四只电芯的截止电压见[数据说明](https://github.com/changyeon99/Battery-Data-Set/blob/5301bd7e469dc8a1320b55719629571f2c02b6fc/README.md)，因此不能把四个结果当作同一协议下的重复实验。

| Cell · 电芯 | Discharges · 放电次数 | Cutoff · 截止电压 (V) | First · 首次 (Ah) | First ≤ 80% · 首次越线序号 | Final · 末次保持率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0005 | 168 | 2.7 | 1.85649 | 101 | 71.38% |
| B0006 | 168 | 2.5 | 2.03534 | 61 | 58.25% |
| B0007 | 168 | 2.2 | 1.89105 | 124 | 75.75% |
| B0018 | 132 | 2.5 | 1.85500 | 75 | 72.29% |

Each dot marks the first recorded discharge with capacity at or below 80% of that cell’s initial value. B0005 passed back above 80% at discharges 103 and 104. The inset shows discharges 98–106 on an expanded scale. The [original study](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets) used an absolute endpoint of 1.4 Ah. B0005 reached that endpoint at discharge 125. These comparisons check retrospective arithmetic only.

以 B0005 为例，首次触及本图阈值后，第 103、104 次放电容量又回升至阈值以上。按原研究的 1.4 Ah 终点计算，首次达到该值或更低的记录是第 125 次。阈值定义会改变结果，首次越线也不能证明电芯永久失效。

<a name="hydrogen"></a>

## Electrolyzer electricity use · 电解水制氢电耗

[English figure](hydrogen-en.png) · [中文图](hydrogen-zh.png)

[Download the reconstructed CSV](hodges-2022.csv) · [在原生工作室中打开](../ENERGY.md)

The open squares come from [Hodges et al., *Nature Communications* 13, 1304 (2022), Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC8924184/#Tab2), a capillary-fed cell at 85 °C. Circles show an independent calculation with 100% Faradaic efficiency. Each operating point is reconstructed as constant current and voltage at 0 and 3,600 seconds over 1 cm². The time and area cancel when calculating specific energy. Relative gap = 100 × (ideal / published − 1).

| Current density · 电流密度 (A/cm²) | Voltage · 电压 (V) | Published · 论文 (kWh/kg H₂) | Ideal · 理想 (kWh/kg H₂) | Gap · 相对差异 |
| ---: | ---: | ---: | ---: | ---: |
| 0.294 | 1.470 | 39.4 | 39.088 | −0.79% |
| 0.500 | 1.506 | 40.4 | 40.045 | −0.88% |
| 0.800 | 1.551 | 41.6 | 41.242 | −0.86% |
| 1.000 | 1.575 | 42.2 | 41.880 | −0.76% |

空心方块为论文数据，实心圆为程序按 100% 法拉第效率计算的理想直流电耗。程序采用 [H₂ 摩尔质量 2.01588 g/mol](https://webbook.nist.gov/cgi/cbook.cgi?Name=H2)。若仅在复算时改用近似值 2.000 g/mol，四个结果保留一位小数后与论文一致。该敏感性检查无法确定作者采用的常数。重建输入没有实测气量，无法验证实际回收率和法拉第效率。

<a name="rebuild"></a>

## Rebuild locally · 本地复算

Download the four files from the mirror into one directory, keeping their filenames. The links below point to the exact revision used here.

[B0005.mat](https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/5301bd7e469dc8a1320b55719629571f2c02b6fc/B0005.mat) · [B0006.mat](https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/5301bd7e469dc8a1320b55719629571f2c02b6fc/B0006.mat) · [B0007.mat](https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/5301bd7e469dc8a1320b55719629571f2c02b6fc/B0007.mat) · [B0018.mat](https://raw.githubusercontent.com/changyeon99/Battery-Data-Set/5301bd7e469dc8a1320b55719629571f2c02b6fc/B0018.mat)

Run from the repository root in a Python 3.12 virtual environment. Replace `path/to/mat` with your directory. Choose an unused output path. The script uses the project’s Python analyzers, saves four figures, and writes two CSV inputs for Energy Lab. It works offline once files and dependencies are available.

```sh
python -m pip install matplotlib==3.11.2 scipy==1.18.1
python docs/energy-cases/render.py path/to/mat out/energy-cases
```

下载上述四个 MAT 文件后，在仓库根目录运行命令。脚本同时生成可在 GUI 中打开的 `battery.csv` 和 `hydrogen.csv`。电池阈值设为 80%，制氢串联槽数设为 1。请将制氢输入标为重建数据。中文字体可选 Microsoft YaHei、Noto Sans CJK SC 或 PingFang SC。原图使用 Segoe UI 和 Microsoft YaHei，字体差异可能改变排版。
