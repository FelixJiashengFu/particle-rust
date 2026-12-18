# Bond order and GSD maps · 键取向序与 GSD 空间分布

**Can local order hide differently oriented domains?** In the last archived colloid frame, 491 of 512 sites have at least three neighbors within 3.6. Their mean sixfold magnitude is 0.96388, but the magnitude of their complex mean is 0.36846. The two measures answer different questions about local packing and orientation across domains.

**局部排得整齐，整体取向也一致吗？** 二元胶体末帧的 512 个粒子中，有 491 个的 3.6 半径内至少有三个邻居。这些位点的局部六重序均值为 0.96388，全局值为 0.36846。不同区域的取向可以相互抵消。下面的命令可重算[图库数据](phase-gallery/measurements.csv)，并导出可逐粒子着色的轨迹。

Run from the project root in a Python 3.12 environment. 在项目根目录、Python 3.12 虚拟环境中运行。

```bash
python -m pip install freud-analysis==3.6.1 gsd==5.0.1
python tools/local_order.py docs/phase-gallery/frames/colloid-demixing.xyz.gz --cutoff 3.6 --gsd film.gsd > film.csv
python tools/local_order.py docs/phase-gallery/frames/silicon-cycle.xyz.gz --species Si --cutoff 2.8 > silicon.csv
```

## Measurement · 计算口径

- Fixed orthorhombic, periodic HIVE extxyz or gzip, with stable IDs and species. The film uses periodic x/y and z = 0. Use inclusive `--start-step` and `--stop-step`. `--species` filters both centers and neighbors, including the GSD output.
- Choose the neighbor radius in trajectory length units, strictly below half the shortest periodic length. A periodic [freud ball query](https://freud.readthedocs.io/en/stable/topics/querying.html) excludes self and uses **r < cutoff** at single precision. Pairs very close to the boundary can change bins. Coincident points are rejected.
- `mean_coordination` includes every selected site. Order uses equal weights over centers with at least `--min-neighbors` neighbors (default 3). Check `qualified_fraction` before comparing states. If none qualify, CSV order fields are blank and Python returns `None`.
- 固定正交周期盒，粒子 ID 和种类不变。二维要求 z 为零。步数范围含首尾，种类筛选同时作用于中心、邻居和 GSD 输出。截断距离须小于最短周期边长的一半，按单精度严格小于判定，边界附近可有舍入差异。平均配位数包含全部选中位点，序参量只对合格中心等权平均。默认至少三个邻居，合格率为零时序参量留空。

| Dimension | Local mean · 局部均值 | Global · 全局序 |
| --- | --- | --- |
| 2D | `mean_abs_psi6` averages each site's magnitude of the mean of exp(6iθ) over its bonds. | `global_psi6` takes the magnitude after averaging complex site values. |
| 3D | `mean_q4`, `mean_q6` average the per-site [Steinhardt invariants](https://freud.readthedocs.io/en/stable/modules/order.html#freud.order.Steinhardt). | `global_q4`, `global_q6` first average the site harmonics over qualifying centers, then multiply the vector norm by √[4π/(2ℓ+1)]. |

二维先计算每个位点的复数六重序，三维先计算四阶和六阶球谐分量。局部值先取模或求范数再平均，全局值先平均分量再求模或范数。此处按[图库](phase-gallery/README.md)对合格中心归一化。[Rust 界面](../crates/hive-analytics/src/order/mod.rs)将未达标位点计为零并按所有选中位点归一化，且包含截断边界。只有邻居集和门槛相同时，本工具的局部和全局值乘以合格率才可与之对照。单个序参量不足以确定物相。

The [Rust inspector](../crates/hive-analytics/src/order/mod.rs) includes the cutoff boundary and uses all active sites as the denominator. Multiply each order statistic here by the qualifying fraction only when comparing identical neighbor sets and thresholds. These measurements alone cannot establish a phase.

## GSD · 逐粒子结果

Open the new file in [OVITO](https://www.ovito.org/manual/reference/file_formats/input/gsd.html) and color by `abs_psi6`, `q4` or `q6`. The [GSD](https://gsd.readthedocs.io/en/stable/python-module-gsd.hoomd.html) HOOMD schema stores centered, wrapped positions, types and steps. Under `frame.log`, look for `particles/hive_id`, `particles/coordination`, `particles/order_qualified`, particle order fields and the film's `particles/psi6_real` and `particles/psi6_imag`. Unqualified site orders are NaN. The GSD contains structural snapshots only. It omits force fields, velocities, masses and image counters. Existing destinations are refused.

在 OVITO 按序参量着色，或用 GSD 读回。HIVE 原始 ID 存于 `particles/hive_id`，未达标位点的序参量为 NaN。坐标平移到以原点为中心的周期盒。文件仅供结构分析，不适合作为续算检查点。输出路径需为新文件。Python 直接调用 `local_order.iter_order(path, cutoff, gsd=...)` 时须遍历到底才能完成写入。

[freud, BSD-3-Clause](https://github.com/glotzerlab/freud) and [GSD, BSD-2-Clause](https://github.com/glotzerlab/gsd) are separately installed dependencies. GSD is optional for CSV-only analysis.
