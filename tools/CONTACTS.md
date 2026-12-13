# How long does the same pair stay together? · 同一对粒子能保持接触多久？

Use Python 3.10+ and NumPy 1.24+ from the repository root. The scripts are optional
post-processing tools. They read the CLI's periodic 2D and 3D Extended XYZ files,
plain or gzip, and write CSV to standard output. Use a new output filename and
check the exit status before using the CSV.

在仓库根目录运行，需 Python 3.10+ 和 NumPy 1.24+。也可直接使用
[离子捕获实验](../docs/ION-TRAPS.md) 中的轨迹。输出时间与距离均为约化单位。

Use `particle-hive-rs trajectory contact-survival` in the release binary or `python3 tools/contact_survival.py` with the same arguments.
发行版内置 Rust 实现，以下示例使用原生命令。Python 参考实现和测试可单独运行。

The Rust command uses a periodic cell list to find candidate pairs, then checks their minimum-image distances.
原生命令先按周期网格查找候选粒子对，再检查最小镜像距离。

The native reader accepts up to 256 MiB of decompressed XYZ data and keeps the selected frames in memory.
原生读取器支持解压后最多 256 MiB 的 XYZ 数据，所选帧会保存在内存中。

```sh
particle-hive-rs run presets/17_dynamic_ion_traps.yml --backend cpu --seed 42 \
  --steps 12000 --xyz-every 100 --out-xyz traps.xyz
particle-hive-rs trajectory contact-survival traps.xyz --tracer Li --site Site --cutoff 2.6 \
  --start-step 3000 --max-lag 30 > contacts.csv
python3 -m unittest discover -s tools -v
```

At each origin, take all tracer–site pairs within the cutoff (minimum image,
inclusive). For delay k use only origins with a recorded endpoint. Sum their
contact counts to get the denominator `pair_origins`. Each initial pair contributes
one observation. An ion touching three sites therefore contributes three.
Divide the following counts by this denominator. Empty fields mean no eligible pairs.

* **survival** counts pairs present at every saved frame from the origin through k.
* **endpoint_probability** counts pairs present at the endpoint, including returns
  after any number of gaps. Switching to a new partner does not count as a return.

For a contact present, absent, then present again, lag two gives 0 and 1 respectively.
Brief breaks between saves remain invisible. Repeat at smaller sampling intervals
and several cutoffs. These probabilities are conditional on contact at the origin,
not distributions of newly formed bond lifetimes. Overlapping origins are correlated.
Use independent seeds for uncertainty and keep the analysis window stationary.

以每个起点已接触的粒子对为分母，按粒子对累计。前一列要求中间每一帧均接触，
后一列允许中断后与原位点重新接触。更换位点不计为返回。没有可统计的起始接触时留空。
采样间隔会掩盖短暂断开，建议改变间隔与截断半径复核，并用独立种子估计误差。

## Input checks and cost · 输入与开销

Step bounds are inclusive. Use equally spaced Step and Time samples for lag curves.
If the CLI appended a short final interval, set `--stop-step` to the preceding save.
Lag is in saved frames. Default maximum is half the frame count. Use one fixed
orthorhombic periodic box, unique stable integer ids and unchanged species.
The reader aligns rows by id, looks up columns by Properties and rejects missing
required vectors. It checks the full input even outside the selected window.

For F frames, A tracers and B sites, the distance pass costs O(FAB). The script
stores sparse pair sets and performs up to max-lag intersections per origin.
Use short windows for large systems. The three archived ionic-film snapshots are
unevenly spaced. The regression test checks their contact counts separately.

Method background: [MDAnalysis survival and intermittency](https://docs.mdanalysis.org/stable/documentation_pages/lib/correlations.html).
Here the weighting is per starting pair and the endpoint statistic allows unlimited gaps.
