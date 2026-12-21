# Ionic transport from Particle/Dance trajectories / 离子输运

Use the native single-trajectory charge-displacement CSV to test how much the estimated conductivity changes when you change the fit window. All quantities are in reduced model units. For measured capacity loss, see [cycle life](energy-battery.md).

使用原生轨迹分析导出的 CSV，在指定时延范围内分别拟合集体电荷位移和自项，并检查拟合窗口敏感性。结果使用模型约化单位。比较预设 15 和 16 时，需检查热平衡、独立种子和盒子尺寸效应。该结果不能直接换算成电池循环寿命或制氢速率。

## Try an analytical fixture

```sh
python tools/energy.py transport tools/examples/energy/transport.csv --start 1 --stop 4 --out demo-transport
```

The [synthetic fixture](../tools/examples/energy/transport.csv) has collective and self curves of 3 + 12t and 6 + 24t. The shared normalization is 30. The expected slope-based conductivities are 0.4 and 0.8. At lag 1 the direct quotients are 0.5 and 1.0 because the fixture has nonzero intercepts.

## Use a simulation

Start with a trajectory generated following [the electrolyte comparison](ELECTROLYTE-PRESETS.md#reproduce--复现). The example uses a short run to check the data path. For scientific use, assess equilibration and generate enough post-equilibration data to probe longer lag times with many origins.

```sh
particle-hive-rs trajectory charge-transport electrolyte-runs/15_electrolyte_dilute-42.xyz \
  --charge Cation=1 --charge Anion=-1 --charge Solvent=0 --kbt 0.5 \
  --start-step 3000 --max-lag 6 --out dilute-charge.csv
python tools/energy.py transport dilute-charge.csv --start 0.5 --stop 3 --out dilute-fit
```

The native reader requires explicit species charges, neutrality, a fixed periodic cell and unwrapped positions. Supply thermal energy in model units. Use the unedited native CSV, with one trajectory per file. The Python reader checks the full lag grid, origin counts, constant metadata, charge MSDs, their difference and ratio, and the lag-dependent conductivities. The native CSV lacks particle identities and charge assignments. Keep the command, YAML, trajectory and seed with the analysis.

## Interpret the fits

- Choose `--start` and `--stop` in **lag time**, distinct from frame numbers or simulation steps. At least four measured lags must fall inside the inclusive window. A relative endpoint tolerance of 10⁻⁶ accommodates floating-point step sizes.
- For each lag, the native collective curve is the time-origin average of the squared norm of the sum of charge-weighted displacements. The self curve sums the individual squared norms, omitting cross terms. See the [native implementation](../crates/hive-analytics/src/transport.rs) and [Einstein–Helfand and Nernst–Einstein formulations](https://doi.org/10.1021/acs.jctc.3c00562).
- Each unweighted least-squares fit uses a free intercept. Divide the slope by `2 × dimensions × cell_measure × kbt` to obtain `sigma`. In 2D the measure is area and the result describes a sheet. The native ratio convention is `haven_ratio = sigma_self / sigma_collective`. A zero collective denominator leaves it undefined. Negative slopes are reported, with the corresponding conductivity left empty.
- The two trimmed fits discard the first or last quarter of lag points (rounded down). For a positive full-window slope, `sensitivity_pct` is the larger absolute change in slope relative to that slope, in percent. The report flags changes above 20%, nonpositive slopes, R² below 0.95 or undefined, and fewer than ten origins at the last selected lag. These are screening choices. A linear-looking short window can still miss the long-time regime.
- A single trajectory supplies [correlated observations](https://doi.org/10.1002/jcc.27090). Origin counts measure overlap availability. They cannot be used as independent sample sizes. No ordinary regression confidence intervals are given. Check independent runs, cell sizes, trajectory lengths, and sensitivity to both lag and equilibration windows before comparing conditions.

A physically calibrated electrolyte, validated charge assignments, and appropriate dimensional conversion would be required for SI comparisons. These displacement statistics contain no electrode chemistry, cycling history, or capacity data.
