# Cycle life from measured capacities / 电池循环寿命

Use the [synthetic cycling CSV](../tools/examples/energy/battery.csv) to try the workflow. The curves illustrate two measurement outcomes. They contain no experimental data.

使用[合成样例](../tools/examples/energy/battery.csv)测试流程。A 组两颗电芯在第 400 圈时仍高于阈值，后续寿命未知。B1 和 B2 首次测到容量保持率不高于 80% 的圈数分别为 400 和 350。以第一条放电记录为基准，充电量缺失时不补值。可选线性外推只用于查看趋势，不能代替实测寿命。

```sh
python tools/energy.py battery tools/examples/energy/battery.csv --out demo-battery --eol-pct 80
python tools/energy.py battery tools/examples/energy/battery.csv --out demo-trend --project
```

## Prepare your data

Use one row per capacity check. Keep chemistry, reference-test conditions, temperature, charge protocol, discharge rate, voltage limits and rest periods in your experiment log. Give different protocols distinct condition names. Remove formation cycles before analysis if the first reference should be post-formation. Compare like-for-like discharge tests.

| Column | Meaning |
| --- | --- |
| `condition` | Protocol name shared by replicate cells |
| `cell_id` | Unique cell identifier assigned to one condition only |
| `cycle` | Actual cycle number, 0–9,999,999,999, strictly increasing within each cell |
| `discharge_ah` | Measured discharge capacity in Ah, positive at reference and nonnegative thereafter |
| `charge_ah` | Optional preceding charge in Ah, positive when supplied. Leave missing entries blank. |

Provide at least two observations per cell. Cells may be interleaved. Convert mAh to Ah by dividing by 1,000. Use aligned check schedules across replicates whenever possible. Do not enter missing capacities as zeros.

## Read the results

**Retention** is 100 × discharge capacity / first recorded discharge capacity for that cell. **Coulombic efficiency** is 100 × discharge capacity / preceding charge. The cell mean is the arithmetic mean over the `n_ce` paired samples only. Results above 100% are flagged and retained. CE and capacity retention capture different information, as [Xu et al. illustrate](https://doi.org/10.1149/2.0291510jes).

**First detection.** The default 80% threshold is configurable between 0 and 100, exclusive. Choose an endpoint appropriate for the [application and baseline](https://doi.org/10.1002/batt.202300594). An `observed` result records the first measured retention at or below threshold in `eol_cycle`. `last_above_cycle` identifies the preceding check. `interpolated_eol_cycle` estimates the crossing between those two checks assuming a straight line. For B1 that gives about 354.05, while the first observed low reading was at 400. A later recovery generates a warning. Check for noise and protocol changes before concluding that fade is persistent.

**Right censoring.** If the threshold has yet to be detected, the cell is `right_censored` at its last measured cycle. Its observed endpoint stays empty. No values are filled in between checks. Condition curves show mean retention, sample standard deviation (at least two cells) and sample count at each measured cycle. As cells leave the test these averages may increasingly reflect the survivors.

**Time to detection across cells.** With at least two cells and a shared inspection schedule through detection or censoring, the condition series includes a [Kaplan–Meier estimate](https://www.itl.nist.gov/div898/handbook/apr/section2/apr215.htm) of the percentage still without a detected low reading. Each visit multiplies the previous fraction by `1 − detected / at_risk`, then removes detections and same-visit censored cells. The median is the first visit with at most 50% still undetected. It stays empty when the median was never reached. `km_status` identifies excluded groups.

Use independent cells with non-informative censoring. Cells removed for signs of failure may violate this assumption. The endpoint is the recorded detection visit. To estimate an unobserved physical crossing between visits, use a model for interval-censored data. Treat small replicate groups as descriptive.

## Optional sensitivity check

`--project` tests a linear trend for right-censored cells only. With at least eight observations, a least-squares line trained on the earlier readings predicts the final quarter of observations (rounded up). The reported `backtest_mae_pp` is the mean absolute prediction error in retention percentage points. A second line fits all observations using actual cycle numbers and a free intercept. An extrapolated cycle appears only when both slopes are negative, full-fit R² ≥ 0.95, holdout error ≤ 1 percentage point and the crossing is within one observed time span beyond the last cycle. `projection_status` records the outcome.

These are software screening choices. A good holdout result cannot rule out [later nonlinear degradation](https://doi.org/10.1149/1945-7111/ac6d13). Projected values never enter the survival calculation. Validate any prediction model on independent cells and protocols before using it for decisions. This analysis does not identify degradation mechanisms or translate MD transport into battery lifetime.
