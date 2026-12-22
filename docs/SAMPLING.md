# Sampling diagnostics · 采样诊断

How many independent observations does an energy trace represent? Run the **same fixed protocol** with different seeds. Each CSV should contain equally spaced `step`, `time` and the selected observable. A provenance header starting with `#` is accepted. Use one CSV for single-run diagnostics, multiple CSVs for the additional agreement check.

同一固定条件下用不同种子重复实验。每个副本保留一份热力学 CSV，按相同步数与时间等间隔采样，至少 8 个点。脚本只核对采样网格，模型、种子、单位、初态独立性需核对原始配置和运行记录。扫描汇总表缺少逐帧数据，请用 `run --out-csv` 导出。

```bash
python -m pip install pymbar==4.0.3
for seed in 17 42 73 91; do
  particle-hive-rs run presets/17_dynamic_ion_traps.yml --backend cpu \
    --steps 4000 --thermo-every 10 --seed "$seed" --out-csv "seed-$seed.csv"
done
python tools/sampling.py seed-{17,42,73,91}.csv > automatic.json
python tools/sampling.py seed-{17,42,73,91}.csv --start-step 2000 --no-detect > late.json
python tools/sampling.py seed-17.csv --column temperature --stop-step 4000
```

**What changed in this example?** An initial overlap produced a very large potential in a local CPU run. The automatic cut kept all 401 points for seed 17, giving an apparent effective count of 197. Starting at step 2000 left 201 points but only about 6 effective samples. Across the four seeds, the late-window split R̂ was about 1.84. Inspect initial overlaps, extend the run and repeat before interpreting any difference.

**示例中的陷阱**　本机 CPU 短跑中，初始粒子重叠导致势能异常。种子 17 的自动检测保留 401 个点，估计有效样本数约 197。手动只看后 2000 步，201 个点仅相当于约 6 个独立样本，四副本 R̂ 仍约为 1.84。请检查初态、延长模拟并复测。该示例仅展示诊断方法。

For several **biased** equilibrium windows, see [umbrella sampling and free energy](UMBRELLA.md). 不同偏置窗口不能当作同一条件下的独立副本来算 R̂。

## Read the JSON · 如何解读

- `--start-step` and `--stop-step` are inclusive. Use the latter to exclude a short last interval. Separate cooling ramps and heating ramps from stationary holds. 自动检测仅在所选区间内进行。升降温期间不可将整段视作平稳采样，温控平台也需要单独检查。
- `t0_index` is a zero-based row offset in the selected window. `t0_step` is the actual first retained step. PyMBAR searches up to 128 candidate origins with `fast=True` and the reported `nskip`. `--no-detect` uses the entire selection. 起点是针对单个观测量的启发式估计。请检查曲线并比较多个预先选定的窗口。
- For the retained count **M**, we recompute statistical inefficiency **g** (fast approximation above 4096 samples). **N_eff = M/g** and **SEM = sample SD / √N_eff**, assuming stationarity. `naive_sem` ignores autocorrelation. 均值和标准误沿用输入单位。有效样本数低于 20 时提示，过慢的过程仍可能导致低估误差。
- A constant, flat second half (at least 8 repeated values) or fewer than 8 retained samples suppresses error estimates. A deviation over 20 interquartile ranges from the median raises `extreme_excursion`. These are screening rules. 常数、后半段僵死或保留点太少时，误差显示为空。极端偏离时保留原值并提示复查，未自动删点。
- Multiple runs use the common suffix from the latest cut. Each is split in half, omitting an odd middle point. The larger of the rank-normalized and median-folded split R̂ measures flags location or scale disagreement above 1.01. Identical traces or degenerate variance can leave this undefined. 多副本只在公共尾段比较。该阈值来自马尔可夫链诊断的经验做法，在分子动力学中只供筛查。单个观测量的 R̂ 接近 1 不能证明平衡或相变。

[PyMBAR timeseries](https://pymbar.readthedocs.io/en/latest/timeseries.html) · [PyMBAR, MIT](https://github.com/choderalab/pymbar/blob/main/LICENSE) · [Chodera 2016](https://doi.org/10.1021/acs.jctc.5b00784) · [Vehtari et al. 2021](https://doi.org/10.1214/20-BA1221) · [ArviZ rank conventions](https://github.com/arviz-devs/arviz/blob/v0.22.0/arviz/stats/diagnostics.py#L471-L568)
