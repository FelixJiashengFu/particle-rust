# Hydrogen from water electrolysis

Given the same electrical charge, how much hydrogen was recovered under each load profile, and how much stack energy did each kilogram require? This analysis works from synchronized current, voltage and optional gas measurements. Particle trajectories alone cannot supply these quantities.

## Try the synthetic comparison

From the repository root, run

```sh
python tools/energy.py hydrogen tools/examples/energy/hydrogen.csv --out results/hydrogen --cells 1
```

The [example CSV](../tools/examples/energy/hydrogen.csv) contains four **synthetic** single-cell runs. Each spans 600 s and passes 600 C. The example assigns different collection efficiencies to the two profiles to exercise the analysis.

| Profile | Runs | Mean apparent Faradaic efficiency | Mean electrical energy per kg collected |
| --- | ---: | ---: | ---: |
| Steady | 2 | 96.45% | 52.59 kWh/kg |
| Variable | 2 | 93.60% | 55.72 kWh/kg |

These fixture values verify the calculation. They provide no experimental evidence for an effect of fluctuating load.

## Prepare the CSV

Use one file per series cell count. Set `--cells N` to the number of electrolysis cells carrying the same current in series. The default is one. A stack with parallel branches requires separate accounting for each branch.

| Column | Meaning |
| --- | --- |
| `condition` | Comparison label. Match stack geometry and measurement boundaries across replicates. |
| `run_id` | One independent trace within the condition. |
| `time_s` | Nonnegative seconds, strictly increasing per trace. The start can be nonzero. |
| `current_a` | Nonnegative stack current in amperes, with electrolysis positive. |
| `stack_voltage_v` | Full stack DC voltage in volts, positive whenever current flows. |
| `cumulative_h2_mmol` | Optional nondecreasing meter total in mmol of H₂ collected from **all** cells. A nonzero starting value is subtracted. |

Rows from different runs can interleave. Include at least two electrical samples per run. Each run requires positive integrated charge and energy. Split traces at counter resets. Reverse-current operation falls outside this model.

If gas is available, include both endpoint readings aligned to the electrical window. Missing intermediate gas readings remain blank. If gas was never measured, omit the column or leave every gas entry in that run blank. Convert volume or mixture readings to hydrogen amount before import, accounting for temperature, pressure, humidity and composition. Keep those corrections and instrument uncertainties with the original records.

## Calculation and checks

For each pair of samples, the analyzer integrates current and **sampled power** by the trapezoid rule, including irregular intervals. With time in seconds and `P = I × V`, the resulting charge and energy are

```text
Q_C  = sum(dt × (I₀ + I₁) / 2)
E_Wh = sum(dt × (P₀ + P₁) / 2) / 3600
```

Since voltage covers the entire stack, the energy already includes all series cells. Hydrogen production scales with their count [by Faraday's law for stacks, Eq. 10](https://www.mdpi.com/2079-9292/9/5/871). Each H₂ molecule requires two electrons. The calculation uses [CODATA's Faraday constant](https://physics.nist.gov/cuu/pdf/JPCRD2022CODATA.pdf#page=44) and [NIST's H₂ molecular weight](https://webbook.nist.gov/cgi/cbook.cgi?Name=H2).

```text
F = 96485.33212331002 C/mol
M = 2.01588 g/mol
ideal_h2_mmol           = 1000 × N × Q_C / (2 × F)
measured_h2_mmol        = final meter reading − initial meter reading
faradaic_efficiency_pct = 100 × measured_h2_mmol / ideal_h2_mmol
measured_mmol_per_h     = 3600 × measured_h2_mmol / duration_s
specific energy, kWh/kg = 1000 × E_Wh / (H₂ amount in mmol × M)
```

`ideal_kwh_per_kg` uses the charge-equivalent yield at 100% Faradaic efficiency with the recorded voltage. `measured_kwh_per_kg` uses collected H₂. Both describe stack DC input only. Cooling, power conversion, purification and compression require separate energy data.

- **Time resolution.** Check `max_gap_s` against instrument cadence and transient timescales. `power_model_delta_wh` is the signed change in energy from choosing linear power interpolation over separately linear current and voltage. It equals `sum(dt × ΔI × ΔV) / (6 × 3600)`. Large absolute differences warrant denser sampling. Small differences can hide cancellation or missed events. This diagnostic gives no error bound.
- **Gas accounting.** Absent readings leave measured metrics undefined. A measured zero yield gives zero apparent efficiency and an undefined measured energy per kg. Values above 100% are preserved and flagged. Check collection delays, background hydrogen, calibration, crossover and cell count before interpreting the apparent efficiency. See [Reliable reporting of Faradaic efficiencies](https://www.nature.com/articles/s41467-023-36880-8).
- **Replicates.** Each condition reports arithmetic means over defined run values with equal run weights. Sample standard deviations require two or more defined values. `measured_runs` counts runs with gas data and `positive_yield_runs` counts those contributing measured specific energy. Flagged numerical values remain in summaries. Review the flags before comparing profiles. Sample scatter omits shared calibration uncertainty.
