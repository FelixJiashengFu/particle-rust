//! Single-stack Faraday balance and DC energy. See docs/energy-hydrogen.md.

use std::collections::HashMap;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::{Row, Settings};

const FARADAY_C_PER_MOL: f64 = 96_485.332_123_310_02;
const H2_G_PER_MOL: f64 = 2.01588;

struct Reading {
    time: f64,
    current: f64,
    voltage: f64,
    gas: Option<f64>,
}

struct Run<'a> {
    condition: &'a str,
    id: &'a str,
    samples: Vec<Reading>,
}

fn read_sample(row: &Row, line: usize) -> Result<Reading> {
    let number = |key: &str| -> Result<f64> {
        let value = row
            .get(key)
            .map_or("", String::as_str)
            .parse::<f64>()
            .with_context(|| format!("row {line}: expected a number for {key}"))?;
        ensure!(
            value.is_finite() && value >= 0.,
            "row {line}: {key} must be finite and nonnegative"
        );
        Ok(value)
    };
    let time = number("time_s")?;
    let current = number("current_a")?;
    let voltage = number("stack_voltage_v")?;
    ensure!(
        current == 0. || voltage > 0.,
        "row {line}: positive current requires positive stack_voltage_v"
    );
    let gas = row
        .get("cumulative_h2_mmol")
        .filter(|v| !v.is_empty())
        .map(|_| number("cumulative_h2_mmol"))
        .transpose()?;
    Ok(Reading {
        time,
        current,
        voltage,
        gas,
    })
}

fn group(rows: &[Row]) -> Result<Vec<Run<'_>>> {
    let mut runs = Vec::new();
    let mut indices = HashMap::new();
    for (i, row) in rows.iter().enumerate() {
        let line = i + 2;
        let condition = row.get("condition").map_or("", String::as_str);
        let id = row.get("run_id").map_or("", String::as_str);
        ensure!(
            !condition.is_empty() && !id.is_empty(),
            "row {line}: condition and run_id must be nonempty"
        );
        let sample = read_sample(row, line)?;
        let index = *indices.entry((condition, id)).or_insert_with(|| {
            runs.push(Run {
                condition,
                id,
                samples: Vec::new(),
            });
            runs.len() - 1
        });
        let samples = &mut runs[index].samples;
        if let Some(prev) = samples.last() {
            ensure!(
                sample.time > prev.time,
                "row {line}: time_s must strictly increase within {condition}/{id}"
            );
        }
        samples.push(sample);
    }
    Ok(runs)
}

#[derive(Default)]
struct Balance {
    charge: f64,
    energy_j: f64,
    delta_j: f64,
    ideal: f64,
    max_gap: f64,
}

impl Balance {
    fn advance(&mut self, prev: &Reading, now: &Reading, cells: u32) -> Result<()> {
        let dt = now.time - prev.time;
        self.max_gap = self.max_gap.max(dt);
        self.charge += dt * (0.5 * prev.current + 0.5 * now.current);
        self.energy_j += dt * (0.5 * prev.current * prev.voltage + 0.5 * now.current * now.voltage);
        // Difference between interpolating measured power and multiplying linear I and V.
        self.delta_j += dt * (now.current - prev.current) * (now.voltage - prev.voltage) / 6.;
        self.ideal = self.charge * f64::from(cells) * (1000. / (2. * FARADAY_C_PER_MOL));
        ensure!(
            [self.charge, self.energy_j, self.delta_j, self.ideal]
                .into_iter()
                .all(f64::is_finite),
            "nonfinite integral: check electrical units and time scale"
        );
        Ok(())
    }
}

fn check_gas(samples: &[Reading]) -> Result<()> {
    let mut previous = None;
    for gas in samples.iter().filter_map(|sample| sample.gas) {
        if let Some(last) = previous {
            ensure!(
                gas >= last,
                "cumulative_h2_mmol decreased: check for counter resets or split the run"
            );
        }
        previous = Some(gas);
    }
    ensure!(
        previous.is_none()
            || (samples[0].gas.is_some() && samples[samples.len() - 1].gas.is_some()),
        "cumulative_h2_mmol requires readings at both endpoints, or no readings"
    );
    Ok(())
}

fn summarize(run: &Run<'_>, cells: u32, warnings: &mut Vec<String>) -> Result<Value> {
    let samples = &run.samples;
    ensure!(samples.len() >= 2, "at least two samples required");
    check_gas(samples)?;
    let start = &samples[0];
    let mut prev = start;
    let mut balance = Balance::default();
    let mut series = Vec::with_capacity(samples.len());
    let mut measured = None;
    for now in samples {
        balance.advance(prev, now, cells)?;
        measured = now.gas.zip(start.gas).map(|(end, begin)| end - begin);
        series.push(json!({
            "elapsed_s": now.time - start.time,
            "current_a": now.current,
            "stack_voltage_v": now.voltage,
            "energy_wh": balance.energy_j / 3600.,
            "ideal_h2_mmol": balance.ideal,
            "measured_h2_mmol": measured,
        }));
        prev = now;
    }
    let duration = prev.time - start.time;
    let energy = balance.energy_j / 3600.;
    let ideal = balance.ideal;
    ensure!(
        ideal > 0. && energy > 0.,
        "integrated charge and energy must both be positive"
    );
    let mut flags = Vec::new();
    match measured {
        None => flags.push("No gas readings. Only ideal hydrogen and ideal specific energy are available."),
        Some(0.) => flags.push("No net H2 collected. Measured specific energy is undefined."),
        Some(value) if value > ideal => flags.push(
            "Apparent Faradaic efficiency exceeds 100%. Check gas calibration, timing and cell count."),
        _ => {}
    }
    warnings.extend(
        flags
            .iter()
            .map(|msg| format!("{}/{}: {msg}", run.condition, run.id)),
    );
    // Wh/g and kWh/kg have identical numerical values.
    let specific = |mmol: f64| energy / mmol * (1000. / H2_G_PER_MOL);
    let fe = measured.map(|n| n / ideal * 100.);
    let rate = measured.map(|n| n / duration * 3600.);
    let measured_specific = measured.filter(|n| *n > 0.).map(specific);
    ensure!(
        [fe, rate, measured_specific, Some(specific(ideal))]
            .into_iter()
            .flatten()
            .all(f64::is_finite),
        "nonfinite result: check measurement units and time scale"
    );
    let mut result = json!({
        "condition": run.condition,
        "run_id": run.id,
        "cells": cells,
        "samples": samples.len(),
        "duration_s": duration,
        "max_gap_s": balance.max_gap,
        "charge_c": balance.charge,
        "energy_wh": energy,
        "power_model_delta_wh": balance.delta_j / 3600.,
        "ideal_h2_mmol": ideal,
        "measured_h2_mmol": measured,
        "faradaic_efficiency_pct": fe,
        "ideal_kwh_per_kg": specific(ideal),
        "measured_kwh_per_kg": measured_specific,
        "measured_mmol_per_h": rate,
        "flags": flags,
    });
    result["series"] = Value::Array(series);
    Ok(result)
}

// Equal weight per run. Scaling keeps the sum of squares finite for very large measurements.
fn mean_sd(values: &[f64]) -> (Option<f64>, Option<f64>) {
    let n = values.len();
    if n == 0 {
        return (None, None);
    }
    let scale = values.iter().copied().fold(0., f64::max);
    if scale == 0. {
        return (Some(0.), (n > 1).then_some(0.));
    }
    let mean = values.iter().map(|x| x / scale).sum::<f64>() / n as f64;
    let sd = (n > 1).then(|| {
        let ss = values
            .iter()
            .map(|x| (x / scale - mean).powi(2))
            .sum::<f64>();
        (ss / (n - 1) as f64).sqrt() * scale
    });
    (Some(mean * scale), sd)
}

fn condition(name: &str, runs: &[&Value]) -> Value {
    let mut result = json!({
        "condition": name,
        "runs": runs.len(),
        "measured_runs": runs.iter().filter(|r| r["measured_h2_mmol"].is_number()).count(),
        "positive_yield_runs": runs.iter().filter(|r| r["measured_h2_mmol"].as_f64().is_some_and(|x| x > 0.)).count(),
        "flagged_runs": runs.iter().filter(|r| r["flags"].as_array().is_some_and(|v| !v.is_empty())).count(),
    });
    for metric in [
        "ideal_kwh_per_kg",
        "measured_kwh_per_kg",
        "faradaic_efficiency_pct",
        "measured_mmol_per_h",
    ] {
        let values: Vec<_> = runs.iter().filter_map(|r| r[metric].as_f64()).collect();
        let (mean, sd) = mean_sd(&values);
        result[format!("mean_{metric}")] = json!(mean);
        result[format!("sd_{metric}")] = json!(sd);
    }
    result
}

pub(super) fn analyze(rows: &[Row], settings: &Settings) -> Result<Value> {
    ensure!(!rows.is_empty(), "expected at least one hydrogen run");
    ensure!(settings.cells > 0, "cells must be a positive integer");
    let mut runs = Vec::new();
    let mut warnings = Vec::new();
    for run in group(rows)? {
        let summary = summarize(&run, settings.cells, &mut warnings)
            .map_err(|error| anyhow::anyhow!("{}/{}: {error}", run.condition, run.id))?;
        runs.push(summary);
    }
    let mut order = Vec::new();
    let mut by_condition = HashMap::new();
    for run in &runs {
        let name = run["condition"].as_str().context("missing condition")?;
        by_condition
            .entry(name)
            .or_insert_with(|| {
                order.push(name);
                Vec::new()
            })
            .push(run);
    }
    let conditions: Vec<_> = order
        .iter()
        .map(|&name| condition(name, &by_condition[name]))
        .collect();
    let mut result = json!({"conditions": conditions, "warnings": warnings});
    result["runs"] = Value::Array(runs);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(id: &str, gas: Option<&str>) -> Vec<Row> {
        ["60", "1860", "3660"]
            .into_iter()
            .enumerate()
            .map(|(i, time)| {
                let mut row = Row::from([
                    ("condition".into(), "A".into()),
                    ("run_id".into(), id.into()),
                    ("time_s".into(), time.into()),
                    ("current_a".into(), "1".into()),
                    ("stack_voltage_v".into(), "2".into()),
                ]);
                if let Some(last) = gas {
                    row.insert("cumulative_h2_mmol".into(), ["3", "", last][i].into());
                }
                row
            })
            .collect()
    }

    #[test]
    fn stack_charge_uses_shared_current_and_whole_stack_voltage() {
        let mut rows = trace("first", Some("71"));
        for row in &mut rows {
            row.insert("stack_voltage_v".into(), "8".into());
        }
        let data = analyze(
            &rows,
            &Settings {
                cells: 4,
                ..Settings::default()
            },
        )
        .unwrap();
        let run = &data["runs"][0];
        assert_eq!(run["charge_c"], 3600.);
        assert_eq!(run["energy_wh"], 8.);
        assert_eq!(run["measured_h2_mmol"], 68.);
        assert_eq!(run["measured_mmol_per_h"], 68.);
        assert!(run["series"][1]["measured_h2_mmol"].is_null());
        assert!((run["ideal_kwh_per_kg"].as_f64().unwrap() - 53.18070747).abs() < 1e-7);
        assert!(data["conditions"][0]["sd_measured_kwh_per_kg"].is_null());
    }

    #[test]
    fn integrate_nonuniform_power_and_respect_each_run_as_one_replicate() {
        let mut rows = trace("load", None);
        let steps = [("10", "1", "1"), ("12", "3", "2"), ("16", "3", "1")];
        for (row, (time, current, voltage)) in rows.iter_mut().zip(steps) {
            row.insert("time_s".into(), time.into());
            row.insert("current_a".into(), current.into());
            row.insert("stack_voltage_v".into(), voltage.into());
        }
        rows.extend(trace("first", Some("20")));
        let mut sparse = trace("second", Some("18"));
        sparse.remove(1);
        rows.extend(sparse);
        let result = analyze(&rows, &Settings::default()).unwrap();
        let run = &result["runs"][0];
        assert_eq!(run["charge_c"], 16.);
        assert_eq!(run["max_gap_s"], 4.);
        assert!((run["energy_wh"].as_f64().unwrap() * 3600. - 25.).abs() < 1e-12);
        let delta = run["power_model_delta_wh"].as_f64().unwrap();
        assert!((delta * 3600. - 2. / 3.).abs() < 1e-12);
        let group = &result["conditions"][0];
        assert_eq!(group["mean_measured_mmol_per_h"], 16.);
        let sd = group["sd_measured_mmol_per_h"].as_f64().unwrap();
        assert!((sd - std::f64::consts::SQRT_2).abs() < 1e-12);
    }

    #[test]
    fn distinguish_absent_zero_and_excess_yield() {
        let mut rows = trace("z", None);
        rows.extend(trace("a", Some("3")));
        rows.extend(trace("x", Some("40")));
        let data = analyze(
            &rows,
            &Settings {
                cells: 1,
                ..Settings::default()
            },
        )
        .unwrap();
        assert!(data["runs"][0]["measured_h2_mmol"].is_null());
        assert_eq!(data["runs"][1]["measured_h2_mmol"], 0.);
        assert!(data["runs"][1]["measured_kwh_per_kg"].is_null());
        assert_eq!(data["conditions"][0]["positive_yield_runs"], 1);
        assert_eq!(data["conditions"][0]["measured_runs"], 2);
        assert_eq!(data["conditions"][0]["flagged_runs"], 3);
        assert_eq!(data["warnings"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn reject_reset_missing_endpoint_and_repeated_time() {
        for (idx, key, bad) in [
            (1, "cumulative_h2_mmol", "2"),
            (2, "cumulative_h2_mmol", ""),
            (1, "time_s", "60"),
            (1, "current_a", "NaN"),
            (0, "stack_voltage_v", "1e308"),
        ] {
            let mut rows = trace("test", Some("20"));
            rows[idx].insert(key.into(), bad.into());
            assert!(analyze(
                &rows,
                &Settings {
                    cells: 1,
                    ..Settings::default()
                }
            )
            .is_err());
        }
    }
}
