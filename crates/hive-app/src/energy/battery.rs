//! Cycle-resolved retention and first threshold detection. See docs/energy-battery.md.
use std::collections::BTreeMap;

use anyhow::{ensure, Context, Result};
use hive_analytics::linear_fit;
use serde::Serialize;
use serde_json::{json, Value};

use super::{Row, Settings};

#[derive(Serialize)]
struct Point {
    cycle: u64,
    discharge_ah: f64,
    charge_ah: Option<f64>,
    retention_pct: f64,
    ce_pct: Option<f64>,
}

fn capacity(raw: &str, key: &str, line: usize, zero_ok: bool) -> Result<f64> {
    let value = raw
        .parse::<f64>()
        .with_context(|| format!("Row {line}: {key} must be numeric"))?;
    let sign = if zero_ok { "nonnegative" } else { "positive" };
    ensure!(
        value.is_finite() && (value > 0.0 || (zero_ok && value == 0.0)),
        "Row {line}: {key} must be finite and {sign}"
    );
    Ok(value)
}

fn parse_point(row: &Row, line: usize, prior: &[Point]) -> Result<Point> {
    let cycle = row.get("cycle").map(String::as_str).unwrap_or_default();
    ensure!(
        (1..=10).contains(&cycle.len()) && cycle.bytes().all(|c| c.is_ascii_digit()),
        "Row {line}: cycle must be a nonnegative integer of at most ten digits"
    );
    let cycle = cycle.parse()?;
    ensure!(
        prior.last().is_none_or(|p| cycle > p.cycle),
        "Row {line}: cycle must strictly increase within each cell"
    );
    let raw = row.get("discharge_ah").context("Missing discharge_ah")?;
    let discharge_ah = capacity(raw, "discharge_ah", line, !prior.is_empty())?;
    let charge_ah = row
        .get("charge_ah")
        .filter(|v| !v.is_empty())
        .map(|q| capacity(q, "charge_ah", line, false))
        .transpose()?;
    let reference = prior.first().map_or(discharge_ah, |p| p.discharge_ah);
    let retention_pct = discharge_ah / reference * 100.0;
    let ce_pct = charge_ah.map(|q| discharge_ah / q * 100.0);
    ensure!(
        retention_pct.is_finite() && ce_pct.is_none_or(f64::is_finite),
        "Row {line}: capacity ratio exceeds numeric range"
    );
    Ok(Point {
        cycle,
        discharge_ah,
        charge_ah,
        retention_pct,
        ce_pct,
    })
}

type Groups<'a> = BTreeMap<&'a str, BTreeMap<&'a str, Vec<Point>>>;

fn group(rows: &[Row]) -> Result<Groups<'_>> {
    let mut groups = Groups::new();
    let mut conditions = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        let line = idx + 2;
        let cell = row.get("cell_id").context("Missing cell_id")?.as_str();
        let name = row.get("condition").context("Missing condition")?.as_str();
        ensure!(
            !cell.is_empty() && !name.is_empty(),
            "Row {line}: expected nonempty cell_id and condition"
        );
        ensure!(
            *conditions.entry(cell).or_insert(name) == name,
            "Row {line}: cell_id {cell:?} appears in multiple conditions"
        );
        let points = groups.entry(name).or_default().entry(cell).or_default();
        points.push(parse_point(row, line, points)?);
    }
    Ok(groups)
}

#[derive(Default, Serialize)]
struct Endpoint {
    status: &'static str,
    last_above_cycle: u64,
    eol_cycle: Option<u64>,
    interpolated_eol_cycle: Option<f64>,
    projected_eol_cycle: Option<f64>,
    backtest_mae_pp: Option<f64>,
    backtest_train_n: Option<usize>,
    slope_pp_per_cycle: Option<f64>,
    fit_r_squared: Option<f64>,
    projection_status: &'static str,
}

fn at_or_below(value: f64, threshold: f64) -> bool {
    value <= threshold || (value - threshold).abs() <= 1e-15 * value.max(threshold)
}

impl Endpoint {
    fn detect(points: &[Point], settings: &Settings) -> Result<Self> {
        let threshold = settings.eol_pct;
        for pair in points.windows(2) {
            let (prev, current) = (&pair[0], &pair[1]);
            let (high, value) = (prev.retention_pct, current.retention_pct);
            if value < high && at_or_below(value, threshold) {
                let fraction = ((high - threshold) / (high - value)).min(1.0);
                let estimate = prev.cycle as f64 + fraction * (current.cycle - prev.cycle) as f64;
                return Ok(Self {
                    status: "observed",
                    last_above_cycle: prev.cycle,
                    eol_cycle: Some(current.cycle),
                    interpolated_eol_cycle: Some(estimate),
                    projection_status: "already_observed",
                    ..Self::default()
                });
            }
        }
        let mut result = Self {
            status: "right_censored",
            last_above_cycle: points.last().context("Empty cell")?.cycle,
            projection_status: "disabled",
            ..Self::default()
        };
        // Only right-censored cells are eligible. Scenarios never become observed events.
        if settings.project {
            result.projection_status = result.project(points, threshold)?;
        }
        Ok(result)
    }

    fn project(&mut self, points: &[Point], threshold: f64) -> Result<&'static str> {
        if points.len() < 8 {
            return Ok("too_few_samples");
        }
        let reference = points[0].cycle;
        let xy: Vec<_> = points
            .iter()
            .map(|p| ((p.cycle - reference) as f64, p.retention_pct))
            .collect();
        let split = xy.len() - xy.len().div_ceil(4);
        let (train_slope, train_intercept, _) =
            linear_fit(&xy[..split]).context("Invalid training fit")?;
        let (slope, intercept, r2) = linear_fit(&xy).context("Invalid battery fit")?;
        let holdout = &xy[split..];
        let mae = holdout
            .iter()
            .map(|&(x, y)| (train_intercept + train_slope * x - y).abs())
            .sum::<f64>()
            / holdout.len() as f64;
        ensure!(
            [train_slope, train_intercept, slope, intercept, mae, r2]
                .into_iter()
                .all(f64::is_finite),
            "Battery regression exceeds numeric range"
        );
        self.backtest_mae_pp = Some(mae);
        self.backtest_train_n = Some(split);
        self.slope_pp_per_cycle = Some(slope);
        if train_slope >= 0.0 || slope >= 0.0 {
            return Ok("non_declining");
        }
        self.fit_r_squared = Some(r2);
        if r2 < 0.95 || mae > 1.0 {
            return Ok("poor_fit_or_backtest");
        }
        let elapsed = (threshold - intercept) / slope;
        let span = xy[xy.len() - 1].0;
        if elapsed <= span || elapsed > 2.0 * span {
            return Ok("outside_horizon");
        }
        self.projected_eol_cycle = Some(elapsed + reference as f64);
        Ok("projected")
    }
}

#[derive(Serialize)]
struct Cell<'a> {
    condition: &'a str,
    cell_id: &'a str,
    n_samples: usize,
    reference_cycle: u64,
    reference_ah: f64,
    last_cycle: u64,
    last_retention_pct: f64,
    mean_ce_pct: Option<f64>,
    n_ce: usize,
    series: &'a [Point],
    #[serde(flatten)]
    endpoint: Endpoint,
}

fn summarize_cell<'a>(
    condition: &'a str,
    cell: &'a str,
    points: &'a [Point],
    settings: &Settings,
    warnings: &mut Vec<String>,
) -> Result<Cell<'a>> {
    let n = points.len();
    ensure!(
        n >= 2,
        "Cell {cell:?}: at least two observations are required"
    );
    let ce = points.iter().filter_map(|p| p.ce_pct);
    let n_ce = ce.clone().count();
    if ce.clone().any(|q| q > 100.0) {
        warnings.push(format!(
            "{cell}: CE above 100%. Check charge/discharge pairing and integration."
        ));
    }
    if n_ce < n {
        warnings.push(format!(
            "{cell}: CE is available for {n_ce} of {n} observations."
        ));
    }
    let mean_ce_pct = (n_ce > 0).then(|| ce.sum::<f64>() / n_ce as f64);
    ensure!(
        mean_ce_pct.is_none_or(f64::is_finite),
        "Battery data exceed numeric range"
    );
    let endpoint = Endpoint::detect(points, settings)?;
    if endpoint.eol_cycle.is_some_and(|cycle| {
        points
            .iter()
            .any(|p| p.cycle > cycle && !at_or_below(p.retention_pct, settings.eol_pct))
    }) {
        warnings.push(format!(
            "{cell}: capacity rose above threshold after first detection. Inspect the raw trace."
        ));
    }
    Ok(Cell {
        condition,
        cell_id: cell,
        n_samples: n,
        reference_cycle: points[0].cycle,
        reference_ah: points[0].discharge_ah,
        last_cycle: points[n - 1].cycle,
        last_retention_pct: points[n - 1].retention_pct,
        mean_ce_pct,
        n_ce,
        series: points,
        endpoint,
    })
}

#[derive(Serialize)]
struct Visit {
    cycle: u64,
    n_cells: usize,
    mean_retention_pct: f64,
    sd_retention_pct: Option<f64>,
    at_risk: Option<usize>,
    detected: Option<usize>,
    censored: Option<usize>,
    survival_pct: Option<f64>,
}

fn visits(cells: &[Cell<'_>]) -> Result<Vec<Visit>> {
    let mut values: BTreeMap<u64, Vec<f64>> = BTreeMap::new();
    for cell in cells {
        for p in cell.series {
            values.entry(p.cycle).or_default().push(p.retention_pct);
        }
    }
    values
        .into_iter()
        .map(|(cycle, samples)| {
            let n = samples.len();
            let mean = samples.iter().sum::<f64>() / n as f64;
            let sd = (n > 1).then(|| {
                let ss = samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
                (ss / (n - 1) as f64).sqrt()
            });
            ensure!(
                mean.is_finite() && sd.is_none_or(f64::is_finite),
                "Battery data exceed numeric range"
            );
            Ok(Visit {
                cycle,
                n_cells: n,
                mean_retention_pct: mean,
                sd_retention_pct: sd,
                at_risk: None,
                detected: None,
                censored: None,
                survival_pct: None,
            })
        })
        .collect()
}

/// Kaplan–Meier time to first detection. Only inspections through detection or
/// censoring constrain the shared schedule. Later visits still contribute retention.
fn detection_curve(cells: &[Cell<'_>], visits: &mut [Visit]) -> (&'static str, Option<u64>) {
    if cells.len() < 2 {
        return ("single_cell", None);
    }
    let mut schedule = Vec::new();
    let mut counts = BTreeMap::new();
    for cell in cells {
        for (idx, p) in cell.series.iter().enumerate() {
            if idx == schedule.len() {
                schedule.push(p.cycle);
            } else if schedule[idx] != p.cycle {
                return ("unaligned_cycles", None);
            }
            let (events, exits) = counts.entry(p.cycle).or_insert((0usize, 0usize));
            if Some(p.cycle) == cell.endpoint.eol_cycle {
                *events += 1;
                break;
            }
            if p.cycle == cell.last_cycle {
                *exits += 1;
            }
        }
    }
    let mut at_risk = cells.len();
    let mut survival = 1.0;
    let mut median = None;
    for visit in visits {
        let Some(&(events, exits)) = counts.get(&visit.cycle) else {
            continue;
        };
        // Events precede censoring on a shared visit.
        survival *= (at_risk - events) as f64 / at_risk as f64;
        if median.is_none() && survival <= 0.5 + 5e-15 {
            median = Some(visit.cycle);
        }
        visit.at_risk = Some(at_risk);
        visit.detected = Some(events);
        visit.censored = Some(exits);
        visit.survival_pct = Some(100.0 * survival);
        at_risk -= events + exits;
    }
    ("estimated", median)
}

fn condition(name: &str, cells: &[Cell<'_>], warnings: &mut Vec<String>) -> Result<Value> {
    let mut series = visits(cells)?;
    let (status, median) = detection_curve(cells, &mut series);
    if status == "unaligned_cycles" {
        warnings.push(format!(
            "{name}: different observation schedules. Kaplan–Meier curve omitted."
        ));
    }
    if series.iter().any(|visit| visit.n_cells != cells.len()) {
        warnings.push(format!(
            "{name}: replicate counts vary by cycle. Compare matching cells and visits."
        ));
    }
    let observed = cells
        .iter()
        .filter(|c| c.endpoint.eol_cycle.is_some())
        .count();
    Ok(json!({
        "condition": name, "n_cells": cells.len(), "n_observed": observed,
        "n_right_censored": cells.len()-observed, "series": series,
        "km_status": status, "km_median_detection_cycle": median,
    }))
}

pub(super) fn analyze(rows: &[Row], settings: &Settings) -> Result<Value> {
    ensure!(!rows.is_empty(), "Battery data must contain observations");
    let threshold = settings.eol_pct;
    ensure!(
        threshold > 0.0 && threshold < 100.0,
        "eol_pct must be strictly between 0 and 100"
    );
    let groups = group(rows)?;
    let mut cells = Vec::new();
    let mut warnings = Vec::new();
    let mut conditions = Vec::new();
    let mut group_warnings = Vec::new();
    for (&name, traces) in &groups {
        let first = cells.len();
        for (&cell, points) in traces {
            cells.push(summarize_cell(name, cell, points, settings, &mut warnings)?);
        }
        conditions.push(condition(name, &cells[first..], &mut group_warnings)?);
    }
    warnings.extend(group_warnings);
    if cells
        .iter()
        .any(|c| c.endpoint.projected_eol_cycle.is_some())
    {
        warnings.push(
            "Linear projections assume unchanged fade. A later knee can invalidate them.".into(),
        );
    }
    let mut result = json!({"eol_pct": threshold, "cells": cells, "warnings": warnings});
    result["conditions"] = Value::Array(conditions);
    Ok(result)
}

#[cfg(test)]
mod tests;
