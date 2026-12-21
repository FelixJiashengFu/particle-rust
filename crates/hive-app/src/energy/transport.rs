//! Fit native charge-transport CSVs without inferring cycle life or SI conductivity.
use anyhow::{ensure, Context, Result};
use hive_analytics::{linear_fit, transport::ChargeTransportRow as Lag};
use serde::Serialize;
use serde_json::{json, Value};

use super::{Row, Settings};

fn close(x: f64, y: f64, tolerance: f64) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= tolerance * x.abs().max(y.abs())
}

fn validate(p: &Lag, line: usize) -> Result<()> {
    ensure!(
        matches!(p.dimensions, 2 | 3) && p.charged_particles >= 2,
        "Row {line}: expected 2D or 3D and at least two charged particles"
    );
    ensure!(
        p.kbt > 0.0 && p.cell_measure > 0.0 && p.lag_time > 0.0,
        "Row {line}: kbt, cell_measure and lag_time must be positive"
    );
    let (c, s) = (p.collective_msd, p.self_msd);
    let denom = 2.0 * p.dimensions as f64 * p.cell_measure * p.kbt * p.lag_time;
    ensure!(
        c >= 0.0 && s >= 0.0 && denom.is_finite() && denom > 0.0,
        "Row {line}: invalid MSD or conductivity denominator"
    );
    // Cauchy–Schwarz bound on the sum of charge-weighted displacements.
    ensure!(
        c <= s * p.charged_particles as f64 * (1.0 + 1e-10),
        "Row {line}: collective_msd exceeds charged_particles × self_msd"
    );
    let valid_ratio = match p.collective_over_self {
        Some(value) => s > 0.0 && close(value, c / s, 1e-9),
        None => s == 0.0,
    };
    ensure!(
        valid_ratio,
        "Row {line}: collective_over_self inconsistent with native MSDs and normalization"
    );
    for (key, value, target) in [
        ("distinct_msd", p.distinct_msd, c - s),
        ("sigma_collective_lag", p.sigma_collective_lag, c / denom),
        ("sigma_self_lag", p.sigma_self_lag, s / denom),
    ] {
        ensure!(
            close(value, target, 1e-9),
            "Row {line}: {key} inconsistent with native MSDs and normalization"
        );
    }
    Ok(())
}

fn parse(row: &Row, line: usize) -> Result<Lag> {
    let field = |key: &str| {
        row.get(key)
            .with_context(|| format!("Row {line}: missing {key}"))
    };
    let number = |key: &str| -> Result<f64> {
        let value = field(key)?
            .parse::<f64>()
            .with_context(|| format!("Row {line}: invalid {key}"))?;
        ensure!(value.is_finite(), "Row {line}: invalid {key}");
        Ok(value)
    };
    let integer = |key: &str| -> Result<usize> {
        let text = field(key)?;
        let error = || format!("Row {line}: {key} must be a positive integer");
        let value = text.parse::<usize>().with_context(error)?;
        ensure!(
            value > 0 && text.len() <= 20 && text.bytes().all(|b| b.is_ascii_digit()),
            "{}",
            error()
        );
        Ok(value)
    };
    let p = Lag {
        lag_frames: integer("lag_frames")?,
        lag_time: number("lag_time")?,
        origins: integer("origins")?,
        dimensions: integer("dimensions")?,
        cell_measure: number("cell_measure")?,
        kbt: number("kbt")?,
        charged_particles: integer("charged_particles")?,
        collective_msd: number("collective_msd")?,
        self_msd: number("self_msd")?,
        distinct_msd: number("distinct_msd")?,
        collective_over_self: (!field("collective_over_self")?.is_empty())
            .then(|| number("collective_over_self"))
            .transpose()?,
        sigma_collective_lag: number("sigma_collective_lag")?,
        sigma_self_lag: number("sigma_self_lag")?,
    };
    validate(&p, line)?;
    Ok(p)
}

fn trajectory(rows: &[Row]) -> Result<Vec<Lag>> {
    let points = rows
        .iter()
        .enumerate()
        .map(|(i, row)| parse(row, i + 2))
        .collect::<Result<Vec<_>>>()?;
    let first = points.first().context("No transport observations")?;
    for (i, p) in points.iter().enumerate() {
        let line = i + 2;
        ensure!(
            p.charged_particles == first.charged_particles
                && p.dimensions == first.dimensions
                && p.kbt == first.kbt
                && p.cell_measure == first.cell_measure,
            "Row {line}: mixed trajectory metadata"
        );
        ensure!(
            p.lag_frames == i + 1 && first.origins.checked_sub(i) == Some(p.origins),
            "Row {line}: expected consecutive lag_frames from one with decreasing origins"
        );
        ensure!(
            close(p.lag_time, p.lag_frames as f64 * first.lag_time, 1e-10),
            "Row {line}: inconsistent lag_time grid"
        );
    }
    Ok(points)
}

fn finite(value: f64) -> Result<f64> {
    ensure!(value.is_finite(), "Transport fit exceeds numeric range");
    Ok(value)
}

#[derive(Serialize)]
struct Sample {
    lag_time: f64,
    origins: usize,
    msd: f64,
    sigma_lag: f64,
    fitted_msd: Option<f64>,
}

#[derive(Serialize)]
struct Fit {
    component: &'static str,
    n_lags: usize,
    first_lag: f64,
    last_lag: f64,
    min_origins: usize,
    slope: f64,
    intercept: f64,
    r_squared: Option<f64>,
    sigma: Option<f64>,
    sigma_trim_start: Option<f64>,
    sigma_trim_end: Option<f64>,
    sensitivity_pct: Option<f64>,
    series: Vec<Sample>,
}

fn component_fit(
    component: &'static str,
    points: &[Lag],
    window: &[Lag],
    normalization: f64,
    warnings: &mut Vec<String>,
) -> Result<Fit> {
    let observables = |p: &Lag| {
        if component == "collective" {
            (p.collective_msd, p.sigma_collective_lag)
        } else {
            (p.self_msd, p.sigma_self_lag)
        }
    };
    let xy: Vec<_> = window
        .iter()
        .map(|p| (p.lag_time, observables(p).0))
        .collect();
    let n = xy.len();
    let trim = n / 4;
    let fit =
        |pairs: &[(f64, f64)]| linear_fit(pairs).context("Transport fit exceeds numeric precision");
    let (slope, intercept, r2) = fit(&xy)?;
    finite(intercept)?;
    // Constant curves have undefined correlation despite a perfect residual fit.
    let r_squared = if xy.iter().all(|p| p.1 == xy[0].1) {
        None
    } else {
        Some(finite(r2)?)
    };
    let sigma = finite(slope / normalization)?;
    let later = finite(fit(&xy[trim..])?.0 / normalization)?;
    let earlier = finite(fit(&xy[..n - trim])?.0 / normalization)?;
    let sensitivity_pct = if sigma > 0.0 {
        Some(finite(
            100.0
                * (later / sigma - 1.0)
                    .abs()
                    .max((earlier / sigma - 1.0).abs()),
        )?)
    } else {
        None
    };
    if sigma.min(later).min(earlier) <= 0.0 {
        warnings.push(format!(
            "{component}: a nonpositive slope prevents a stable positive transport estimate."
        ));
    }
    if r_squared.is_none_or(|v| v < 0.95) {
        warnings.push(format!(
            "{component}: weak or undefined linear fit. Inspect the selected lag range."
        ));
    }
    if sensitivity_pct.is_some_and(|s| s > 20.0) {
        warnings.push(format!(
            "{component}: changing the window shifts the slope by more than 20%."
        ));
    }
    let first_lag = window[0].lag_time;
    let last_lag = window[n - 1].lag_time;
    let mut series = Vec::with_capacity(points.len());
    for p in points {
        let (msd, sigma_lag) = observables(p);
        let fitted_msd = (first_lag..=last_lag)
            .contains(&p.lag_time)
            .then(|| finite(slope * p.lag_time + intercept))
            .transpose()?;
        series.push(Sample {
            lag_time: p.lag_time,
            origins: p.origins,
            msd,
            sigma_lag,
            fitted_msd,
        });
    }
    Ok(Fit {
        component,
        n_lags: n,
        first_lag,
        last_lag,
        min_origins: window[n - 1].origins,
        slope,
        intercept,
        r_squared,
        sigma: (sigma >= 0.0).then_some(sigma),
        sigma_trim_start: (later >= 0.0).then_some(later),
        sigma_trim_end: (earlier >= 0.0).then_some(earlier),
        sensitivity_pct,
        series,
    })
}

pub(super) fn analyze(rows: &[Row], settings: &Settings) -> Result<Value> {
    let (start, stop) = (settings.start, settings.stop);
    ensure!(
        start.is_finite() && stop.is_finite() && 0.0 <= start && start < stop,
        "Specify a finite lag-time window with 0 <= start < stop"
    );
    let points = trajectory(rows)?;
    // Native times can reflect a simulation step originally represented in f32.
    let left = points.partition_point(|p| p.lag_time < start * (1.0 - 1e-6));
    let right = points.partition_point(|p| p.lag_time <= stop * (1.0 + 1e-6));
    let window = &points[left..right];
    ensure!(
        window.len() >= 4,
        "Fit window must contain at least four sampled lag times"
    );
    let first = &points[0];
    let normalization = finite(2.0 * first.dimensions as f64 * first.cell_measure * first.kbt)?;
    let mut warnings = vec![
        "Overlapping time origins and lag values are correlated. Compare independent seeds and box sizes.".into(),
        "Reduced-unit fits require a diffusive regime. They do not predict battery cycle life.".into(),
    ];
    if window[window.len() - 1].origins < 10 {
        warnings.push("Fewer than ten time origins at the last selected lag.".into());
    }
    if stop > points[points.len() - 1].lag_time * (1.0 + 1e-6) {
        warnings.push(
            "Requested stop exceeds the last available lag. Fit uses sampled lags only.".into(),
        );
    }
    let collective = component_fit("collective", &points, window, normalization, &mut warnings)?;
    let independent = component_fit("self", &points, window, normalization, &mut warnings)?;
    let haven_ratio = match (collective.sigma, independent.sigma) {
        (Some(c), Some(s)) if c > 0.0 => Some(finite(s / c)?),
        _ => None,
    };
    Ok(json!({
        "start": start, "stop": stop, "dimensions": first.dimensions,
        "cell_measure": first.cell_measure, "kbt": first.kbt, "charged_particles": first.charged_particles,
        "fits": [collective, independent], "haven_ratio": haven_ratio, "warnings": warnings,
        "conditions": [],
    }))
}

#[cfg(test)]
mod tests;
