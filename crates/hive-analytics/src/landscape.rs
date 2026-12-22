//! Equilibrium histograms for two equally spaced, paired collective variables.
//!
//! Supply one continuous time series with linear relative statistical weights.
//! Equilibration, regular sampling and the origin of weights must be checked
//! upstream. No smoothing, pseudocounts or geometric Jacobian are applied.

mod regions;
#[cfg(test)]
mod tests;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

pub use regions::{
    compare_regions, compare_regions_interruptible, Bootstrap, Comparison, Interval, Population,
    Region,
};

pub const MAX_SAMPLES: usize = 1_000_000;
pub const MAX_BINS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub x: f64,
    pub y: f64,
    /// Nonnegative relative weight. Use one for ordinary equilibrium observations.
    pub weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Axis {
    pub min: f64,
    pub max: f64,
    pub bins: usize,
    pub periodic: bool,
}

impl Axis {
    pub fn width(self) -> f64 {
        (self.max - self.min) / self.bins as f64
    }

    pub fn center(self, index: usize) -> f64 {
        self.min + (index as f64 + 0.5) * self.width()
    }

    /// Internal edges belong to the right bin. At the periodic seam max maps to min.
    fn index(self, value: f64) -> Result<usize> {
        let coordinate = self.coordinate(value)?;
        // Correct the rounded quotient against the actual internal edges.
        let dx = self.width();
        let mut i = (((coordinate - self.min) / dx) as usize).min(self.bins - 1);
        if i > 0 && coordinate < self.min + i as f64 * dx {
            i -= 1;
        } else if i + 1 < self.bins && coordinate >= self.min + (i + 1) as f64 * dx {
            i += 1;
        }
        Ok(i)
    }

    fn coordinate(self, value: f64) -> Result<f64> {
        ensure!(value.is_finite(), "non-finite coordinate");
        let coordinate = if (self.min..self.max).contains(&value) {
            value
        } else if self.periodic {
            let period = self.max - self.min;
            let delta = value - self.min;
            let shifted = if delta.is_finite() {
                delta.rem_euclid(period)
            } else {
                (value.rem_euclid(period) - self.min.rem_euclid(period)).rem_euclid(period)
            };
            self.min + shifted
        } else {
            ensure!(value == self.max, "coordinate {value} outside grid");
            return Ok(self.max);
        };
        Ok(coordinate)
    }

    fn validate(self) -> Result<()> {
        ensure!(
            (2..=MAX_BINS).contains(&self.bins),
            "expected 2..={MAX_BINS} bins"
        );
        let dx = self.width();
        ensure!(dx.is_finite() && dx > 0.0, "invalid axis bounds");
        let mut left = self.min;
        for i in 0..self.bins {
            let right = if i + 1 == self.bins {
                self.max
            } else {
                self.min + (i + 1) as f64 * dx
            };
            ensure!(
                left < self.center(i) && self.center(i) < right,
                "unresolvable bin {i}"
            );
            left = right;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Cell {
    /// Raw observations, including zero-weight rows.
    pub count: usize,
    pub probability: f64,
    /// None for zero support. Computed in log space even if probability underflows.
    pub free_energy_kbt: Option<f64>,
    /// Kish weight ESS, without any time correlation correction.
    pub kish_ess: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Surface {
    pub x: Axis,
    pub y: Axis,
    /// Row-major, cell (i, j) has index j * x.bins + i.
    pub cells: Vec<Cell>,
    /// Each marginal PMF is zeroed at its own most populated bin.
    pub marginal_x: Vec<Cell>,
    pub marginal_y: Vec<Cell>,
    pub count: usize,
    pub positive_count: usize,
    pub kish_ess: f64,
    /// Total variation of the two equal halves (odd middle row omitted).
    /// Undefined if either half has no positive weight.
    pub split_tv: Option<f64>,
    pub occupied_cells: usize,
    /// Four-neighbor connected components of positive mass, respecting seams.
    pub components: usize,
    /// Fraction of mass in cells with Kish ESS below five.
    pub low_ess_mass: f64,
    pub max_weight_fraction: f64,
}

// Keep sums relative to a local maximum. This avoids squaring raw weights,
// losing tiny isolated bins or overflowing sums of very large finite weights.
#[derive(Clone, Copy, Default)]
struct Sum {
    scale: f64,
    value: f64,
}

impl Sum {
    fn add(&mut self, weight: f64) {
        if weight > self.scale {
            self.value = self.value * (self.scale / weight) + 1.0;
            self.scale = weight;
        } else if weight > 0.0 {
            self.value += weight / self.scale;
        }
    }

    fn log(self) -> Option<f64> {
        (self.scale > 0.0).then(|| self.scale.ln() + self.value.ln())
    }

    fn fraction(self, total: Self) -> f64 {
        if self.scale == 0.0 {
            return 0.0;
        }
        let ratio = self.scale / total.scale;
        if ratio < f64::MIN_POSITIVE {
            return (self.scale.ln() - total.scale.ln() + (self.value / total.value).ln()).exp();
        }
        (ratio * (self.value / total.value)).min(1.0)
    }
}

#[derive(Clone, Copy, Default)]
struct Mass {
    count: usize,
    positive: usize,
    sum: Sum,
    squares: f64,
}

impl Mass {
    fn add(&mut self, weight: f64) {
        self.count += 1;
        if weight > 0.0 {
            self.positive += 1;
            if weight > self.sum.scale {
                self.squares *= (self.sum.scale / weight).powi(2);
            }
            self.sum.add(weight);
            self.squares += (weight / self.sum.scale).powi(2);
        }
    }

    fn ess(self) -> f64 {
        if self.positive == 0 {
            return 0.0;
        }
        (self.sum.value.powi(2) / self.squares).clamp(1.0, self.positive as f64)
    }
}

fn cells(masses: &[Mass], total: Sum) -> Vec<Cell> {
    let peak = masses
        .iter()
        .filter_map(|m| m.sum.log())
        .fold(f64::NEG_INFINITY, f64::max);
    masses
        .iter()
        .map(|m| Cell {
            count: m.count,
            probability: m.sum.fraction(total),
            free_energy_kbt: m.sum.log().map(|lp| peak - lp),
            kish_ess: m.ess(),
        })
        .collect()
}

fn validate(n: usize, x: Axis, y: Axis) -> Result<()> {
    ensure!(
        (2..=MAX_SAMPLES).contains(&n),
        "expected 2..={MAX_SAMPLES} observations"
    );
    x.validate().context("invalid x axis")?;
    y.validate().context("invalid y axis")
}

fn indices(sample: Observation, x: Axis, y: Axis) -> Result<(usize, usize)> {
    ensure!(
        sample.weight.is_finite() && sample.weight >= 0.0,
        "expected finite nonnegative weight"
    );
    Ok((
        x.index(sample.x).context("invalid x")?,
        y.index(sample.y).context("invalid y")?,
    ))
}

/// Estimate weighted bin probabilities and screening diagnostics. Sparse or
/// disconnected support and large split TV merit further sampling checks.
pub fn analyze(samples: &[Observation], x: Axis, y: Axis) -> Result<Surface> {
    let n = samples.len();
    validate(n, x, y)?;
    let size = x.bins * y.bins;
    let mut total = Mass::default();
    let mut masses = vec![Mass::default(); size];
    let mut mx = vec![Mass::default(); x.bins];
    let mut my = vec![Mass::default(); y.bins];
    let mut halves = vec![[Sum::default(); 2]; size];
    let mut sums = [Sum::default(); 2];
    for (row, &sample) in samples.iter().enumerate() {
        let (i, j) = indices(sample, x, y).with_context(|| format!("observation {}", row + 1))?;
        let k = j * x.bins + i;
        let w = sample.weight;
        total.add(w);
        masses[k].add(w);
        mx[i].add(w);
        my[j].add(w);
        if row < n / 2 || row >= n - n / 2 {
            let half = usize::from(row >= n / 2);
            halves[k][half].add(w);
            sums[half].add(w);
        }
    }
    ensure!(total.positive > 0, "all sample weights are zero");
    let split_tv = sums.iter().all(|s| s.scale > 0.0).then(|| {
        let l1 = halves
            .iter()
            .map(|pair| (pair[0].fraction(sums[0]) - pair[1].fraction(sums[1])).abs())
            .sum::<f64>();
        (0.5 * l1).min(1.0)
    });
    drop(halves);
    let grid = cells(&masses, total.sum);
    let low_ess_mass = grid
        .iter()
        .filter(|c| c.kish_ess < 5.0)
        .map(|c| c.probability)
        .sum::<f64>()
        .min(1.0);
    let occupied_cells = masses.iter().filter(|m| m.positive > 0).count();
    Ok(Surface {
        x,
        y,
        components: components(&grid, x, y),
        occupied_cells,
        cells: grid,
        marginal_x: cells(&mx, total.sum),
        marginal_y: cells(&my, total.sum),
        count: n,
        positive_count: total.positive,
        kish_ess: total.ess(),
        max_weight_fraction: 1.0 / total.sum.value,
        low_ess_mass,
        split_tv,
    })
}

fn components(grid: &[Cell], x: Axis, y: Axis) -> usize {
    let mut unseen: Vec<_> = grid.iter().map(|c| c.free_energy_kbt.is_some()).collect();
    let mut stack = Vec::new();
    let mut components = 0;
    for start in 0..grid.len() {
        if !std::mem::take(&mut unseen[start]) {
            continue;
        }
        components += 1;
        stack.push(start);
        while let Some(k) = stack.pop() {
            let (i, j) = (k % x.bins, k / x.bins);
            let mut visit = |col, row| {
                let other: usize = row * x.bins + col;
                if std::mem::take(&mut unseen[other]) {
                    stack.push(other);
                }
            };
            if i > 0 || x.periodic {
                visit((i + x.bins - 1) % x.bins, j);
            }
            if i + 1 < x.bins || x.periodic {
                visit((i + 1) % x.bins, j);
            }
            if j > 0 || y.periodic {
                visit(i, (j + y.bins - 1) % y.bins);
            }
            if j + 1 < y.bins || y.periodic {
                visit(i, (j + 1) % y.bins);
            }
        }
    }
    components
}
