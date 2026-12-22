use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{ensure, Context, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use super::{indices, validate, Axis, Mass, Observation, Sum};

/// Zero-based inclusive bin ranges. A reversed range crosses a periodic seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Region {
    pub x_start: usize,
    pub x_end: usize,
    pub y_start: usize,
    pub y_end: usize,
}

impl Region {
    fn validate(self, x: Axis, y: Axis) -> Result<()> {
        for (start, end, axis) in [(self.x_start, self.x_end, x), (self.y_start, self.y_end, y)] {
            ensure!(start < axis.bins && end < axis.bins, "region outside grid");
            ensure!(
                start <= end || axis.periodic,
                "reversed region requires a periodic axis"
            );
        }
        Ok(())
    }

    pub fn contains(self, i: usize, j: usize) -> bool {
        let within = |k, start, end| {
            if start <= end {
                start <= k && k <= end
            } else {
                k >= start || k <= end
            }
        };
        within(i, self.x_start, self.x_end) && within(j, self.y_start, self.y_end)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bootstrap {
    pub replicates: usize,
    pub block_size: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Population {
    pub count: usize,
    pub positive_count: usize,
    pub probability: f64,
    pub kish_ess: f64,
    /// Zero-based sample index nearest the center of the most populated cell,
    /// in units of bin widths. Ties use lowest row-major bin, then earliest row.
    pub representative: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Interval {
    pub requested: usize,
    pub valid: usize,
    pub lower_kbt: Option<f64>,
    pub upper_kbt: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Comparison {
    pub a: Population,
    pub b: Population,
    /// -ln(P_B / P_A). Undefined when either region has no positive observations.
    pub delta_f_kbt: Option<f64>,
    pub interval: Option<Interval>,
}

/// Compare the integrated probabilities of two disjoint, fixed rectangles.
pub fn compare_regions(
    samples: &[Observation],
    x: Axis,
    y: Axis,
    a: Region,
    b: Region,
    bootstrap: Option<Bootstrap>,
) -> Result<Comparison> {
    compare_regions_interruptible(samples, x, y, a, b, bootstrap, &AtomicBool::new(false))
}

#[derive(Default, Clone, Copy)]
struct Candidate {
    sum: Sum,
    distance: f64,
    index: usize,
}

fn population(
    mass: Mass,
    total: Sum,
    bins: &[Candidate],
    region: Region,
    columns: usize,
) -> Population {
    let mut representative = None;
    let mut peak = f64::NEG_INFINITY;
    for (k, bin) in bins.iter().enumerate() {
        if let Some(lp) = bin.sum.log() {
            if lp > peak && region.contains(k % columns, k / columns) {
                representative = Some(bin.index);
                peak = lp;
            }
        }
    }
    Population {
        count: mass.count,
        positive_count: mass.positive,
        probability: mass.sum.fraction(total),
        kish_ess: mass.ess(),
        representative,
    }
}

/// Supports cancellation during input processing and between bootstrap draws.
pub fn compare_regions_interruptible(
    samples: &[Observation],
    x: Axis,
    y: Axis,
    a: Region,
    b: Region,
    bootstrap: Option<Bootstrap>,
    cancel: &AtomicBool,
) -> Result<Comparison> {
    let n = samples.len();
    validate(n, x, y)?;
    a.validate(x, y).context("region A")?;
    b.validate(x, y).context("region B")?;
    for j in 0..y.bins {
        for i in 0..x.bins {
            ensure!(
                !a.contains(i, j) || !b.contains(i, j),
                "regions A and B overlap"
            );
        }
    }
    if let Some(cfg) = bootstrap {
        ensure!(
            (50..=1000).contains(&cfg.replicates),
            "expected 50..=1000 bootstrap draws"
        );
        ensure!(
            cfg.block_size > 0 && n / cfg.block_size >= 4,
            "need at least four complete blocks"
        );
    }
    let mut bins = vec![Candidate::default(); x.bins * y.bins];
    let mut total = Sum::default();
    let (mut ma, mut mb) = (Mass::default(), Mass::default());
    let mut series = bootstrap.map(|_| Vec::with_capacity(n));
    for (row, &sample) in samples.iter().enumerate() {
        ensure!(!cancel.load(Ordering::Relaxed), "region analysis cancelled");
        let (i, j) = indices(sample, x, y).with_context(|| format!("observation {}", row + 1))?;
        let w = sample.weight;
        total.add(w);
        // Pack disjoint contributions into one signed value per frame. Outside
        // rows and zeros stay in the series so block resampling retains timing.
        let contribution = if a.contains(i, j) {
            ma.add(w);
            w
        } else if b.contains(i, j) {
            mb.add(w);
            -w
        } else {
            0.0
        };
        if let Some(values) = &mut series {
            values.push(contribution);
        }
        if contribution != 0.0 {
            let bin = &mut bins[j * x.bins + i];
            let dx = (x.coordinate(sample.x)? - x.center(i)) / x.width();
            let dy = (y.coordinate(sample.y)? - y.center(j)) / y.width();
            let distance = dx * dx + dy * dy;
            if bin.sum.scale == 0.0 || distance < bin.distance {
                bin.index = row;
                bin.distance = distance;
            }
            bin.sum.add(w);
        }
    }
    ensure!(total.scale > 0.0, "all sample weights are zero");
    let delta_f_kbt = difference(ma.sum, mb.sum);
    let interval = bootstrap
        .zip(series)
        .map(|(cfg, values)| estimate(&values, cfg, delta_f_kbt.is_some(), cancel))
        .transpose()?;
    Ok(Comparison {
        a: population(ma, total, &bins, a, x.bins),
        b: population(mb, total, &bins, b, x.bins),
        delta_f_kbt,
        interval,
    })
}

fn difference(a: Sum, b: Sum) -> Option<f64> {
    Some(a.log()? - b.log()?)
}

fn draw(values: &[f64], block: usize, rng: &mut ChaCha8Rng) -> Option<f64> {
    let n = values.len();
    let mut a = Sum::default();
    let mut b = Sum::default();
    for offset in (0..n).step_by(block) {
        let start = rng.gen_range(0..n);
        let len = block.min(n - offset);
        for &w in values[start..].iter().chain(&values[..start]).take(len) {
            if w > 0.0 {
                a.add(w);
            } else if w < 0.0 {
                b.add(-w);
            }
        }
    }
    difference(a, b)
}

// Percentile interval with linear interpolation. Report the usable count even
// when missing populations make too many replicates undefined.
fn estimate(
    values: &[f64],
    cfg: Bootstrap,
    supported: bool,
    cancel: &AtomicBool,
) -> Result<Interval> {
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let requested = cfg.replicates;
    let mut draws = Vec::with_capacity(requested);
    if supported {
        for _ in 0..requested {
            ensure!(!cancel.load(Ordering::Relaxed), "bootstrap cancelled");
            if let Some(delta) = draw(values, cfg.block_size, &mut rng) {
                draws.push(delta);
            }
        }
    }
    let valid = draws.len();
    draws.sort_unstable_by(f64::total_cmp);
    let quantile = |p: f64| {
        if valid * 10 < requested * 9 {
            return None;
        }
        let h = (valid - 1) as f64 * p;
        let lo = draws[h.floor() as usize];
        let hi = draws[h.ceil() as usize];
        Some(lo * (1.0 - h.fract()) + hi * h.fract())
    };
    Ok(Interval {
        requested,
        valid,
        lower_kbt: quantile(0.025),
        upper_kbt: quantile(0.975),
    })
}
