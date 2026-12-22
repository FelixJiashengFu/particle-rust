use std::collections::HashSet;

use anyhow::{ensure, Result};

use super::{Bin, Options, Overlap, Profile, Window, WindowStats};

fn validate(windows: &[Window], options: Options) -> Result<()> {
    ensure!(
        (2..=256).contains(&windows.len()),
        "expected 2..=256 windows"
    );
    ensure!(
        (2..=16_384).contains(&options.bins),
        "expected 2..=16384 bins"
    );
    ensure!(
        (1..=1_000_000).contains(&options.max_iterations),
        "expected 1..=1000000 iterations"
    );
    ensure!(
        options.tolerance.is_finite() && options.tolerance > 0.0,
        "tolerance must be positive and finite"
    );
    ensure!(
        options.min < options.max && (options.max - options.min).is_finite(),
        "expected finite increasing histogram bounds with finite span"
    );
    let mut labels = HashSet::new();
    for w in windows {
        ensure!(
            !w.label.trim().is_empty() && labels.insert(w.label.trim()),
            "expected distinct nonempty window labels"
        );
        ensure!(!w.samples.is_empty(), "empty window {:?}", w.label);
        ensure!(
            w.center.is_finite() && w.kappa.is_finite() && w.kappa > 0.0,
            "window {:?} needs a finite center and positive finite kappa",
            w.label
        );
    }
    Ok(())
}

pub(super) fn build(windows: &[Window], options: Options) -> Result<Profile> {
    validate(windows, options)?;
    let width = (options.max - options.min) / options.bins as f64;
    let edges: Vec<_> = (1..options.bins)
        .map(|j| options.min + j as f64 * width)
        .collect();
    let mut bins = Vec::with_capacity(options.bins);
    let mut lower = options.min;
    for (j, upper) in edges.iter().copied().chain([options.max]).enumerate() {
        let center = options.min + (j as f64 + 0.5) * width;
        ensure!(
            lower < center && center < upper,
            "histogram bin {j} is too narrow to resolve in floating point"
        );
        lower = upper;
        bins.push(Bin {
            center,
            count: 0,
            contributing_windows: 0,
            probability: 0.0,
            free_energy_kbt: None,
        });
    }

    let mut counts = Vec::with_capacity(windows.len());
    let mut stats = Vec::with_capacity(windows.len());
    for w in windows {
        let mut row = vec![0_usize; bins.len()];
        for (index, &x) in w.samples.iter().enumerate() {
            ensure!(
                (options.min..=options.max).contains(&x),
                "window {:?} sample {index} ({x}) must be finite and inside [{}, {}]",
                w.label,
                options.min,
                options.max
            );
            let j = edges.partition_point(|&edge| edge <= x);
            row[j] += 1;
            bins[j].count += 1;
            if row[j] == 1 {
                bins[j].contributing_windows += 1;
            }
        }
        counts.push(row);
        stats.push(WindowStats {
            label: w.label.clone(),
            center: w.center,
            kappa: w.kappa,
            count: w.samples.len(),
            offset_kbt: 0.0,
        });
    }
    ensure!(
        bins.iter().filter(|b| b.count > 0).count() >= 2,
        "WHAM requires at least two occupied bins"
    );
    check_connectivity(&counts, windows)?;
    Ok(Profile {
        bins,
        windows: stats,
        adjacent_overlap: adjacent_overlap(&counts, windows),
        iterations: 0,
        residual: 0.0,
        bin_width: width,
    })
}

/// Traverse the bipartite window-bin graph. Visit each row and column once,
/// even if every window samples every bin.
fn check_connectivity(counts: &[Vec<usize>], windows: &[Window]) -> Result<()> {
    let mut seen_bins = vec![false; counts[0].len()];
    let mut seen_windows = vec![false; windows.len()];
    seen_windows[0] = true;
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        for (j, &count) in counts[i].iter().enumerate() {
            if count == 0 || seen_bins[j] {
                continue;
            }
            seen_bins[j] = true;
            for (k, row) in counts.iter().enumerate() {
                if row[j] > 0 && !seen_windows[k] {
                    seen_windows[k] = true;
                    stack.push(k);
                }
            }
        }
    }
    for (w, connected) in windows.iter().zip(seen_windows) {
        ensure!(
            connected,
            "disconnected histogram overlap between windows {:?} and {:?}",
            windows[0].label,
            w.label
        );
    }
    Ok(())
}

fn adjacent_overlap(counts: &[Vec<usize>], windows: &[Window]) -> Vec<Overlap> {
    let mut order: Vec<_> = (0..windows.len()).collect();
    order.sort_by(|&a, &b| windows[a].center.total_cmp(&windows[b].center));
    order
        .windows(2)
        .map(|pair| {
            let (a, b) = (pair[0], pair[1]);
            let n = windows[a].samples.len() as f64;
            let m = windows[b].samples.len() as f64;
            let coefficient = counts[a]
                .iter()
                .zip(&counts[b])
                .map(|(&x, &y)| (x as f64 / n).min(y as f64 / m))
                .sum::<f64>()
                .min(1.0);
            Overlap {
                left: windows[a].label.clone(),
                right: windows[b].label.clone(),
                coefficient,
            }
        })
        .collect()
}
