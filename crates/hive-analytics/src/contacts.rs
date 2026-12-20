//! Continuous pair survival and endpoint contact probabilities for periodic trajectories.
mod timeline;

use std::collections::{BTreeMap, HashSet};

use anyhow::{ensure, Result};
use glam::DVec3;
use rayon::prelude::*;

use crate::spatial::PeriodicGridF64;
use crate::trajectory::{minimum_image, Frame, Trajectory};

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ContactSurvivalRow {
    pub lag_frames: usize,
    pub lag_time: f64,
    pub origins: usize,
    pub pair_origins: u64,
    pub continuous_pairs: u64,
    pub endpoint_pairs: u64,
    pub survival: Option<f64>,
    pub endpoint_probability: Option<f64>,
}

fn checked_ratio(numerator: f64, denominator: f64) -> Result<Option<f64>> {
    if denominator == 0.0 {
        return Ok(None);
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(Some(value))
}

/// Finds all deduplicated `(tracer_idx, site_idx)` pairs within `cutoff` (inclusive, minimum-image).
fn frame_contact_pairs(
    frame: &Frame,
    left: &[usize],
    right: &[usize],
    cell: DVec3,
    dimensions: usize,
    cutoff: f64,
) -> Vec<(usize, usize)> {
    let cutoff_sq = cutoff * cutoff;
    let grid = PeriodicGridF64::build(&frame.positions, right, cell, dimensions == 3, cutoff);
    let mut pairs = Vec::new();
    for &i in left {
        let pos_i = frame.positions[i];
        grid.for_each_candidate(pos_i, |j| {
            let dr = minimum_image(pos_i - frame.positions[j], cell);
            if dr.length_squared() <= cutoff_sq {
                pairs.push((i, j));
            }
        });
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

#[cfg(test)]
fn frame_contacts(
    frame: &Frame,
    left: &[usize],
    right: &[usize],
    cell: DVec3,
    dimensions: usize,
    cutoff: f64,
) -> HashSet<(usize, usize)> {
    frame_contact_pairs(frame, left, right, cell, dimensions, cutoff)
        .into_iter()
        .collect()
}

/// Computes continuous survival and endpoint return probabilities from per-frame contact sets.
pub fn survival_from_history(
    history: &[HashSet<(usize, usize)>],
    max_lag: usize,
    dt: f64,
) -> Result<Vec<ContactSurvivalRow>> {
    ensure!(
        !history.is_empty() && max_lag < history.len(),
        "invalid lag range for contact history"
    );
    let prefix = timeline::prefix_counts_from_lens(history.iter().map(HashSet::len));
    let entries: Vec<(usize, usize, u32)> = history
        .par_iter()
        .enumerate()
        .flat_map_iter(|(frame, set)| {
            let f = frame as u32;
            set.iter().map(move |&(i, j)| (i, j, f))
        })
        .collect();
    timeline::survival_from_entries(history.len(), &prefix, entries, max_lag, dt)
}

/// Computes continuous pair survival and endpoint contact probabilities for `tracer`–`site` pairs.
pub fn contact_survival(
    data: &Trajectory,
    tracer: &str,
    site: &str,
    cutoff: f64,
    max_lag: Option<usize>,
) -> Result<Vec<ContactSurvivalRow>> {
    data.check_cutoff(cutoff)?;
    ensure!(tracer != site, "choose two different species");
    let left = data.species(tracer)?;
    let right = data.species(site)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let per_frame: Vec<Vec<(usize, usize)>> = data
        .frames
        .par_iter()
        .map(|frame| frame_contact_pairs(frame, &left, &right, data.cell, data.dimensions, cutoff))
        .collect();
    let num_frames = per_frame.len();
    let prefix = timeline::prefix_counts_from_lens(per_frame.iter().map(Vec::len));
    let entries: Vec<(usize, usize, u32)> = per_frame
        .into_par_iter()
        .enumerate()
        .flat_map_iter(|(frame, pairs)| {
            let f = frame as u32;
            pairs.into_iter().map(move |(i, j)| (i, j, f))
        })
        .collect();
    timeline::survival_from_entries(num_frames, &prefix, entries, max, dt)
}

/// Summarizes continuous contact survival into scalar observables:
/// `continuous_residence_time` (trapezoidal integral of survival over the lag grid)
/// and `endpoint_retention` (final-lag endpoint contact probability).
pub fn contact_scalars(rows: &[ContactSurvivalRow], dt: f64) -> BTreeMap<String, Option<f64>> {
    let mut residence = if rows.len() >= 2 { Some(0.0) } else { None };
    if let Some(ref mut integral) = residence {
        for pair in rows.windows(2) {
            match (pair[0].survival, pair[1].survival) {
                (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
                    *integral += 0.5 * (a + b) * dt;
                }
                _ => {
                    residence = None;
                    break;
                }
            }
        }
    }
    let endpoint_retention = rows.last().and_then(|r| r.endpoint_probability);
    let mut scalars = BTreeMap::new();
    scalars.insert("continuous_residence_time".into(), residence);
    scalars.insert("endpoint_retention".into(), endpoint_retention);
    scalars
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use super::*;
    use crate::trajectory::Fields;

    const SAMPLE: &str = "\
2
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:other:R:1:pos:R:3:species:S:1 Step=0 Time=0
95 0 9.5 0 0 Site
3 0 0.5 0 0 Li
2
Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=species:S:1:id:I:1:pos:R:3 Step=5 Time=0.5
Li 3 0.5 0 0
Site 95 9.5 0 0
";

    fn read_temp_xyz(
        content: &str,
        fields: Fields,
        start: u64,
        stop: Option<u64>,
    ) -> Result<Trajectory> {
        // Tests run in parallel and can share a clock tick on macOS.
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("frames.xyz");
        std::fs::write(&path, content)?;
        Trajectory::read(&path, fields, start, stop)
    }

    #[test]
    fn reordered_rows_columns_and_exact_periodic_cutoff() {
        let data = read_temp_xyz(SAMPLE, Fields::Positions, 0, None).unwrap();
        let ids: Vec<u64> = data.identities.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![3, 95]);
        let left = data.species("Li").unwrap();
        let right = data.species("Site").unwrap();
        for frame in &data.frames {
            let hit = frame_contacts(frame, &left, &right, data.cell, data.dimensions, 1.0);
            assert_eq!(hit, HashSet::from([(0, 1)]));
            let miss = frame_contacts(frame, &left, &right, data.cell, data.dimensions, 0.99);
            assert!(miss.is_empty());
        }
        let single = read_temp_xyz(SAMPLE, Fields::Positions, 5, Some(5)).unwrap();
        assert_eq!(single.frames.len(), 1);
        assert_eq!(single.frames[0].step, 5);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        for (before, after) in [
            ("Site 95", "Site 3"),
            ("Site 95", "Site 94"),
            ("Site 95", "X 95"),
            ("Time=0.5", "Time=0"),
            ("0.5 0 0 Li", "nan 0 0 Li"),
            ("10 0 0", "10 1 0"),
            ("T T F", "F F F"),
            ("id:I:1", "a:I:1"),
            ("Site 95 9.5 0 0", ""),
            ("Step=5", "Step=-1"),
        ] {
            let mutated = SAMPLE.replace(before, after);
            assert!(
                read_temp_xyz(&mutated, Fields::Positions, 0, None).is_err(),
                "expected error for replacement {before:?} -> {after:?}"
            );
        }
        assert!(read_temp_xyz(SAMPLE, Fields::Unwrapped, 0, None).is_err());
        assert!(read_temp_xyz(SAMPLE, Fields::UnwrappedAndVelocity, 0, None).is_err());
    }

    #[test]
    fn break_return_and_partner_exchange() {
        let history = vec![
            HashSet::from([(0, 1), (0, 2)]),
            HashSet::from([(0, 2), (0, 3)]),
            HashSet::from([(0, 1), (0, 2)]),
        ];
        let rows = survival_from_history(&history, 2, 1.0).unwrap();
        assert_eq!(
            rows.iter().map(|r| r.pair_origins).collect::<Vec<_>>(),
            vec![6, 4, 2]
        );
        assert_eq!(
            rows.iter().map(|r| r.survival).collect::<Vec<_>>(),
            vec![Some(1.0), Some(0.5), Some(0.5)]
        );
        assert_eq!(
            rows.iter()
                .map(|r| r.endpoint_probability)
                .collect::<Vec<_>>(),
            vec![Some(1.0), Some(0.5), Some(1.0)]
        );
    }

    #[test]
    fn no_origins_is_undefined() {
        let history = vec![HashSet::new(), HashSet::from([(0, 3)])];
        let rows = survival_from_history(&history, 1, 1.0).unwrap();
        assert_eq!(rows[0].survival, Some(1.0));
        assert_eq!(rows[1].survival, None);
        assert_eq!(rows[1].endpoint_probability, None);
    }

    #[test]
    fn ionic_gallery_contact_counts_match_measurements() {
        let gallery = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/phase-gallery");
        let csv_text = std::fs::read_to_string(gallery.join("measurements.csv")).unwrap();
        let mut expected = HashMap::new();
        let mut lines = csv_text.lines();
        let header: Vec<_> = lines.next().unwrap().split(',').collect();
        let model_col = header.iter().position(|&h| h == "model").unwrap();
        let step_col = header.iter().position(|&h| h == "step").unwrap();
        let contacts_col = header.iter().position(|&h| h == "unlike_contacts").unwrap();
        for line in lines {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<_> = line.split(',').collect();
            if cols[model_col] == "ionic-film" {
                expected.insert(
                    cols[step_col].parse::<u64>().unwrap(),
                    cols[contacts_col].parse::<usize>().unwrap(),
                );
            }
        }
        let traj = Trajectory::read(
            &gallery.join("frames/ionic-film.xyz.gz"),
            Fields::Positions,
            0,
            None,
        )
        .unwrap();
        let left = traj.species("Na").unwrap();
        let right = traj.species("Cl").unwrap();
        let actual: HashMap<u64, usize> = traj
            .frames
            .iter()
            .map(|f| {
                (
                    f.step,
                    frame_contacts(f, &left, &right, traj.cell, traj.dimensions, 2.7).len(),
                )
            })
            .collect();
        assert_eq!(actual.len(), 3);
        assert_eq!(actual, expected);
    }

    #[test]
    fn rejects_same_species_and_invalid_cutoff() {
        let data = read_temp_xyz(SAMPLE, Fields::Positions, 0, None).unwrap();
        assert!(contact_survival(&data, "Li", "Li", 1.0, None).is_err());
        assert!(contact_survival(&data, "Li", "Site", 0.0, None).is_err());
        assert!(contact_survival(&data, "Li", "Site", 5.1, None).is_err());
    }

    #[test]
    fn contact_scalars_integrates_survival_and_handles_missing_values() {
        let history = vec![
            HashSet::from([(0, 1), (0, 2)]),
            HashSet::from([(0, 2), (0, 3)]),
            HashSet::from([(0, 1), (0, 2)]),
        ];
        let rows = survival_from_history(&history, 2, 0.5).unwrap();
        // survival = [1.0, 0.5, 0.5], dt = 0.5 => 0.5*(1+0.5)*0.5 + 0.5*(0.5+0.5)*0.5 = 0.625
        let scalars = contact_scalars(&rows, 0.5);
        assert!((scalars["continuous_residence_time"].unwrap() - 0.625).abs() < 1e-12);
        assert_eq!(scalars["endpoint_retention"], Some(1.0));

        // Fewer than 2 rows => residence is None
        let single = contact_scalars(&rows[..1], 0.5);
        assert_eq!(single["continuous_residence_time"], None);
        assert_eq!(single["endpoint_retention"], Some(1.0));

        // Undefined survival invalidates trapezoidal integral
        let no_origins = vec![HashSet::new(), HashSet::from([(0, 3)])];
        let undef_rows = survival_from_history(&no_origins, 1, 1.0).unwrap();
        let undef_scalars = contact_scalars(&undef_rows, 1.0);
        assert_eq!(undef_scalars["continuous_residence_time"], None);
        assert_eq!(undef_scalars["endpoint_retention"], None);
    }

    fn oracle_survival_from_history(
        history: &[HashSet<(usize, usize)>],
        max_lag: usize,
        dt: f64,
    ) -> Result<Vec<ContactSurvivalRow>> {
        ensure!(
            !history.is_empty() && max_lag < history.len(),
            "invalid lag range for contact history"
        );
        let mut counts = vec![(0u64, 0u64, 0u64); max_lag + 1];
        for (origin, initial) in history.iter().enumerate() {
            let mut alive = initial.clone();
            for (current, (total, continuous, endpoint)) in
                history[origin..].iter().zip(&mut counts)
            {
                alive.retain(|pair| current.contains(pair));
                *total += initial.len() as u64;
                *continuous += alive.len() as u64;
                *endpoint += initial.intersection(current).count() as u64;
            }
        }
        counts
            .into_iter()
            .enumerate()
            .map(|(lag, (total, continuous, endpoint))| {
                Ok(ContactSurvivalRow {
                    lag_frames: lag,
                    lag_time: lag as f64 * dt,
                    origins: history.len() - lag,
                    pair_origins: total,
                    continuous_pairs: continuous,
                    endpoint_pairs: endpoint,
                    survival: checked_ratio(continuous as f64, total as f64)?,
                    endpoint_probability: checked_ratio(endpoint as f64, total as f64)?,
                })
            })
            .collect()
    }

    fn next_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn randomized_equivalence_with_origin_major_oracle() {
        let mut seed = 0x5eed_cafe_1234_5678u64;
        // (frames, num_pairs, keep_pct, add_pct, empty_frame_pct, max_lag)
        let scenarios = [
            (1, 4, 0, 50, 0, 0),       // single frame, max_lag = 0
            (25, 10, 0, 0, 100, 12),   // all empty frames
            (40, 30, 15, 5, 25, 20),   // sparse with empty frames
            (90, 12, 92, 60, 0, 75),   // dense persistent (>64 frames, hits bitset path)
            (150, 20, 65, 35, 10, 90), // break-and-return across multiple 64-bit words
            (135, 8, 50, 50, 5, 134),  // full max_lag = F - 1
        ];
        for (frames, num_pairs, keep_pct, add_pct, empty_pct, max_lag) in scenarios {
            let mut history = Vec::with_capacity(frames);
            let mut active = HashSet::new();
            for _ in 0..frames {
                if (next_u64(&mut seed) % 100) < empty_pct {
                    active.clear();
                    history.push(HashSet::new());
                    continue;
                }
                let mut next = HashSet::new();
                for &p in &active {
                    if (next_u64(&mut seed) % 100) < keep_pct {
                        next.insert(p);
                    }
                }
                for p_idx in 0..num_pairs {
                    if (next_u64(&mut seed) % 100) < add_pct {
                        next.insert((p_idx / 4, 100 + (p_idx % 4)));
                    }
                }
                active = next;
                history.push(active.clone());
            }
            let expected = oracle_survival_from_history(&history, max_lag, 0.25).unwrap();
            let actual = survival_from_history(&history, max_lag, 0.25).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn reentrant_word_boundary_and_scaling_regression() {
        // Re-entrant contacts straddling 64-bit word boundaries (lags 63, 64, 65, 128).
        let frames = 140;
        let mut history = vec![HashSet::new(); frames];
        for (f, set) in history.iter_mut().enumerate() {
            // Pair (0, 1): dense periodic break-and-return (triggers bitset autocorrelation).
            if f % 5 != 3 {
                set.insert((0, 1));
            }
            // Pair (0, 2): sparse re-entry at exact word-boundary offsets.
            if matches!(f, 0 | 1 | 63 | 64 | 65 | 128 | 129) {
                set.insert((0, 2));
            }
            // Pair (0, 3): unbroken run longer than max_lag.
            set.insert((0, 3));
        }
        let expected = oracle_survival_from_history(&history, 130, 0.5).unwrap();
        let actual = survival_from_history(&history, 130, 0.5).unwrap();
        assert_eq!(actual, expected);

        // Scaling guard: 400 frames x ~400 contacts/frame, max_lag = 200.
        // Inverted timelines finish in a fraction of a second even in debug mode, whereas
        // O(F * L * C) single-threaded hash probing takes many seconds.
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut large = Vec::with_capacity(400);
        let mut cur: HashSet<(usize, usize)> = (0..400).map(|i| (i % 100, 100 + i / 4)).collect();
        for _ in 0..400 {
            large.push(cur.clone());
            cur.retain(|_| !next_u64(&mut rng).is_multiple_of(20));
            while cur.len() < 400 {
                let a = (next_u64(&mut rng) as usize) % 100;
                let b = 100 + ((next_u64(&mut rng) as usize) % 100);
                cur.insert((a, b));
            }
        }
        let start = std::time::Instant::now();
        let rows = survival_from_history(&large, 200, 0.1).unwrap();
        let elapsed = start.elapsed();
        assert_eq!(rows.len(), 201);
        assert_eq!(rows[0].pair_origins, 400 * 400);
        assert!(
            elapsed.as_secs_f64() < 5.0,
            "survival_from_history regressed to slow hash probing: {elapsed:?}"
        );
    }
}
