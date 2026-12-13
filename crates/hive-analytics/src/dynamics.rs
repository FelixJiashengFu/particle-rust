//! Velocity autocorrelation, non-Gaussian parameter, and displacement moments for tracer species.
use anyhow::{ensure, Result};

use crate::trajectory::Trajectory;

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct TracerDynamicsRow {
    pub lag_frames: usize,
    pub lag_time: f64,
    pub origins: usize,
    pub particles: usize,
    pub dimensions: usize,
    pub msd: f64,
    pub fourth_moment: f64,
    pub alpha2: Option<f64>,
    pub vacf: f64,
    pub normalized_vacf: Option<f64>,
    pub diffusion_vacf_running: f64,
    pub diffusion_msd_lag: Option<f64>,
}

fn checked_ratio(numerator: f64, denominator: f64) -> Result<Option<f64>> {
    if denominator == 0.0 {
        return Ok(None);
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(Some(value))
}

/// Computes velocity autocorrelation, MSD, fourth moment, non-Gaussian parameter, and
/// running Green-Kubo vs Einstein lag diffusion estimates for `species`.
pub fn tracer_dynamics(
    data: &Trajectory,
    species: &str,
    max_lag: Option<usize>,
) -> Result<Vec<TracerDynamicsRow>> {
    data.validate_frames(true)?;
    let indices = data.species(species)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let frames = &data.frames;
    let d = data.dimensions as f64;
    let mut initial = 0.0;
    let mut previous = 0.0;
    let mut integral = 0.0;
    let mut rows = Vec::with_capacity(max + 1);
    for lag in 0..=max {
        let time = lag as f64 * dt;
        let origins = frames.len() - lag;
        let samples = (indices.len() * origins) as f64;
        let (mut msd, mut fourth, mut vacf) = (0.0, 0.0, 0.0);
        for (a, b) in frames.iter().zip(&frames[lag..]) {
            for &i in &indices {
                let r2 = a.positions[i].distance_squared(b.positions[i]);
                msd += r2;
                fourth += r2 * r2;
                vacf += a.velocities[i].dot(b.velocities[i]);
            }
        }
        msd /= samples;
        fourth /= samples;
        vacf /= samples;
        if lag == 0 {
            initial = vacf;
        } else {
            integral += (previous + vacf) * dt / (2.0 * d);
        }
        previous = vacf;
        let alpha2 = if msd == 0.0 {
            None
        } else {
            let value = d * fourth / ((d + 2.0) * msd.powi(2)) - 1.0;
            ensure!(value.is_finite(), "invalid non-Gaussian parameter");
            Some(value)
        };
        ensure!(
            vacf.is_finite() && integral.is_finite() && fourth.is_finite(),
            "invalid dynamics result"
        );
        rows.push(TracerDynamicsRow {
            lag_frames: lag,
            lag_time: time,
            origins,
            particles: indices.len(),
            dimensions: data.dimensions,
            msd,
            fourth_moment: fourth,
            alpha2,
            vacf,
            normalized_vacf: checked_ratio(vacf, initial)?,
            diffusion_vacf_running: integral,
            diffusion_msd_lag: checked_ratio(msd, 2.0 * d * time)?,
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use glam::DVec3;

    use super::*;
    use crate::trajectory::{Fields, Frame};

    fn make_traj(
        dimensions: usize,
        species: &[&str],
        frames: Vec<(u64, f64, Vec<DVec3>, Vec<DVec3>)>,
    ) -> Trajectory {
        Trajectory {
            dimensions,
            cell: DVec3::new(10.0, 10.0, if dimensions == 3 { 10.0 } else { 1.0 }),
            identities: species
                .iter()
                .enumerate()
                .map(|(i, s)| (i as u64, (*s).to_owned()))
                .collect(),
            frames: frames
                .into_iter()
                .map(|(step, time, positions, velocities)| Frame {
                    step,
                    time,
                    positions,
                    velocities,
                })
                .collect(),
        }
    }

    #[test]
    fn ballistic_film_with_zero_bulk_velocity() {
        let v = [DVec3::new(2.0, 0.0, 0.0), DVec3::new(-2.0, 0.0, 0.0)];
        let times = [0.0, 0.5, 1.0];
        let frames = times
            .iter()
            .enumerate()
            .map(|(s, &t)| (s as u64, t, vec![v[0] * t, v[1] * t], v.to_vec()))
            .collect();
        let data = make_traj(2, &["Li", "Li"], frames);
        let rows = tracer_dynamics(&data, "Li", Some(2)).unwrap();
        assert_eq!(
            rows.iter().map(|r| r.origins).collect::<Vec<_>>(),
            vec![3, 2, 1]
        );
        assert_eq!(
            rows.iter().map(|r| r.msd).collect::<Vec<_>>(),
            vec![0.0, 1.0, 4.0]
        );
        assert_eq!(rows[0].alpha2, None);
        assert_eq!(rows[0].diffusion_msd_lag, None);
        assert_eq!(rows[2].alpha2, Some(-0.5));
        assert_eq!(rows[2].vacf, 4.0);
        assert_eq!(rows[2].normalized_vacf, Some(1.0));
        assert_eq!(rows[2].diffusion_vacf_running, 2.0);
        assert_eq!(rows[2].diffusion_msd_lag, Some(1.0));
    }

    #[test]
    fn reversal_and_zero_speed() {
        let data = make_traj(
            3,
            &["A"],
            vec![
                (0, 0.0, vec![DVec3::ZERO], vec![DVec3::new(0.0, 0.0, 1.0)]),
                (1, 1.0, vec![DVec3::ZERO], vec![DVec3::new(0.0, 0.0, -1.0)]),
            ],
        );
        let rows = tracer_dynamics(&data, "A", Some(1)).unwrap();
        let end = &rows[1];
        assert_eq!(end.normalized_vacf, Some(-1.0));
        assert_eq!(end.diffusion_vacf_running, 0.0);
        assert_eq!(end.alpha2, None);

        let zero = make_traj(
            3,
            &["A"],
            vec![
                (0, 0.0, vec![DVec3::ZERO], vec![DVec3::ZERO]),
                (1, 1.0, vec![DVec3::ZERO], vec![DVec3::ZERO]),
            ],
        );
        let zero_rows = tracer_dynamics(&zero, "A", Some(1)).unwrap();
        assert_eq!(zero_rows[0].normalized_vacf, None);
    }

    #[test]
    fn heterogeneous_bulk_motion() {
        let data = make_traj(
            3,
            &["A", "A", "A"],
            vec![
                (0, 0.0, vec![DVec3::ZERO; 3], vec![DVec3::ZERO; 3]),
                (
                    1,
                    1.0,
                    vec![DVec3::new(0.0, 0.0, 3.0), DVec3::ZERO, DVec3::ZERO],
                    vec![DVec3::ZERO; 3],
                ),
            ],
        );
        let rows = tracer_dynamics(&data, "A", Some(1)).unwrap();
        let end = &rows[1];
        assert_eq!(end.msd, 3.0);
        assert_eq!(end.fourth_moment, 27.0);
        assert!((end.alpha2.unwrap() - 0.8).abs() < 1e-12);
        assert_eq!(end.diffusion_msd_lag, Some(0.5));
    }

    #[test]
    fn archived_silicon_zero_lag_matches_kinetic_temperature() {
        let gallery = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/phase-gallery");
        let traj = Trajectory::read(
            &gallery.join("frames/silicon-cycle.xyz.gz"),
            Fields::UnwrappedAndVelocity,
            0,
            None,
        )
        .unwrap();
        let rows = tracer_dynamics(&traj, "Si", Some(2)).unwrap();
        let csv_text = std::fs::read_to_string(gallery.join("measurements.csv")).unwrap();
        let mut lines = csv_text.lines();
        let header: Vec<_> = lines.next().unwrap().split(',').collect();
        let model_col = header.iter().position(|&h| h == "model").unwrap();
        let temp_col = header.iter().position(|&h| h == "temperature").unwrap();
        let temps: Vec<f64> = lines
            .filter(|l| !l.trim().is_empty())
            .filter_map(|line| {
                let cols: Vec<_> = line.split(',').collect();
                (cols[model_col] == "silicon-cycle").then(|| cols[temp_col].parse().unwrap())
            })
            .collect();
        let mean_temp = temps.iter().sum::<f64>() / temps.len() as f64;
        assert!((rows[0].vacf - 3.0 * mean_temp).abs() < 1e-9);
        assert_eq!(rows[0].particles, 512);
    }
}
