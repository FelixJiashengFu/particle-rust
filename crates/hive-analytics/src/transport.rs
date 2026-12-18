//! Collective and independent-ion charge displacement correlations in a neutral periodic cell.
use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{ensure, Context, Result};
use glam::DVec3;
use rayon::prelude::*;

use crate::replicates::{mean_finite, plateau_range};
use crate::trajectory::Trajectory;

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ChargeTransportRow {
    pub lag_frames: usize,
    pub lag_time: f64,
    pub origins: usize,
    pub dimensions: usize,
    pub cell_measure: f64,
    pub kbt: f64,
    pub charged_particles: usize,
    pub collective_msd: f64,
    pub self_msd: f64,
    pub distinct_msd: f64,
    pub collective_over_self: Option<f64>,
    pub sigma_collective_lag: f64,
    pub sigma_self_lag: f64,
}

fn checked_ratio(numerator: f64, denominator: f64) -> Result<Option<f64>> {
    if denominator == 0.0 {
        return Ok(None);
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(Some(value))
}

/// Parses `SPECIES=Q` specifications and validates exact species coverage and cell neutrality.
pub fn charged_particles(data: &Trajectory, entries: &[String]) -> Result<Vec<(usize, f64)>> {
    let mut mapping = HashMap::new();
    for entry in entries {
        let (name, raw) = entry
            .split_once('=')
            .context("expected --charge Species=value")?;
        let q: f64 = raw.parse()?;
        ensure!(
            q.is_finite() && mapping.insert(name, q).is_none(),
            "invalid or duplicate charge for {name}"
        );
    }
    let mut ions = Vec::new();
    let mut species = HashSet::new();
    for (i, (_, name)) in data.identities.iter().enumerate() {
        species.insert(name);
        let &q = mapping
            .get(name.as_str())
            .with_context(|| format!("missing charge for {name}"))?;
        if q != 0.0 {
            ions.push((i, q));
        }
    }
    ensure!(
        species.len() == mapping.len() && !ions.is_empty(),
        "supply charges for exactly the species present, including neutrals"
    );
    let net: f64 = ions.iter().map(|(_, q)| q).sum();
    let total: f64 = ions.iter().map(|(_, q)| q.abs()).sum();
    ensure!(
        total.is_finite() && net.abs() <= 1e-12 * total,
        "non-neutral cell"
    );
    Ok(ions)
}

/// Computes collective and independent-ion charge displacements and Einstein-Helfand lag conductivities.
pub fn charge_transport(
    data: &Trajectory,
    charges: &[String],
    kbt: f64,
    max_lag: Option<usize>,
) -> Result<Vec<ChargeTransportRow>> {
    ensure!(
        kbt.is_finite() && kbt > 0.0,
        "kbt must be positive and finite"
    );
    data.validate_frames(false)?;
    let ions = charged_particles(data, charges)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let dim = data.dimensions;
    let volume = data.cell.element_product();
    let frames = &data.frames;
    let n_frames = frames.len();
    let n_ions = ions.len();
    let origin = &frames[0].positions;
    let mut dipoles = Vec::with_capacity(n_frames);
    let mut weighted_positions = Vec::with_capacity(n_frames * n_ions);
    for frame in frames {
        let mut dipole = DVec3::ZERO;
        for &(i, q) in &ions {
            let weighted = (frame.positions[i] - origin[i]) * q;
            dipole += weighted;
            weighted_positions.push(weighted);
        }
        dipoles.push(dipole);
    }

    (1..=max)
        .into_par_iter()
        .map(|lag| {
            let origins = n_frames - lag;
            let time = lag as f64 * dt;
            let collective = dipoles
                .iter()
                .zip(&dipoles[lag..])
                .map(|(&da, &db)| (db - da).length_squared())
                .sum::<f64>()
                / origins as f64;
            let count = origins * n_ions;
            let offset = lag * n_ions;
            let independent = weighted_positions[..count]
                .iter()
                .zip(&weighted_positions[offset..])
                .map(|(&pa, &pb)| (pb - pa).length_squared())
                .sum::<f64>()
                / origins as f64;
            let denom = 2.0 * dim as f64 * volume * kbt * time;
            ensure!(
                denom.is_finite()
                    && denom > 0.0
                    && collective.is_finite()
                    && independent.is_finite(),
                "invalid transport result"
            );
            let sigma_collective_lag =
                checked_ratio(collective, denom)?.context("invalid denominator")?;
            let sigma_self_lag =
                checked_ratio(independent, denom)?.context("invalid denominator")?;
            Ok(ChargeTransportRow {
                lag_frames: lag,
                lag_time: time,
                origins,
                dimensions: dim,
                cell_measure: volume,
                kbt,
                charged_particles: n_ions,
                collective_msd: collective,
                self_msd: independent,
                distinct_msd: collective - independent,
                collective_over_self: checked_ratio(collective, independent)?,
                sigma_collective_lag,
                sigma_self_lag,
            })
        })
        .collect()
}

/// Summarizes lag-dependent charge transport into plateau scalar observables:
/// `plateau_sigma_collective`, `plateau_sigma_self`, and `haven_ratio`
/// (`plateau_sigma_self / plateau_sigma_collective`).
pub fn transport_scalars(rows: &[ChargeTransportRow]) -> BTreeMap<String, Option<f64>> {
    let slice = &rows[plateau_range(rows.len())];
    let sigma_coll = mean_finite(
        &slice
            .iter()
            .map(|r| Some(r.sigma_collective_lag))
            .collect::<Vec<_>>(),
    );
    let sigma_self = mean_finite(
        &slice
            .iter()
            .map(|r| Some(r.sigma_self_lag))
            .collect::<Vec<_>>(),
    );
    let haven_ratio = match (sigma_self, sigma_coll) {
        (Some(s), Some(c)) if c > 0.0 && (s / c).is_finite() => Some(s / c),
        _ => None,
    };
    let mut scalars = BTreeMap::new();
    scalars.insert("plateau_sigma_collective".into(), sigma_coll);
    scalars.insert("plateau_sigma_self".into(), sigma_self);
    scalars.insert("haven_ratio".into(), haven_ratio);
    scalars
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trajectory::Frame;

    fn make_traj(
        dimensions: usize,
        cell: DVec3,
        species: &[&str],
        frames: Vec<(u64, f64, Vec<DVec3>)>,
    ) -> Trajectory {
        Trajectory {
            dimensions,
            cell,
            identities: species
                .iter()
                .enumerate()
                .map(|(i, s)| (i as u64, (*s).to_owned()))
                .collect(),
            frames: frames
                .into_iter()
                .map(|(step, time, positions)| Frame {
                    step,
                    time,
                    positions,
                    velocities: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn neutral_rigid_translation_cancels() {
        let data = make_traj(
            2,
            DVec3::new(10.0, 10.0, 1.0),
            &["A", "B"],
            vec![
                (
                    0,
                    0.0,
                    vec![DVec3::new(0.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0)],
                ),
                (
                    1,
                    2.0,
                    vec![DVec3::new(2.0, 0.0, 0.0), DVec3::new(3.0, 0.0, 0.0)],
                ),
            ],
        );
        let charges = vec!["A=1".to_owned(), "B=-1".to_owned()];
        let rows = charge_transport(&data, &charges, 0.5, Some(1)).unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.collective_msd, 0.0);
        assert_eq!(row.self_msd, 8.0);
        assert_eq!(row.distinct_msd, -8.0);
        assert_eq!(row.collective_over_self, Some(0.0));
        assert!((row.sigma_self_lag - 0.02).abs() < 1e-12);
    }

    #[test]
    fn orthogonal_motion_in_3d_across_periodic_face() {
        let frames = (0..3)
            .map(|t| {
                let tf = t as f64;
                (
                    t,
                    tf / 2.0,
                    vec![
                        DVec3::new(9.5 + tf, 0.0, 0.0),
                        DVec3::new(0.0, 0.0, -tf),
                        DVec3::new(100.0 * tf, 0.0, 0.0),
                    ],
                )
            })
            .collect();
        let data = make_traj(3, DVec3::splat(10.0), &["A", "B", "S"], frames);
        let charges = vec!["A=2".to_owned(), "B=-2".to_owned(), "S=0".to_owned()];
        let rows = charge_transport(&data, &charges, 0.5, Some(2)).unwrap();
        assert_eq!(rows.len(), 2);
        let (one, two) = (&rows[0], &rows[1]);
        assert_eq!(one.origins, 2);
        assert_eq!(one.self_msd, 8.0);
        assert_eq!(two.collective_msd, 32.0);
        assert!((two.sigma_collective_lag - 32.0 / 3000.0).abs() < 1e-12);
        assert_eq!(two.collective_over_self, Some(1.0));
    }

    #[test]
    fn opposite_displacements_and_static_limit() {
        let data = make_traj(
            2,
            DVec3::new(10.0, 10.0, 1.0),
            &["A", "B"],
            vec![
                (0, 0.0, vec![DVec3::ZERO, DVec3::ZERO]),
                (1, 1.0, vec![DVec3::ZERO, DVec3::ZERO]),
                (
                    2,
                    2.0,
                    vec![DVec3::new(1.0, 0.0, 0.0), DVec3::new(-1.0, 0.0, 0.0)],
                ),
            ],
        );
        let charges = vec!["A=1".to_owned(), "B=-1".to_owned()];
        let rows = charge_transport(&data, &charges, 1.0, Some(2)).unwrap();
        assert_eq!(rows[0].collective_msd, 2.0);
        assert_eq!(rows[1].collective_over_self, Some(2.0));

        let static_data = make_traj(
            2,
            DVec3::new(10.0, 10.0, 1.0),
            &["A", "B"],
            vec![
                (0, 0.0, vec![DVec3::ZERO, DVec3::ZERO]),
                (1, 1.0, vec![DVec3::ZERO, DVec3::ZERO]),
            ],
        );
        let zero_rows = charge_transport(&static_data, &charges, 1.0, Some(1)).unwrap();
        assert_eq!(zero_rows[0].collective_over_self, None);
    }

    #[test]
    fn rejects_missing_non_neutral_or_ambiguous_charges() {
        let data = make_traj(
            2,
            DVec3::new(10.0, 10.0, 1.0),
            &["A", "B"],
            vec![
                (0, 0.0, vec![DVec3::ZERO, DVec3::ZERO]),
                (1, 1.0, vec![DVec3::ZERO, DVec3::ZERO]),
            ],
        );
        for entries in [
            vec!["A=1"],
            vec!["A=1", "B=0"],
            vec!["A=0", "B=0"],
            vec!["A=nan", "B=1"],
            vec!["A=1", "A=2", "B=-1"],
            vec!["A=1", "B=-1", "C=0"],
        ] {
            let owned: Vec<String> = entries.into_iter().map(str::to_owned).collect();
            assert!(
                charged_particles(&data, &owned).is_err(),
                "expected error for {owned:?}"
            );
        }
        let valid = vec!["A=1".to_owned(), "B=-1".to_owned()];
        assert!(charge_transport(&data, &valid, 0.0, None).is_err());
        assert!(charge_transport(&data, &valid, f64::NAN, None).is_err());
    }

    #[test]
    fn transport_scalars_computes_plateau_means_and_haven_ratio() {
        let frames = (0..5)
            .map(|t| {
                let tf = t as f64;
                (
                    t,
                    tf / 2.0,
                    vec![
                        DVec3::new(9.5 + tf, 0.0, 0.0),
                        DVec3::new(0.0, 0.0, -tf),
                        DVec3::new(100.0 * tf, 0.0, 0.0),
                    ],
                )
            })
            .collect();
        let data = make_traj(3, DVec3::splat(10.0), &["A", "B", "S"], frames);
        let charges = vec!["A=2".to_owned(), "B=-2".to_owned(), "S=0".to_owned()];
        let rows = charge_transport(&data, &charges, 0.5, Some(4)).unwrap();
        let scalars = transport_scalars(&rows);
        assert!(scalars["plateau_sigma_collective"].unwrap() > 0.0);
        assert!(scalars["plateau_sigma_self"].unwrap() > 0.0);
        assert!((scalars["haven_ratio"].unwrap() - 1.0).abs() < 1e-12);

        // Rigid neutral translation has zero collective conductivity => haven_ratio is None
        let rigid = make_traj(
            2,
            DVec3::new(10.0, 10.0, 1.0),
            &["A", "B"],
            vec![
                (0, 0.0, vec![DVec3::ZERO, DVec3::new(1.0, 0.0, 0.0)]),
                (
                    1,
                    2.0,
                    vec![DVec3::new(2.0, 0.0, 0.0), DVec3::new(3.0, 0.0, 0.0)],
                ),
            ],
        );
        let rigid_rows =
            charge_transport(&rigid, &["A=1".to_owned(), "B=-1".to_owned()], 0.5, Some(1)).unwrap();
        let rigid_scalars = transport_scalars(&rigid_rows);
        assert_eq!(rigid_scalars["plateau_sigma_collective"], Some(0.0));
        assert_eq!(rigid_scalars["haven_ratio"], None);
    }

    fn reference_charge_transport(
        data: &Trajectory,
        charges: &[String],
        kbt: f64,
        max_lag: Option<usize>,
    ) -> Vec<ChargeTransportRow> {
        let ions = charged_particles(data, charges).unwrap();
        let (max, dt) = data.lag_grid(max_lag).unwrap();
        let dim = data.dimensions;
        let volume = data.cell.element_product();
        let frames = &data.frames;
        let mut rows = Vec::with_capacity(max);
        for lag in 1..=max {
            let origins = frames.len() - lag;
            let time = lag as f64 * dt;
            let mut collective = 0.0;
            let mut independent = 0.0;
            for (a, b) in frames.iter().zip(&frames[lag..]) {
                let mut moment = DVec3::ZERO;
                for &(i, q) in &ions {
                    let displacement = (b.positions[i] - a.positions[i]) * q;
                    moment += displacement;
                    independent += displacement.length_squared();
                }
                collective += moment.length_squared();
            }
            collective /= origins as f64;
            independent /= origins as f64;
            let denom = 2.0 * dim as f64 * volume * kbt * time;
            rows.push(ChargeTransportRow {
                lag_frames: lag,
                lag_time: time,
                origins,
                dimensions: dim,
                cell_measure: volume,
                kbt,
                charged_particles: ions.len(),
                collective_msd: collective,
                self_msd: independent,
                distinct_msd: collective - independent,
                collective_over_self: checked_ratio(collective, independent).unwrap(),
                sigma_collective_lag: checked_ratio(collective, denom).unwrap().unwrap(),
                sigma_self_lag: checked_ratio(independent, denom).unwrap().unwrap(),
            });
        }
        rows
    }

    fn assert_rows_equivalent(actual: &[ChargeTransportRow], expected: &[ChargeTransportRow]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.lag_frames, e.lag_frames);
            assert_eq!(a.origins, e.origins);
            assert_eq!(a.dimensions, e.dimensions);
            assert_eq!(a.charged_particles, e.charged_particles);
            for (lhs, rhs) in [
                (a.lag_time, e.lag_time),
                (a.cell_measure, e.cell_measure),
                (a.kbt, e.kbt),
                (a.collective_msd, e.collective_msd),
                (a.self_msd, e.self_msd),
                (a.distinct_msd, e.distinct_msd),
                (a.sigma_collective_lag, e.sigma_collective_lag),
                (a.sigma_self_lag, e.sigma_self_lag),
            ] {
                let tol = 1e-11 * rhs.abs().max(1.0);
                assert!((lhs - rhs).abs() <= tol, "mismatch: {lhs} vs {rhs}");
            }
            match (a.collective_over_self, e.collective_over_self) {
                (Some(lhs), Some(rhs)) => {
                    let tol = 1e-11 * rhs.abs().max(1.0);
                    assert!((lhs - rhs).abs() <= tol, "ratio mismatch: {lhs} vs {rhs}");
                }
                (None, None) => {}
                pair => panic!("ratio option mismatch: {pair:?}"),
            }
        }
    }

    #[test]
    fn matches_direct_triple_loop_on_2d_and_3d_with_neutrals_and_large_offsets() {
        let species = ["Na", "Cl", "Mg", "S", "S"];
        let charges: Vec<String> = ["Na=1", "Cl=-3", "Mg=2", "S=0"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        for (dim, cell, z_scale) in [
            (2, DVec3::new(15.0, 12.0, 1.0), 0.0),
            (3, DVec3::new(15.0, 12.0, 10.0), 1.0),
        ] {
            let frames = (0..12u64)
                .map(|t| {
                    let tf = t as f64;
                    let positions = (0..species.len())
                        .map(|i| {
                            let idx = i as f64 + 1.0;
                            DVec3::new(
                                1e8 * idx + 0.35 * tf * (idx * 0.7 + tf * 0.2).sin(),
                                -1e8 * idx + 0.25 * tf * (idx * 0.5 - tf * 0.3).cos(),
                                z_scale * (5e7 * idx + 0.4 * tf * (idx * 0.9 + tf * 0.1).sin()),
                            )
                        })
                        .collect();
                    (t * 5, tf * 0.25, positions)
                })
                .collect();
            let data = make_traj(dim, cell, &species, frames);
            let actual = charge_transport(&data, &charges, 0.75, Some(10)).unwrap();
            let expected = reference_charge_transport(&data, &charges, 0.75, Some(10));
            assert_rows_equivalent(&actual, &expected);
        }
    }
}
