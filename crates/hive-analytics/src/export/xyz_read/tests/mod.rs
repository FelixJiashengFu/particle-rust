mod cut_short;
mod lattice_validation;
mod limits_and_errors;
mod roundtrip;

use hive_core::{BoundaryMode, ParticleSnapshot};

pub(super) fn sample_snapshot(
    step: u64,
    sim_time: f64,
    is_3d: bool,
    boundary: BoundaryMode,
) -> ParticleSnapshot {
    ParticleSnapshot {
        positions: vec![
            [1.25, 2.5, if is_3d { 3.75 } else { 0.0 }],
            [4.0, 5.5, if is_3d { 6.25 } else { 0.0 }],
        ],
        velocities: vec![
            [0.1, -0.2, if is_3d { 0.3 } else { 0.0 }],
            [-0.4, 0.5, if is_3d { -0.6 } else { 0.0 }],
        ],
        forces: vec![
            [1.0, -1.0, if is_3d { 0.5 } else { 0.0 }],
            [-1.0, 1.0, if is_3d { -0.5 } else { 0.0 }],
        ],
        potential_energies: vec![-0.5, -0.5],
        unwrapped_positions: vec![
            [1.25, 2.5, if is_3d { 3.75 } else { 0.0 }],
            [4.0, 5.5, if is_3d { 6.25 } else { 0.0 }],
        ],
        types: vec![0, 1],
        orig_ids: vec![10, 20],
        local_counts: vec![0.0, 0.0],
        cluster_ids: None,
        step,
        sim_time,
        box_size: [20.0, 25.0, if is_3d { 30.0 } else { 0.0 }],
        is_3d,
        boundary,
        species_names: vec!["Ar".to_string(), "Ne".to_string()].into(),
        species_masses: vec![1.0, 1.0].into(),
        species_radii: vec![1.5, 1.5].into(),
    }
}
