use hive_core::{BoundaryMode, ParticleSnapshot};

pub(crate) fn make_snap(
    positions: Vec<[f32; 3]>,
    is_3d: bool,
    boundary: BoundaryMode,
    box_size: [f32; 3],
) -> ParticleSnapshot {
    let n = positions.len();
    ParticleSnapshot {
        unwrapped_positions: positions.clone(),
        positions,
        velocities: vec![[0.0; 3]; n],
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        types: vec![0; n],
        orig_ids: (0..n as u32).collect(),
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step: 0,
        sim_time: 0.0,
        box_size,
        is_3d,
        boundary,
        species_names: vec!["A".to_string()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
    }
}
