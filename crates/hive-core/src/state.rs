mod engine;
mod pack;

use std::sync::Arc;

use crate::config::BoundaryMode;

pub use engine::EngineState;
pub use pack::pack_snapshot_particles;

/// CPU-accessible snapshot of all particle data and metadata at a given step.
#[derive(Debug, Clone)]
pub struct ParticleSnapshot {
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub forces: Vec<[f32; 3]>,
    pub potential_energies: Vec<f32>,
    pub unwrapped_positions: Vec<[f32; 3]>,
    pub types: Vec<u32>,
    pub orig_ids: Vec<u32>,
    pub local_counts: Vec<f32>,
    pub cluster_ids: Option<Vec<u32>>,
    pub step: u64,
    pub sim_time: f64,
    pub box_size: [f32; 3],
    pub is_3d: bool,
    pub boundary: BoundaryMode,
    pub species_names: Arc<[String]>,
    pub species_masses: Arc<[f32]>,
    pub species_radii: Arc<[f32]>,
}

impl ParticleSnapshot {
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Minimum-image vector `pos_a - pos_b` respecting `Periodic` boundaries.
    pub fn min_image_delta(&self, pos_a: [f32; 3], pos_b: [f32; 3]) -> [f32; 3] {
        let mut dx = pos_a[0] - pos_b[0];
        let mut dy = pos_a[1] - pos_b[1];
        let mut dz = if self.is_3d { pos_a[2] - pos_b[2] } else { 0.0 };
        if self.boundary == BoundaryMode::Periodic {
            let w = self.box_size[0].max(1e-3);
            let h = self.box_size[1].max(1e-3);
            dx -= (dx / w).round() * w;
            dy -= (dy / h).round() * h;
            if self.is_3d {
                let d = self.box_size[2].max(1e-3);
                dz -= (dz / d).round() * d;
            }
        }
        [dx, dy, dz]
    }

    /// Returns a new snapshot containing only the particles at `indices`, preserving aligned
    /// per-particle arrays, box metadata, and species tables.
    pub fn filter_by_indices(&self, indices: &[usize]) -> Self {
        let valid: Vec<usize> = indices
            .iter()
            .copied()
            .filter(|&i| i < self.positions.len())
            .collect();
        let gather_vec = |src: &[[f32; 3]]| -> Vec<[f32; 3]> {
            valid.iter().filter_map(|&i| src.get(i).copied()).collect()
        };
        let gather_f32 = |src: &[f32]| -> Vec<f32> {
            valid.iter().filter_map(|&i| src.get(i).copied()).collect()
        };
        let gather_u32 = |src: &[u32]| -> Vec<u32> {
            valid.iter().filter_map(|&i| src.get(i).copied()).collect()
        };

        Self {
            positions: gather_vec(&self.positions),
            velocities: gather_vec(&self.velocities),
            forces: gather_vec(&self.forces),
            potential_energies: gather_f32(&self.potential_energies),
            unwrapped_positions: gather_vec(&self.unwrapped_positions),
            types: gather_u32(&self.types),
            orig_ids: gather_u32(&self.orig_ids),
            local_counts: gather_f32(&self.local_counts),
            cluster_ids: self.cluster_ids.as_deref().map(gather_u32),
            step: self.step,
            sim_time: self.sim_time,
            box_size: self.box_size,
            is_3d: self.is_3d,
            boundary: self.boundary,
            species_names: Arc::clone(&self.species_names),
            species_masses: Arc::clone(&self.species_masses),
            species_radii: Arc::clone(&self.species_radii),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot() -> ParticleSnapshot {
        ParticleSnapshot {
            positions: vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            velocities: vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
            forces: vec![[10.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 30.0]],
            potential_energies: vec![-1.5, -2.5, -3.5],
            unwrapped_positions: vec![[11.0, 2.0, 3.0], [14.0, 5.0, 6.0], [17.0, 8.0, 9.0]],
            types: vec![0, 1, 0],
            orig_ids: vec![100, 200, 300],
            local_counts: vec![3.0, 6.0, 9.0],
            cluster_ids: Some(vec![0, u32::MAX, 2]),
            step: 42,
            sim_time: 1.25,
            box_size: [20.0, 30.0, 40.0],
            is_3d: true,
            boundary: BoundaryMode::Periodic,
            species_names: Arc::from(["A".to_string(), "B".to_string()]),
            species_masses: Arc::from([1.0_f32, 2.0]),
            species_radii: Arc::from([0.5_f32, 0.75]),
        }
    }

    #[test]
    fn filter_by_indices_preserves_aligned_arrays_and_metadata() {
        let snap = sample_snapshot();
        let filtered = snap.filter_by_indices(&[2, 0, 99]);

        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered.positions, vec![[7.0, 8.0, 9.0], [1.0, 2.0, 3.0]]);
        assert_eq!(filtered.velocities, vec![[0.7, 0.8, 0.9], [0.1, 0.2, 0.3]]);
        assert_eq!(filtered.forces, vec![[0.0, 0.0, 30.0], [10.0, 0.0, 0.0]]);
        assert_eq!(filtered.potential_energies, vec![-3.5, -1.5]);
        assert_eq!(
            filtered.unwrapped_positions,
            vec![[17.0, 8.0, 9.0], [11.0, 2.0, 3.0]]
        );
        assert_eq!(filtered.types, vec![0, 0]);
        assert_eq!(filtered.orig_ids, vec![300, 100]);
        assert_eq!(filtered.local_counts, vec![9.0, 3.0]);
        assert_eq!(filtered.cluster_ids, Some(vec![2, 0]));
        assert_eq!(filtered.step, 42);
        assert_eq!(filtered.sim_time, 1.25);
        assert_eq!(filtered.box_size, [20.0, 30.0, 40.0]);
        assert!(filtered.is_3d);
        assert_eq!(filtered.boundary, BoundaryMode::Periodic);
        assert_eq!(filtered.species_names.as_ref(), snap.species_names.as_ref());
        assert_eq!(
            filtered.species_masses.as_ref(),
            snap.species_masses.as_ref()
        );
        assert_eq!(filtered.species_radii.as_ref(), snap.species_radii.as_ref());
    }

    #[test]
    fn filter_by_indices_handles_empty_selection() {
        let snap = sample_snapshot();
        let filtered = snap.filter_by_indices(&[]);
        assert!(filtered.is_empty());
        assert!(filtered.velocities.is_empty());
        assert!(filtered.forces.is_empty());
        assert!(filtered.potential_energies.is_empty());
        assert!(filtered.unwrapped_positions.is_empty());
        assert!(filtered.types.is_empty());
        assert!(filtered.orig_ids.is_empty());
        assert!(filtered.local_counts.is_empty());
        assert_eq!(filtered.cluster_ids, Some(Vec::new()));
        assert_eq!(filtered.box_size, snap.box_size);
        assert_eq!(filtered.species_names.as_ref(), snap.species_names.as_ref());
    }
}
