use std::sync::Arc;

use crate::config::BoundaryMode;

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
}
