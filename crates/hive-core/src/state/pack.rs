//! Turns a saved frame back into the particle buffers of an engine.

use super::ParticleSnapshot;
use crate::config::{BoundaryMode, BoxSize, SimulationConfig};
use crate::gpu_types::{AuxParticleGpu, ParticleGpu};

#[inline]
fn sanitize_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
fn sanitize_vec3(v: [f32; 3]) -> [f32; 3] {
    [sanitize_f32(v[0]), sanitize_f32(v[1]), sanitize_f32(v[2])]
}

#[inline]
fn finite_at_least(v: f32, lo: f32) -> f32 {
    if v.is_finite() {
        v.max(lo)
    } else {
        1.0
    }
}

fn resolve_snapshot_radius_inv_mass(
    config: &SimulationConfig,
    snapshot: &ParticleSnapshot,
    type_id: u32,
) -> (f32, f32) {
    let idx = type_id as usize;
    let sp = config.particles.get(idx).map(|s| &s.def);
    let raw_radius = snapshot
        .species_radii
        .get(idx)
        .copied()
        .or_else(|| sp.map(|d| d.radius))
        .unwrap_or(1.0);
    let raw_mass = snapshot
        .species_masses
        .get(idx)
        .copied()
        .or_else(|| sp.map(|d| d.mass))
        .unwrap_or(1.0);
    (
        finite_at_least(raw_radius, 0.0),
        1.0 / finite_at_least(raw_mass, 1e-4),
    )
}

/// GPU-layout particles and auxiliary data of a saved frame, with the first unused `orig_id`.
/// Missing columns become zero, and the masses and radii of the frame win over the configuration.
pub fn pack_snapshot_particles(
    config: &SimulationConfig,
    snapshot: &ParticleSnapshot,
) -> (Vec<ParticleGpu>, Vec<AuxParticleGpu>, u32) {
    let n = snapshot.positions.len();
    let num_species = config.particles.len();
    let mut particles = Vec::with_capacity(n);
    let mut aux = Vec::with_capacity(n);
    let mut max_orig_id_plus_one: u32 = 0;
    let mut oob_type_count: usize = 0;
    let mut max_oob_type_id: u32 = 0;

    for i in 0..n {
        let pos = sanitize_vec3(snapshot.positions[i]);
        let vel = sanitize_vec3(snapshot.velocities.get(i).copied().unwrap_or([0.0; 3]));
        let force = sanitize_vec3(snapshot.forces.get(i).copied().unwrap_or([0.0; 3]));
        let pot = sanitize_f32(snapshot.potential_energies.get(i).copied().unwrap_or(0.0));
        let unwrapped = sanitize_vec3(snapshot.unwrapped_positions.get(i).copied().unwrap_or(pos));
        let local_count = sanitize_f32(snapshot.local_counts.get(i).copied().unwrap_or(0.0));
        let type_id = snapshot.types.get(i).copied().unwrap_or(0);
        if (type_id as usize) >= num_species {
            oob_type_count += 1;
            max_oob_type_id = max_oob_type_id.max(type_id);
        }
        let orig_id = snapshot.orig_ids.get(i).copied().unwrap_or(i as u32);
        let cluster_id = snapshot
            .cluster_ids
            .as_ref()
            .and_then(|c| c.get(i).copied())
            .unwrap_or(u32::MAX);
        let (radius, inv_mass) = resolve_snapshot_radius_inv_mass(config, snapshot, type_id);

        max_orig_id_plus_one = max_orig_id_plus_one.max(orig_id.saturating_add(1));

        particles.push(ParticleGpu {
            pos_radius: [pos[0], pos[1], pos[2], radius],
            vel_inv_mass: [vel[0], vel[1], vel[2], inv_mass],
            force_pot: [force[0], force[1], force[2], pot],
            meta: [type_id, orig_id, cluster_id, 0],
        });
        aux.push(AuxParticleGpu {
            unwrapped_local: [unwrapped[0], unwrapped[1], unwrapped[2], local_count],
        });
    }

    if oob_type_count > 0 {
        log::warn!(
            "pack_snapshot_particles: {oob_type_count} particle(s) have type_id >= config species count ({num_species}); max type_id={max_oob_type_id}"
        );
    }

    let next_orig_id = max_orig_id_plus_one.max(n as u32);
    (particles, aux, next_orig_id)
}

impl ParticleSnapshot {
    /// The box of this frame, when it can replace the configured one and differs from it. Frames
    /// of a run at constant pressure and of imported trajectories have their own box.
    pub fn live_box(&self, config: &SimulationConfig) -> Option<BoxSize> {
        let s = &config.simulation;
        let same_kind = s.boundary == BoundaryMode::Periodic
            && self.boundary == s.boundary
            && self.is_3d == s.three_dimensions
            && !self.is_empty();
        let [width, height, depth] = self.box_size;
        let size = BoxSize {
            width,
            height,
            depth: if self.is_3d { depth } else { s.size.depth },
        };
        let usable = [width, height]
            .into_iter()
            .chain(self.is_3d.then_some(depth))
            .all(|edge| edge.is_finite() && edge > 0.0);
        (same_kind && usable && size != s.size).then_some(size)
    }
}
