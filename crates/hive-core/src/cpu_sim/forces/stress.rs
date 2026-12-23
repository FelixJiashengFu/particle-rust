//! Pressure tensor of the current configuration, evaluated separately from the force loop.

use super::*;
use crate::stress::PressureTensor;

/// Diagonal `[xx, yy, zz]` and off-diagonal `[xy, xz, yz]` parts of a symmetric tensor.
#[derive(Copy, Clone, Default)]
struct Symmetric {
    diagonal: Vec3,
    shear: Vec3,
}

impl Symmetric {
    /// Adds the symmetric part of `weight · a⊗b`.
    #[inline(always)]
    fn add(&mut self, a: Vec3, b: Vec3, weight: f32) {
        self.diagonal += a * b * weight;
        self.shear += (Vec3::new(a.x, a.x, a.y) * Vec3::new(b.y, b.z, b.z)
            + Vec3::new(a.y, a.z, a.z) * Vec3::new(b.x, b.x, b.y))
            * (0.5 * weight);
    }

    fn components(self) -> [f64; 6] {
        let (d, s) = (self.diagonal, self.shear);
        [d.x, d.y, d.z, s.x, s.y, s.z].map(f64::from)
    }
}

impl CpuSimulation {
    /// Advances `passes` steps like [`Self::step`] and appends the pressure tensor after every
    /// step whose number is a multiple of `every`, before a volume move that is due there.
    pub fn step_recording_stress(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<PressureTensor>,
    ) {
        let every = u64::from(every.max(1));
        self.advance(passes, |sim| {
            if sim.step.is_multiple_of(every) {
                series.push(sim.pressure_tensor());
            }
        });
    }

    /// Instantaneous pressure tensor `(Σ m·v⊗v + Σ r⊗f)/V`.
    ///
    /// Its trace gives the scalar pressure: pair and three-body forces count, walls and external
    /// fields do not. In 2D the `z` components are zero.
    pub fn pressure_tensor(&self) -> PressureTensor {
        let s = &self.effective_config.simulation;
        let is_3d = s.three_dimensions;
        let is_pbc = s.boundary == BoundaryMode::Periodic;
        let box_arr = s.size.as_array(is_3d);
        let inv_box = self.grid.inv_box();
        let max_force = s.max_force.max(1e-3);
        let n_species = self.species_gpu.len();
        let directed = self.effective_config.requires_local_count();
        let angular = self.effective_config.has_stillinger_weber();
        let volume = s.size.volume_f64(is_3d);

        let sum = (0..self.particles.len())
            .into_par_iter()
            .map_init(Vec::new, |neighbors: &mut Vec<SwNeighbor>, i| {
                neighbors.clear();
                let p = &self.particles[i];
                let pos = Vec3::from_slice(&p.pos_radius);
                let vel = Vec3::from_slice(&p.vel_inv_mass);
                let type_i = p.meta[0] as usize;
                let mut acc = Symmetric::default();
                acc.add(vel, vel, 1.0 / p.vel_inv_mass[3]);

                let bond_order = precompute_tersoff_b_row(
                    &self.pair_cache,
                    &self.pair_table,
                    type_i,
                    n_species,
                    self.aux[i].unwrapped_local[3],
                );
                // A coordination-dependent pair has a different force in each direction, so every
                // pair is seen twice and counted by half. Otherwise once is enough.
                let weight = if directed { 0.5 } else { 1.0 };
                let order = if directed || angular {
                    VisitOrder::Full
                } else {
                    VisitOrder::Half(i)
                };
                self.grid.for_each_neighbor(i, is_3d, is_pbc, order, |j| {
                    let q = &self.particles[j];
                    let type_j = q.meta[0] as usize;
                    if i == j || type_i >= n_species || type_j >= n_species {
                        return ControlFlow::Continue(());
                    }
                    let idx = type_i * n_species + type_j;
                    let cache = &self.pair_cache.entries[idx];
                    let collect = angular && cache.flags & PAIR_STILLINGER_WEBER != 0;
                    let evaluate = directed || j > i;
                    if cache.flags == 0 || !(evaluate || collect) {
                        return ControlFlow::Continue(());
                    }
                    let other = Vec3::from_slice(&q.pos_radius);
                    let dr = min_image_vec(pos, other, box_arr, inv_box, is_3d, is_pbc);
                    let r2 = dr.length_squared();
                    if r2 < 1e-10 || r2 > cache.max_r_cut_sq {
                        return ControlFlow::Continue(());
                    }
                    let (entry, r) = (&self.pair_table[idx], r2.sqrt());
                    if evaluate {
                        let b = bond_order.as_ref().map_or(0.0, |row| row[type_j]);
                        let (_, f) = eval_pairwise_entry_cached(entry, cache, r, b, max_force);
                        acc.add(dr, dr, weight * f / r);
                    }
                    if collect {
                        record_sw_neighbor(neighbors, j, type_j, dr, r, entry);
                    }
                    ControlFlow::Continue(())
                });
                angular::for_each_triplet(
                    neighbors,
                    &self.sw_triplets,
                    type_i,
                    n_species,
                    |a, b, f| {
                        acc.add(a.u, f.arm_a, 1.0);
                        acc.add(b.u, f.arm_b, 1.0);
                    },
                );
                acc.components()
            })
            .reduce(|| [0.0; 6], |a, b| std::array::from_fn(|k| a[k] + b[k]));
        PressureTensor(sum.map(|component| component / volume))
    }
}

#[cfg(test)]
mod tests;
