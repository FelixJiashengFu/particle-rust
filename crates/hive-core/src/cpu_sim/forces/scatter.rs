//! Forces that are scattered to both partners of a pair, or to all three of a triplet.

use glam::{Vec3, Vec4};
use rayon::prelude::*;

use super::angular::SwNeighbor;
use super::{eval_particle_forces, ForceBuffers, ForceEvalParams};
use crate::cpu_sim::CpuSimulation;
use crate::gpu_types::ParticleGpu;

/// Smallest part of the particle list that gets a workspace of its own.
const MIN_PART: usize = 64;
/// Largest number of parts, each with one force slot per particle.
const MAX_PARTS: usize = 32;
/// Blocks of slots that a workspace keeps track of, one bit each.
const MAX_BLOCKS: usize = u64::BITS as usize;

/// Number of parts for `n` particles.
///
/// The forces of the parts are added in a fixed order. Their number must not depend on the number
/// of threads, because the rounding of the sums would then differ between machines, and the
/// particles would follow other trajectories.
fn part_count(n: usize) -> usize {
    // Every part holds 16 bytes per particle, which adds up in large systems.
    let most = if n > 200_000 {
        MAX_PARTS / 2
    } else {
        MAX_PARTS
    };
    n.div_ceil(MIN_PART).clamp(1, most)
}

/// The particles of one part, a stretch from the front of the list and its mirror image from the
/// back. A pair is evaluated by its first particle, so that the front has more pairs than the back
/// and the two stretches together give every part about the same work.
fn members(part: usize, parts: usize, n: usize) -> impl Iterator<Item = usize> {
    let stretch = n.div_ceil(2 * parts);
    [part, 2 * parts - 1 - part]
        .into_iter()
        .flat_map(move |k| (k * stretch).min(n)..((k + 1) * stretch).min(n))
}

/// Persistent workspace of one part of the particle list. Reusing it avoids heap allocations
/// during half-shell pairwise scatter and single-pass Stillinger-Weber apex scatter.
pub(in crate::cpu_sim) struct ForceChunkScratch {
    pub(super) slots: ForceSlots,
    pub(super) neighbors: Vec<SwNeighbor>,
    virial: f64,
}

impl ForceChunkScratch {
    fn new(n: usize) -> Self {
        Self {
            slots: ForceSlots::new(n),
            neighbors: Vec::with_capacity(32),
            virial: 0.0,
        }
    }
}

/// Force and energy of every particle from one part. All slots of a block are zero unless its bit
/// in `touched` is set. A part reaches only nearby cells, so most blocks never have to be read.
pub(super) struct ForceSlots {
    pub(super) force_pot: Vec<Vec4>,
    pub(super) touched: u64,
    block_shift: u32,
}

impl ForceSlots {
    fn new(n: usize) -> Self {
        Self {
            force_pot: vec![Vec4::ZERO; n],
            touched: 0,
            block_shift: n.div_ceil(MAX_BLOCKS).next_power_of_two().trailing_zeros(),
        }
    }

    #[inline(always)]
    pub(super) fn add(&mut self, i: usize, force_pot: Vec4) {
        self.force_pot[i] += force_pot;
        self.touched |= 1 << (i >> self.block_shift);
    }
}

impl CpuSimulation {
    /// Single pass over all pairs (`HALF`) and Stillinger-Weber triplets (`SW`). Every part of the
    /// particle list collects forces in its own workspace, and the workspaces are then added up.
    pub(super) fn compute_scattered_forces<const HALF: bool, const SW: bool>(
        &mut self,
        params: ForceEvalParams,
    ) -> f32 {
        let n = self.particles.len();
        let parts = part_count(n);

        // A panic in an earlier step can leave forces behind.
        let stale =
            |part: &ForceChunkScratch| part.slots.force_pot.len() != n || part.slots.touched != 0;
        if self.chunk_scratch.len() != parts || self.chunk_scratch.iter().any(stale) {
            self.chunk_scratch.clear();
            self.chunk_scratch
                .resize_with(parts, || ForceChunkScratch::new(n));
        }

        let bufs = ForceBuffers {
            particles: &self.particles,
            aux: &self.aux,
            species_gpu: &self.species_gpu,
            pair_table: &self.pair_table,
            pair_cache: &self.pair_cache,
            sw_triplets: &self.sw_triplets,
            grid: &self.grid,
        };

        self.chunk_scratch
            .par_iter_mut()
            .with_max_len(1)
            .enumerate()
            .for_each(|(part, scratch)| {
                let mut virial = 0.0f64;
                for i in members(part, parts, n) {
                    scratch.neighbors.clear();
                    let (_, net_force_i, pe_i, virial_i) =
                        eval_particle_forces::<HALF, SW>(i, bufs, params, Some(scratch));
                    scratch.slots.add(i, net_force_i.extend(pe_i));
                    if virial_i.is_finite() {
                        virial += f64::from(virial_i);
                    }
                }
                scratch.virial = virial;
            });
        let total_virial: f64 = self.chunk_scratch.iter().map(|part| part.virial).sum();

        let block_len = 1 << self.chunk_scratch[0].slots.block_shift;
        let mut slices: [PartSlice; MAX_PARTS] = std::array::from_fn(|_| PartSlice::default());
        for (slice, scratch) in slices.iter_mut().zip(&mut self.chunk_scratch) {
            slice.touched = std::mem::take(&mut scratch.slots.touched);
            slice.force_pot = &mut scratch.slots.force_pot;
        }
        add_parts(&mut self.particles, &mut slices[..parts], block_len, params);

        if total_virial.is_finite() {
            total_virial as f32
        } else {
            0.0
        }
    }
}

/// Slots of one part for a range of blocks. Bit 0 of `touched` belongs to the first of them.
#[derive(Default)]
struct PartSlice<'a> {
    force_pot: &'a mut [Vec4],
    touched: u64,
}

/// Adds the parts up in order and zeroes their slots. Splits the blocks recursively and does not
/// allocate.
fn add_parts(
    particles: &mut [ParticleGpu],
    parts: &mut [PartSlice<'_>],
    block_len: usize,
    params: ForceEvalParams,
) {
    let blocks = particles.len().div_ceil(block_len);
    if blocks <= 1 {
        let mut touching: [&mut [Vec4]; MAX_PARTS] = std::array::from_fn(|_| &mut [][..]);
        let mut count = 0;
        for part in parts.iter_mut().filter(|part| part.touched & 1 != 0) {
            touching[count] = std::mem::take(&mut part.force_pot);
            count += 1;
        }
        for (i, p) in particles.iter_mut().enumerate() {
            let mut acc = Vec4::ZERO;
            for part in &mut touching[..count] {
                acc += std::mem::replace(&mut part[i], Vec4::ZERO);
            }
            let pos_i = Vec3::new(p.pos_radius[0], p.pos_radius[1], p.pos_radius[2]);
            let (f, pe) = params.finalize_force(pos_i, acc.truncate(), acc.w);
            p.force_pot = [f.x, f.y, f.z, pe];
        }
        return;
    }

    let half = blocks / 2;
    let mid = half * block_len;
    let (p_left, p_right) = particles.split_at_mut(mid);
    let mut left: [PartSlice; MAX_PARTS] = std::array::from_fn(|_| PartSlice::default());
    let mut right: [PartSlice; MAX_PARTS] = std::array::from_fn(|_| PartSlice::default());
    let count = parts.len();
    for (idx, part) in parts.iter_mut().enumerate() {
        let (l, r) = std::mem::take(&mut part.force_pot).split_at_mut(mid);
        (left[idx].force_pot, right[idx].force_pot) = (l, r);
        (left[idx].touched, right[idx].touched) = (part.touched, part.touched >> half);
    }
    let mut left = || add_parts(p_left, &mut left[..count], block_len, params);
    let mut right = || add_parts(p_right, &mut right[..count], block_len, params);
    // Small systems finish sooner without waking another thread.
    if mid >= 256 {
        rayon::join(left, right);
    } else {
        left();
        right();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_particle_belongs_to_exactly_one_part() {
        for n in [1, 2, 63, 128, 129, 1000, 4097, 20_000] {
            let parts = part_count(n);
            let mut all: Vec<usize> = (0..parts).flat_map(|k| members(k, parts, n)).collect();
            all.sort_unstable();
            assert!(all.into_iter().eq(0..n), "{n} particles in {parts} parts");
        }
    }
}
