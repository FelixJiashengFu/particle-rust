#![forbid(unsafe_code)]

use crate::barostat::{
    box_fits_range, interaction_range, volume_move_draws, Barostat, BarostatCounts, BoxState,
};
use crate::config::BoxSize;
use crate::gpu_types::{AuxParticleGpu, ParticleGpu};
use crate::potentials::derive_rng_seed;

use super::CpuSimulation;

/// Move counters and the saved configuration that a refused volume move returns to.
#[derive(Default)]
pub(super) struct VolumeMoves {
    pub(super) counts: BarostatCounts,
    particles: Vec<ParticleGpu>,
    aux: Vec<AuxParticleGpu>,
}

impl CpuSimulation {
    /// Volume moves made since the run started.
    pub fn barostat_counts(&self) -> BarostatCounts {
        self.volume_moves.counts
    }

    fn box_state(&self) -> BoxState {
        let mut kinetic = 0.0f64;
        let mut potential = 0.0f64;
        for p in &self.particles {
            let [vx, vy, vz, inv_mass] = p.vel_inv_mass.map(f64::from);
            kinetic += 0.5 * (vx * vx + vy * vy + vz * vz) / inv_mass;
            potential += f64::from(p.force_pot[3]);
        }
        let s = &self.effective_config.simulation;
        BoxState {
            volume: s.size.volume_f64(s.three_dimensions),
            kinetic,
            potential,
            virial: f64::from(self.last_virial),
        }
    }

    /// Tries one volume move when the barostat is due. Unwrapped coordinates keep accumulating
    /// `∫v·dt` and are not rescaled, so the box motion does not leak into displacements.
    pub(super) fn apply_barostat(&mut self) {
        let Some(barostat) = Barostat::from_config(&self.effective_config) else {
            return;
        };
        if !barostat.is_due(self.step) {
            return;
        }
        self.volume_moves.counts.attempted += 1;
        let kt = f64::from(self.effective_target_thermostat().0) / barostat.dimensions;
        let (normal, uniform) = volume_move_draws(derive_rng_seed(self.seed), self.step);
        let Some(proposal) = barostat.propose(self.box_state(), kt, normal) else {
            return;
        };
        let is_3d = self.effective_config.simulation.three_dimensions;
        let old_size = self.effective_config.simulation.size;
        let factor = proposal.scale as f32;
        let new_size = old_size.scaled(factor, is_3d);
        let range = interaction_range(&self.pair_table);
        // A frame loaded with a box below the limit may still grow out of it.
        if factor < 1.0 && !box_fits_range(&new_size, is_3d, range) {
            self.volume_moves.counts.too_small += 1;
            return;
        }

        self.volume_moves.particles.clone_from(&self.particles);
        self.volume_moves.aux.clone_from(&self.aux);
        let old_virial = self.last_virial;
        self.rescale(factor, new_size);
        if barostat.accepts(&proposal, &self.box_state(), uniform) {
            self.volume_moves.counts.accepted += 1;
            return;
        }
        self.particles.clone_from(&self.volume_moves.particles);
        self.aux.clone_from(&self.volume_moves.aux);
        self.last_virial = old_virial;
        self.effective_config.simulation.size = old_size;
        self.grid
            .rebuild(&mut self.particles, &mut self.aux, &self.effective_config);
    }

    /// Scales positions and the box by `factor`, velocities by its inverse, and refreshes forces.
    fn rescale(&mut self, factor: f32, size: BoxSize) {
        let edges = [size.width, size.height, size.depth];
        let axes = if self.effective_config.simulation.three_dimensions {
            3
        } else {
            2
        };
        for p in &mut self.particles {
            for (k, &edge) in edges.iter().enumerate().take(axes) {
                let x = p.pos_radius[k] * factor;
                // Rounding can land exactly on the upper edge, which is the same point as zero.
                p.pos_radius[k] = if x < edge { x } else { 0.0 };
                p.vel_inv_mass[k] /= factor;
            }
        }
        self.effective_config.simulation.size = size;
        self.initialize_forces();
    }
}

#[cfg(test)]
mod tests;
