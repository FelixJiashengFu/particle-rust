#![forbid(unsafe_code)]

use crate::gpu_types::GpuStatsOut;
use crate::state::EngineState;

use super::CpuSimulation;

impl CpuSimulation {
    /// The state between two steps, with all its bits.
    pub fn engine_state(&self) -> EngineState {
        EngineState {
            step: self.step,
            sim_time: self.sim_time,
            box_size: self.effective_config.simulation.size,
            nose_hoover_xi: self.nose_hoover_xi,
            stats: GpuStatsOut {
                sum_virial: self.last_virial,
                ..self.stats()
            },
            volume_moves: self.volume_moves.counts,
            particles: self.particles.clone(),
            aux: self.aux.clone(),
        }
    }

    /// Continues from a state of a simulation with the same configuration, overrides and seed.
    /// Every later step then gives the same bits as in that simulation.
    pub fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        state.ensure_particles(self.particles.len())?;
        self.step = state.step;
        self.sim_time = state.sim_time;
        self.effective_config.simulation.size = state.box_size;
        self.nose_hoover_xi = state.nose_hoover_xi;
        self.last_virial = state.stats.sum_virial;
        self.volume_moves.counts = state.volume_moves;
        self.particles.clone_from(&state.particles);
        self.aux.clone_from(&state.aux);
        // The particles are sorted by cell already, so this keeps their order and their forces.
        self.grid
            .rebuild(&mut self.particles, &mut self.aux, &self.effective_config);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
