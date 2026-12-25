//! Reads and restores the complete state of the engine.

use anyhow::Context;
use hive_core::{AuxParticleGpu, EngineState, GpuStatsOut, ParticleGpu};

use crate::types::ThermoStateGpu;

use super::GpuSimulation;

impl GpuSimulation {
    /// The state between two steps, with all its bits.
    pub fn engine_state(&self) -> anyhow::Result<EngineState> {
        let count = self.particle_count as usize;
        let (mut particles, mut aux) = (Vec::new(), Vec::new());
        if count > 0 {
            let bytes = |stride: usize| (count * stride) as u64;
            particles = self.read_buffer(
                &self.buffers.particles_a,
                bytes(std::mem::size_of::<ParticleGpu>()),
                "checkpoint_particles",
            )?;
            aux = self.read_buffer(
                &self.buffers.aux_a,
                bytes(std::mem::size_of::<AuxParticleGpu>()),
                "checkpoint_aux",
            )?;
        }
        let thermostat: Vec<ThermoStateGpu> = self.read_buffer(
            &self.buffers.thermo_state,
            std::mem::size_of::<ThermoStateGpu>() as u64,
            "checkpoint_thermostat",
        )?;
        Ok(EngineState {
            step: self.step_count,
            sim_time: self.sim_time,
            box_size: self.effective_config.simulation.size,
            nose_hoover_xi: thermostat
                .first()
                .map_or(0.0, |thermostat| thermostat.state[0]),
            stats: self.readback_stats()?,
            volume_moves: self.volume_moves.counts,
            particles,
            aux,
        })
    }

    /// Continues from a state of a simulation with the same configuration, overrides and seed.
    pub fn restore_engine_state(&mut self, state: &EngineState) -> anyhow::Result<()> {
        state.ensure_particles(self.particle_count as usize)?;
        self.set_live_box(state.box_size)
            .context("the saved box does not fit this GPU")?;
        self.forget_previous_run();
        self.step_count = state.step;
        self.sim_time = state.sim_time;
        self.volume_moves.counts = state.volume_moves;

        let thermostat = ThermoStateGpu {
            state: [state.nose_hoover_xi, 1.0, 0.0, 0.0],
            ..Default::default()
        };
        let writes: [(&wgpu::Buffer, &[u8]); 4] = [
            (
                &self.buffers.particles_a,
                bytemuck::cast_slice(&state.particles),
            ),
            (&self.buffers.aux_a, bytemuck::cast_slice(&state.aux)),
            (&self.buffers.thermo_state, bytemuck::bytes_of(&thermostat)),
            (
                &self.buffers.stats_out,
                bytemuck::bytes_of::<GpuStatsOut>(&state.stats),
            ),
        ];
        for (buffer, bytes) in writes {
            self.queue.write_buffer(buffer, 0, bytes);
        }
        self.write_uniforms(&self.build_step_uniforms(self.step_count));

        self.invalidate_readback_rings();
        self.sim_epoch = self.sim_epoch.wrapping_add(1);
        // The saved forces and neighbor counts belong to the saved positions. The cell grid is
        // built anew in every step, and by the passes that need it between two steps.
        self.grid_dirty = true;
        self.forces_dirty = false;
        self.local_count_fresh = self.effective_config.requires_local_count();
        self.invalidate_visual_cache(true);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
