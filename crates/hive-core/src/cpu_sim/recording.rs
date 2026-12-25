use crate::config::BoxSize;
use crate::gpu_types::GpuStatsOut;

use super::CpuSimulation;

/// Totals after one step of a run, with the box that they belong to.
#[derive(Debug, Clone, Copy)]
pub struct StatsSample {
    pub step: u64,
    pub sim_time: f64,
    pub box_size: BoxSize,
    pub stats: GpuStatsOut,
}

impl CpuSimulation {
    /// Advances `passes` steps like [`Self::step`] and appends the totals after every step whose
    /// number is a multiple of `every`, before a volume move that is due there.
    pub fn step_recording_stats(&mut self, passes: u32, every: u32, series: &mut Vec<StatsSample>) {
        let every = u64::from(every.max(1));
        self.advance(passes, |sim| {
            if sim.step.is_multiple_of(every) {
                series.push(StatsSample {
                    step: sim.step,
                    sim_time: sim.sim_time,
                    box_size: sim.effective_config.simulation.size,
                    stats: sim.stats(),
                });
            }
        });
    }
}
