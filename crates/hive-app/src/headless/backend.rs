use crate::cli::BackendChoice;
use anyhow::Result;
use hive_core::{
    BarostatCounts, CpuSimulation, EngineState, GpuStatsOut, ParticleSnapshot, PressureTensor,
    RuntimeOverrides, SimulationConfig, StatsSample,
};
use hive_gpu::GpuSimulation;

pub(crate) enum SimBackend<'a> {
    Gpu(Box<GpuSimulation>),
    GpuBorrowed(&'a mut GpuSimulation),
    Cpu(Box<CpuSimulation>),
}

impl SimBackend<'static> {
    pub(crate) fn try_new(
        cfg: &SimulationConfig,
        backend: BackendChoice,
        seed: u64,
        overrides: &RuntimeOverrides,
    ) -> Result<Self> {
        let mut sim = match backend {
            BackendChoice::Gpu => Self::Gpu(Box::new(GpuSimulation::new_headless(cfg, seed)?)),
            BackendChoice::Cpu => Self::Cpu(Box::new(CpuSimulation::try_new(cfg, seed)?)),
        };
        sim.update_overrides(overrides)?;
        Ok(sim)
    }
}

impl SimBackend<'static> {
    /// An engine that continues from a saved frame. `cfg` already contains the overrides, but
    /// those of the thermostat also replace an annealing schedule.
    pub(crate) fn try_from_frame(
        cfg: &SimulationConfig,
        backend: BackendChoice,
        seed: u64,
        frame: &ParticleSnapshot,
        overrides: &RuntimeOverrides,
    ) -> Result<Self> {
        let mut sim = match backend {
            BackendChoice::Gpu => {
                let mut gpu = GpuSimulation::new_headless_from_snapshot(cfg, frame)?;
                gpu.restart_from_snapshot(cfg, frame, seed)?;
                Self::Gpu(Box::new(gpu))
            }
            BackendChoice::Cpu => {
                Self::Cpu(Box::new(CpuSimulation::from_snapshot(cfg, frame, seed)?))
            }
        };
        sim.update_overrides(&overrides.thermostat_only())?;
        Ok(sim)
    }
}

impl<'a> SimBackend<'a> {
    fn update_overrides(&mut self, overrides: &RuntimeOverrides) -> Result<()> {
        match self {
            Self::Gpu(s) => s.update_overrides(overrides)?,
            Self::GpuBorrowed(s) => s.update_overrides(overrides)?,
            Self::Cpu(s) => s.update_overrides(overrides)?,
        }
        Ok(())
    }

    pub(crate) fn reuse_gpu(
        gpu: &'a mut GpuSimulation,
        base_cfg: &SimulationConfig,
        seed: u64,
        overrides: &RuntimeOverrides,
    ) -> Result<Self> {
        gpu.reload_config_with_overrides(base_cfg, overrides, seed)?;
        Ok(Self::GpuBorrowed(gpu))
    }

    pub(super) fn as_gpu_mut(&mut self) -> Option<&mut GpuSimulation> {
        match self {
            Self::Gpu(s) => Some(s.as_mut()),
            Self::GpuBorrowed(s) => Some(*s),
            Self::Cpu(_) => None,
        }
    }

    /// Starts over from `cfg` with another seed. A GPU keeps its device and buffers.
    pub(crate) fn reset(&mut self, cfg: &SimulationConfig, seed: u64) -> Result<()> {
        match self.as_gpu_mut() {
            Some(gpu) => gpu.reload_config_with_overrides(cfg, &RuntimeOverrides::default(), seed),
            None => {
                *self = Self::Cpu(Box::new(CpuSimulation::try_new(cfg, seed)?));
                Ok(())
            }
        }
    }

    /// Continues from a saved frame, with the random numbers of `seed` from its step on.
    pub(crate) fn restart(
        &mut self,
        cfg: &SimulationConfig,
        snapshot: &ParticleSnapshot,
        seed: u64,
    ) -> Result<()> {
        match self.as_gpu_mut() {
            Some(gpu) => gpu.restart_from_snapshot(cfg, snapshot, seed),
            None => {
                *self = Self::Cpu(Box::new(CpuSimulation::from_snapshot(cfg, snapshot, seed)?));
                Ok(())
            }
        }
    }

    /// The configuration in effect, with the live box.
    pub(crate) fn config(&self) -> &SimulationConfig {
        match self {
            Self::Gpu(s) => s.config(),
            Self::GpuBorrowed(s) => s.config(),
            Self::Cpu(s) => s.config(),
        }
    }

    pub(crate) fn barostat_counts(&self) -> BarostatCounts {
        match self {
            Self::Gpu(s) => s.barostat_counts(),
            Self::GpuBorrowed(s) => s.barostat_counts(),
            Self::Cpu(s) => s.barostat_counts(),
        }
    }

    /// Advances like [`Self::step`] and appends the pressure tensor after every step whose number
    /// is a multiple of `every`.
    pub(crate) fn step_recording_stress(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<PressureTensor>,
    ) -> Result<()> {
        match self {
            Self::Gpu(s) => s.step_recording_stress(passes, every, series),
            Self::GpuBorrowed(s) => s.step_recording_stress(passes, every, series),
            Self::Cpu(s) => {
                s.step_recording_stress(passes, every, series);
                Ok(())
            }
        }
    }

    /// Advances like [`Self::step`] and appends the totals after every step whose number is a
    /// multiple of `every`. Each sample carries the box it was taken in, because a volume move
    /// that is due at the same step comes after it.
    pub(crate) fn step_recording_stats(
        &mut self,
        passes: u32,
        every: u32,
        series: &mut Vec<StatsSample>,
    ) -> Result<()> {
        match self {
            Self::Gpu(s) => s.step_recording_stats(passes, every, series),
            Self::GpuBorrowed(s) => s.step_recording_stats(passes, every, series),
            Self::Cpu(s) => {
                s.step_recording_stats(passes, every, series);
                Ok(())
            }
        }
    }

    pub(crate) fn step(&mut self, passes: u32) {
        match self {
            Self::Gpu(s) => s.step(passes),
            Self::GpuBorrowed(s) => s.step(passes),
            Self::Cpu(s) => s.step(passes),
        }
    }

    pub(crate) fn snapshot_with_stats(&mut self) -> Result<(ParticleSnapshot, GpuStatsOut)> {
        match self {
            Self::Gpu(s) => s.readback_snapshot_with_stats(),
            Self::GpuBorrowed(s) => s.readback_snapshot_with_stats(),
            Self::Cpu(s) => Ok((s.snapshot(), s.stats())),
        }
    }

    pub(crate) fn stats(&self) -> Result<GpuStatsOut> {
        match self {
            Self::Gpu(s) => s.readback_stats(),
            Self::GpuBorrowed(s) => s.readback_stats(),
            Self::Cpu(s) => Ok(s.stats()),
        }
    }

    /// Returns when all steps are done. A GPU otherwise works on while the program goes ahead.
    pub(super) fn wait(&self) -> Result<()> {
        if !matches!(self, Self::Cpu(_)) {
            self.stats()?;
        }
        Ok(())
    }

    pub(super) fn engine_state(&self) -> Result<EngineState> {
        match self {
            Self::Gpu(s) => s.engine_state(),
            Self::GpuBorrowed(s) => s.engine_state(),
            Self::Cpu(s) => Ok(s.engine_state()),
        }
    }

    pub(super) fn restore_engine_state(&mut self, state: &EngineState) -> Result<()> {
        match self {
            Self::Gpu(s) => s.restore_engine_state(state),
            Self::GpuBorrowed(s) => s.restore_engine_state(state),
            Self::Cpu(s) => s.restore_engine_state(state),
        }
    }

    /// What computes: the name of the GPU, or the kind of processor and system.
    pub(super) fn hardware(&self) -> String {
        match self {
            Self::Gpu(s) => s.adapter_name().to_string(),
            Self::GpuBorrowed(s) => s.adapter_name().to_string(),
            Self::Cpu(_) => format!("{} {}", std::env::consts::ARCH, std::env::consts::OS),
        }
    }

    pub(crate) fn step_count(&self) -> u64 {
        match self {
            Self::Gpu(s) => s.step_count(),
            Self::GpuBorrowed(s) => s.step_count(),
            Self::Cpu(s) => s.step_count(),
        }
    }

    pub(super) fn sim_time(&self) -> f64 {
        match self {
            Self::Gpu(s) => s.sim_time(),
            Self::GpuBorrowed(s) => s.sim_time(),
            Self::Cpu(s) => s.sim_time(),
        }
    }

    pub(super) fn particle_count(&self) -> usize {
        match self {
            Self::Gpu(s) => s.particle_count() as usize,
            Self::GpuBorrowed(s) => s.particle_count() as usize,
            Self::Cpu(s) => s.particle_count() as usize,
        }
    }

    pub(crate) fn backend_label(&self) -> &'static str {
        match self {
            Self::Gpu(_) | Self::GpuBorrowed(_) => "gpu",
            Self::Cpu(_) => "cpu",
        }
    }
}
