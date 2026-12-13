use crate::cli::BackendChoice;
use anyhow::Result;
use hive_core::{CpuSimulation, GpuStatsOut, ParticleSnapshot, RuntimeOverrides, SimulationConfig};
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
        match &mut sim {
            Self::Gpu(s) => s.update_overrides(overrides)?,
            Self::GpuBorrowed(s) => s.update_overrides(overrides)?,
            Self::Cpu(s) => s.update_overrides(overrides)?,
        }
        Ok(sim)
    }
}

impl<'a> SimBackend<'a> {
    pub(crate) fn reuse_gpu(
        gpu: &'a mut GpuSimulation,
        base_cfg: &SimulationConfig,
        seed: u64,
        overrides: &RuntimeOverrides,
    ) -> Result<Self> {
        gpu.reload_config_with_overrides(base_cfg, overrides, seed)?;
        Ok(Self::GpuBorrowed(gpu))
    }

    pub(crate) fn from_ready_gpu(gpu: &'a mut GpuSimulation) -> Self {
        Self::GpuBorrowed(gpu)
    }

    pub(super) fn as_gpu_mut(&mut self) -> Option<&mut GpuSimulation> {
        match self {
            Self::Gpu(s) => Some(s.as_mut()),
            Self::GpuBorrowed(s) => Some(*s),
            Self::Cpu(_) => None,
        }
    }

    pub(super) fn step(&mut self, passes: u32) {
        match self {
            Self::Gpu(s) => s.step(passes),
            Self::GpuBorrowed(s) => s.step(passes),
            Self::Cpu(s) => s.step(passes),
        }
    }

    pub(super) fn snapshot_with_stats(&mut self) -> Result<(ParticleSnapshot, GpuStatsOut)> {
        match self {
            Self::Gpu(s) => s.readback_snapshot_with_stats(),
            Self::GpuBorrowed(s) => s.readback_snapshot_with_stats(),
            Self::Cpu(s) => Ok((s.snapshot(), s.stats())),
        }
    }

    pub(super) fn stats(&self) -> Result<GpuStatsOut> {
        match self {
            Self::Gpu(s) => s.readback_stats(),
            Self::GpuBorrowed(s) => s.readback_stats(),
            Self::Cpu(s) => Ok(s.stats()),
        }
    }

    pub(super) fn step_count(&self) -> u64 {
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
