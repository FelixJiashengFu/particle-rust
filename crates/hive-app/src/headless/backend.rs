use anyhow::Result;
use hive_core::{CpuSimulation, ParticleSnapshot, RuntimeOverrides, SimulationConfig};
use hive_gpu::GpuSimulation;

use crate::cli::BackendChoice;

pub(crate) enum SimBackend {
    Gpu(Box<GpuSimulation>),
    Cpu(Box<CpuSimulation>),
}

impl SimBackend {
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
            Self::Gpu(s) => s.update_overrides(overrides),
            Self::Cpu(s) => s.update_overrides(overrides),
        }
        Ok(sim)
    }

    pub(crate) fn step(&mut self, passes: u32) {
        match self {
            Self::Gpu(s) => s.step(passes),
            Self::Cpu(s) => s.step(passes),
        }
    }

    pub(crate) fn snapshot(&self) -> Result<ParticleSnapshot> {
        match self {
            Self::Gpu(s) => s.readback_snapshot(),
            Self::Cpu(s) => Ok(s.snapshot()),
        }
    }

    pub(crate) fn virial(&self) -> Result<f32> {
        match self {
            Self::Gpu(s) => Ok(s.readback_stats()?.sum_virial),
            Self::Cpu(s) => Ok(s.stats().sum_virial),
        }
    }

    pub(crate) fn backend_label(&self) -> &'static str {
        match self {
            Self::Gpu(_) => "gpu",
            Self::Cpu(_) => "cpu",
        }
    }
}
