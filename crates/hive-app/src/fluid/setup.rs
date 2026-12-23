//! Arguments and preparation shared by the fluid studies.

use std::path::PathBuf;

use anyhow::{ensure, Result};
use hive_core::{ensure_valid_config, IntegratorMode, SimulationConfig};

use crate::cli::{BackendChoice, ConfigSourceArgs};
use crate::config_io::{config_warnings, parse_and_validate_set_overrides, print_warnings};
use crate::headless::SimBackend;

#[derive(Debug, Clone, clap::Args)]
pub struct Common {
    #[command(flatten)]
    pub source: ConfigSourceArgs,

    /// Temperature, stored as targetVelocity = d*T [default: from the configuration]
    #[arg(long, value_name = "T")]
    pub temperature: Option<f32>,

    /// Independent runs, one per seed
    #[arg(long, value_delimiter = ',', default_value = "1,2,3,4,5,6,7,8")]
    pub seeds: Vec<u64>,

    /// Steps of every run before sampling starts; `viscosity` adds half as many to find the mean energy
    #[arg(long, default_value_t = 20_000)]
    pub equilibrate: u32,

    /// Sampled steps of every run
    #[arg(long, default_value_t = 100_000, value_parser = clap::value_parser!(u32).range(100..))]
    pub steps: u32,

    /// Simulation execution backend
    #[arg(long, value_enum, default_value_t = BackendChoice::Gpu)]
    pub backend: BackendChoice,

    /// Override a simulation, species, or interaction parameter (repeatable: `PATH=VALUE`)
    #[arg(long = "set", value_name = "PATH=VALUE")]
    pub set: Vec<String>,

    /// New directory for the report, the tables and the final frames
    #[arg(long, value_name = "DIR")]
    pub out: PathBuf,
}

impl Common {
    /// The configured system with a Langevin thermostat, not validated yet.
    pub fn thermostatted_config(&self, command: &str) -> Result<SimulationConfig> {
        crate::study_bundle::validate_output_dir(&self.out, false)?;
        let mut seeds = self.seeds.clone();
        seeds.sort_unstable();
        seeds.dedup();
        ensure!(
            !seeds.is_empty() && seeds.len() == self.seeds.len(),
            "--seeds needs distinct values"
        );
        let loaded = self.source.require_and_load(command, "")?;
        let overrides = parse_and_validate_set_overrides(&self.set, &loaded.config)?;
        let mut cfg = loaded.config.apply_overrides(&overrides);
        ensure!(
            cfg.annealing.iter().all(|stage| !stage.enabled),
            "an annealing schedule changes the temperature during the run; remove it first"
        );
        ensure!(
            cfg.reactions.is_empty() && cfg.particles.iter().all(|p| p.def.convert_to.is_none()),
            "bulk properties need a constant composition; remove the reactions first"
        );
        let s = &mut cfg.simulation;
        s.integrator = IntegratorMode::Langevin;
        if let Some(t) = self.temperature {
            ensure!(t.is_finite() && t > 0.0, "--temperature must be positive");
            s.target_velocity = t * if s.three_dimensions { 3.0 } else { 2.0 };
        }
        ensure!(
            s.target_velocity > 0.0,
            "the temperature is zero; give --temperature or set simulation.targetVelocity = d*T"
        );
        ensure!(
            s.langevin_gamma > 0.0,
            "the runs equilibrate with a Langevin thermostat; set simulation.langevinGamma above zero"
        );
        Ok(cfg)
    }

    /// Runs `study` once per seed on one engine and collects the results.
    pub fn for_each_seed<T>(
        &self,
        cfg: &SimulationConfig,
        mut study: impl FnMut(&mut SimBackend<'static>, u64) -> Result<T>,
    ) -> Result<Vec<T>> {
        ensure_valid_config(cfg)?;
        print_warnings(config_warnings(cfg));
        let mut engine: Option<SimBackend<'static>> = None;
        self.seeds
            .iter()
            .map(|&seed| {
                let sim = match &mut engine {
                    Some(sim) => {
                        sim.reset(cfg, seed)?;
                        sim
                    }
                    none => none.insert(SimBackend::try_new(
                        cfg,
                        self.backend,
                        seed,
                        &Default::default(),
                    )?),
                };
                sim.step(self.equilibrate);
                study(sim, seed)
            })
            .collect()
    }
}

/// Temperature that the thermostat aims at.
pub fn target_temperature(cfg: &SimulationConfig) -> f64 {
    f64::from(cfg.simulation.target_velocity) / dimensions(cfg) as f64
}

pub fn dimensions(cfg: &SimulationConfig) -> usize {
    if cfg.simulation.three_dimensions {
        3
    } else {
        2
    }
}
