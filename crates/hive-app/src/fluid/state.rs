//! Equation of state and response functions at constant pressure.

mod output;

use anyhow::{ensure, Result};
use hive_analytics::fluid::response::{
    drift_significance, response, Response, Sample, State, SAMPLES_PER_BLOCK,
};
use hive_core::{BarostatCounts, BarostatMode, SimulationConfig, StatsSample};
use serde::Serialize;

use super::export::Stage;
use super::setup::{dimensions, target_temperature, Common};
use crate::headless::SimBackend;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[command(flatten)]
    common: Common,

    /// Imposed pressure [default: targetPressure of the configuration]
    #[arg(long, value_name = "P", allow_negative_numbers = true)]
    pressure: Option<f32>,

    /// Steps between samples
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
    sample_every: u32,
}

/// One run at constant pressure.
struct Run {
    seed: u64,
    /// The first sample comes `--sample-every` steps later.
    first_step: u64,
    samples: Vec<Sample>,
    moves: BarostatCounts,
}

#[derive(Serialize)]
struct RunSummary {
    seed: u64,
    density: f64,
    /// Drift of the density over the sampled part, in units of its standard error.
    drift: Option<f64>,
    #[serde(flatten)]
    moves: BarostatCounts,
}

fn config(args: &Args) -> Result<SimulationConfig> {
    let mut cfg = args.common.thermostatted_config("fluid state")?;
    cfg.simulation.barostat = BarostatMode::CellRescale;
    match args.pressure {
        Some(p) => cfg.simulation.target_pressure = p,
        None => ensure!(
            cfg.simulation.target_pressure != 0.0,
            "the configuration has no pressure; give --pressure or set simulation.targetPressure"
        ),
    }
    Ok(cfg)
}

fn sample(recorded: &StatsSample, is_3d: bool) -> Sample {
    Sample {
        volume: recorded.box_size.volume_f64(is_3d),
        potential: f64::from(recorded.stats.sum_pe),
        kinetic: f64::from(recorded.stats.sum_ke),
        virial: f64::from(recorded.stats.sum_virial),
    }
}

impl Run {
    fn densities(&self, state: &State) -> Vec<f64> {
        let n = state.particles as f64;
        self.samples.iter().map(|s| n / s.volume).collect()
    }

    fn summary(&self, state: &State) -> RunSummary {
        let volume: f64 = self.samples.iter().map(|s| s.volume).sum();
        RunSummary {
            seed: self.seed,
            density: (state.particles * self.samples.len()) as f64 / volume,
            drift: drift_significance(&self.densities(state)),
            moves: self.moves,
        }
    }
}

/// A finished study, ready to be written down.
struct Study<'a> {
    args: &'a Args,
    cfg: &'a SimulationConfig,
    backend: &'static str,
    state: State,
    response: Response,
    runs: Vec<Run>,
    summaries: Vec<RunSummary>,
}

pub fn run(args: &Args) -> Result<()> {
    let cfg = config(args)?;
    let state = State {
        particles: cfg.simulation.count as usize,
        dimensions: dimensions(&cfg),
        temperature: target_temperature(&cfg),
        // Rounded back from f32, so that the report shows what was asked for.
        pressure: cfg.simulation.target_pressure.to_string().parse()?,
    };
    let blocks = (40 / args.common.seeds.len()).clamp(2, 20);
    let needed = (blocks * SAMPLES_PER_BLOCK) as u32;
    // An off-grid equilibration brings the first absolute sampling step closer.
    let needed_steps = u64::from(needed) * u64::from(args.sample_every)
        - u64::from(args.common.equilibrate % args.sample_every);
    ensure!(
        u64::from(args.common.steps) >= needed_steps,
        "every run needs at least {needed} samples; use --steps {needed_steps} or a smaller --sample-every"
    );
    let stage = Stage::new(&args.common.out)?;
    let mut backend = "";
    let runs = args.common.for_each_seed(&cfg, |sim, seed| {
        backend = sim.backend_label();
        follow(sim, seed, args, &stage)
    })?;
    let series: Vec<Vec<Sample>> = runs.iter().map(|run| run.samples.clone()).collect();
    let study = Study {
        args,
        cfg: &cfg,
        backend,
        response: response(&series, state, blocks)?,
        summaries: runs.iter().map(|run| run.summary(&state)).collect(),
        state,
        runs,
    };
    study.write_samples(&stage)?;
    let report = study.report();
    report.print();
    stage.finish(&cfg, &study.summary(&report), &report)
}

/// Samples one equilibrated run and saves its last frame.
fn follow(sim: &mut SimBackend<'_>, seed: u64, args: &Args, stage: &Stage) -> Result<Run> {
    let before = sim.barostat_counts();
    let every = args.sample_every;
    let mut recorded = Vec::new();
    sim.step_recording_stats(args.common.steps, every, &mut recorded)?;
    let is_3d = sim.config().simulation.three_dimensions;
    let samples: Vec<Sample> = recorded.iter().map(|s| sample(s, is_3d)).collect();
    // Samples lie at multiples of `every`, also when the equilibration did not end on one.
    let first_step = recorded[0].step - u64::from(every);
    stage.save_final_frame(sim, seed)?;
    let after = sim.barostat_counts();
    let moves = BarostatCounts {
        attempted: after.attempted - before.attempted,
        accepted: after.accepted - before.accepted,
        too_small: after.too_small - before.too_small,
    };
    let volume = samples.iter().map(|s| s.volume).sum::<f64>() / samples.len() as f64;
    eprintln!(
        "seed {seed}: density {:.5}, {:.0} % of volume moves accepted",
        f64::from(sim.config().simulation.count) / volume,
        100.0 * moves.acceptance().unwrap_or(0.0)
    );
    Ok(Run {
        seed,
        first_step,
        samples,
        moves,
    })
}
