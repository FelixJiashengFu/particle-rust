//! Shear viscosity and self-diffusion from runs at constant energy.

mod output;

use anyhow::{bail, ensure, Context, Result};
use hive_analytics::fluid::diffusion::{
    infinite_size, slope_coefficients, slope_growth, Diffusion, Displacements,
};
use hive_analytics::fluid::viscosity::{shear_correlations, viscosity, Viscosity};
use hive_analytics::fluid::Estimate;
use hive_analytics::linear_fit;
use hive_core::barostat::interaction_range;
use hive_core::potentials::PairCutoff;
use hive_core::{
    cutoff_problem, BarostatMode, IntegratorMode, ParticleSnapshot, PressureTensor,
    SimulationConfig, ThermostatMode,
};

use super::export::Stage;
use super::setup::{dimensions, target_temperature, Common};
use crate::headless::SimBackend;

#[derive(Debug, Clone, clap::Args)]
pub struct Args {
    #[command(flatten)]
    common: Common,

    /// Number density. The box of the configuration is scaled to it [default: box as configured]
    #[arg(long, value_name = "RHO")]
    density: Option<f32>,

    /// Steps between samples of the pressure tensor
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    sample_every: u32,

    /// Upper limit of the Green-Kubo integral, in time units. It has to outlast the stress
    /// correlation, but a longer window makes the result less precise
    #[arg(long, default_value_t = 5.0)]
    window: f64,

    /// Longest time of the displacement curve. Its second half gives the diffusion
    /// coefficient [default: a tenth of the sampled time]
    #[arg(long)]
    diffusion_window: Option<f64>,
}

/// Points on the displacement curve.
const DIFFUSION_LAGS: usize = 20;

struct Run {
    seed: u64,
    temperature: f64,
    pressure: f64,
    /// Change of the total energy per particle over the run, in units of `kT`.
    energy_drift: f64,
    /// One correlation function per independent component of the stress.
    correlations: Vec<Vec<f64>>,
    /// Displacements along each axis for every species.
    displacements: Vec<Vec<[f64; 3]>>,
}

/// Sampling intervals in steps.
struct Plan {
    dt: f64,
    energy_steps: u32,
    /// Time between two samples of the pressure tensor.
    stress_time: f64,
    lags: usize,
    frame_every: u32,
    frames: u32,
}

impl Plan {
    fn new(args: &Args, cfg: &SimulationConfig) -> Result<Self> {
        let dt = f64::from(cfg.simulation.dt);
        let steps = args.common.steps;
        let stress_time = dt * f64::from(args.sample_every);
        let lags = (args.window / stress_time).round() as usize;
        ensure!(lags >= 2, "--window holds fewer than two stress samples");
        // Stress is recorded on absolute step multiples, even if production starts off-grid.
        let energy_steps = args.common.equilibrate / 2;
        let start = u64::from(args.common.equilibrate) + u64::from(energy_steps);
        let every = u64::from(args.sample_every);
        let stress_samples = (start + u64::from(steps)) / every - start / every;
        ensure!(
            stress_samples as usize > lags.saturating_mul(2),
            "--steps covers less than two correlation windows; sample longer or shorten --window"
        );
        let duration = f64::from(steps) * dt;
        let window = args.diffusion_window.unwrap_or(0.1 * duration);
        ensure!(
            window > 0.0 && window <= 0.5 * duration,
            "--diffusion-window must be positive and at most half of the sampled time"
        );
        let frame_every = (window / (dt * DIFFUSION_LAGS as f64)).round().max(1.0) as u32;
        let frames = steps / frame_every;
        ensure!(
            frames as usize > DIFFUSION_LAGS,
            "too few displacement frames; sample longer or shorten --diffusion-window"
        );
        Ok(Self {
            dt,
            energy_steps,
            stress_time,
            lags,
            frame_every,
            frames,
        })
    }

    fn frame_time(&self) -> f64 {
        f64::from(self.frame_every) * self.dt
    }
}

fn config(args: &Args) -> Result<SimulationConfig> {
    let mut cfg = args.common.thermostatted_config("fluid viscosity")?;
    ensure!(
        cfg.simulation.boundary == hive_core::BoundaryMode::Periodic && cfg.individual.is_empty(),
        "bulk transport needs periodic boundaries and no external forces"
    );
    ensure!(
        args.density.is_some() || cfg.simulation.barostat.is_none(),
        "the configuration asks for constant pressure, but the viscosity is measured in a fixed box; give --density, for example the result of `fluid state`"
    );
    cfg.simulation.barostat = BarostatMode::None;
    if let Some(density) = args.density {
        ensure!(
            density.is_finite() && density > 0.0,
            "--density must be positive"
        );
        let s = &mut cfg.simulation;
        let volume = f64::from(s.count) / f64::from(density);
        let factor =
            (volume / s.size.volume_f64(s.three_dimensions)).powf(1.0 / dimensions_of(s) as f64);
        s.size = s.size.scaled(factor as f32, s.three_dimensions);
    }
    if let Some(problem) = cutoff_problem(&cfg) {
        bail!("`fluid viscosity` {problem}");
    }
    Ok(cfg)
}

/// Whether every interaction ends at a cutoff instead of somewhere in the cell grid.
fn has_cutoffs(cfg: &SimulationConfig) -> Result<bool> {
    let range = interaction_range(&cfg.try_to_gpu_pair_table()?);
    Ok(range != PairCutoff::Unbounded)
}

fn dimensions_of(s: &hive_core::SimSettings) -> usize {
    if s.three_dimensions {
        3
    } else {
        2
    }
}

/// Removes the motion of the center of mass, which would otherwise add to every displacement.
fn at_rest(mut frame: ParticleSnapshot) -> ParticleSnapshot {
    let mass = |t: u32| f64::from(frame.species_masses[t as usize]);
    let total: f64 = frame.types.iter().map(|&t| mass(t)).sum();
    let mut momentum = [0.0f64; 3];
    for (v, &t) in frame.velocities.iter().zip(&frame.types) {
        for (p, &x) in momentum.iter_mut().zip(v) {
            *p += mass(t) * f64::from(x);
        }
    }
    let drift = momentum.map(|p| (p / total) as f32);
    for v in &mut frame.velocities {
        for (x, d) in v.iter_mut().zip(drift) {
            *x -= d;
        }
    }
    frame
}

/// Samples of the potential energy behind the energy of an isolated run.
const ENERGY_SAMPLES: u32 = 100;

/// A frame of the thermostatted run, at rest and with the mean energy of that run. Without this
/// step the energy of a single frame would leave each run at its own temperature.
fn isolated_start(sim: &mut SimBackend<'_>, kt: f64, steps: u32) -> Result<ParticleSnapshot> {
    // Space up to 100 samples across exactly the requested steps. With no equilibration
    // the starting frame itself supplies the potential energy.
    let samples = steps.clamp(1, ENERGY_SAMPLES);
    let mut potential = 0.0;
    let mut previous = 0;
    for i in 1..=samples {
        let next = (u64::from(i) * u64::from(steps) / u64::from(samples)) as u32;
        if next > previous {
            sim.step(next - previous);
        }
        previous = next;
        potential += f64::from(sim.stats()?.sum_pe) / f64::from(samples);
    }
    let (frame, stats) = sim.snapshot_with_stats()?;
    let mut frame = at_rest(frame);
    let d = if frame.is_3d { 3.0 } else { 2.0 };
    let wanted = 0.5 * d * (frame.len() as f64 - 1.0) * kt + potential - f64::from(stats.sum_pe);
    let kinetic: f64 = frame
        .velocities
        .iter()
        .zip(&frame.types)
        .map(|(v, &t)| {
            let square: f64 = v.iter().map(|&x| f64::from(x).powi(2)).sum();
            0.5 * f64::from(frame.species_masses[t as usize]) * square
        })
        .sum();
    ensure!(
        wanted > 0.0 && kinetic > 0.0,
        "the system is not in equilibrium; increase --equilibrate"
    );
    let factor = (wanted / kinetic).sqrt() as f32;
    for v in &mut frame.velocities {
        for x in v {
            *x *= factor;
        }
    }
    Ok(frame)
}

/// Follows one equilibrated system at constant energy.
fn sample(
    sim: &mut SimBackend<'_>,
    isolated: &SimulationConfig,
    seed: u64,
    args: &Args,
    plan: &Plan,
    stage: &Stage,
) -> Result<Run> {
    let start = isolated_start(sim, target_temperature(isolated), plan.energy_steps)?;
    sim.restart(isolated, &start, seed)?;

    let d = dimensions(isolated);
    let n = f64::from(isolated.simulation.count);
    let species = isolated.species_count();
    let volume = isolated.simulation.size.volume_f64(d == 3);
    let mut stress: Vec<PressureTensor> = Vec::new();
    let mut displacements = Displacements::new(DIFFUSION_LAGS, species);
    let mut energy = Vec::new();
    let (mut kinetic, mut virial) = (0.0, 0.0);
    for frame in 0..=plan.frames {
        if frame > 0 {
            sim.step_recording_stress(plan.frame_every, args.sample_every, &mut stress)?;
        }
        let (snapshot, stats) = sim.snapshot_with_stats()?;
        displacements.push(&snapshot)?;
        let total = f64::from(stats.sum_ke) + f64::from(stats.sum_pe);
        energy.push((f64::from(frame), total / n));
        kinetic += f64::from(stats.sum_ke);
        virial += f64::from(stats.sum_virial);
    }
    // Keep the displacement grid uniform, but collect all remaining stress samples and
    // save the actual last step even if it falls between two displacement frames.
    let tail = args.common.steps % plan.frame_every;
    if tail > 0 {
        sim.step_recording_stress(tail, args.sample_every, &mut stress)?;
    }
    stage.save_final_frame(sim, seed)?;
    let frames = energy.len() as f64;
    // The center of mass is at rest, which removes one particle's worth of momenta.
    let temperature = 2.0 * kinetic / (frames * d as f64 * (n - 1.0));
    let slope = linear_fit(&energy).map_or(f64::NAN, |fit| fit.0);
    let run = Run {
        seed,
        temperature,
        pressure: (2.0 * kinetic + virial) / (frames * d as f64 * volume),
        energy_drift: slope * f64::from(plan.frames) / temperature,
        correlations: shear_correlations(&stress, d == 3, plan.lags)?,
        displacements: (0..species).map(|s| displacements.curves(s)).collect(),
    };
    eprintln!(
        "seed {seed}: T = {:.4}, P = {:.4}, energy drift {:+.1e} kT per particle",
        run.temperature, run.pressure, run.energy_drift
    );
    Ok(run)
}

fn diffusion(
    runs: &[Run],
    cfg: &SimulationConfig,
    plan: &Plan,
    eta: Estimate,
    kt: f64,
) -> Result<Vec<Diffusion>> {
    let s = &cfg.simulation;
    let d = dimensions(cfg);
    let cube = d == 3 && s.size.width == s.size.height && s.size.width == s.size.depth;
    let present = |index: &usize| runs[0].displacements[*index][1][0].is_finite();
    (0..cfg.species_count())
        .filter(present)
        .map(|index| {
            let axes = runs
                .iter()
                .map(|run| slope_coefficients(&run.displacements[index], plan.frame_time(), d))
                .collect::<Option<Vec<Vec<f64>>>>()
                .context("the displacement curve is incomplete; sample longer")?;
            let periodic = Estimate::of_independent(&axes.concat())
                .context("the displacements are not finite")?;
            let per_run = axes
                .iter()
                .map(|run| run.iter().sum::<f64>() / run.len() as f64)
                .collect();
            let growth: Option<Vec<Vec<f64>>> = runs
                .iter()
                .map(|run| slope_growth(&run.displacements[index], plan.frame_time(), d))
                .collect();
            let late_change = growth
                .and_then(|axes| Estimate::of_independent(&axes.concat()))
                .context("the displacement curve is incomplete; sample longer")?;
            let mut diffusion = Diffusion {
                species: cfg.particles[index].name.clone(),
                periodic,
                late_change,
                infinite: None,
                per_run,
            };
            if cube && eta.value > 0.0 && diffusion.is_diffusive() {
                let edge = f64::from(s.size.width);
                diffusion.infinite = Some(infinite_size(periodic, eta, kt, edge));
            }
            Ok(diffusion)
        })
        .collect()
}

/// A finished study, ready to be written down.
struct Study<'a> {
    args: &'a Args,
    cfg: &'a SimulationConfig,
    plan: &'a Plan,
    backend: &'static str,
    runs: Vec<Run>,
    volume: f64,
    temperature: Estimate,
    pressure: Estimate,
    viscosity: Viscosity,
    diffusion: Vec<Diffusion>,
}

pub fn run(args: &Args) -> Result<()> {
    ensure!(
        args.common.seeds.len() >= 2,
        "fluid viscosity needs at least two seeds for an error estimate"
    );
    let cfg = config(args)?;
    let mut isolated = cfg.clone();
    isolated.simulation.integrator = IntegratorMode::VelocityVerlet;
    isolated.simulation.thermostat = ThermostatMode::None;
    let plan = Plan::new(args, &cfg)?;
    let stage = Stage::new(&args.common.out)?;
    let mut backend = "";
    let runs = args.common.for_each_seed(&cfg, |sim, seed| {
        backend = sim.backend_label();
        sample(sim, &isolated, seed, args, &plan, &stage)
    })?;

    let across = |value: fn(&Run) -> f64| {
        let values: Vec<f64> = runs.iter().map(value).collect();
        Estimate::of_independent(&values).context("a run is not finite")
    };
    let (temperature, pressure) = (across(|r| r.temperature)?, across(|r| r.pressure)?);
    let volume = cfg.simulation.size.volume_f64(dimensions(&cfg) == 3);
    let temperatures: Vec<f64> = runs.iter().map(|r| r.temperature).collect();
    let correlations: Vec<Vec<Vec<f64>>> = runs.iter().map(|r| r.correlations.clone()).collect();
    let viscosity = viscosity(&correlations, &temperatures, plan.stress_time, volume)?;
    let diffusion = diffusion(&runs, &cfg, &plan, viscosity.value, temperature.value)?;
    let study = Study {
        args,
        cfg: &cfg,
        plan: &plan,
        backend,
        runs,
        volume,
        temperature,
        pressure,
        viscosity,
        diffusion,
    };
    study.write_tables(&stage)?;
    let report = study.report();
    report.print();
    stage.finish(&cfg, &study.summary(&report), &report)
}
