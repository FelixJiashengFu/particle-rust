//! Numerical health of a run: particles held at a cap, values that are not finite, and a mean
//! temperature that misses the thermostat target.

use hive_core::{IntegratorMode, ParticleSnapshot, SimulationConfig, ThermostatMode};
use serde::{Deserialize, Serialize};

use crate::thermo::{ThermoHistory, ThermoPoint};

/// Share of `maxVelocity` or `maxForce` from which a particle counts as held at the cap.
const AT_CAP: f64 = 0.999;
/// A run is unstable when, on average, one particle in this many sits at a cap.
const UNSTABLE_ONE_IN: u64 = 100;
/// An explosion does not heal. A run that ends with one particle in this many at a cap has just
/// exploded, however few frames show it.
const EXPLODED_ONE_IN: u32 = 10;
/// Relative temperature errors up to this size also come from an ordinary time step.
const TEMPERATURE_TOLERANCE: f64 = 0.01;
/// Standard errors by which a relaxed run never misses its target.
const TEMPERATURE_ERRORS: f64 = 5.0;

/// Particles of one frame that are at a cap or have a value that is not finite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameHealth {
    pub step: u64,
    pub particles: u32,
    pub capped: u32,
    pub non_finite: u32,
}

impl FrameHealth {
    fn of(snapshot: &ParticleSnapshot, config: &SimulationConfig) -> Self {
        let square = |v: &[f32; 3]| v.iter().map(|&c| f64::from(c).powi(2)).sum::<f64>();
        let cap = |limit: f32| (AT_CAP * f64::from(limit)).powi(2);
        let max_speed = cap(config.simulation.max_velocity);
        let max_force = cap(config.simulation.max_force);
        let mut frame = Self {
            step: snapshot.step,
            particles: snapshot.len() as u32,
            capped: 0,
            non_finite: 0,
        };
        for i in 0..snapshot.len() {
            let position = snapshot.positions.get(i).map_or(0.0, square);
            let speed = snapshot.velocities.get(i).map_or(0.0, square);
            let force = snapshot.forces.get(i).map_or(0.0, square);
            let energy = snapshot.potential_energies.get(i).copied().unwrap_or(0.0);
            if !(position + speed + force + f64::from(energy)).is_finite() {
                frame.non_finite += 1;
            } else if speed >= max_speed || force >= max_force {
                frame.capped += 1;
            }
        }
        frame
    }
}

/// Health of every full frame that a run has taken.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthLog(pub(crate) Vec<FrameHealth>);

impl HealthLog {
    /// Checks a frame. Energy minimization is left out: it has no velocities and starts from
    /// overlaps on purpose.
    pub(crate) fn record(&mut self, snapshot: &ParticleSnapshot, config: &SimulationConfig) {
        if config.simulation.integrator != IntegratorMode::Minimize {
            self.0.push(FrameHealth::of(snapshot, config));
        }
    }

    pub fn frames(&self) -> &[FrameHealth] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    pub(crate) fn truncate_after_step(&mut self, step: u64) {
        self.0.retain(|frame| frame.step <= step);
    }

    fn instability(&self, discard: f64) -> Option<Instability> {
        let frames = retained(&self.0, discard);
        let last = frames.last()?;
        let total = |count: fn(&FrameHealth) -> u32| -> u64 {
            frames.iter().map(|frame| u64::from(count(frame))).sum()
        };
        let found = Instability {
            checked: total(|frame| frame.particles),
            capped: total(|frame| frame.capped),
            non_finite: total(|frame| frame.non_finite),
            first_step: frames
                .iter()
                .find(|frame| frame.capped + frame.non_finite > 0)?
                .step,
        };
        let unstable = found.non_finite > 0
            || UNSTABLE_ONE_IN * found.capped >= found.checked
            || EXPLODED_ONE_IN.saturating_mul(last.capped) >= last.particles;
        unstable.then_some(found)
    }
}

/// Why a run is unstable. Particles are counted once in every frame after the equilibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Instability {
    pub checked: u64,
    /// Particles held at `maxVelocity` or `maxForce`.
    pub capped: u64,
    /// Particles with a position, velocity, force or energy that is not finite.
    pub non_finite: u64,
    /// First frame with a particle of either kind.
    pub first_step: u64,
}

/// Signs that the numbers of a run do not describe the configured model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunHealth {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instability: Option<Instability>,
    /// The mean temperature misses the thermostat target by more than chance allows.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub temperature_off_target: bool,
}

impl RunHealth {
    /// Judges a run by its samples after the equilibration. A history without checked frames
    /// does not come from a run of this configuration and passes.
    pub fn of(
        history: &ThermoHistory,
        config: &SimulationConfig,
        annealing: bool,
        discard: f64,
    ) -> Self {
        Self {
            instability: history.health().instability(discard),
            temperature_off_target: TemperatureCheck::of(history, config, annealing, discard)
                .is_some_and(|check| check.off_target()),
        }
    }
}

/// The findings of [`RunHealth::of`] in words.
pub fn health_warnings(
    history: &ThermoHistory,
    config: &SimulationConfig,
    annealing: bool,
    discard: f64,
) -> Vec<String> {
    let mut warnings = Vec::new();
    if let Some(found) = history.health().instability(discard) {
        let share = |count: u64| 100.0 * count as f64 / found.checked as f64;
        let mut signs = Vec::new();
        if found.non_finite > 0 {
            signs.push(format!(
                "on average {:.2} % of the particles have a value that is not finite",
                share(found.non_finite)
            ));
        }
        if found.capped > 0 {
            signs.push(format!(
                "on average {:.2} % of the particles are held at maxVelocity or maxForce",
                share(found.capped)
            ));
        }
        warnings.push(format!(
            "the run is unstable: {} (first at step {}). Its results do not describe the model; reduce dT, start from a relaxed state or raise the caps",
            signs.join(" and "),
            found.first_step
        ));
    }
    if let Some(check) = TemperatureCheck::of(history, config, annealing, discard) {
        if check.off_target() {
            warnings.push(format!(
                "the mean {} {:.4} misses the thermostat target {:.4} by {:+.1} %. The run is still relaxing, is driven, or has a time step that is too large",
                check.quantity,
                check.mean,
                check.target,
                100.0 * check.deviation()
            ));
        }
    }
    warnings
}

/// Mean temperature of a thermostatted run against its target.
struct TemperatureCheck {
    quantity: &'static str,
    mean: f64,
    target: f64,
    /// Standard error of the mean of a relaxed run, relative to the target.
    error: f64,
}

impl TemperatureCheck {
    fn of(
        history: &ThermoHistory,
        config: &SimulationConfig,
        annealing: bool,
        discard: f64,
    ) -> Option<Self> {
        let particles = history.health().0.last()?.particles;
        let thermostat = Thermostat::of(config).filter(|_| !annealing)?;
        let samples: Vec<(f64, f64)> = history
            .points()
            .iter()
            .map(|point| (point.time, f64::from((thermostat.value)(point))))
            .filter(|(time, value)| time.is_finite() && value.is_finite())
            .collect();
        let samples = retained(&samples, discard);
        let time = samples.last()?.0 - samples.first()?.0;
        let degrees = thermostat.dimensions * f64::from(particles);
        Some(Self {
            quantity: thermostat.quantity,
            mean: samples.iter().map(|sample| sample.1).sum::<f64>() / samples.len() as f64,
            target: thermostat.target,
            error: error_of_mean(degrees, thermostat.rate * time, samples.len()),
        })
    }

    fn deviation(&self) -> f64 {
        self.mean / self.target - 1.0
    }

    fn off_target(&self) -> bool {
        self.deviation().abs() > TEMPERATURE_TOLERANCE.max(TEMPERATURE_ERRORS * self.error)
    }
}

/// What a thermostat controls, and how fast.
struct Thermostat {
    quantity: &'static str,
    value: fn(&ThermoPoint) -> f32,
    target: f64,
    rate: f64,
    dimensions: f64,
}

impl Thermostat {
    fn of(config: &SimulationConfig) -> Option<Self> {
        let s = &config.simulation;
        let dimensions = if s.three_dimensions { 3.0 } else { 2.0 };
        let mean_square = f64::from(s.target_velocity);
        let temperature = mean_square / dimensions;
        let kinetic = |rate: f64| Self {
            quantity: "temperature",
            value: |point| point.temperature,
            target: temperature,
            rate,
            dimensions,
        };
        let found = match (s.integrator, s.thermostat) {
            (IntegratorMode::Langevin, _)
            | (IntegratorMode::VelocityVerlet, ThermostatMode::Langevin) => {
                kinetic(f64::from(s.langevin_gamma))
            }
            // The friction follows `dξ/dt = (T/T₀ − 1)/10`, or `2(T − T₀)` below T₀ = 0.05, and
            // varies by `√(T₀/Q)`. This rate gives the same bound as the energy balance.
            (IntegratorMode::VelocityVerlet, ThermostatMode::NoseHoover) => {
                kinetic((8.0 * temperature.min(0.05)).sqrt())
            }
            // It scales by the plain mean of v², which is not the temperature of unequal masses.
            (IntegratorMode::VelocityVerlet, ThermostatMode::Berendsen) => Self {
                quantity: "squared speed",
                value: |point| point.msqv,
                target: mean_square,
                rate: f64::from(s.target_velocity_strength),
                dimensions,
            },
            (IntegratorMode::VelocityVerlet, ThermostatMode::None)
            | (IntegratorMode::Minimize, _) => return None,
        };
        (found.target > 0.0 && found.rate > 0.0).then_some(found)
    }
}

/// Relative standard error of the mean temperature of a relaxed run, whatever the forces are.
///
/// One state scatters by `√(2/dN)`. A Langevin bath exchanges the heat `dE/dt = 2r(K₀ − K)` plus
/// noise, Berendsen scaling `dE/dt = r(K₀ − K)`. Over `x = rt` this ties the mean of `K` to `K₀`
/// up to the noise, worth `1/x` single states, and up to the energy difference between both ends,
/// worth at most `4/x²` for a heat capacity up to that of a harmonic solid.
fn error_of_mean(degrees: f64, x: f64, samples: usize) -> f64 {
    let single_states = 1.0 / x + 4.0 / (x * x) + 1.0 / samples as f64;
    (2.0 / degrees * single_states.min(1.0)).sqrt()
}

/// Drops the equilibration in the same way as [`crate::stats::series_stats`].
fn retained<T>(series: &[T], discard: f64) -> &[T] {
    &series[(series.len() as f64 * discard.clamp(0.0, 0.9)).floor() as usize..]
}

#[cfg(test)]
mod tests;
