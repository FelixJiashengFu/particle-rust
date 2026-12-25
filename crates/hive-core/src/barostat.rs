//! Constant-pressure volume moves by stochastic cell rescaling.
//!
//! The proposal is the isotropic first-order barostat of Bernetti and Bussi, J. Chem. Phys. 153,
//! 114107 (2020), written for `λ = √V`, whose noise amplitude is constant. Each move is then
//! accepted or rejected with the Metropolis–Hastings rule. The sampled volume distribution
//! therefore does not depend on the size of the moves or on the number of steps between them.
//!
//! A move keeps the scaled positions `r/L` and scaled momenta `L·p` fixed. Under those variables
//! the isothermal–isobaric density is `ρ(λ) ∝ λ·exp(−[K(λ) + U(λ) + P₀λ²]/kT)`: the momentum
//! measure cancels the `V^N` of the positions, and `dV = 2λ·dλ`.

use serde::{Deserialize, Serialize};

use crate::config::{BoxSize, RuntimeOverrides, SimulationConfig};
use crate::gpu_types::PairInteractionGpu;
use crate::potentials::{pcg_hash, step_rng_key, PairCutoff};

/// Largest deterministic change of `√V` in one move. It limits the approach from a badly
/// prepared box; the acceptance rule uses the same limit in both directions.
const MAX_RELATIVE_DRIFT: f64 = 0.02;

/// Box edges stay above this even when the particles do not interact.
const MIN_FREE_EDGE: f64 = 0.01;

/// Totals of one configuration in its current box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoxState {
    pub volume: f64,
    pub kinetic: f64,
    pub potential: f64,
    pub virial: f64,
}

impl BoxState {
    /// Instantaneous pressure `(2K + W)/(d·V)`.
    pub fn pressure(&self, dimensions: f64) -> f64 {
        (2.0 * self.kinetic + self.virial) / (dimensions * self.volume)
    }

    fn energy(&self) -> f64 {
        self.kinetic + self.potential
    }
}

/// How volume moves are made, in reduced units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Barostat {
    pub pressure: f64,
    /// `compressibility / tau`, the only combination that enters a move.
    pub rate: f64,
    pub every: u32,
    /// Simulated time between two moves.
    pub interval: f64,
    pub dimensions: f64,
}

/// A proposed length scaling, waiting for the energy of the rescaled configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumeMove {
    before: BoxState,
    kt: f64,
    sigma: f64,
    drift: f64,
    /// Factor for every length; velocities take its inverse.
    pub scale: f64,
}

impl Barostat {
    /// The configured barostat, or `None` at fixed volume.
    pub fn from_config(config: &SimulationConfig) -> Option<Self> {
        let s = &config.simulation;
        if s.barostat.is_none() {
            return None;
        }
        let every = s.barostat_every.max(1);
        Some(Self {
            pressure: f64::from(s.target_pressure),
            rate: f64::from(s.compressibility) / f64::from(s.barostat_tau),
            every,
            interval: f64::from(s.dt) * f64::from(every),
            dimensions: if s.three_dimensions { 3.0 } else { 2.0 },
        })
    }

    pub fn is_due(&self, completed_step: u64) -> bool {
        completed_step > 0 && completed_step.is_multiple_of(u64::from(self.every))
    }

    /// Steps that may run before the next volume move is due.
    pub fn steps_until_due(&self, completed_step: u64) -> u64 {
        let every = u64::from(self.every);
        every - completed_step % every
    }

    fn drift(&self, state: &BoxState, kt: f64) -> f64 {
        let root = state.volume.sqrt();
        let excess = state.pressure(self.dimensions) - self.pressure + 0.5 * kt / state.volume;
        (0.5 * self.rate * self.interval * excess).clamp(-MAX_RELATIVE_DRIFT, MAX_RELATIVE_DRIFT)
            * root
    }

    /// Proposes a new box from a standard normal draw. `None` means that no box can be proposed.
    pub fn propose(&self, before: BoxState, kt: f64, normal: f64) -> Option<VolumeMove> {
        let root = before.volume.sqrt();
        let sigma = (0.5 * kt * self.rate * self.interval).sqrt();
        let drift = self.drift(&before, kt);
        let next = root + drift + sigma * normal;
        let scale = (next / root).powf(2.0 / self.dimensions);
        (sigma > 0.0 && next > 0.0 && scale.is_finite()).then_some(VolumeMove {
            before,
            kt,
            sigma,
            drift,
            scale,
        })
    }

    /// Metropolis–Hastings test of a proposed move against a uniform draw from `(0, 1)`.
    pub fn accepts(&self, proposal: &VolumeMove, after: &BoxState, uniform: f64) -> bool {
        let before = &proposal.before;
        let (old, new) = (before.volume.sqrt(), after.volume.sqrt());
        let enthalpy =
            after.energy() - before.energy() + self.pressure * (after.volume - before.volume);
        let forward = new - old - proposal.drift;
        let backward = old - new - self.drift(after, proposal.kt);
        let log_ratio = (new / old).ln() - enthalpy / proposal.kt
            + (forward * forward - backward * backward) / (2.0 * proposal.sigma * proposal.sigma);
        !log_ratio.is_nan() && uniform.ln() < log_ratio
    }
}

/// Number of volume moves tried, accepted and refused by the box limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarostatCounts {
    pub attempted: u64,
    pub accepted: u64,
    /// Moves refused because an edge would no longer exceed twice the interaction range.
    pub too_small: u64,
}

impl BarostatCounts {
    pub fn acceptance(&self) -> Option<f64> {
        (self.attempted > 0).then_some(self.accepted as f64 / self.attempted as f64)
    }
}

/// Reproducible draws for the volume move after `step`: a standard normal and a uniform in `(0, 1)`.
pub fn volume_move_draws(rng_seed: u32, step: u64) -> (f64, f64) {
    let open_unit = |word: u32| (f64::from(word) + 0.5) / 4_294_967_296.0;
    let a = pcg_hash(step_rng_key(rng_seed, step) ^ 0x6a09_e667);
    let b = pcg_hash(a ^ 0xbb67_ae85);
    let c = pcg_hash(b ^ 0x3c6e_f372);
    let radius = (-2.0 * open_unit(a).ln()).sqrt();
    let normal = radius * (std::f64::consts::TAU * open_unit(b)).cos();
    (normal, open_unit(c))
}

/// The longest range of any pair or three-body interaction in the table.
pub fn interaction_range(table: &[PairInteractionGpu]) -> PairCutoff {
    table
        .iter()
        .map(PairCutoff::from_entry)
        .fold(PairCutoff::Empty, |longest, next| match (longest, next) {
            (PairCutoff::Unbounded, _) | (_, PairCutoff::Unbounded) => PairCutoff::Unbounded,
            (PairCutoff::Finite(a), PairCutoff::Finite(b)) => PairCutoff::Finite(a.max(b)),
            (PairCutoff::Empty, other) | (other, PairCutoff::Empty) => other,
        })
}

/// Whether each particle still meets at most one image of any other particle in this box.
pub fn box_fits_range(size: &BoxSize, is_3d: bool, range: PairCutoff) -> bool {
    let shortest = f64::from(size.shortest_edge(is_3d));
    match range {
        PairCutoff::Empty => shortest > MIN_FREE_EDGE,
        PairCutoff::Finite(r) => shortest > 2.0 * f64::from(r),
        PairCutoff::Unbounded => false,
    }
}

/// The settings of a running simulation after its overrides change from `old` to `new`. A box
/// moved by the barostat is kept, also when the barostat is switched off, unless the change
/// itself sets another size.
pub fn updated_live_config(
    base: &SimulationConfig,
    old: &RuntimeOverrides,
    new: &RuntimeOverrides,
    live: BoxSize,
) -> SimulationConfig {
    let mut updated = base.apply_overrides(new);
    if updated.simulation.size == base.apply_overrides(old).simulation.size {
        updated.simulation.size = live;
    }
    updated
}

#[cfg(test)]
#[path = "barostat/tests.rs"]
mod tests;
