//! Bulk properties of simple fluids from equilibrium runs: response functions at constant
//! pressure, shear viscosity and self-diffusion. Reduced units with `k_B = 1`.

pub mod diffusion;
pub mod response;
pub mod viscosity;

use serde::{Deserialize, Serialize};

/// A value with its standard error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub value: f64,
    pub sem: f64,
}

impl Estimate {
    /// Mean of independent values. `None` for fewer than two, which give no error.
    pub fn of_independent(values: &[f64]) -> Option<Self> {
        let stats = crate::stats::strict_ensemble_stats(values)?;
        Some(Self {
            value: stats.mean,
            sem: stats.sem?,
        })
    }

    /// Distance from `reference` in standard errors.
    pub fn deviation(&self, reference: f64) -> f64 {
        (self.value - reference) / self.sem
    }
}
