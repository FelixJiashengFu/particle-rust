//! Orthorhombic unit cells for reproducible, structured initial conditions.

use std::collections::HashSet;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::SimulationConfig;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialCell {
    /// Number of copies along each box axis. In 2D the last entry must be 1.
    pub repeat: [u32; 3],
    pub sites: Vec<CellSite>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellSite {
    /// Fractional coordinates within one cell, in [0, 1).
    pub at: [f32; 3],
    /// Omit on every site for a substitutional mixture using the seeded species shuffle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub species: Option<String>,
}

impl InitialCell {
    pub(crate) fn position(&self, index: usize, size: [f32; 3]) -> [f32; 3] {
        let site = &self.sites[index % self.sites.len()];
        let mut cell = index / self.sites.len();
        std::array::from_fn(|axis| {
            let n = self.repeat[axis] as usize;
            let offset = cell % n;
            cell /= n;
            if size[axis] <= 0.0 {
                return 0.0;
            }
            let pos =
                (((offset as f64 + site.at[axis] as f64) * size[axis] as f64) / n as f64) as f32;
            if pos >= size[axis] {
                size[axis].next_down()
            } else {
                pos
            }
        })
    }
}

impl SimulationConfig {
    /// Validate before building particles, even for callers bypassing YAML validation.
    /// Returns one cell's fixed species indices or None for seeded assignment.
    pub(crate) fn cell_species(&self) -> Result<Option<Vec<u32>>> {
        let sim = &self.simulation;
        let Some(cell) = &sim.initial_cell else {
            return Ok(None);
        };
        ensure!(
            !sim.initial_lattice,
            "simulation.initialCell and initialLattice are mutually exclusive"
        );
        ensure!(
            !cell.sites.is_empty() && cell.repeat.iter().all(|&n| n > 0),
            "simulation.initialCell needs at least one site and positive repeats"
        );
        let count = cell
            .repeat
            .iter()
            .try_fold(cell.sites.len(), |n, &r| n.checked_mul(r as usize));
        ensure!(count == Some(sim.count as usize),
            "simulation.initialCell needs simulation.count = sites × repeat[0] × repeat[1] × repeat[2]");
        ensure!(
            sim.three_dimensions || cell.repeat[2] == 1,
            "2D simulation.initialCell needs one repeat along z"
        );
        let mut seen = HashSet::new();
        let mut types = Vec::new();
        for (i, site) in cell.sites.iter().enumerate() {
            ensure!(
                site.at.iter().all(|x| (0.0..1.0).contains(x)),
                "simulation.initialCell site {i} needs fractional coordinates in [0, 1)"
            );
            ensure!(
                sim.three_dimensions || site.at[2] == 0.0,
                "2D simulation.initialCell site {i} must have z = 0"
            );
            // Treat -0.0 and +0.0 as the same location.
            ensure!(
                seen.insert(site.at.map(|x| if x == 0.0 { 0 } else { x.to_bits() })),
                "duplicate simulation.initialCell site {i}"
            );
            if let Some(name) = &site.species {
                let id = self.species_index(name).with_context(|| {
                    format!("unknown simulation.initialCell species {name:?} at site {i}")
                })?;
                types.push(id as u32);
            }
        }
        ensure!(
            types.is_empty() || types.len() == cell.sites.len(),
            "simulation.initialCell requires species on every site or none"
        );
        Ok((!types.is_empty()).then_some(types))
    }
}
