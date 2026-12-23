//! Bulk properties of fluids from sets of independent equilibrium runs.

mod export;
mod setup;
mod state;
#[cfg(test)]
mod tests;
mod viscosity;

use anyhow::Result;

#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// Density, compressibility, expansion and heat capacity at constant pressure (NPT)
    State(state::Args),
    /// Shear viscosity (Green-Kubo) and self-diffusion at constant energy (NVE)
    Viscosity(viscosity::Args),
}

pub fn run(command: Command) -> Result<()> {
    match command {
        Command::State(args) => state::run(&args),
        Command::Viscosity(args) => viscosity::run(&args),
    }
}
