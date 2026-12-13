use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::Result;
use hive_analytics::contacts::contact_survival;
use hive_analytics::dynamics::tracer_dynamics;
use hive_analytics::scattering::direct_structure_factor;
use hive_analytics::silicon::{silicon_order_per_site, silicon_order_summary};
use hive_analytics::trajectory::{Fields, Trajectory};
use hive_analytics::transport::charge_transport;

#[derive(Debug, Clone, clap::Args)]
pub struct Window {
    /// Periodic HIVE Extended XYZ file, optionally gzip compressed
    trajectory: PathBuf,
    #[arg(long, default_value_t = 0)]
    start_step: u64,
    #[arg(long)]
    stop_step: Option<u64>,
}

impl Window {
    fn read(&self, fields: Fields) -> Result<Trajectory> {
        Trajectory::read(&self.trajectory, fields, self.start_step, self.stop_step)
    }
}

#[derive(Debug, Clone, clap::Subcommand)]
pub enum Analysis {
    /// Continuous pair survival and endpoint contact probabilities
    ContactSurvival {
        #[command(flatten)]
        window: Window,
        #[arg(long)]
        tracer: String,
        #[arg(long)]
        site: String,
        #[arg(long)]
        cutoff: f64,
        /// Maximum lag in frames (default half the window)
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Collective and independent-ion displacements in a neutral cell
    ChargeTransport {
        #[command(flatten)]
        window: Window,
        #[arg(long, required = true, value_name = "SPECIES=Q")]
        charge: Vec<String>,
        /// Thermal energy in model units
        #[arg(long)]
        kbt: f64,
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Velocity autocorrelation and moments of unwrapped displacement
    TracerDynamics {
        #[command(flatten)]
        window: Window,
        #[arg(long)]
        species: String,
        #[arg(long)]
        max_lag: Option<usize>,
    },
    /// Direct static S(k) from the periodic cell's nonzero reciprocal vectors
    StructureFactor {
        #[command(flatten)]
        window: Window,
        /// Use only these particles, including for normalization (default all)
        #[arg(long)]
        species: Option<String>,
        /// Maximum angular wavenumber, inclusive (default 6 × 2π / longest side)
        #[arg(long)]
        k_max: Option<f64>,
        /// Radial bins, empty bins omitted
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u32).range(1..=65536))]
        bins: u32,
        /// Write one row per ±k pair, retaining directional information
        #[arg(long, conflicts_with = "bins")]
        per_mode: bool,
    },
    /// Tetrahedral order, coordination and neighbor exchange in 3D
    SiliconOrder {
        #[command(flatten)]
        window: Window,
        #[arg(long, default_value = "Si")]
        species: String,
        #[arg(long, default_value_t = 2.8)]
        cutoff: f64,
        #[arg(long)]
        per_site: bool,
    },
}

fn opt_cell<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(String::new, |v| v.to_string())
}

pub fn run(analysis: Analysis) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    write_analysis(analysis, &mut out)?;
    out.flush()?;
    Ok(())
}

fn write_analysis(analysis: Analysis, out: &mut impl Write) -> Result<()> {
    match analysis {
        Analysis::ContactSurvival {
            window,
            tracer,
            site,
            cutoff,
            max_lag,
        } => {
            let data = window.read(Fields::Positions)?;
            let rows = contact_survival(&data, &tracer, &site, cutoff, max_lag)?;
            writeln!(
                out,
                "lag_frames,lag_time,origins,pair_origins,continuous_pairs,endpoint_pairs,survival,endpoint_probability"
            )?;
            for row in rows {
                writeln!(
                    out,
                    "{},{},{},{},{},{},{},{}",
                    row.lag_frames,
                    row.lag_time,
                    row.origins,
                    row.pair_origins,
                    row.continuous_pairs,
                    row.endpoint_pairs,
                    opt_cell(row.survival),
                    opt_cell(row.endpoint_probability),
                )?;
            }
        }
        Analysis::ChargeTransport {
            window,
            charge,
            kbt,
            max_lag,
        } => {
            let data = window.read(Fields::Unwrapped)?;
            let rows = charge_transport(&data, &charge, kbt, max_lag)?;
            writeln!(
                out,
                "lag_frames,lag_time,origins,dimensions,cell_measure,kbt,charged_particles,collective_msd,self_msd,distinct_msd,collective_over_self,sigma_collective_lag,sigma_self_lag"
            )?;
            for row in rows {
                writeln!(
                    out,
                    "{},{},{},{},{},{},{},{},{},{},{},{},{}",
                    row.lag_frames,
                    row.lag_time,
                    row.origins,
                    row.dimensions,
                    row.cell_measure,
                    row.kbt,
                    row.charged_particles,
                    row.collective_msd,
                    row.self_msd,
                    row.distinct_msd,
                    opt_cell(row.collective_over_self),
                    row.sigma_collective_lag,
                    row.sigma_self_lag,
                )?;
            }
        }
        Analysis::TracerDynamics {
            window,
            species,
            max_lag,
        } => {
            let data = window.read(Fields::UnwrappedAndVelocity)?;
            let rows = tracer_dynamics(&data, &species, max_lag)?;
            writeln!(
                out,
                "lag_frames,lag_time,origins,particles,dimensions,msd,fourth_moment,alpha2,vacf,normalized_vacf,diffusion_vacf_running,diffusion_msd_lag"
            )?;
            for row in rows {
                writeln!(
                    out,
                    "{},{},{},{},{},{},{},{},{},{},{},{}",
                    row.lag_frames,
                    row.lag_time,
                    row.origins,
                    row.particles,
                    row.dimensions,
                    row.msd,
                    row.fourth_moment,
                    opt_cell(row.alpha2),
                    row.vacf,
                    opt_cell(row.normalized_vacf),
                    row.diffusion_vacf_running,
                    opt_cell(row.diffusion_msd_lag),
                )?;
            }
        }
        Analysis::StructureFactor {
            window,
            species,
            k_max,
            bins,
            per_mode,
        } => {
            let data = window.read(Fields::Positions)?;
            let spectrum = direct_structure_factor(&data, species.as_deref(), k_max)?;
            let frames = data.frames.len();
            let particles = spectrum.particles;
            let dimensions = data.dimensions;
            if per_mode {
                writeln!(
                    out,
                    "h,k,l,kx,ky,kz,k_magnitude,frames,particles,dimensions,s_k"
                )?;
                for mode in spectrum.modes {
                    let [h, k, l] = mode.indices;
                    let [x, y, z] = mode.wavevector.to_array();
                    writeln!(
                        out,
                        "{h},{k},{l},{x},{y},{z},{},{frames},{particles},{dimensions},{}",
                        mode.magnitude, mode.s_k
                    )?;
                }
            } else {
                writeln!(
                    out,
                    "k_min,k_max,k_mean,modes,frames,particles,dimensions,s_k"
                )?;
                for shell in spectrum.radial_average(bins as usize)? {
                    writeln!(
                        out,
                        "{},{},{},{},{frames},{particles},{dimensions},{}",
                        shell.k_min, shell.k_max, shell.k_mean, shell.modes, shell.s_k
                    )?;
                }
            }
        }
        Analysis::SiliconOrder {
            window,
            species,
            cutoff,
            per_site,
        } => {
            let data = window.read(Fields::Positions)?;
            if per_site {
                let rows = silicon_order_per_site(&data, &species, cutoff)?;
                writeln!(
                    out,
                    "step,time,id,coordination,tetrahedral_q,fourth_distance,previous_step,gained,lost"
                )?;
                for row in rows {
                    writeln!(
                        out,
                        "{},{},{},{},{},{},{},{},{}",
                        row.step,
                        row.time,
                        row.id,
                        row.coordination,
                        row.tetrahedral_q,
                        row.fourth_distance,
                        opt_cell(row.previous_step),
                        opt_cell(row.gained),
                        opt_cell(row.lost),
                    )?;
                }
            } else {
                let rows = silicon_order_summary(&data, &species, cutoff)?;
                writeln!(
                    out,
                    "step,time,particles,mean_tetrahedral_q,mean_coordination,under_four_fraction,four_neighbors_fraction,over_four_fraction,previous_step,mean_gained,mean_lost"
                )?;
                for row in rows {
                    writeln!(
                        out,
                        "{},{},{},{},{},{},{},{},{},{},{}",
                        row.step,
                        row.time,
                        row.particles,
                        row.mean_tetrahedral_q,
                        row.mean_coordination,
                        row.under_four_fraction,
                        row.four_neighbors_fraction,
                        row.over_four_fraction,
                        opt_cell(row.previous_step),
                        opt_cell(row.mean_gained),
                        opt_cell(row.mean_lost),
                    )?;
                }
            }
        }
    }
    Ok(())
}
