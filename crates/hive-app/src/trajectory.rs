use std::collections::{HashMap, HashSet};
use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use glam::DVec3;
use hive_analytics::scattering::direct_structure_factor;
use hive_analytics::trajectory::{Fields, Frame, Trajectory};
use hive_analytics::{
    compute_rdf, dbscan_clusters, hydrate_trajectory, materials_morphology, number_density,
    read_extended_xyz_frames, structure_factor, AnalyticsExportConfig, AnalyticsExportInput,
    AnalyticsExportPipeline, CachedObservables, DensityProfile, RunProvenance, StructureFactor,
    TrajectoryHydrationOptions,
};
use hive_core::RuntimeOverrides;
use rayon::prelude::*;

use crate::cli::{AnalysisWindowArgs, MaterialsCliArgs};
use crate::config_io::load_config_source;
use crate::export_helpers::{
    resolve_materials_options, save_clusters_csv, save_density_profile_csv, save_materials_csv,
    save_msd_csv, save_rdf_csv, save_structure_factor_csv, save_thermo_csv, save_velocity_csv,
    APP_VERSION,
};
use crate::orchestration::default_cluster_options;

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

#[derive(Debug, Clone, clap::Args)]
pub struct BundleArgs {
    /// Extended XYZ trajectory file (plain or gzipped, periodic or non-periodic)
    pub trajectory: PathBuf,
    /// Inclusive lower simulation step bound
    #[arg(long)]
    pub start_step: Option<u64>,
    /// Inclusive upper simulation step bound
    #[arg(long)]
    pub stop_step: Option<u64>,
    /// Optional YAML simulation configuration file to recover ensemble and species metadata
    #[arg(long, value_name = "CONFIG_YML")]
    pub config: Option<PathBuf>,
    #[command(flatten)]
    pub analysis: AnalysisWindowArgs,
    #[command(flatten)]
    pub materials: MaterialsCliArgs,
    /// Embed raw curve arrays directly inside summary.json under "curves"
    #[arg(long, default_value_t = false)]
    pub include_curves: bool,
    /// Export complete analytics bundle directory (manifest.json, summary.json, and all curve CSVs)
    #[arg(long, value_name = "DIR")]
    pub out_dir: Option<PathBuf>,
    /// Export run summary JSON path
    #[arg(long, value_name = "PATH")]
    pub out_json: Option<PathBuf>,
    /// Export thermodynamics time-series CSV path
    #[arg(long, value_name = "PATH")]
    pub out_csv: Option<PathBuf>,
    /// Export speed distribution and Maxwell-Boltzmann CSV path
    #[arg(long, value_name = "PATH")]
    pub out_speeds: Option<PathBuf>,
    /// Export radial distribution function g(r) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_rdf: Option<PathBuf>,
    /// Export mean-squared displacement MSD(t) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_msd: Option<PathBuf>,
    /// Export per-particle DBSCAN cluster assignments CSV path
    #[arg(long, value_name = "PATH")]
    pub out_clusters: Option<PathBuf>,
    /// Export static structure factor S(q) CSV path
    #[arg(long, value_name = "PATH")]
    pub out_sq: Option<PathBuf>,
    /// Export slab density profile CSV path
    #[arg(long, value_name = "PATH")]
    pub out_density: Option<PathBuf>,
    /// Export material morphology slab table CSV path
    #[arg(long, value_name = "PATH")]
    pub out_materials: Option<PathBuf>,
}

#[derive(Debug, Clone, clap::Subcommand)]
pub enum Analysis {
    /// Hydrate a saved Extended XYZ trajectory into standard summary.json and curve CSV bundles
    Bundle(Box<BundleArgs>),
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

pub fn run(analysis: Analysis) -> Result<()> {
    if let Analysis::Bundle(args) = analysis {
        return run_bundle(*args);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    match analysis {
        Analysis::Bundle(_) => unreachable!("handled above"),
        Analysis::ContactSurvival {
            window,
            tracer,
            site,
            cutoff,
            max_lag,
        } => contacts(
            &window.read(Fields::Positions)?,
            &tracer,
            &site,
            cutoff,
            max_lag,
            &mut out,
        )?,
        Analysis::ChargeTransport {
            window,
            charge,
            kbt,
            max_lag,
        } => transport(
            &window.read(Fields::Unwrapped)?,
            &charge,
            kbt,
            max_lag,
            &mut out,
        )?,
        Analysis::TracerDynamics {
            window,
            species,
            max_lag,
        } => dynamics(
            &window.read(Fields::UnwrappedAndVelocity)?,
            &species,
            max_lag,
            &mut out,
        )?,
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
        } => silicon(
            &window.read(Fields::Positions)?,
            &species,
            cutoff,
            per_site,
            &mut out,
        )?,
    }
    out.flush()?;
    Ok(())
}

fn check_radius(data: &Trajectory, radius: f64) -> Result<()> {
    let limit = data.cell.to_array()[..data.dimensions]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    ensure!(
        radius > 0.0 && radius <= limit / 2.0,
        "cutoff must be positive and at most half the shortest periodic length"
    );
    Ok(())
}

fn minimum_image(dr: DVec3, cell: DVec3) -> DVec3 {
    dr - cell * (dr / cell).map(f64::round_ties_even)
}

fn ratio(numerator: f64, denominator: f64) -> Result<String> {
    if denominator == 0.0 {
        return Ok(String::new());
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(value.to_string())
}

fn contacts(
    data: &Trajectory,
    tracer: &str,
    site: &str,
    cutoff: f64,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    check_radius(data, cutoff)?;
    ensure!(tracer != site, "choose two different species");
    let left = data.species(tracer)?;
    let right = data.species(site)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let history: Vec<_> = data
        .frames
        .par_iter()
        .map(|frame| {
            let mut pairs = HashSet::new();
            for &i in &left {
                for &j in &right {
                    let dr = minimum_image(frame.positions[i] - frame.positions[j], data.cell);
                    if dr.length_squared() <= cutoff * cutoff {
                        pairs.insert((i, j));
                    }
                }
            }
            pairs
        })
        .collect();
    let mut counts = vec![(0u64, 0u64, 0u64); max + 1];
    for (origin, initial) in history.iter().enumerate() {
        let mut alive = initial.clone();
        for (current, (total, continuous, endpoint)) in history[origin..].iter().zip(&mut counts) {
            alive.retain(|pair| current.contains(pair));
            *total += initial.len() as u64;
            *continuous += alive.len() as u64;
            *endpoint += initial.intersection(current).count() as u64;
        }
    }
    writeln!(out, "lag_frames,lag_time,origins,pair_origins,continuous_pairs,endpoint_pairs,survival,endpoint_probability")?;
    for (lag, (total, continuous, endpoint)) in counts.into_iter().enumerate() {
        writeln!(
            out,
            "{lag},{},{},{total},{continuous},{endpoint},{},{}",
            lag as f64 * dt,
            history.len() - lag,
            ratio(continuous as f64, total as f64)?,
            ratio(endpoint as f64, total as f64)?
        )?;
    }
    Ok(())
}

fn charged_particles(data: &Trajectory, entries: &[String]) -> Result<Vec<(usize, f64)>> {
    let mut mapping = HashMap::new();
    for entry in entries {
        let (name, raw) = entry
            .split_once('=')
            .context("expected --charge Species=value")?;
        let q: f64 = raw.parse()?;
        ensure!(
            q.is_finite() && mapping.insert(name, q).is_none(),
            "invalid or duplicate charge for {name}"
        );
    }
    let mut ions = Vec::new();
    let mut species = HashSet::new();
    for (i, (_, name)) in data.identities.iter().enumerate() {
        species.insert(name);
        let &q = mapping
            .get(name.as_str())
            .with_context(|| format!("missing charge for {name}"))?;
        if q != 0.0 {
            ions.push((i, q));
        }
    }
    ensure!(
        species.len() == mapping.len() && !ions.is_empty(),
        "supply charges for exactly the species present, including neutrals"
    );
    let net: f64 = ions.iter().map(|(_, q)| q).sum();
    let total: f64 = ions.iter().map(|(_, q)| q.abs()).sum();
    ensure!(
        total.is_finite() && net.abs() <= 1e-12 * total,
        "non-neutral cell"
    );
    Ok(ions)
}

fn transport(
    data: &Trajectory,
    charges: &[String],
    kbt: f64,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(
        kbt.is_finite() && kbt > 0.0,
        "kbt must be positive and finite"
    );
    let ions = charged_particles(data, charges)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let dim = data.dimensions;
    let volume = data.cell.element_product();
    let frames = &data.frames;
    writeln!(out, "lag_frames,lag_time,origins,dimensions,cell_measure,kbt,charged_particles,collective_msd,self_msd,distinct_msd,collective_over_self,sigma_collective_lag,sigma_self_lag")?;
    for lag in 1..=max {
        let origins = frames.len() - lag;
        let time = lag as f64 * dt;
        let mut collective = 0.0;
        let mut independent = 0.0;
        for (a, b) in frames.iter().zip(&frames[lag..]) {
            let mut moment = DVec3::ZERO;
            for &(i, q) in &ions {
                let displacement = (b.positions[i] - a.positions[i]) * q;
                moment += displacement;
                independent += displacement.length_squared();
            }
            collective += moment.length_squared();
        }
        collective /= origins as f64;
        independent /= origins as f64;
        let denom = 2.0 * dim as f64 * volume * kbt * time;
        ensure!(
            denom.is_finite() && denom > 0.0 && collective.is_finite() && independent.is_finite(),
            "invalid transport result"
        );
        writeln!(
            out,
            "{lag},{time},{origins},{dim},{volume},{kbt},{},{collective},{independent},{},{},{},{}",
            ions.len(),
            collective - independent,
            ratio(collective, independent)?,
            ratio(collective, denom)?,
            ratio(independent, denom)?
        )?;
    }
    Ok(())
}

fn dynamics(
    data: &Trajectory,
    species: &str,
    max_lag: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    let indices = data.species(species)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let frames = &data.frames;
    let d = data.dimensions as f64;
    let mut initial = 0.0;
    let mut previous = 0.0;
    let mut integral = 0.0;
    writeln!(out, "lag_frames,lag_time,origins,particles,dimensions,msd,fourth_moment,alpha2,vacf,normalized_vacf,diffusion_vacf_running,diffusion_msd_lag")?;
    for lag in 0..=max {
        let time = lag as f64 * dt;
        let origins = frames.len() - lag;
        let samples = (indices.len() * origins) as f64;
        let (mut msd, mut fourth, mut vacf) = (0.0, 0.0, 0.0);
        for (a, b) in frames.iter().zip(&frames[lag..]) {
            for &i in &indices {
                let r2 = a.positions[i].distance_squared(b.positions[i]);
                msd += r2;
                fourth += r2 * r2;
                vacf += a.velocities[i].dot(b.velocities[i]);
            }
        }
        msd /= samples;
        fourth /= samples;
        vacf /= samples;
        if lag == 0 {
            initial = vacf;
        } else {
            integral += (previous + vacf) * dt / (2.0 * d);
        }
        previous = vacf;
        let alpha = if msd == 0.0 {
            String::new()
        } else {
            let value = d * fourth / ((d + 2.0) * msd.powi(2)) - 1.0;
            ensure!(value.is_finite(), "invalid non-Gaussian parameter");
            value.to_string()
        };
        ensure!(
            vacf.is_finite() && integral.is_finite() && fourth.is_finite(),
            "invalid dynamics result"
        );
        writeln!(
            out,
            "{lag},{time},{origins},{},{d},{msd},{fourth},{alpha},{vacf},{},{integral},{}",
            indices.len(),
            ratio(vacf, initial)?,
            ratio(msd, 2.0 * d * time)?
        )?;
    }
    Ok(())
}

struct Site {
    q: f64,
    fourth: f64,
    shell: HashSet<usize>,
}

fn tetrahedron(
    frame: &Frame,
    i: usize,
    indices: &[usize],
    cell: DVec3,
    cutoff: f64,
) -> Result<Site> {
    let mut shell = HashSet::new();
    // Keep just four neighbors in order. Scanning aligned IDs makes ties deterministic.
    let mut nearest = [(f64::INFINITY, DVec3::ZERO); 4];
    for &j in indices {
        if j == i {
            continue;
        }
        let dr = minimum_image(frame.positions[j] - frame.positions[i], cell);
        let r2 = dr.length_squared();
        ensure!(
            r2.is_finite() && r2 > 0.0,
            "invalid or coincident particles at step {}",
            frame.step
        );
        if r2 < cutoff * cutoff {
            shell.insert(j);
        }
        let rank = nearest.partition_point(|(distance, _)| *distance <= r2);
        if rank < 4 {
            nearest.copy_within(rank..3, rank + 1);
            nearest[rank] = (r2, dr);
        }
    }
    let directions = nearest.map(|(r2, dr)| dr / r2.sqrt());
    let mut q = 1.0;
    for (j, direction) in directions.iter().enumerate() {
        for other in &directions[..j] {
            q -= 0.375 * (direction.dot(*other) + 1.0 / 3.0).powi(2);
        }
    }
    Ok(Site {
        q,
        fourth: nearest[3].0.sqrt(),
        shell,
    })
}

fn silicon(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
    per_site: bool,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(
        data.dimensions == 3,
        "tetrahedral analysis requires a periodic 3D cell"
    );
    check_radius(data, cutoff)?;
    let indices = data.species(species)?;
    ensure!(indices.len() >= 5, "need at least four like neighbors");
    let count = indices.len() as f64;
    if per_site {
        writeln!(
            out,
            "step,time,id,coordination,tetrahedral_q,fourth_distance,previous_step,gained,lost"
        )?;
    } else {
        writeln!(out, "step,time,particles,mean_tetrahedral_q,mean_coordination,under_four_fraction,four_neighbors_fraction,over_four_fraction,previous_step,mean_gained,mean_lost")?;
    }
    let mut previous: Vec<Site> = Vec::new();
    let mut previous_step = String::new();
    for frame in &data.frames {
        let sites: Vec<_> = indices
            .par_iter()
            .map(|&i| tetrahedron(frame, i, &indices, data.cell, cutoff))
            .collect::<Result<_>>()?;
        let mut gained = 0;
        let mut lost = 0;
        let mut bins = [0usize; 3];
        let mut coordination = 0;
        let mut order = 0.0;
        for (k, site) in sites.iter().enumerate() {
            let n = site.shell.len();
            bins[if n < 4 {
                0
            } else if n == 4 {
                1
            } else {
                2
            }] += 1;
            coordination += n;
            order += site.q;
            let exchange = previous.get(k).map(|prev| {
                let new = site.shell.difference(&prev.shell).count();
                let gone = prev.shell.difference(&site.shell).count();
                gained += new;
                lost += gone;
                (new, gone)
            });
            if per_site {
                let changes = exchange.map_or_else(|| ",".to_owned(), |(a, b)| format!("{a},{b}"));
                writeln!(
                    out,
                    "{},{},{},{n},{},{},{previous_step},{changes}",
                    frame.step, frame.time, data.identities[indices[k]].0, site.q, site.fourth
                )?;
            }
        }
        if !per_site {
            let changes = if previous.is_empty() {
                ",".to_owned()
            } else {
                format!("{},{}", gained as f64 / count, lost as f64 / count)
            };
            let [under, four, over] = bins.map(|n| n as f64 / count);
            writeln!(
                out,
                "{},{},{count},{},{},{under},{four},{over},{previous_step},{changes}",
                frame.step,
                frame.time,
                order / count,
                coordination as f64 / count
            )?;
        }
        previous_step = frame.step.to_string();
        previous = sites;
    }
    Ok(())
}

fn run_bundle(args: BundleArgs) -> Result<()> {
    let loaded_cfg = match &args.config {
        Some(path) => Some(load_config_source(
            Some(path.as_path()),
            None,
            "01_morse_liquids",
        )?),
        None => None,
    };

    let parsed_frames = read_extended_xyz_frames(&args.trajectory)?;
    let fallback_name = args
        .trajectory
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("trajectory.xyz");

    let hydrated = hydrate_trajectory(
        parsed_frames,
        &TrajectoryHydrationOptions {
            name: Some(fallback_name),
            config: loaded_cfg.as_ref().map(|c| &c.config),
            start_step: args.start_step,
            stop_step: args.stop_step,
            thermo_capacity: None,
            msd_capacity: None,
            order_history_capacity: None,
        },
    )?;

    let cfg = &hydrated.config;
    let materials_opts = resolve_materials_options(cfg, &args.materials)?;

    let mut export_cfg = AnalyticsExportConfig::for_config(cfg);
    export_cfg.params.stats_discard = args.analysis.equilibration_discard;
    export_cfg.params.msd_fit_skip = args.analysis.msd_fit_skip;
    export_cfg.params.materials = materials_opts;
    export_cfg.params = export_cfg.params.sanitized();
    export_cfg.include_curves = args.include_curves;

    let mut provenance = RunProvenance::new(
        APP_VERSION,
        0,
        None,
        args.config
            .as_ref()
            .map(|p| p.display().to_string())
            .or_else(|| Some(args.trajectory.display().to_string())),
        cfg.simulation.dt,
        "trajectory",
        !cfg.annealing.is_empty(),
        RuntimeOverrides::default(),
        export_cfg.params.clone(),
    );
    provenance.kinetic_only_pressure_through_step = hydrated.kinetic_only_pressure_through_step;

    let final_snap = hydrated
        .frames
        .last()
        .context("hydrated trajectory contains no frames")?;

    let bundle = AnalyticsExportPipeline::build(&AnalyticsExportInput {
        config: cfg,
        snapshot: final_snap,
        thermo_history: &hydrated.thermo_history,
        virial: 0.0,
        msd_history: Some(hydrated.msd_tracker.history()),
        msd_origin_time: Some(hydrated.msd_tracker.origin_time()),
        order_history: Some(&hydrated.order_history),
        wall_secs: None,
        export_config: export_cfg.clone(),
        provenance,
        cached: CachedObservables::default(),
        force_recompute: false,
    });

    if let Some(csv_path) = &args.out_csv {
        save_thermo_csv(csv_path, &hydrated.thermo_history, &cfg.species_names())?;
        println!("Wrote Thermodynamics CSV: {}", csv_path.display());
    }

    if let Some(speeds_path) = &args.out_speeds {
        save_velocity_csv(speeds_path, &bundle.velocity_hist)?;
        println!("Wrote Speed Distribution CSV: {}", speeds_path.display());
    }

    let fallback_rdf = if (args.out_rdf.is_some() || args.out_sq.is_some()) && bundle.rdf.is_none()
    {
        Some(compute_rdf(
            final_snap,
            cfg,
            export_cfg.params.rdf_r_max,
            export_cfg.params.rdf_bins,
        ))
    } else {
        None
    };

    if let Some(rdf_path) = &args.out_rdf {
        if let Some(rdf) = bundle.rdf.as_ref().or(fallback_rdf.as_ref()) {
            save_rdf_csv(rdf_path, rdf)?;
            println!("Wrote RDF CSV: {}", rdf_path.display());
        }
    }

    if let Some(msd_path) = &args.out_msd {
        save_msd_csv(msd_path, hydrated.msd_tracker.history())?;
        println!("Wrote MSD CSV: {}", msd_path.display());
    }

    if let Some(clusters_path) = &args.out_clusters {
        let computed = if bundle.clusters.is_none() {
            Some(dbscan_clusters(final_snap, &default_cluster_options(cfg)))
        } else {
            None
        };
        if let Some(cl) = bundle.clusters.as_ref().or(computed.as_ref()) {
            save_clusters_csv(clusters_path, cl)?;
            println!("Wrote Clusters CSV: {}", clusters_path.display());
        }
    }

    if let Some(sq_path) = &args.out_sq {
        let computed = if bundle.structure_factor.is_none() {
            let rho = number_density(final_snap);
            bundle
                .rdf
                .as_ref()
                .or(fallback_rdf.as_ref())
                .and_then(|rdf| {
                    structure_factor(
                        &rdf.r_bins,
                        &rdf.total_gr,
                        rho,
                        final_snap.is_3d,
                        export_cfg.params.sq_q_points,
                    )
                })
                .unwrap_or(StructureFactor {
                    q: Vec::new(),
                    s: Vec::new(),
                    peak: None,
                })
        } else {
            StructureFactor {
                q: Vec::new(),
                s: Vec::new(),
                peak: None,
            }
        };
        let sq = bundle.structure_factor.as_ref().unwrap_or(&computed);
        save_structure_factor_csv(sq_path, sq)?;
        println!("Wrote Structure Factor CSV: {}", sq_path.display());
    }

    if let Some(density_path) = &args.out_density {
        let fallback = DensityProfile {
            axis: export_cfg.params.density_axis,
            centers: Vec::new(),
            total: Vec::new(),
            per_species: Vec::new(),
            segregation: 0.0,
        };
        let prof = bundle.density_profile.as_ref().unwrap_or(&fallback);
        save_density_profile_csv(density_path, prof)?;
        println!("Wrote Density Profile CSV: {}", density_path.display());
    }

    if let Some(materials_path) = &args.out_materials {
        let morphology = match bundle.materials.clone() {
            Some(m) => m,
            None => {
                let opts = materials_opts.ok_or_else(|| {
                    anyhow::anyhow!("No particle species available for material morphology")
                })?;
                materials_morphology(final_snap, opts)?
            }
        };
        save_materials_csv(materials_path, &morphology)?;
        println!("Wrote Materials CSV: {}", materials_path.display());
    }

    if let Some(json_path) = &args.out_json {
        bundle.write_summary_json(json_path)?;
        println!("Wrote Summary JSON: {}", json_path.display());
    }

    if let Some(out_dir) = &args.out_dir {
        let manifest = bundle.write_bundle_dir(out_dir)?;
        println!(
            "Wrote Analytics Bundle ({} files): {}",
            manifest.files.len(),
            out_dir.display()
        );
    }

    let first_step = hydrated.frames.first().map_or(0, |f| f.step);
    let last_step = final_snap.step;
    if let Some(latest) = hydrated.thermo_history.latest() {
        println!(
            "Hydrated {} frames (steps {first_step}..={last_step}) | T={:.4} | KE={:.2} | PE={:.2} | Etot={:.2}",
            hydrated.frames.len(),
            latest.temperature,
            latest.kinetic_energy,
            latest.potential_energy,
            latest.total_energy
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;

    use hive_analytics::{write_extended_xyz, OrderMetrics};
    use hive_core::{
        builtin_presets, find_preset, parse_yaml_config, serialize_yaml_config, BoundaryMode,
        CpuSimulation, IntegratorMode, ThermostatMode,
    };

    use crate::cli::CompareArgs;
    use crate::experiment::cmd_compare;
    use crate::studio::analytics_controller::AnalyticsController;
    use crate::studio::camera_controller::CameraController;
    use crate::studio::replay::load_trajectory_from_path;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hive_traj_bundle_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_fixture_trajectory(path: &Path, cfg: &hive_core::SimulationConfig, n_frames: usize) {
        let mut sim = CpuSimulation::new(cfg, 7);
        for i in 0..n_frames {
            if i > 0 {
                sim.step(5);
            }
            let snap = sim.snapshot();
            let ord = OrderMetrics {
                psi4_global: 0.35 + 0.01 * i as f32,
                psi6_global: 0.45 + 0.02 * i as f32,
                q4_global: 0.25 + 0.01 * i as f32,
                q6_global: 0.55 + 0.02 * i as f32,
                per_particle_psi4: vec![0.35 + 0.01 * i as f32; snap.len()],
                per_particle_psi6: vec![0.45 + 0.02 * i as f32; snap.len()],
                per_particle_q4: vec![0.25 + 0.01 * i as f32; snap.len()],
                per_particle_q6: vec![0.55 + 0.02 * i as f32; snap.len()],
                ..Default::default()
            };
            write_extended_xyz(path, &snap, cfg, Some(&ord), None, i > 0)
                .expect("write fixture frame");
        }
    }

    fn default_bundle_args(trajectory: PathBuf) -> BundleArgs {
        BundleArgs {
            trajectory,
            start_step: None,
            stop_step: None,
            config: None,
            analysis: AnalysisWindowArgs::default(),
            materials: MaterialsCliArgs::default(),
            include_curves: false,
            out_dir: None,
            out_json: None,
            out_csv: None,
            out_speeds: None,
            out_rdf: None,
            out_msd: None,
            out_clusters: None,
            out_sq: None,
            out_density: None,
            out_materials: None,
        }
    }

    #[test]
    fn bundle_writes_full_bundle_for_periodic_and_non_periodic_gzipped_trajectories() {
        let dir = temp_test_dir("periodic_and_nonperiodic");
        let preset = &builtin_presets()[0];
        let base_cfg = parse_yaml_config(preset.yaml).expect("parse preset");

        for (label, boundary) in [
            ("periodic", BoundaryMode::Periodic),
            ("nonperiodic", BoundaryMode::SoftWall),
        ] {
            let mut cfg = base_cfg.clone();
            cfg.simulation.count = 24;
            cfg.simulation.boundary = boundary;

            let traj_path = dir.join(format!("{label}.xyz.gz"));
            write_fixture_trajectory(&traj_path, &cfg, 6);

            let out_dir = dir.join(format!("bundle_{label}"));
            let mut args = default_bundle_args(traj_path);
            args.out_dir = Some(out_dir.clone());
            run(Analysis::Bundle(Box::new(args))).expect("run trajectory bundle");

            assert!(out_dir.join("manifest.json").is_file());
            assert!(out_dir.join("summary.json").is_file());
            for csv in [
                "thermodynamics.csv",
                "velocity_histogram.csv",
                "rdf.csv",
                "structure_factor.csv",
                "msd.csv",
                "density_profile.csv",
                "clusters.csv",
                "order_history.csv",
                "materials.csv",
            ] {
                assert!(
                    out_dir.join(csv).is_file(),
                    "missing {csv} in {label} bundle"
                );
            }

            let summary: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(out_dir.join("summary.json")).expect("read summary"),
            )
            .expect("parse summary");
            assert_eq!(summary["backend"], "trajectory");
            assert_eq!(summary["provenance"]["backend"], "trajectory");
            assert_eq!(
                summary["provenance"]["kinetic_only_pressure_through_step"],
                25
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundle_respects_window_materials_config_and_loads_in_compare() {
        let dir = temp_test_dir("config_materials_compare");
        let preset = find_preset("18_oled_host_guest").expect("oled preset");
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse oled preset");
        cfg.simulation.count = 32;
        cfg.simulation.boundary = BoundaryMode::SoftWall;
        cfg.simulation.integrator = IntegratorMode::Langevin;
        cfg.simulation.thermostat = ThermostatMode::Langevin;

        let cfg_path = dir.join("run.yml");
        fs::write(&cfg_path, serialize_yaml_config(&cfg).expect("yaml")).expect("write run.yml");

        let traj_path = dir.join("droplet.xyz.gz");
        write_fixture_trajectory(&traj_path, &cfg, 10);

        let bundle_a = dir.join("bundle_a");
        let mut args_a = default_bundle_args(traj_path.clone());
        args_a.config = Some(cfg_path.clone());
        args_a.analysis.equilibration_discard = 0.1;
        args_a.analysis.msd_fit_skip = 0.1;
        args_a.materials = MaterialsCliArgs {
            materials_species_a: Some(cfg.particles[0].name.clone()),
            materials_species_b: Some(cfg.particles[1].name.clone()),
            materials_cutoff: Some(2.4),
            materials_axis: Some("z".to_string()),
            materials_slabs: Some(16),
        };
        args_a.include_curves = true;
        args_a.out_dir = Some(bundle_a.clone());
        args_a.out_json = Some(dir.join("summary_a.json"));
        args_a.out_csv = Some(dir.join("thermo_a.csv"));
        args_a.out_msd = Some(dir.join("msd_a.csv"));
        args_a.out_speeds = Some(dir.join("speeds_a.csv"));
        args_a.out_rdf = Some(dir.join("rdf_a.csv"));
        args_a.out_sq = Some(dir.join("sq_a.csv"));
        args_a.out_density = Some(dir.join("density_a.csv"));
        args_a.out_clusters = Some(dir.join("clusters_a.csv"));
        args_a.out_materials = Some(dir.join("materials_a.csv"));
        run(Analysis::Bundle(Box::new(args_a))).expect("run bundle A");

        for file in [
            "summary_a.json",
            "thermo_a.csv",
            "msd_a.csv",
            "speeds_a.csv",
            "rdf_a.csv",
            "sq_a.csv",
            "density_a.csv",
            "clusters_a.csv",
            "materials_a.csv",
        ] {
            assert!(dir.join(file).is_file(), "expected {file}");
        }

        let bundle_b = dir.join("bundle_b");
        let mut args_b = default_bundle_args(traj_path);
        args_b.config = Some(cfg_path);
        args_b.analysis.equilibration_discard = 0.4;
        args_b.analysis.msd_fit_skip = 0.4;
        args_b.materials.materials_cutoff = Some(3.2);
        args_b.out_dir = Some(bundle_b.clone());
        run(Analysis::Bundle(Box::new(args_b))).expect("run bundle B");

        let sum_a: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(bundle_a.join("summary.json")).expect("read sum A"),
        )
        .expect("parse sum A");
        let sum_b: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(bundle_b.join("summary.json")).expect("read sum B"),
        )
        .expect("parse sum B");

        // Config provenance & ensemble preserved
        assert_eq!(sum_a["integrator"], "Langevin");
        assert_eq!(sum_a["thermostat"], "Langevin");
        assert_eq!(sum_a["statistics"]["ensemble"], "nvt");
        assert_eq!(sum_a["statistics"]["canonical_fluctuations"], true);
        assert_eq!(
            sum_a["provenance"]["analytics_params"]["stats_discard"],
            0.1
        );
        assert_eq!(
            sum_b["provenance"]["analytics_params"]["stats_discard"],
            0.4
        );
        assert_eq!(sum_a["provenance"]["analytics_params"]["msd_fit_skip"], 0.1);
        assert_eq!(sum_b["provenance"]["analytics_params"]["msd_fit_skip"], 0.4);
        assert!(
            (sum_a["provenance"]["analytics_params"]["materials"]["cutoff"]
                .as_f64()
                .unwrap()
                - 2.4)
                .abs()
                < 1e-5
        );
        assert!(
            (sum_b["provenance"]["analytics_params"]["materials"]["cutoff"]
                .as_f64()
                .unwrap()
                - 3.2)
                .abs()
                < 1e-5
        );
        assert_ne!(
            sum_a["statistics"]["thermo"]["temperature"]["n"],
            sum_b["statistics"]["thermo"]["temperature"]["n"]
        );
        assert!(sum_a["curves"].is_object());

        // Downstream `compare` accepts generated bundles cleanly
        let compare_json = dir.join("compare.json");
        cmd_compare(CompareArgs {
            baseline: vec![bundle_a.join("summary.json")],
            against: vec![bundle_b.join("summary.json")],
            baseline_condition: None,
            against_condition: None,
            pool_conditions: false,
            out_json: Some(compare_json.clone()),
            out_csv: None,
        })
        .expect("compare trajectory bundles");
        assert!(compare_json.is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gui_replay_and_cli_bundle_hydration_produce_identical_series() {
        let dir = temp_test_dir("gui_cli_parity");
        let preset = &builtin_presets()[0];
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        cfg.simulation.count = 16;

        let traj_path = dir.join("parity.xyz");
        write_fixture_trajectory(&traj_path, &cfg, 6);

        // 1. Hydrate via GUI Studio replay
        let mut state = crate::app_state::StudioState::from_yaml(
            preset.yaml,
            Some(preset.id.into()),
            None,
            7,
            UiLang::En,
        )
        .expect("init studio state");
        let init_snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 0);
        let sim = MockSimBackend::new(init_snap.clone());
        let mut analytics = AnalyticsController::new(&state, init_snap, Default::default());
        let mut camera = CameraController::new([20.0, 20.0, 1.0], false);
        assert!(load_trajectory_from_path(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            None,
            &traj_path,
        ));

        // 2. Hydrate via shared path used by CLI `trajectory bundle`
        let parsed = read_extended_xyz_frames(&traj_path).expect("read frames");
        let hydrated = hydrate_trajectory(
            parsed,
            &TrajectoryHydrationOptions {
                name: Some("parity.xyz"),
                ..Default::default()
            },
        )
        .expect("cli hydrate");

        assert_eq!(
            analytics.cache.thermo_history.points(),
            hydrated.thermo_history.points()
        );
        assert_eq!(
            analytics.cache.kinetic_only_pressure_through_step,
            hydrated.kinetic_only_pressure_through_step
        );
        assert_eq!(
            analytics.cache.msd_tracker.history(),
            hydrated.msd_tracker.history()
        );
        assert_eq!(
            analytics.cache.msd_tracker.origin_time(),
            hydrated.msd_tracker.origin_time()
        );
        assert_eq!(analytics.cache.order_history, hydrated.order_history);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bundle_rejects_empty_step_window_and_config_species_mismatch() {
        let dir = temp_test_dir("errors");
        let preset = &builtin_presets()[0];
        let mut cfg = parse_yaml_config(preset.yaml).expect("parse preset");
        cfg.simulation.count = 12;

        let traj_path = dir.join("err.xyz");
        write_fixture_trajectory(&traj_path, &cfg, 4);

        // Empty step window
        let mut empty_args = default_bundle_args(traj_path.clone());
        empty_args.start_step = Some(999);
        empty_args.stop_step = Some(1500);
        let err = run(Analysis::Bundle(Box::new(empty_args))).unwrap_err();
        assert!(err
            .to_string()
            .contains("No trajectory frames fall within step window"));

        // Mismatched species in --config (valid YAML config whose species don't match trajectory)
        let mismatch_cfg = hive_core::SimulationConfig {
            name: "mismatch".to_string(),
            simulation: cfg.simulation.clone(),
            particles: vec![hive_core::SpeciesSpec {
                name: "UnrelatedSpecies".to_string(),
                def: hive_core::ParticleDef::default(),
            }],
            ..hive_core::SimulationConfig::default()
        };
        let bad_cfg_path = dir.join("bad.yml");
        fs::write(
            &bad_cfg_path,
            serialize_yaml_config(&mismatch_cfg).expect("yaml"),
        )
        .expect("write bad.yml");

        let mut mismatch_args = default_bundle_args(traj_path);
        mismatch_args.config = Some(bad_cfg_path);
        let err = run(Analysis::Bundle(Box::new(mismatch_args))).unwrap_err();
        assert!(err.to_string().contains("Config species mismatch"));

        let _ = fs::remove_dir_all(&dir);
    }
}
