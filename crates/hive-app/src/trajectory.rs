use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::ops::Range;
use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use glam::DVec3;
use hive_analytics::scattering::{direct_structure_factor, primary_peak_shell};
use hive_analytics::trajectory::{Fields, Frame, Trajectory};
use hive_analytics::{
    compute_rdf, dbscan_clusters, hydrate_trajectory, number_density, read_extended_xyz_frames,
    structure_factor, AnalyticsExportConfig, AnalyticsExportInput, AnalyticsExportPipeline,
    CachedObservables, DensityProfile, RunProvenance, StructureFactor, TrajectoryHydrationOptions,
};
use hive_core::RuntimeOverrides;
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    Csv,
    Json,
}

use crate::cli::{AnalysisWindowArgs, MaterialsCliArgs};
use crate::config_io::load_config_source;
use crate::export_helpers::{
    resolve_and_save_materials_csv, resolve_materials_options, save_clusters_csv,
    save_density_profile_csv, save_msd_csv, save_rdf_csv, save_structure_factor_csv,
    save_thermo_csv, save_velocity_csv, APP_VERSION,
};
use crate::orchestration::default_cluster_options;

#[derive(Debug, Clone, clap::Args)]
pub struct Window {
    /// One or more periodic HIVE Extended XYZ files, optionally gzip compressed
    #[arg(required = true)]
    trajectories: Vec<PathBuf>,
    #[arg(long, default_value_t = 0)]
    start_step: u64,
    #[arg(long)]
    stop_step: Option<u64>,
    /// Write output to a file instead of stdout
    #[arg(long)]
    out: Option<PathBuf>,
    /// Output format: csv (default) or json
    #[arg(long, value_enum, default_value_t = OutputFormat::Csv)]
    format: OutputFormat,
    /// Prepend `# ` provenance comment lines before the CSV header
    #[arg(long)]
    with_provenance: bool,
    /// Omit per-replicate curve arrays from JSON output
    #[arg(long)]
    omit_curves: bool,
}

impl Window {
    fn read_single(&self, fields: Fields) -> Result<Trajectory> {
        ensure!(
            self.trajectories.len() == 1,
            "CSV output requires a single trajectory file; pass --format json for multiple replicates"
        );
        Trajectory::read(
            &self.trajectories[0],
            fields,
            self.start_step,
            self.stop_step,
        )
    }

    fn read_all(&self, fields: Fields) -> Result<Vec<(PathBuf, Trajectory)>> {
        ensure!(
            !self.trajectories.is_empty(),
            "provide at least one trajectory path"
        );
        let mut loaded = Vec::with_capacity(self.trajectories.len());
        for path in &self.trajectories {
            let traj = Trajectory::read(path, fields, self.start_step, self.stop_step)
                .with_context(|| format!("failed to read trajectory {}", path.display()))?;
            loaded.push((path.clone(), traj));
        }
        Ok(loaded)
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

#[derive(Debug, Clone, Serialize)]
struct ScalarAggregate {
    n: usize,
    mean: Option<f64>,
    sd: Option<f64>,
    sem: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct PlateauWindow {
    rule: &'static str,
    lag_frames_min: usize,
    lag_frames_max: usize,
    lag_time_min: f64,
    lag_time_max: f64,
    points: usize,
}

#[derive(Debug, Clone, Serialize)]
struct ReplicateOutput {
    path: String,
    frames: usize,
    scalars: BTreeMap<String, Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    curve: Option<Vec<Value>>,
}

fn open_writer(out: Option<&PathBuf>) -> Result<Box<dyn Write>> {
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        Ok(Box::new(BufWriter::new(File::create(path)?)))
    } else {
        Ok(Box::new(BufWriter::new(io::stdout().lock())))
    }
}

fn write_csv_provenance(
    out: &mut impl Write,
    subcommand: &str,
    window: &Window,
    params: &str,
) -> Result<()> {
    if !window.with_provenance {
        return Ok(());
    }
    let inputs: Vec<String> = window
        .trajectories
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let stop = window
        .stop_step
        .map_or_else(|| "none".to_string(), |s| s.to_string());
    writeln!(out, "# command: particle-hive-rs trajectory {subcommand}")?;
    writeln!(out, "# version: {}", env!("CARGO_PKG_VERSION"))?;
    writeln!(out, "# inputs: {}", inputs.join(", "))?;
    writeln!(
        out,
        "# step_window: start_step={} stop_step={stop}",
        window.start_step
    )?;
    writeln!(out, "# params: {params}")?;
    Ok(())
}

fn species_set(traj: &Trajectory) -> BTreeSet<String> {
    traj.identities.iter().map(|(_, s)| s.clone()).collect()
}

struct ValidatedReplicates {
    dimensions: usize,
    species: Vec<String>,
    lag_grid: Option<(usize, f64)>,
}

fn validate_replicates(
    replicates: &[(PathBuf, Trajectory)],
    require_lag_grid: bool,
    max_lag: Option<usize>,
) -> Result<ValidatedReplicates> {
    let (_, first) = replicates
        .first()
        .context("at least one trajectory is required")?;
    let ref_dim = first.dimensions;
    let ref_species = species_set(first);
    let ref_grid = if require_lag_grid {
        Some(first.lag_grid(max_lag)?)
    } else {
        None
    };

    for (path, traj) in &replicates[1..] {
        ensure!(
            traj.dimensions == ref_dim,
            "dimension mismatch in {}: expected {ref_dim}, found {}",
            path.display(),
            traj.dimensions
        );
        let sp = species_set(traj);
        ensure!(
            sp == ref_species,
            "species set mismatch in {}: expected {:?}, found {:?}",
            path.display(),
            ref_species,
            sp
        );
        if let Some((ref_max, ref_dt)) = ref_grid {
            let (m, dt) = traj
                .lag_grid(max_lag)
                .with_context(|| format!("invalid lag grid in {}", path.display()))?;
            ensure!(
                m == ref_max && (dt - ref_dt).abs() <= 2e-8 + 1e-5 * ref_dt,
                "lag grid mismatch in {}: expected (max_lag={ref_max}, dt={ref_dt}), found (max_lag={m}, dt={dt})",
                path.display()
            );
        }
    }

    Ok(ValidatedReplicates {
        dimensions: ref_dim,
        species: ref_species.into_iter().collect(),
        lag_grid: ref_grid,
    })
}

/// Default plateau fit window: upper half of the positive lag grid (`len / 2 .. len`).
fn plateau_range(len: usize) -> Range<usize> {
    if len == 0 {
        0..0
    } else {
        (len / 2)..len
    }
}

fn plateau_window_info(max_lag: usize, dt: f64) -> Option<PlateauWindow> {
    if max_lag == 0 {
        return None;
    }
    let range = plateau_range(max_lag);
    let lag_frames_min = range.start + 1;
    let lag_frames_max = range.end;
    Some(PlateauWindow {
        rule: "upper_half_of_lag_grid",
        lag_frames_min,
        lag_frames_max,
        lag_time_min: lag_frames_min as f64 * dt,
        lag_time_max: lag_frames_max as f64 * dt,
        points: range.len(),
    })
}

fn mean_finite(values: &[Option<f64>]) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for v in values.iter().flatten().copied() {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    (count > 0).then(|| sum / count as f64)
}

fn aggregate_scalars(
    keys: &[&str],
    replicates: &[ReplicateOutput],
) -> BTreeMap<String, ScalarAggregate> {
    let mut summary = BTreeMap::new();
    for &key in keys {
        let vals: Vec<f64> = replicates
            .iter()
            .filter_map(|r| r.scalars.get(key).copied().flatten())
            .filter(|v| v.is_finite())
            .collect();
        let n = vals.len();
        let mean = (n >= 1).then(|| vals.iter().sum::<f64>() / n as f64);
        let (sd, sem) = if let (Some(m), true) = (mean, n >= 2) {
            let var = vals.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
            let s = var.sqrt();
            (Some(s), Some(s / (n as f64).sqrt()))
        } else {
            (None, None)
        };
        summary.insert(key.to_string(), ScalarAggregate { n, mean, sd, sem });
    }
    summary
}

struct JsonSummaryMeta<'a> {
    analysis: &'a str,
    window: &'a Window,
    validated: ValidatedReplicates,
    params: Value,
    plateau_window: Option<PlateauWindow>,
    scalar_keys: &'a [&'a str],
}

fn write_json_summary(
    out: &mut impl Write,
    meta: JsonSummaryMeta<'_>,
    replicates: Vec<ReplicateOutput>,
) -> Result<()> {
    let summary = aggregate_scalars(meta.scalar_keys, &replicates);
    let inputs: Vec<String> = meta
        .window
        .trajectories
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    let mut provenance = json!({
        "tool": "particle-hive-rs",
        "version": env!("CARGO_PKG_VERSION"),
        "subcommand": format!("trajectory {}", meta.analysis),
        "inputs": inputs,
        "replicate_count": replicates.len(),
        "start_step": meta.window.start_step,
        "stop_step": meta.window.stop_step,
        "dimensions": meta.validated.dimensions,
        "species": meta.validated.species,
        "params": meta.params,
    });
    if let Some(pw) = meta.plateau_window {
        provenance
            .as_object_mut()
            .expect("provenance is object")
            .insert("plateau_window".into(), serde_json::to_value(pw)?);
    }
    let payload = json!({
        "analysis": meta.analysis,
        "provenance": provenance,
        "summary": summary,
        "replicates": replicates,
    });
    writeln!(out, "{}", serde_json::to_string_pretty(&payload)?)?;
    Ok(())
}

pub fn run(analysis: Analysis) -> Result<()> {
    match analysis {
        Analysis::Bundle(args) => run_bundle(*args),
        Analysis::ContactSurvival {
            window,
            tracer,
            site,
            cutoff,
            max_lag,
        } => {
            let mut out = open_writer(window.out.as_ref())?;
            match window.format {
                OutputFormat::Csv => {
                    let data = window.read_single(Fields::Positions)?;
                    let params = format!(
                        "tracer={tracer} site={site} cutoff={cutoff} max_lag={}",
                        max_lag.map_or_else(|| "auto".into(), |v| v.to_string())
                    );
                    write_csv_provenance(&mut out, "contact-survival", &window, &params)?;
                    let rows = compute_contacts(&data, &tracer, &site, cutoff, max_lag)?;
                    write_contacts_csv(&rows, &mut out)?;
                }
                OutputFormat::Json => {
                    let loaded = window.read_all(Fields::Positions)?;
                    let validated = validate_replicates(&loaded, true, max_lag)?;
                    let (resolved_max_lag, dt) = validated.lag_grid.expect("lag grid validated");
                    let mut replicates = Vec::with_capacity(loaded.len());
                    for (path, data) in &loaded {
                        let rows = compute_contacts(data, &tracer, &site, cutoff, max_lag)?;
                        let scalars = contact_scalars(&rows, dt);
                        let curve = (!window.omit_curves).then(|| {
                            rows.iter()
                                .map(|r| serde_json::to_value(r).expect("serializable row"))
                                .collect()
                        });
                        replicates.push(ReplicateOutput {
                            path: path.display().to_string(),
                            frames: data.frames.len(),
                            scalars,
                            curve,
                        });
                    }
                    write_json_summary(
                        &mut out,
                        JsonSummaryMeta {
                            analysis: "contact-survival",
                            window: &window,
                            validated,
                            params: json!({
                                "tracer": tracer,
                                "site": site,
                                "cutoff": cutoff,
                                "max_lag": resolved_max_lag,
                                "dt": dt,
                            }),
                            plateau_window: None,
                            scalar_keys: &["continuous_residence_time", "endpoint_retention"],
                        },
                        replicates,
                    )?;
                }
            }
            out.flush()?;
            Ok(())
        }
        Analysis::ChargeTransport {
            window,
            charge,
            kbt,
            max_lag,
        } => {
            let mut out = open_writer(window.out.as_ref())?;
            match window.format {
                OutputFormat::Csv => {
                    let data = window.read_single(Fields::Unwrapped)?;
                    let params = format!(
                        "charge=[{}] kbt={kbt} max_lag={}",
                        charge.join(","),
                        max_lag.map_or_else(|| "auto".into(), |v| v.to_string())
                    );
                    write_csv_provenance(&mut out, "charge-transport", &window, &params)?;
                    let rows = compute_transport(&data, &charge, kbt, max_lag)?;
                    write_transport_csv(&rows, &mut out)?;
                }
                OutputFormat::Json => {
                    let loaded = window.read_all(Fields::Unwrapped)?;
                    let validated = validate_replicates(&loaded, true, max_lag)?;
                    let (resolved_max_lag, dt) = validated.lag_grid.expect("lag grid validated");
                    let pw = plateau_window_info(resolved_max_lag, dt);
                    let mut replicates = Vec::with_capacity(loaded.len());
                    for (path, data) in &loaded {
                        let rows = compute_transport(data, &charge, kbt, max_lag)?;
                        let scalars = transport_scalars(&rows);
                        let curve = (!window.omit_curves).then(|| {
                            rows.iter()
                                .map(|r| serde_json::to_value(r).expect("serializable row"))
                                .collect()
                        });
                        replicates.push(ReplicateOutput {
                            path: path.display().to_string(),
                            frames: data.frames.len(),
                            scalars,
                            curve,
                        });
                    }
                    write_json_summary(
                        &mut out,
                        JsonSummaryMeta {
                            analysis: "charge-transport",
                            window: &window,
                            validated,
                            params: json!({
                                "charge": charge,
                                "kbt": kbt,
                                "max_lag": resolved_max_lag,
                                "dt": dt,
                                "haven_ratio_definition": "plateau_sigma_self / plateau_sigma_collective",
                            }),
                            plateau_window: pw,
                            scalar_keys: &[
                                "plateau_sigma_collective",
                                "plateau_sigma_self",
                                "haven_ratio",
                            ],
                        },
                        replicates,
                    )?;
                }
            }
            out.flush()?;
            Ok(())
        }
        Analysis::TracerDynamics {
            window,
            species: target_species,
            max_lag,
        } => {
            let mut out = open_writer(window.out.as_ref())?;
            match window.format {
                OutputFormat::Csv => {
                    let data = window.read_single(Fields::UnwrappedAndVelocity)?;
                    let params = format!(
                        "species={target_species} max_lag={}",
                        max_lag.map_or_else(|| "auto".into(), |v| v.to_string())
                    );
                    write_csv_provenance(&mut out, "tracer-dynamics", &window, &params)?;
                    let rows = compute_dynamics(&data, &target_species, max_lag)?;
                    write_dynamics_csv(&rows, &mut out)?;
                }
                OutputFormat::Json => {
                    let loaded = window.read_all(Fields::UnwrappedAndVelocity)?;
                    let validated = validate_replicates(&loaded, true, max_lag)?;
                    let (resolved_max_lag, dt) = validated.lag_grid.expect("lag grid validated");
                    let pw = plateau_window_info(resolved_max_lag, dt);
                    let mut replicates = Vec::with_capacity(loaded.len());
                    for (path, data) in &loaded {
                        let rows = compute_dynamics(data, &target_species, max_lag)?;
                        let scalars = dynamics_scalars(&rows);
                        let curve = (!window.omit_curves).then(|| {
                            rows.iter()
                                .map(|r| serde_json::to_value(r).expect("serializable row"))
                                .collect()
                        });
                        replicates.push(ReplicateOutput {
                            path: path.display().to_string(),
                            frames: data.frames.len(),
                            scalars,
                            curve,
                        });
                    }
                    write_json_summary(
                        &mut out,
                        JsonSummaryMeta {
                            analysis: "tracer-dynamics",
                            window: &window,
                            validated,
                            params: json!({
                                "species": target_species,
                                "max_lag": resolved_max_lag,
                                "dt": dt,
                            }),
                            plateau_window: pw,
                            scalar_keys: &[
                                "plateau_diffusion_msd",
                                "vacf_running_diffusion",
                                "peak_alpha2",
                            ],
                        },
                        replicates,
                    )?;
                }
            }
            out.flush()?;
            Ok(())
        }
        Analysis::StructureFactor {
            window,
            species: target_species,
            k_max,
            bins,
            per_mode,
        } => {
            let mut out = open_writer(window.out.as_ref())?;
            match window.format {
                OutputFormat::Csv => {
                    let data = window.read_single(Fields::Positions)?;
                    let params = format!(
                        "species={} k_max={} bins={bins} per_mode={per_mode}",
                        target_species.as_deref().unwrap_or("all"),
                        k_max.map_or_else(|| "auto".into(), |v| v.to_string())
                    );
                    write_csv_provenance(&mut out, "structure-factor", &window, &params)?;
                    let spectrum =
                        direct_structure_factor(&data, target_species.as_deref(), k_max)?;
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
                OutputFormat::Json => {
                    let loaded = window.read_all(Fields::Positions)?;
                    let validated = validate_replicates(&loaded, false, None)?;
                    let mut replicates = Vec::with_capacity(loaded.len());
                    for (path, data) in &loaded {
                        let spectrum =
                            direct_structure_factor(data, target_species.as_deref(), k_max)?;
                        let frames = data.frames.len();
                        let particles = spectrum.particles;
                        let dimensions = data.dimensions;
                        let (peak, curve) = if per_mode {
                            let peak = spectrum.primary_peak_mode();
                            let curve = (!window.omit_curves).then(|| {
                                spectrum
                                    .modes
                                    .iter()
                                    .map(|m| {
                                        let [h, k, l] = m.indices;
                                        let [kx, ky, kz] = m.wavevector.to_array();
                                        json!({
                                            "h": h, "k": k, "l": l,
                                            "kx": kx, "ky": ky, "kz": kz,
                                            "k_magnitude": m.magnitude,
                                            "frames": frames,
                                            "particles": particles,
                                            "dimensions": dimensions,
                                            "s_k": m.s_k,
                                        })
                                    })
                                    .collect()
                            });
                            (peak, curve)
                        } else {
                            let shells = spectrum.radial_average(bins as usize)?;
                            let peak = primary_peak_shell(&shells);
                            let curve = (!window.omit_curves).then(|| {
                                shells
                                    .iter()
                                    .map(|s| {
                                        json!({
                                            "k_min": s.k_min,
                                            "k_max": s.k_max,
                                            "k_mean": s.k_mean,
                                            "modes": s.modes,
                                            "frames": frames,
                                            "particles": particles,
                                            "dimensions": dimensions,
                                            "s_k": s.s_k,
                                        })
                                    })
                                    .collect()
                            });
                            (peak, curve)
                        };
                        let mut scalars = BTreeMap::new();
                        scalars.insert("peak_k".into(), peak.map(|(k, _)| k));
                        scalars.insert("peak_s_k".into(), peak.map(|(_, s)| s));
                        replicates.push(ReplicateOutput {
                            path: path.display().to_string(),
                            frames,
                            scalars,
                            curve,
                        });
                    }
                    write_json_summary(
                        &mut out,
                        JsonSummaryMeta {
                            analysis: "structure-factor",
                            window: &window,
                            validated,
                            params: json!({
                                "species": target_species,
                                "k_max": k_max,
                                "bins": (!per_mode).then_some(bins),
                                "per_mode": per_mode,
                            }),
                            plateau_window: None,
                            scalar_keys: &["peak_k", "peak_s_k"],
                        },
                        replicates,
                    )?;
                }
            }
            out.flush()?;
            Ok(())
        }
        Analysis::SiliconOrder {
            window,
            species: target_species,
            cutoff,
            per_site,
        } => {
            let mut out = open_writer(window.out.as_ref())?;
            match window.format {
                OutputFormat::Csv => {
                    let data = window.read_single(Fields::Positions)?;
                    let params =
                        format!("species={target_species} cutoff={cutoff} per_site={per_site}");
                    write_csv_provenance(&mut out, "silicon-order", &window, &params)?;
                    let result = compute_silicon(&data, &target_species, cutoff, per_site)?;
                    write_silicon_csv(&result, per_site, &mut out)?;
                }
                OutputFormat::Json => {
                    let loaded = window.read_all(Fields::Positions)?;
                    let validated = validate_replicates(&loaded, false, None)?;
                    let mut replicates = Vec::with_capacity(loaded.len());
                    for (path, data) in &loaded {
                        let result = compute_silicon(data, &target_species, cutoff, per_site)?;
                        let scalars = silicon_scalars(&result.frames);
                        let curve = (!window.omit_curves).then(|| {
                            if per_site {
                                result
                                    .sites
                                    .iter()
                                    .map(|r| serde_json::to_value(r).expect("serializable row"))
                                    .collect()
                            } else {
                                result
                                    .frames
                                    .iter()
                                    .map(|r| serde_json::to_value(r).expect("serializable row"))
                                    .collect()
                            }
                        });
                        replicates.push(ReplicateOutput {
                            path: path.display().to_string(),
                            frames: data.frames.len(),
                            scalars,
                            curve,
                        });
                    }
                    write_json_summary(
                        &mut out,
                        JsonSummaryMeta {
                            analysis: "silicon-order",
                            window: &window,
                            validated,
                            params: json!({
                                "species": target_species,
                                "cutoff": cutoff,
                                "per_site": per_site,
                            }),
                            plateau_window: None,
                            scalar_keys: &[
                                "mean_tetrahedral_q",
                                "mean_coordination",
                                "four_neighbors_fraction",
                                "neighbor_exchange_rate",
                            ],
                        },
                        replicates,
                    )?;
                }
            }
            out.flush()?;
            Ok(())
        }
    }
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

fn ratio_opt(numerator: f64, denominator: f64) -> Result<Option<f64>> {
    if denominator == 0.0 {
        return Ok(None);
    }
    let value = numerator / denominator;
    ensure!(value.is_finite(), "non-finite ratio");
    Ok(Some(value))
}

fn fmt_opt_f64(value: Option<f64>) -> String {
    value.map_or_else(String::new, |v| v.to_string())
}

#[derive(Serialize)]
struct ContactRow {
    lag_frames: usize,
    lag_time: f64,
    origins: usize,
    pair_origins: u64,
    continuous_pairs: u64,
    endpoint_pairs: u64,
    survival: Option<f64>,
    endpoint_probability: Option<f64>,
}

fn compute_contacts(
    data: &Trajectory,
    tracer: &str,
    site: &str,
    cutoff: f64,
    max_lag: Option<usize>,
) -> Result<Vec<ContactRow>> {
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
    let mut rows = Vec::with_capacity(counts.len());
    for (lag, (total, continuous, endpoint)) in counts.into_iter().enumerate() {
        rows.push(ContactRow {
            lag_frames: lag,
            lag_time: lag as f64 * dt,
            origins: history.len() - lag,
            pair_origins: total,
            continuous_pairs: continuous,
            endpoint_pairs: endpoint,
            survival: ratio_opt(continuous as f64, total as f64)?,
            endpoint_probability: ratio_opt(endpoint as f64, total as f64)?,
        });
    }
    Ok(rows)
}

fn write_contacts_csv(rows: &[ContactRow], out: &mut impl Write) -> Result<()> {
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
            fmt_opt_f64(row.survival),
            fmt_opt_f64(row.endpoint_probability),
        )?;
    }
    Ok(())
}

fn contact_scalars(rows: &[ContactRow], dt: f64) -> BTreeMap<String, Option<f64>> {
    let mut residence = if rows.len() >= 2 { Some(0.0) } else { None };
    if let Some(ref mut integral) = residence {
        for pair in rows.windows(2) {
            match (pair[0].survival, pair[1].survival) {
                (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
                    *integral += 0.5 * (a + b) * dt;
                }
                _ => {
                    residence = None;
                    break;
                }
            }
        }
    }
    let endpoint_retention = rows.last().and_then(|r| r.endpoint_probability);
    let mut scalars = BTreeMap::new();
    scalars.insert("continuous_residence_time".into(), residence);
    scalars.insert("endpoint_retention".into(), endpoint_retention);
    scalars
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

#[derive(Serialize)]
struct TransportRow {
    lag_frames: usize,
    lag_time: f64,
    origins: usize,
    dimensions: usize,
    cell_measure: f64,
    kbt: f64,
    charged_particles: usize,
    collective_msd: f64,
    self_msd: f64,
    distinct_msd: f64,
    collective_over_self: Option<f64>,
    sigma_collective_lag: Option<f64>,
    sigma_self_lag: Option<f64>,
}

fn compute_transport(
    data: &Trajectory,
    charges: &[String],
    kbt: f64,
    max_lag: Option<usize>,
) -> Result<Vec<TransportRow>> {
    ensure!(
        kbt.is_finite() && kbt > 0.0,
        "kbt must be positive and finite"
    );
    let ions = charged_particles(data, charges)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let dim = data.dimensions;
    let volume = data.cell.element_product();
    let frames = &data.frames;
    let mut rows = Vec::with_capacity(max);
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
        rows.push(TransportRow {
            lag_frames: lag,
            lag_time: time,
            origins,
            dimensions: dim,
            cell_measure: volume,
            kbt,
            charged_particles: ions.len(),
            collective_msd: collective,
            self_msd: independent,
            distinct_msd: collective - independent,
            collective_over_self: ratio_opt(collective, independent)?,
            sigma_collective_lag: ratio_opt(collective, denom)?,
            sigma_self_lag: ratio_opt(independent, denom)?,
        });
    }
    Ok(rows)
}

fn write_transport_csv(rows: &[TransportRow], out: &mut impl Write) -> Result<()> {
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
            fmt_opt_f64(row.collective_over_self),
            fmt_opt_f64(row.sigma_collective_lag),
            fmt_opt_f64(row.sigma_self_lag),
        )?;
    }
    Ok(())
}

fn transport_scalars(rows: &[TransportRow]) -> BTreeMap<String, Option<f64>> {
    let slice = &rows[plateau_range(rows.len())];
    let sigma_coll = mean_finite(
        &slice
            .iter()
            .map(|r| r.sigma_collective_lag)
            .collect::<Vec<_>>(),
    );
    let sigma_self = mean_finite(&slice.iter().map(|r| r.sigma_self_lag).collect::<Vec<_>>());
    let haven_ratio = match (sigma_self, sigma_coll) {
        (Some(s), Some(c)) if c > 0.0 && (s / c).is_finite() => Some(s / c),
        _ => None,
    };
    let mut scalars = BTreeMap::new();
    scalars.insert("plateau_sigma_collective".into(), sigma_coll);
    scalars.insert("plateau_sigma_self".into(), sigma_self);
    scalars.insert("haven_ratio".into(), haven_ratio);
    scalars
}

#[derive(Serialize)]
struct DynamicsRow {
    lag_frames: usize,
    lag_time: f64,
    origins: usize,
    particles: usize,
    dimensions: f64,
    msd: f64,
    fourth_moment: f64,
    alpha2: Option<f64>,
    vacf: f64,
    normalized_vacf: Option<f64>,
    diffusion_vacf_running: f64,
    diffusion_msd_lag: Option<f64>,
}

fn compute_dynamics(
    data: &Trajectory,
    species: &str,
    max_lag: Option<usize>,
) -> Result<Vec<DynamicsRow>> {
    let indices = data.species(species)?;
    let (max, dt) = data.lag_grid(max_lag)?;
    let frames = &data.frames;
    let d = data.dimensions as f64;
    let mut initial = 0.0;
    let mut previous = 0.0;
    let mut integral = 0.0;
    let mut rows = Vec::with_capacity(max + 1);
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
        let alpha2 = if msd == 0.0 {
            None
        } else {
            let value = d * fourth / ((d + 2.0) * msd.powi(2)) - 1.0;
            ensure!(value.is_finite(), "invalid non-Gaussian parameter");
            Some(value)
        };
        ensure!(
            vacf.is_finite() && integral.is_finite() && fourth.is_finite(),
            "invalid dynamics result"
        );
        rows.push(DynamicsRow {
            lag_frames: lag,
            lag_time: time,
            origins,
            particles: indices.len(),
            dimensions: d,
            msd,
            fourth_moment: fourth,
            alpha2,
            vacf,
            normalized_vacf: ratio_opt(vacf, initial)?,
            diffusion_vacf_running: integral,
            diffusion_msd_lag: ratio_opt(msd, 2.0 * d * time)?,
        });
    }
    Ok(rows)
}

fn write_dynamics_csv(rows: &[DynamicsRow], out: &mut impl Write) -> Result<()> {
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
            fmt_opt_f64(row.alpha2),
            row.vacf,
            fmt_opt_f64(row.normalized_vacf),
            row.diffusion_vacf_running,
            fmt_opt_f64(row.diffusion_msd_lag),
        )?;
    }
    Ok(())
}

fn dynamics_scalars(rows: &[DynamicsRow]) -> BTreeMap<String, Option<f64>> {
    // Positive lag rows are indices 1..rows.len() (lag_frames = 1..=max_lag).
    let positive_lags = if rows.len() > 1 { &rows[1..] } else { &[] };
    let plateau = &positive_lags[plateau_range(positive_lags.len())];
    let plateau_diffusion_msd = mean_finite(
        &plateau
            .iter()
            .map(|r| r.diffusion_msd_lag)
            .collect::<Vec<_>>(),
    );
    let vacf_running_diffusion = mean_finite(
        &plateau
            .iter()
            .map(|r| Some(r.diffusion_vacf_running))
            .collect::<Vec<_>>(),
    );
    let peak_alpha2 = positive_lags
        .iter()
        .filter_map(|r| r.alpha2)
        .filter(|v| v.is_finite())
        .max_by(f64::total_cmp);
    let mut scalars = BTreeMap::new();
    scalars.insert("plateau_diffusion_msd".into(), plateau_diffusion_msd);
    scalars.insert("vacf_running_diffusion".into(), vacf_running_diffusion);
    scalars.insert("peak_alpha2".into(), peak_alpha2);
    scalars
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

#[derive(Serialize)]
struct SiliconFrameRow {
    step: u64,
    time: f64,
    particles: f64,
    mean_tetrahedral_q: f64,
    mean_coordination: f64,
    under_four_fraction: f64,
    four_neighbors_fraction: f64,
    over_four_fraction: f64,
    previous_step: Option<u64>,
    mean_gained: Option<f64>,
    mean_lost: Option<f64>,
}

#[derive(Serialize)]
struct SiliconSiteRow {
    step: u64,
    time: f64,
    id: u64,
    coordination: usize,
    tetrahedral_q: f64,
    fourth_distance: f64,
    previous_step: Option<u64>,
    gained: Option<usize>,
    lost: Option<usize>,
}

struct SiliconResult {
    frames: Vec<SiliconFrameRow>,
    sites: Vec<SiliconSiteRow>,
}

fn compute_silicon(
    data: &Trajectory,
    species: &str,
    cutoff: f64,
    per_site: bool,
) -> Result<SiliconResult> {
    ensure!(
        data.dimensions == 3,
        "tetrahedral analysis requires a periodic 3D cell"
    );
    check_radius(data, cutoff)?;
    let indices = data.species(species)?;
    ensure!(indices.len() >= 5, "need at least four like neighbors");
    let count = indices.len() as f64;
    let mut frame_rows = Vec::with_capacity(data.frames.len());
    let mut site_rows = Vec::new();
    let mut previous: Vec<Site> = Vec::new();
    let mut previous_step: Option<u64> = None;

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
                site_rows.push(SiliconSiteRow {
                    step: frame.step,
                    time: frame.time,
                    id: data.identities[indices[k]].0,
                    coordination: n,
                    tetrahedral_q: site.q,
                    fourth_distance: site.fourth,
                    previous_step,
                    gained: exchange.map(|(a, _)| a),
                    lost: exchange.map(|(_, b)| b),
                });
            }
        }
        let [under, four, over] = bins.map(|n| n as f64 / count);
        let (mean_gained, mean_lost) = if previous.is_empty() {
            (None, None)
        } else {
            (Some(gained as f64 / count), Some(lost as f64 / count))
        };
        frame_rows.push(SiliconFrameRow {
            step: frame.step,
            time: frame.time,
            particles: count,
            mean_tetrahedral_q: order / count,
            mean_coordination: coordination as f64 / count,
            under_four_fraction: under,
            four_neighbors_fraction: four,
            over_four_fraction: over,
            previous_step,
            mean_gained,
            mean_lost,
        });
        previous_step = Some(frame.step);
        previous = sites;
    }

    Ok(SiliconResult {
        frames: frame_rows,
        sites: site_rows,
    })
}

fn write_silicon_csv(result: &SiliconResult, per_site: bool, out: &mut impl Write) -> Result<()> {
    if per_site {
        writeln!(
            out,
            "step,time,id,coordination,tetrahedral_q,fourth_distance,previous_step,gained,lost"
        )?;
        for row in &result.sites {
            let prev = row
                .previous_step
                .map_or_else(String::new, |s| s.to_string());
            let changes = match (row.gained, row.lost) {
                (Some(a), Some(b)) => format!("{a},{b}"),
                _ => ",".to_owned(),
            };
            writeln!(
                out,
                "{},{},{},{},{},{},{prev},{changes}",
                row.step,
                row.time,
                row.id,
                row.coordination,
                row.tetrahedral_q,
                row.fourth_distance,
            )?;
        }
    } else {
        writeln!(
            out,
            "step,time,particles,mean_tetrahedral_q,mean_coordination,under_four_fraction,four_neighbors_fraction,over_four_fraction,previous_step,mean_gained,mean_lost"
        )?;
        for row in &result.frames {
            let prev = row
                .previous_step
                .map_or_else(String::new, |s| s.to_string());
            let changes = match (row.mean_gained, row.mean_lost) {
                (Some(a), Some(b)) => format!("{a},{b}"),
                _ => ",".to_owned(),
            };
            writeln!(
                out,
                "{},{},{},{},{},{},{},{},{prev},{changes}",
                row.step,
                row.time,
                row.particles,
                row.mean_tetrahedral_q,
                row.mean_coordination,
                row.under_four_fraction,
                row.four_neighbors_fraction,
                row.over_four_fraction,
            )?;
        }
    }
    Ok(())
}

fn silicon_scalars(frames: &[SiliconFrameRow]) -> BTreeMap<String, Option<f64>> {
    let mean_q = mean_finite(
        &frames
            .iter()
            .map(|r| Some(r.mean_tetrahedral_q))
            .collect::<Vec<_>>(),
    );
    let mean_coord = mean_finite(
        &frames
            .iter()
            .map(|r| Some(r.mean_coordination))
            .collect::<Vec<_>>(),
    );
    let four_frac = mean_finite(
        &frames
            .iter()
            .map(|r| Some(r.four_neighbors_fraction))
            .collect::<Vec<_>>(),
    );
    let mut exchange_rates = Vec::new();
    for pair in frames.windows(2) {
        let dt = pair[1].time - pair[0].time;
        if let (Some(g), Some(l)) = (pair[1].mean_gained, pair[1].mean_lost) {
            if dt > 0.0 && dt.is_finite() {
                exchange_rates.push(Some(0.5 * (g + l) / dt));
            }
        }
    }
    let exchange_rate = mean_finite(&exchange_rates);
    let mut scalars = BTreeMap::new();
    scalars.insert("mean_tetrahedral_q".into(), mean_q);
    scalars.insert("mean_coordination".into(), mean_coord);
    scalars.insert("four_neighbors_fraction".into(), four_frac);
    scalars.insert("neighbor_exchange_rate".into(), exchange_rate);
    scalars
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn write_2d_ions(path: &std::path::Path, shift: f64) {
        let mut s = String::new();
        for t in 0..4 {
            s.push_str("2\n");
            s.push_str(&format!(
                "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3:velo:R:3 Step={t} Time={}\n",
                t as f64 * 0.5
            ));
            let ax = 9.5 - (t % 2) as f64 * (0.8 + shift);
            let ux = ax + t as f64 * (0.4 + shift);
            s.push_str(&format!("9 A {ax} 0 0 {ux} 0 0 {} 0 0\n", 1.0 + shift));
            s.push_str(&format!(
                "2 B 0.5 0 0 {} 0 0 {} 0 0\n",
                0.5 - t as f64 * 0.1,
                -0.5
            ));
        }
        fs::write(path, s).unwrap();
    }

    fn write_3d_silicon(path: &std::path::Path, jitter: f64) {
        let mut s = String::new();
        let base = [
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ];
        for t in 0..3 {
            s.push_str("5\n");
            s.push_str(&format!(
                "Lattice=\"12 0 0 0 12 0 0 0 12\" pbc=\"T T T\" Properties=id:I:1:species:S:1:pos:R:3 Step={t} Time={}\n",
                t as f64
            ));
            for (idx, &(x, y, z)) in base.iter().enumerate() {
                let dx = if idx == 1 { t as f64 * jitter } else { 0.0 };
                s.push_str(&format!(
                    "{} Si {} {} {}\n",
                    idx + 1,
                    x + 6.0 + dx,
                    y + 6.0,
                    z + 6.0
                ));
            }
        }
        fs::write(path, s).unwrap();
    }

    #[test]
    fn csv_with_provenance_prepends_comment_lines() {
        let dir = TempDir::new().unwrap();
        let traj = dir.path().join("ions.xyz");
        let out = dir.path().join("out.csv");
        write_2d_ions(&traj, 0.0);

        run(Analysis::ContactSurvival {
            window: Window {
                trajectories: vec![traj],
                start_step: 0,
                stop_step: None,
                out: Some(out.clone()),
                format: OutputFormat::Csv,
                with_provenance: true,
                omit_curves: false,
            },
            tracer: "A".into(),
            site: "B".into(),
            cutoff: 1.5,
            max_lag: Some(2),
        })
        .unwrap();

        let text = fs::read_to_string(&out).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert!(lines[0].starts_with("# command: particle-hive-rs trajectory contact-survival"));
        assert!(lines.iter().any(|l| l.starts_with("# inputs:")));
        assert!(lines.iter().any(|l| l.starts_with("# step_window:")));
        assert!(lines.iter().any(|l| l.starts_with("# params:")));
        let header = lines.iter().find(|l| !l.starts_with("# ")).unwrap();
        assert!(header.starts_with("lag_frames,lag_time,origins,"));
    }

    #[test]
    fn multi_replicate_json_summaries_all_subcommands() {
        let dir = TempDir::new().unwrap();
        let r1 = dir.path().join("ions_s1.xyz");
        let r2 = dir.path().join("ions_s2.xyz");
        write_2d_ions(&r1, 0.0);
        write_2d_ions(&r2, 0.25);

        // 1. ContactSurvival
        let out_cs = dir.path().join("cs.json");
        run(Analysis::ContactSurvival {
            window: Window {
                trajectories: vec![r1.clone(), r2.clone()],
                start_step: 0,
                stop_step: None,
                out: Some(out_cs.clone()),
                format: OutputFormat::Json,
                with_provenance: false,
                omit_curves: false,
            },
            tracer: "A".into(),
            site: "B".into(),
            cutoff: 1.5,
            max_lag: Some(2),
        })
        .unwrap();
        let cs: Value = serde_json::from_str(&fs::read_to_string(&out_cs).unwrap()).unwrap();
        assert_eq!(cs["provenance"]["replicate_count"], json!(2));
        assert_eq!(cs["summary"]["continuous_residence_time"]["n"], json!(2));
        assert!(cs["summary"]["endpoint_retention"]["mean"].is_number());
        assert!(cs["replicates"][0]["curve"].is_array());

        // 2. ChargeTransport
        let out_ct = dir.path().join("ct.json");
        run(Analysis::ChargeTransport {
            window: Window {
                trajectories: vec![r1.clone(), r2.clone()],
                start_step: 0,
                stop_step: None,
                out: Some(out_ct.clone()),
                format: OutputFormat::Json,
                with_provenance: false,
                omit_curves: true,
            },
            charge: vec!["A=1".into(), "B=-1".into()],
            kbt: 0.5,
            max_lag: Some(2),
        })
        .unwrap();
        let ct: Value = serde_json::from_str(&fs::read_to_string(&out_ct).unwrap()).unwrap();
        assert_eq!(
            ct["provenance"]["plateau_window"]["rule"],
            json!("upper_half_of_lag_grid")
        );
        assert_eq!(ct["summary"]["plateau_sigma_collective"]["n"], json!(2));
        assert!(ct["summary"]["plateau_sigma_collective"]["sd"].is_number());
        assert!(ct["summary"]["plateau_sigma_collective"]["sem"].is_number());
        assert!(ct["summary"]["haven_ratio"]["mean"].is_number());
        assert!(ct["replicates"][0].get("curve").is_none());

        // 3. TracerDynamics
        let out_td = dir.path().join("td.json");
        run(Analysis::TracerDynamics {
            window: Window {
                trajectories: vec![r1.clone(), r2.clone()],
                start_step: 0,
                stop_step: None,
                out: Some(out_td.clone()),
                format: OutputFormat::Json,
                with_provenance: false,
                omit_curves: false,
            },
            species: "A".into(),
            max_lag: Some(2),
        })
        .unwrap();
        let td: Value = serde_json::from_str(&fs::read_to_string(&out_td).unwrap()).unwrap();
        assert_eq!(
            td["provenance"]["plateau_window"]["rule"],
            json!("upper_half_of_lag_grid")
        );
        assert_eq!(td["summary"]["plateau_diffusion_msd"]["n"], json!(2));
        assert_eq!(td["summary"]["vacf_running_diffusion"]["n"], json!(2));
        assert_eq!(td["summary"]["peak_alpha2"]["n"], json!(2));

        // 4. StructureFactor
        let out_sf = dir.path().join("sf.json");
        run(Analysis::StructureFactor {
            window: Window {
                trajectories: vec![r1, r2],
                start_step: 0,
                stop_step: None,
                out: Some(out_sf.clone()),
                format: OutputFormat::Json,
                with_provenance: false,
                omit_curves: false,
            },
            species: None,
            k_max: Some(3.0),
            bins: 16,
            per_mode: false,
        })
        .unwrap();
        let sf: Value = serde_json::from_str(&fs::read_to_string(&out_sf).unwrap()).unwrap();
        assert_eq!(sf["summary"]["peak_k"]["n"], json!(2));
        assert_eq!(sf["summary"]["peak_s_k"]["n"], json!(2));

        // 5. SiliconOrder
        let si1 = dir.path().join("si1.xyz");
        let si2 = dir.path().join("si2.xyz");
        write_3d_silicon(&si1, 0.05);
        write_3d_silicon(&si2, 0.15);
        let out_si = dir.path().join("si.json");
        run(Analysis::SiliconOrder {
            window: Window {
                trajectories: vec![si1, si2],
                start_step: 0,
                stop_step: None,
                out: Some(out_si.clone()),
                format: OutputFormat::Json,
                with_provenance: false,
                omit_curves: false,
            },
            species: "Si".into(),
            cutoff: 2.5,
            per_site: false,
        })
        .unwrap();
        let si: Value = serde_json::from_str(&fs::read_to_string(&out_si).unwrap()).unwrap();
        assert_eq!(si["summary"]["mean_tetrahedral_q"]["n"], json!(2));
        assert_eq!(si["summary"]["mean_coordination"]["n"], json!(2));
        assert_eq!(si["summary"]["four_neighbors_fraction"]["n"], json!(2));
        assert_eq!(si["summary"]["neighbor_exchange_rate"]["n"], json!(2));
    }

    #[test]
    fn rejects_mismatched_replicates_and_multi_file_csv() {
        let dir = TempDir::new().unwrap();
        let a = dir.path().join("a.xyz");
        let b = dir.path().join("b.xyz");
        write_2d_ions(&a, 0.0);
        write_3d_silicon(&b, 0.1);

        let err = run(Analysis::StructureFactor {
            window: Window {
                trajectories: vec![a.clone(), b],
                start_step: 0,
                stop_step: None,
                out: None,
                format: OutputFormat::Json,
                with_provenance: false,
                omit_curves: true,
            },
            species: None,
            k_max: Some(2.0),
            bins: 8,
            per_mode: false,
        })
        .unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"));

        let csv_err = run(Analysis::StructureFactor {
            window: Window {
                trajectories: vec![a.clone(), a],
                start_step: 0,
                stop_step: None,
                out: None,
                format: OutputFormat::Csv,
                with_provenance: false,
                omit_curves: false,
            },
            species: None,
            k_max: Some(2.0),
            bins: 8,
            per_mode: false,
        })
        .unwrap_err();
        assert!(csv_err.to_string().contains("single trajectory"));
    }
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
        save_msd_csv(
            msd_path,
            hydrated.msd_tracker.history(),
            &cfg.species_names(),
        )?;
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
        resolve_and_save_materials_csv(
            materials_path,
            bundle.materials.as_ref(),
            final_snap,
            materials_opts,
        )?;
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
mod bundle_tests {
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
            all_conditions: false,
            filter: vec![],
            out_md: None,
            top: None,
            sort_by: Default::default(),
            strict: false,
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
