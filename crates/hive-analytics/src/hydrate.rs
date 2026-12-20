//! UI-agnostic trajectory hydration shared between Studio GUI replay, headless `analyze`,
//! and CLI `trajectory bundle`.

use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use hive_core::{
    ensure_valid_config, BoxSize, ParticleDef, ParticleSnapshot, SimSettings, SimulationConfig,
    SpeciesSpec, ThermostatMode,
};

use crate::export::ExtendedXyzFrame;
use crate::mixing::MixingFrame;
use crate::msd::MsdTracker;
use crate::order::{OrderCutoffCache, OrderMetrics};
use crate::pipeline::DEFAULT_MAX_HEAVY_PARTICLES;
use crate::thermo::{compute_thermo, ThermoHistory};

const TRAJECTORY_SPECIES_PALETTE: &[&str] = &[
    "4da6ff", "ff6b6b", "51cf66", "ffd43b", "cc5de8", "22b8cf", "ff922b", "94d82d",
];

/// Builds a safe, renderable `SimulationConfig` from a frame of an Extended XYZ trajectory.
pub fn config_from_trajectory_frame(frame: &ParticleSnapshot, name: String) -> SimulationConfig {
    let is_3d = frame.is_3d;
    let width = frame.box_size[0].max(1.0);
    let height = frame.box_size[1].max(1.0);
    let depth = if is_3d {
        frame.box_size[2].max(1.0)
    } else {
        1.0
    };

    // Choose a grid size that keeps cell count well within MAX_GRID_CELLS for any box scale.
    let max_dim = if is_3d {
        width.max(height).max(depth)
    } else {
        width.max(height)
    };
    let min_grid_size = (max_dim / 32.0).max(2.0);

    let species_names: Vec<String> = if frame.species_names.is_empty() {
        vec!["A".to_string()]
    } else {
        frame.species_names.to_vec()
    };

    let particles: Vec<SpeciesSpec> = species_names
        .iter()
        .enumerate()
        .map(|(i, sp)| {
            let color =
                TRAJECTORY_SPECIES_PALETTE[i % TRAJECTORY_SPECIES_PALETTE.len()].to_string();
            let radius = frame.species_radii.get(i).copied().unwrap_or(1.5).max(0.2);
            let mass = frame
                .species_masses
                .get(i)
                .copied()
                .unwrap_or(1.0)
                .max(1e-3);
            SpeciesSpec {
                name: sp.clone(),
                def: ParticleDef {
                    color,
                    radius,
                    distribution: 1.0,
                    mass,
                    charge: 0.0,
                    convert_to: None,
                },
            }
        })
        .collect();

    SimulationConfig {
        name,
        description: "Loaded Extended XYZ trajectory".to_string(),
        simulation: SimSettings {
            count: frame.len() as u32,
            min_grid_size,
            three_dimensions: is_3d,
            size: BoxSize {
                width,
                height,
                depth,
            },
            boundary: frame.boundary,
            thermostat: ThermostatMode::None,
            ..SimSettings::default()
        },
        particles,
        ..SimulationConfig::default()
    }
}

/// Adapts a user-supplied `SimulationConfig` to match a trajectory frame's box dimensions,
/// particle count, dimensionality, and boundary mode, adjusting `min_grid_size` on validation
/// failure before running `ensure_valid_config`.
pub fn adapt_config_to_trajectory_frame(
    config: &SimulationConfig,
    frame: &ParticleSnapshot,
) -> Result<SimulationConfig> {
    let mut cfg = config.clone();
    let is_3d = frame.is_3d;
    let width = frame.box_size[0].max(1.0);
    let height = frame.box_size[1].max(1.0);
    let depth = if is_3d {
        frame.box_size[2].max(1.0)
    } else {
        1.0
    };
    cfg.simulation.count = frame.len() as u32;
    cfg.simulation.initial_cell = None;
    cfg.simulation.initial_lattice = false;
    cfg.simulation.three_dimensions = is_3d;
    cfg.simulation.boundary = frame.boundary;
    cfg.simulation.size.width = width;
    cfg.simulation.size.height = height;
    cfg.simulation.size.depth = depth;
    let max_dim = if is_3d {
        width.max(height).max(depth)
    } else {
        width.max(height)
    };
    if ensure_valid_config(&cfg).is_err() {
        cfg.simulation.min_grid_size = cfg.simulation.min_grid_size.max((max_dim / 32.0).max(2.0));
    }
    ensure_valid_config(&cfg)?;
    Ok(cfg)
}

/// Controls how `order_history` is populated when hydrating an Extended XYZ trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderHydrationPolicy {
    /// Skip populating `order_history` altogether (leaving it empty).
    Skip,
    /// Populate `order_history` only from embedded per-frame order columns.
    EmbeddedOnly,
    /// Use embedded per-frame order columns when present; otherwise recompute primary
    /// global order using `OrderCutoffCache` for frames with `len() <= max_heavy_particles`.
    EmbeddedOrRecompute { max_heavy_particles: usize },
}

impl Default for OrderHydrationPolicy {
    fn default() -> Self {
        Self::EmbeddedOrRecompute {
            max_heavy_particles: DEFAULT_MAX_HEAVY_PARTICLES,
        }
    }
}

/// Controls how `hydrate_trajectory` handles a supplied `SimulationConfig` whose species or
/// geometry do not match the trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConfigMismatchPolicy {
    /// Fail fast with an error (used for explicit CLI `--config` or `--preset`).
    #[default]
    Error,
    /// Fall back to synthesizing a renderable, force-free config from frame zero.
    FallbackToSynthesized,
}

/// Options controlling how parsed Extended XYZ frames are filtered and hydrated.
#[derive(Debug, Clone, Default)]
pub struct TrajectoryHydrationOptions<'a> {
    /// Display name used when synthesizing a fallback `SimulationConfig`.
    pub name: Option<&'a str>,
    /// Optional `SimulationConfig` override (e.g. from `--config run.yml`).
    pub config: Option<&'a SimulationConfig>,
    /// Policy when `config` is supplied but incompatible with the trajectory.
    pub config_mismatch_policy: ConfigMismatchPolicy,
    /// Inclusive lower step bound.
    pub start_step: Option<u64>,
    /// Inclusive upper step bound.
    pub stop_step: Option<u64>,
    /// Optional 0-based frame index within the step-filtered trajectory at which to truncate.
    pub max_frame_index: Option<usize>,
    /// Optional capacity cap for `ThermoHistory` (defaults to retained frame count).
    pub thermo_capacity: Option<usize>,
    /// Optional capacity cap for `MsdTracker` (defaults to retained frame count).
    pub msd_capacity: Option<usize>,
    /// Optional capacity cap for `order_history` (unbounded when `None`).
    pub order_history_capacity: Option<usize>,
    /// Optional contact cutoff override for mixing history hydration (defaults to `AnalyticsParams::for_config`).
    pub mixing_cutoff: Option<f32>,
    /// Optional capacity cap for `mixing_history` (unbounded when `None`).
    pub mixing_history_capacity: Option<usize>,
    /// Policy governing embedded-only vs fallback-recomputed order hydration.
    pub order_policy: OrderHydrationPolicy,
}

/// Hydrated analytics series and retained snapshots produced from an Extended XYZ trajectory.
#[derive(Debug, Clone)]
pub struct HydratedTrajectory {
    pub config: SimulationConfig,
    /// True when `config` was synthesized via `config_from_trajectory_frame` (force-free fallback).
    pub used_fallback_config: bool,
    /// True when one or more retained frames omitted `time=` headers and used synthetic timestamps.
    pub used_synthetic_timestamps: bool,
    /// True when periodic unwrapped coordinates were reconstructed via minimum-image unwrapping.
    pub reconstructed_unwrapped_positions: bool,
    pub frames: Vec<Arc<ParticleSnapshot>>,
    pub thermo_history: ThermoHistory,
    /// Temperature of the first retained frame (preserved even if `thermo_history` evicts it).
    pub first_temperature: f32,
    /// Last retained step whose pressure excludes interaction virials.
    pub kinetic_only_pressure_through_step: Option<u64>,
    pub msd_tracker: MsdTracker,
    pub order_history: Vec<[f64; 2]>,
    pub mixing_history: Vec<MixingFrame>,
    pub mixing_cutoff: Option<f32>,
    pub first_order: Option<OrderMetrics>,
    pub first_order_complete: bool,
    /// Embedded per-frame order metrics aligned with `frames`.
    pub frame_orders: Vec<Option<OrderMetrics>>,
    /// Whether each retained frame carried complete per-particle embedded order columns.
    pub frame_order_complete: Vec<bool>,
    pub last_order: Option<OrderMetrics>,
    pub last_order_complete: bool,
}

/// Reconciles a user-supplied `SimulationConfig`'s particle count, dimensionality, boundary mode,
/// box geometry, and grid sizing against a trajectory snapshot, validating the resulting config.
pub fn reconcile_config_to_snapshot(
    cfg: &SimulationConfig,
    snapshot: &ParticleSnapshot,
) -> Result<SimulationConfig> {
    adapt_config_to_trajectory_frame(cfg, snapshot)
}

/// Preserve shared metadata when a user-supplied configuration changes species order.
pub fn align_frames_to_config(
    frames: &mut [ExtendedXyzFrame],
    cfg: &SimulationConfig,
) -> Result<()> {
    ensure!(
        !cfg.particles.is_empty(),
        "Config species mismatch: `--config` defines no particle species"
    );
    let names: Arc<[String]> = cfg.particles.iter().map(|s| s.name.clone()).collect();
    let masses: Arc<[f32]> = cfg.particles.iter().map(|s| s.def.mass).collect();
    let radii: Arc<[f32]> = cfg.particles.iter().map(|s| s.def.radius).collect();
    let mut previous: Option<Arc<[String]>> = None;
    let mut remaps: Vec<Vec<u32>> = Vec::with_capacity(frames.len());
    let mut current_remap = Vec::new();
    for frame in frames.iter() {
        let snapshot = &frame.snapshot;
        if !previous
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, &snapshot.species_names))
        {
            current_remap.clear();
            for idx in 0..snapshot.species_names.len().max(1) {
                let sp_name = snapshot.species_names.get(idx).map_or("A", String::as_str);
                let Some(cfg_idx) = names.iter().position(|name| name == sp_name) else {
                    bail!(
                        "Config species mismatch at step {}: trajectory species `{sp_name}` is not defined in `--config` (configured species: {})",
                        snapshot.step, names.join(", ")
                    );
                };
                current_remap.push(cfg_idx as u32);
            }
            previous = Some(Arc::clone(&snapshot.species_names));
        }
        for &ty in &snapshot.types {
            let idx = ty as usize;
            if idx >= current_remap.len() {
                bail!(
                    "Config species mismatch at step {}: particle type index {idx} exceeds trajectory species table ({} species)",
                    snapshot.step, current_remap.len()
                );
            }
        }
        remaps.push(current_remap.clone());
    }
    for (frame, remap) in frames.iter_mut().zip(remaps) {
        let snapshot = &mut frame.snapshot;
        for ty in &mut snapshot.types {
            *ty = remap[*ty as usize];
        }
        snapshot.species_names = Arc::clone(&names);
        snapshot.species_masses = Arc::clone(&masses);
        snapshot.species_radii = Arc::clone(&radii);
    }
    Ok(())
}

fn filter_step_window(
    parsed_frames: Vec<ExtendedXyzFrame>,
    start_step: Option<u64>,
    stop_step: Option<u64>,
) -> Result<Vec<ExtendedXyzFrame>> {
    if let (Some(start), Some(stop)) = (start_step, stop_step) {
        ensure!(
            stop >= start,
            "Invalid step window: stop step ({stop}) must be >= start step ({start})"
        );
    }
    ensure!(!parsed_frames.is_empty(), "Trajectory contains no frames");

    let (mut min_step, mut max_step) = (u64::MAX, 0u64);
    for frame in &parsed_frames {
        min_step = min_step.min(frame.snapshot.step);
        max_step = max_step.max(frame.snapshot.step);
    }

    let retained: Vec<ExtendedXyzFrame> = parsed_frames
        .into_iter()
        .filter(|frame| {
            start_step.is_none_or(|start| frame.snapshot.step >= start)
                && stop_step.is_none_or(|stop| frame.snapshot.step <= stop)
        })
        .collect();

    if retained.is_empty() {
        let start_label = start_step.map_or_else(|| "*".to_string(), |s| s.to_string());
        let stop_label = stop_step.map_or_else(|| "*".to_string(), |s| s.to_string());
        bail!(
            "No trajectory frames fall within step window [{start_label}..={stop_label}] (available steps: {min_step}..={max_step})"
        );
    }
    Ok(retained)
}

fn resolve_hydration_config(
    retained: &mut [ExtendedXyzFrame],
    options: &TrajectoryHydrationOptions<'_>,
) -> Result<(SimulationConfig, bool)> {
    if let Some(cfg) = options.config {
        let target_snapshot = &retained
            .last()
            .expect("retained trajectory is non-empty")
            .snapshot;
        let matched = adapt_config_to_trajectory_frame(cfg, target_snapshot)
            .and_then(|adapted| align_frames_to_config(retained, &adapted).map(|()| adapted));
        match matched {
            Ok(adapted) => return Ok((adapted, false)),
            Err(err) if options.config_mismatch_policy == ConfigMismatchPolicy::Error => {
                return Err(err);
            }
            Err(_) => {}
        }
    }
    let name = options.name.unwrap_or("trajectory.xyz").to_string();
    let cfg = config_from_trajectory_frame(&retained[0].snapshot, name);
    ensure_valid_config(&cfg)?;
    Ok((cfg, true))
}

fn hydrate_thermo_history(
    frames: &[Arc<ParticleSnapshot>],
    config: &SimulationConfig,
    capacity: Option<usize>,
) -> (ThermoHistory, f32, Option<u64>) {
    let thermo_cap = capacity.unwrap_or(frames.len()).max(1);
    let mut thermo_history = ThermoHistory::new(thermo_cap);
    let mut first_temperature = 0.0f32;
    for (index, frame) in frames.iter().enumerate() {
        let point = compute_thermo(frame, config, 0.0);
        if index == 0 {
            first_temperature = point.temperature;
        }
        thermo_history.push(point);
    }
    let kinetic_only_pressure_through_step = thermo_history.latest().map(|p| p.step);
    (
        thermo_history,
        first_temperature,
        kinetic_only_pressure_through_step,
    )
}

fn hydrate_msd_tracker(frames: &[Arc<ParticleSnapshot>], capacity: Option<usize>) -> MsdTracker {
    let msd_cap = capacity.unwrap_or(frames.len()).max(1);
    let mut msd_tracker = MsdTracker::with_capacity(msd_cap);
    msd_tracker.reset(&frames[0]);
    msd_tracker.sample(&frames[0]);
    for frame in &frames[1..] {
        msd_tracker.sample(frame);
    }
    msd_tracker
}

fn hydrate_order_history(
    frames: &[Arc<ParticleSnapshot>],
    frame_orders: &[Option<OrderMetrics>],
    policy: OrderHydrationPolicy,
    capacity: Option<usize>,
) -> Vec<[f64; 2]> {
    if matches!(policy, OrderHydrationPolicy::Skip) {
        return Vec::new();
    }
    let mut order_history: Vec<[f64; 2]> = Vec::new();
    let mut order_cache = OrderCutoffCache::new();
    for (frame, maybe_ord) in frames.iter().zip(frame_orders) {
        if let Some(ord) = maybe_ord {
            let value = if frame.is_3d {
                ord.q6_global
            } else {
                ord.psi6_global
            } as f64;
            if value.is_finite()
                && order_history
                    .last()
                    .is_none_or(|p| frame.sim_time > p[0] + 1e-12)
            {
                order_history.push([frame.sim_time, value]);
            }
        } else if let OrderHydrationPolicy::EmbeddedOrRecompute {
            max_heavy_particles,
        } = policy
        {
            order_cache.record_sample(&mut order_history, frame, max_heavy_particles);
        }
        if let Some(cap) = capacity {
            if order_history.len() > cap {
                let excess = order_history.len() - cap;
                order_history.drain(0..excess);
            }
        }
    }
    order_history
}

/// Filters parsed Extended XYZ frames to the requested step window, resolves or validates
/// `SimulationConfig`, and hydrates `ThermoHistory`, `MsdTracker`, and `order_history`.
pub fn hydrate_trajectory(
    parsed_frames: Vec<ExtendedXyzFrame>,
    options: &TrajectoryHydrationOptions<'_>,
) -> Result<HydratedTrajectory> {
    let mut retained = filter_step_window(parsed_frames, options.start_step, options.stop_step)?;
    if let Some(frame_idx) = options.max_frame_index {
        let available = retained.len();
        ensure!(
            frame_idx < available,
            "Frame index {frame_idx} is out of range: trajectory has {available} frame(s) (valid indices: 0..={})",
            available - 1
        );
        retained.truncate(frame_idx + 1);
    }
    let (config, used_fallback_config) = resolve_hydration_config(&mut retained, options)?;
    let used_synthetic_timestamps = retained.iter().any(|f| !f.has_explicit_time);
    let reconstructed_unwrapped_positions =
        unwrap::reconstruct_periodic_unwrapped_positions(&mut retained);

    let frame_count = retained.len();
    let mut frames = Vec::with_capacity(frame_count);
    let mut frame_orders = Vec::with_capacity(frame_count);
    let mut frame_order_complete = Vec::with_capacity(frame_count);
    for parsed in retained {
        frames.push(Arc::new(parsed.snapshot));
        frame_orders.push(parsed.order);
        frame_order_complete.push(parsed.order_complete);
    }

    let (thermo_history, first_temperature, kinetic_only_pressure_through_step) =
        hydrate_thermo_history(&frames, &config, options.thermo_capacity);
    let msd_tracker = hydrate_msd_tracker(&frames, options.msd_capacity);
    let order_history = hydrate_order_history(
        &frames,
        &frame_orders,
        options.order_policy,
        options.order_history_capacity,
    );
    let (mixing_history, mixing_cutoff) = mixing::hydrate_mixing_history(&frames, &config, options);
    let first_order = frame_orders.first().cloned().flatten();
    let first_order_complete = frame_order_complete.first().copied().unwrap_or(false);
    let last_order = frame_orders.last().cloned().flatten();
    let last_order_complete = frame_order_complete.last().copied().unwrap_or(false);
    Ok(HydratedTrajectory {
        config,
        used_fallback_config,
        used_synthetic_timestamps,
        reconstructed_unwrapped_positions,
        frames,
        thermo_history,
        first_temperature,
        kinetic_only_pressure_through_step,
        msd_tracker,
        order_history,
        mixing_history,
        mixing_cutoff,
        first_order,
        first_order_complete,
        frame_orders,
        frame_order_complete,
        last_order,
        last_order_complete,
    })
}

mod mixing;
#[cfg(test)]
mod tests;
mod unwrap;
