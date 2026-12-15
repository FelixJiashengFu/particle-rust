//! UI-agnostic trajectory hydration shared between Studio GUI replay and CLI `trajectory bundle`.

use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use hive_core::{
    BoxSize, ParticleDef, ParticleSnapshot, SimSettings, SimulationConfig, SpeciesSpec,
    ThermostatMode,
};

use crate::export::ExtendedXyzFrame;
use crate::msd::MsdTracker;
use crate::order::OrderMetrics;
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

/// Options controlling how parsed Extended XYZ frames are filtered and hydrated.
#[derive(Debug, Clone, Default)]
pub struct TrajectoryHydrationOptions<'a> {
    /// Display name used when synthesizing a fallback `SimulationConfig`.
    pub name: Option<&'a str>,
    /// Optional `SimulationConfig` override (e.g. from `--config run.yml`).
    pub config: Option<&'a SimulationConfig>,
    /// Inclusive lower step bound.
    pub start_step: Option<u64>,
    /// Inclusive upper step bound.
    pub stop_step: Option<u64>,
    /// Optional capacity cap for `ThermoHistory` (defaults to retained frame count).
    pub thermo_capacity: Option<usize>,
    /// Optional capacity cap for `MsdTracker` (defaults to retained frame count).
    pub msd_capacity: Option<usize>,
    /// Optional capacity cap for `order_history` (unbounded when `None`).
    pub order_history_capacity: Option<usize>,
}

/// Hydrated analytics series and retained snapshots produced from an Extended XYZ trajectory.
#[derive(Debug, Clone)]
pub struct HydratedTrajectory {
    pub config: SimulationConfig,
    pub frames: Vec<Arc<ParticleSnapshot>>,
    pub thermo_history: ThermoHistory,
    /// Temperature of the first retained frame (preserved even if `thermo_history` evicts it).
    pub first_temperature: f32,
    /// Last retained step whose pressure excludes interaction virials.
    pub kinetic_only_pressure_through_step: Option<u64>,
    pub msd_tracker: MsdTracker,
    pub order_history: Vec<[f64; 2]>,
    pub first_order: Option<OrderMetrics>,
    pub first_order_complete: bool,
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
    let mut remap = Vec::new();
    for frame in frames {
        let snapshot = &mut frame.snapshot;
        if !previous
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, &snapshot.species_names))
        {
            remap.clear();
            for idx in 0..snapshot.species_names.len().max(1) {
                let sp_name = snapshot.species_names.get(idx).map_or("A", String::as_str);
                let Some(cfg_idx) = names.iter().position(|name| name == sp_name) else {
                    bail!(
                        "Config species mismatch at step {}: trajectory species `{sp_name}` is not defined in `--config` (configured species: {})",
                        snapshot.step, names.join(", ")
                    );
                };
                remap.push(cfg_idx as u32);
            }
            previous = Some(Arc::clone(&snapshot.species_names));
        }
        for ty in &mut snapshot.types {
            let idx = *ty as usize;
            let Some(&mapped) = remap.get(idx) else {
                bail!(
                    "Config species mismatch at step {}: particle type index {idx} exceeds trajectory species table ({} species)",
                    snapshot.step, remap.len()
                );
            };
            *ty = mapped;
        }
        snapshot.species_names = Arc::clone(&names);
        snapshot.species_masses = Arc::clone(&masses);
        snapshot.species_radii = Arc::clone(&radii);
    }
    Ok(())
}

/// Filters parsed Extended XYZ frames to the requested step window, resolves or validates
/// `SimulationConfig`, and hydrates `ThermoHistory`, `MsdTracker`, and `order_history`.
pub fn hydrate_trajectory(
    parsed_frames: Vec<ExtendedXyzFrame>,
    options: &TrajectoryHydrationOptions<'_>,
) -> Result<HydratedTrajectory> {
    if let (Some(start), Some(stop)) = (options.start_step, options.stop_step) {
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

    let mut retained: Vec<ExtendedXyzFrame> = parsed_frames
        .into_iter()
        .filter(|frame| {
            options
                .start_step
                .is_none_or(|start| frame.snapshot.step >= start)
                && options
                    .stop_step
                    .is_none_or(|stop| frame.snapshot.step <= stop)
        })
        .collect();

    if retained.is_empty() {
        let start_label = options
            .start_step
            .map_or_else(|| "*".to_string(), |s| s.to_string());
        let stop_label = options
            .stop_step
            .map_or_else(|| "*".to_string(), |s| s.to_string());
        bail!(
            "No trajectory frames fall within step window [{start_label}..={stop_label}] (available steps: {min_step}..={max_step})"
        );
    }

    let config = match options.config {
        Some(cfg) => {
            align_frames_to_config(&mut retained, cfg)?;
            cfg.clone()
        }
        None => {
            let name = options.name.unwrap_or("trajectory.xyz").to_string();
            config_from_trajectory_frame(&retained[0].snapshot, name)
        }
    };

    let frame_count = retained.len();
    let first_order_complete = retained[0].order_complete;
    let mut frames = Vec::with_capacity(frame_count);
    let mut frame_orders = Vec::with_capacity(frame_count);
    for parsed in retained {
        frames.push(Arc::new(parsed.snapshot));
        frame_orders.push(parsed.order);
    }

    // Hydrate thermodynamic time series with zero virial across all retained frames.
    let thermo_cap = options.thermo_capacity.unwrap_or(frame_count).max(1);
    let mut thermo_history = ThermoHistory::new(thermo_cap);
    let mut first_temperature = 0.0f32;
    for (index, frame) in frames.iter().enumerate() {
        let point = compute_thermo(frame, &config, 0.0);
        if index == 0 {
            first_temperature = point.temperature;
        }
        thermo_history.push(point);
    }
    let kinetic_only_pressure_through_step = thermo_history.latest().map(|p| p.step);

    // Hydrate MSD series from the first retained frame as the reference origin.
    let msd_cap = options.msd_capacity.unwrap_or(frame_count).max(1);
    let mut msd_tracker = MsdTracker::with_capacity(msd_cap);
    msd_tracker.reset(&frames[0]);
    msd_tracker.sample(&frames[0]);
    for frame in &frames[1..] {
        msd_tracker.sample(frame);
    }

    // Seed order_history from embedded per-frame order metrics when present.
    let mut order_history: Vec<[f64; 2]> = Vec::new();
    if frame_orders.iter().any(Option::is_some) {
        for (frame, maybe_ord) in frames.iter().zip(&frame_orders) {
            if let Some(ord) = maybe_ord {
                let value = if frame.is_3d {
                    ord.q6_global
                } else {
                    ord.psi6_global
                } as f64;
                if value.is_finite() && order_history.last().is_none_or(|p| frame.sim_time > p[0]) {
                    order_history.push([frame.sim_time, value]);
                    if let Some(cap) = options.order_history_capacity {
                        if order_history.len() > cap {
                            let excess = order_history.len() - cap;
                            order_history.drain(0..excess);
                        }
                    }
                }
            }
        }
    }

    let first_order = frame_orders.into_iter().next().flatten();

    Ok(HydratedTrajectory {
        config,
        frames,
        thermo_history,
        first_temperature,
        kinetic_only_pressure_through_step,
        msd_tracker,
        order_history,
        first_order,
        first_order_complete,
    })
}

#[cfg(test)]
mod tests;
