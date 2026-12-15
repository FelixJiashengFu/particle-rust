//! UI-agnostic trajectory hydration shared between Studio GUI replay and CLI offline trajectory analysis.

use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use hive_core::{
    ensure_valid_config, BoxSize, ParticleDef, ParticleSnapshot, SimSettings, SimulationConfig,
    SpeciesSpec, ThermostatMode,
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

/// Reconciles a user-supplied `SimulationConfig` against the actual geometry and particle
/// count of a trajectory snapshot, adjusting `min_grid_size` if required for grid validation.
pub fn reconcile_config_to_snapshot(
    cfg: &SimulationConfig,
    snapshot: &ParticleSnapshot,
) -> Result<SimulationConfig> {
    let mut reconciled = cfg.clone();
    let is_3d = snapshot.is_3d;
    let width = snapshot.box_size[0].max(1.0);
    let height = snapshot.box_size[1].max(1.0);
    let depth = if is_3d {
        snapshot.box_size[2].max(1.0)
    } else {
        1.0
    };
    reconciled.simulation.count = snapshot.len() as u32;
    reconciled.simulation.three_dimensions = is_3d;
    reconciled.simulation.boundary = snapshot.boundary;
    reconciled.simulation.size.width = width;
    reconciled.simulation.size.height = height;
    reconciled.simulation.size.depth = depth;
    let max_dim = if is_3d {
        width.max(height).max(depth)
    } else {
        width.max(height)
    };
    if ensure_valid_config(&reconciled).is_err() {
        reconciled.simulation.min_grid_size = reconciled
            .simulation
            .min_grid_size
            .max((max_dim / 32.0).max(2.0));
    }
    ensure_valid_config(&reconciled)?;
    Ok(reconciled)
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
    /// Optional 0-based frame index cap within the step-filtered frames.
    /// When set, series hydration and retained frames are truncated through `0..=max_frame_index`.
    pub max_frame_index: Option<usize>,
    /// Optional capacity cap for `ThermoHistory` (defaults to retained frame count).
    pub thermo_capacity: Option<usize>,
    /// Optional capacity cap for `MsdTracker` (defaults to retained frame count).
    pub msd_capacity: Option<usize>,
    /// Optional capacity cap for `order_history` (unbounded when `None`).
    pub order_history_capacity: Option<usize>,
    /// When `Some(max_heavy_particles)`, recompute primary global order for frames lacking
    /// embedded order columns whose particle count is `<= max_heavy_particles`.
    /// When `None`, only embedded per-frame order columns are collected.
    pub fallback_order_max_particles: Option<usize>,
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
    pub last_order: Option<OrderMetrics>,
    pub last_order_complete: bool,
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

    if let Some(max_idx) = options.max_frame_index {
        if max_idx >= retained.len() {
            bail!(
                "Frame index {max_idx} is out of range: trajectory has {} frame(s) (valid indices: 0..={})",
                retained.len(),
                retained.len() - 1
            );
        }
        retained.truncate(max_idx + 1);
    }

    let config = match options.config {
        Some(cfg) => {
            align_frames_to_config(&mut retained, cfg)?;
            let target_snap = &retained[retained.len() - 1].snapshot;
            reconcile_config_to_snapshot(cfg, target_snap)?
        }
        None => {
            let name = options.name.unwrap_or("trajectory.xyz").to_string();
            let target_snap = &retained[retained.len() - 1].snapshot;
            let cfg = config_from_trajectory_frame(target_snap, name);
            ensure_valid_config(&cfg)?;
            cfg
        }
    };

    let frame_count = retained.len();
    let first_order_complete = retained[0].order_complete;
    let last_order_complete = retained[frame_count - 1].order_complete;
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

    // Seed order_history from embedded per-frame order metrics, or optionally recompute
    // primary global order when embedded columns are absent.
    const ORDER_CUTOFF_REFRESH_EVERY: usize = 8;
    let mut order_history: Vec<[f64; 2]> = Vec::new();
    let has_embedded_order = frame_orders.iter().any(Option::is_some);
    if has_embedded_order || options.fallback_order_max_particles.is_some() {
        let mut fallback_cutoff: Option<f32> = None;
        let mut fallback_samples_taken: usize = 0;
        for (frame, maybe_ord) in frames.iter().zip(&frame_orders) {
            let value = if let Some(ord) = maybe_ord {
                let v = if frame.is_3d {
                    ord.q6_global
                } else {
                    ord.psi6_global
                } as f64;
                Some(v)
            } else if let Some(max_heavy) = options.fallback_order_max_particles {
                if frame.len() <= max_heavy {
                    if fallback_samples_taken.is_multiple_of(ORDER_CUTOFF_REFRESH_EVERY) {
                        fallback_cutoff = None;
                    }
                    let (primary, cutoff) = crate::order::compute_primary_global_order_with_cutoff(
                        frame,
                        fallback_cutoff,
                    );
                    fallback_cutoff = cutoff;
                    fallback_samples_taken += 1;
                    Some(primary as f64)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(v) = value {
                if v.is_finite() && order_history.last().is_none_or(|p| frame.sim_time > p[0]) {
                    order_history.push([frame.sim_time, v]);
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

    let last_order = frame_orders.pop().flatten();
    let first_order = if frame_count == 1 {
        last_order.clone()
    } else {
        frame_orders.into_iter().next().flatten()
    };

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
        last_order,
        last_order_complete,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hive_core::{BoundaryMode, IntegratorMode};

    fn make_frame(
        step: u64,
        sim_time: f64,
        boundary: BoundaryMode,
        species: &[&str],
        with_order: bool,
    ) -> ExtendedXyzFrame {
        let n = 8usize;
        let types: Vec<u32> = (0..n).map(|i| (i % species.len()) as u32).collect();
        let positions: Vec<[f32; 3]> = (0..n)
            .map(|i| [i as f32 * 1.5, (i % 3) as f32 * 1.2, 0.0])
            .collect();
        let unwrapped_positions: Vec<[f32; 3]> = positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let drift = step as f32 * (0.05 + 0.01 * i as f32);
                [p[0] + drift, p[1] + drift * 0.5, 0.0]
            })
            .collect();
        let velocities = vec![[0.5 + 0.01 * step as f32, -0.3, 0.0]; n];

        let snapshot = ParticleSnapshot {
            positions,
            velocities,
            forces: vec![[0.0; 3]; n],
            potential_energies: vec![-1.0; n],
            unwrapped_positions,
            types,
            orig_ids: (0..n as u32).collect(),
            local_counts: vec![0.0; n],
            cluster_ids: None,
            step,
            sim_time,
            box_size: [20.0, 20.0, 0.0],
            is_3d: false,
            boundary,
            species_names: species.iter().map(|s| (*s).to_string()).collect(),
            species_masses: vec![1.0; species.len()].into(),
            species_radii: vec![1.2; species.len()].into(),
        };

        let order = with_order.then(|| OrderMetrics {
            psi4_global: 0.3 + 0.001 * step as f32,
            psi6_global: 0.5 + 0.002 * step as f32,
            per_particle_psi4: vec![0.3; n],
            per_particle_psi6: vec![0.5; n],
            ..Default::default()
        });

        ExtendedXyzFrame {
            snapshot,
            order,
            order_complete: with_order,
        }
    }

    #[test]
    fn hydrates_periodic_and_non_periodic_frames_with_fallback_config() {
        for boundary in [BoundaryMode::Periodic, BoundaryMode::SoftWall] {
            let frames: Vec<_> = (0..5)
                .map(|i| make_frame(i * 10, i as f64 * 0.5, boundary, &["A", "B"], true))
                .collect();

            let hydrated = hydrate_trajectory(
                frames,
                &TrajectoryHydrationOptions {
                    name: Some("sample.xyz"),
                    ..Default::default()
                },
            )
            .expect("hydrate trajectory");

            assert_eq!(hydrated.config.name, "sample.xyz");
            assert_eq!(hydrated.config.simulation.boundary, boundary);
            assert_eq!(hydrated.frames.len(), 5);
            assert_eq!(hydrated.thermo_history.len(), 5);
            assert_eq!(hydrated.kinetic_only_pressure_through_step, Some(40));
            assert_eq!(hydrated.msd_tracker.history().len(), 5);
            assert_eq!(hydrated.msd_tracker.origin_time(), 0.0);
            assert_eq!(hydrated.order_history.len(), 5);
            assert!(hydrated.first_order_complete);
            assert!(hydrated.first_order.is_some());
            assert!(
                (hydrated.first_temperature - hydrated.thermo_history.points()[0].temperature)
                    .abs()
                    < 1e-6
            );
        }
    }

    #[test]
    fn filters_step_window_and_rejects_empty_or_inverted_windows() {
        let frames: Vec<_> = (0..5)
            .map(|i| make_frame(i * 10, i as f64 * 0.5, BoundaryMode::Periodic, &["A"], true))
            .collect();

        let hydrated = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                start_step: Some(10),
                stop_step: Some(30),
                ..Default::default()
            },
        )
        .expect("windowed hydration");
        assert_eq!(hydrated.frames.len(), 3);
        assert_eq!(hydrated.frames[0].step, 10);
        assert_eq!(hydrated.frames[2].step, 30);
        assert_eq!(hydrated.kinetic_only_pressure_through_step, Some(30));
        assert_eq!(hydrated.msd_tracker.origin_time(), 0.5);

        let err_inverted = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                start_step: Some(30),
                stop_step: Some(10),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err_inverted.to_string().contains("Invalid step window"));

        let err_empty = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                start_step: Some(100),
                stop_step: Some(200),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err_empty
            .to_string()
            .contains("No trajectory frames fall within step window"));
    }

    #[test]
    fn config_override_remaps_species_order_and_rejects_mismatches() {
        let frames: Vec<_> = (0..3)
            .map(|i| {
                make_frame(
                    i * 10,
                    i as f64 * 0.5,
                    BoundaryMode::SoftWall,
                    &["Guest", "Host"],
                    false,
                )
            })
            .collect();

        let mut cfg = config_from_trajectory_frame(&frames[0].snapshot, "custom.yml".into());
        cfg.simulation.integrator = IntegratorMode::Langevin;
        cfg.simulation.thermostat = ThermostatMode::Langevin;
        cfg.particles = vec![
            SpeciesSpec {
                name: "Host".to_string(),
                def: ParticleDef {
                    mass: 2.5,
                    radius: 1.4,
                    ..ParticleDef::default()
                },
            },
            SpeciesSpec {
                name: "Guest".to_string(),
                def: ParticleDef {
                    mass: 1.5,
                    radius: 1.1,
                    ..ParticleDef::default()
                },
            },
        ];

        let hydrated = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                config: Some(&cfg),
                ..Default::default()
            },
        )
        .expect("config override with reversed species order");

        assert_eq!(
            hydrated.config.simulation.integrator,
            IntegratorMode::Langevin
        );
        assert_eq!(
            hydrated.config.simulation.thermostat,
            ThermostatMode::Langevin
        );
        assert_eq!(
            hydrated.frames[0].species_names.as_ref(),
            vec!["Host".to_string(), "Guest".to_string()]
        );
        assert!(Arc::ptr_eq(
            &hydrated.frames[0].species_names,
            &hydrated.frames[1].species_names
        ));
        assert!(Arc::ptr_eq(
            &hydrated.frames[0].species_masses,
            &hydrated.frames[1].species_masses
        ));
        assert!(Arc::ptr_eq(
            &hydrated.frames[0].species_radii,
            &hydrated.frames[1].species_radii
        ));
        // Particle 0 was Guest (index 0 in trajectory -> index 1 in config).
        assert_eq!(hydrated.frames[0].types[0], 1);
        // Particle 1 was Host (index 1 in trajectory -> index 0 in config).
        assert_eq!(hydrated.frames[0].types[1], 0);
        assert_eq!(hydrated.frames[0].species_masses.as_ref(), vec![2.5, 1.5]);

        // Mismatched species in config must fail with an actionable error.
        let mut bad_cfg = cfg.clone();
        bad_cfg.particles = vec![SpeciesSpec {
            name: "Si".to_string(),
            def: ParticleDef::default(),
        }];
        let err = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                config: Some(&bad_cfg),
                ..Default::default()
            },
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Config species mismatch"), "got: {msg}");
        assert!(msg.contains("Guest"), "got: {msg}");
        assert!(msg.contains("Si"), "got: {msg}");
    }

    #[test]
    fn config_override_reconciles_box_size_and_derived_rdf_cutoff() {
        let mut frames: Vec<_> = (0..3)
            .map(|i| {
                let mut f =
                    make_frame(i * 10, i as f64 * 0.5, BoundaryMode::Periodic, &["A"], true);
                f.snapshot.box_size = [40.0, 40.0, 0.0];
                f
            })
            .collect();
        frames[0].snapshot.box_size = [40.0, 40.0, 0.0];

        // Supply a config with a much larger box (200x200) and mismatched particle count/boundary.
        let mut big_cfg = config_from_trajectory_frame(&frames[0].snapshot, "big.yml".into());
        big_cfg.simulation.count = 500;
        big_cfg.simulation.size = BoxSize {
            width: 200.0,
            height: 200.0,
            depth: 200.0,
        };
        big_cfg.simulation.three_dimensions = true;
        big_cfg.simulation.boundary = BoundaryMode::SoftWall;

        let hydrated = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                config: Some(&big_cfg),
                ..Default::default()
            },
        )
        .expect("reconcile config to 40x40 trajectory");

        assert_eq!(hydrated.config.simulation.count, 8);
        assert!(!hydrated.config.simulation.three_dimensions);
        assert_eq!(hydrated.config.simulation.boundary, BoundaryMode::Periodic);
        assert_eq!(hydrated.config.simulation.size.width, 40.0);
        assert_eq!(hydrated.config.simulation.size.height, 40.0);
        let params = crate::AnalyticsParams::for_config(&hydrated.config);
        assert!(
            (params.rdf_r_max - 18.0).abs() < 1e-6,
            "expected rdf_r_max 18.0 for 40x40 box, got {}",
            params.rdf_r_max
        );
    }

    #[test]
    fn max_frame_index_truncates_series_and_rejects_out_of_range() {
        let frames: Vec<_> = (0..5)
            .map(|i| make_frame(i * 10, i as f64 * 0.5, BoundaryMode::Periodic, &["A"], true))
            .collect();

        // Filter to steps 10..=40 (4 frames: steps 10, 20, 30, 40) and select frame index 1 (step 20).
        let hydrated = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                start_step: Some(10),
                stop_step: Some(40),
                max_frame_index: Some(1),
                ..Default::default()
            },
        )
        .expect("truncated hydration");

        assert_eq!(hydrated.frames.len(), 2);
        assert_eq!(hydrated.frames[0].step, 10);
        assert_eq!(hydrated.frames[1].step, 20);
        assert_eq!(hydrated.thermo_history.len(), 2);
        assert_eq!(hydrated.kinetic_only_pressure_through_step, Some(20));
        assert_eq!(hydrated.msd_tracker.history().len(), 2);
        assert_eq!(hydrated.order_history.len(), 2);
        assert!(hydrated.last_order_complete);
        assert!(hydrated.last_order.is_some());

        // Frame 0 only -> single sample for all series.
        let frame0 = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                max_frame_index: Some(0),
                ..Default::default()
            },
        )
        .expect("frame 0 hydration");
        assert_eq!(frame0.frames.len(), 1);
        assert_eq!(frame0.thermo_history.len(), 1);
        assert_eq!(frame0.kinetic_only_pressure_through_step, Some(0));
        assert_eq!(frame0.msd_tracker.history().len(), 1);
        assert_eq!(frame0.order_history.len(), 1);
        assert!(frame0.first_order.is_some());
        assert!(frame0.last_order.is_some());

        // Out-of-range index fails with frame count in message.
        let err = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                max_frame_index: Some(5),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("5"), "got: {err}");
    }

    #[test]
    fn fallback_order_recomputation_is_opt_in_and_respects_particle_cap() {
        let frames: Vec<_> = (0..3)
            .map(|i| {
                make_frame(
                    i * 10,
                    i as f64 * 0.5,
                    BoundaryMode::Periodic,
                    &["A"],
                    false,
                )
            })
            .collect();

        // Default (Studio replay) does not recompute missing order columns.
        let fast = hydrate_trajectory(frames.clone(), &TrajectoryHydrationOptions::default())
            .expect("fast hydrate");
        assert!(fast.order_history.is_empty());

        // Opt-in fallback recomputes for frames <= cap.
        let recomputed = hydrate_trajectory(
            frames.clone(),
            &TrajectoryHydrationOptions {
                fallback_order_max_particles: Some(100),
                ..Default::default()
            },
        )
        .expect("fallback order hydrate");
        assert_eq!(recomputed.order_history.len(), 3);

        // Cap smaller than particle count (8) skips fallback recomputation.
        let capped = hydrate_trajectory(
            frames,
            &TrajectoryHydrationOptions {
                fallback_order_max_particles: Some(4),
                ..Default::default()
            },
        )
        .expect("capped fallback hydrate");
        assert!(capped.order_history.is_empty());
    }
}
