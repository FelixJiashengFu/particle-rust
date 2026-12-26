//! Starts a run from a saved frame instead of a generated configuration.

use std::collections::HashSet;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use hive_analytics::hydrate::align_frames_to_config;
use hive_analytics::{read_extended_xyz_frame, StartFrameProvenance};
use hive_core::{
    draw_thermal_velocities, ensure_valid_config, BoundaryMode, IntegratorMode, ParticleSnapshot,
    RuntimeOverrides, SimulationConfig, ThermostatMode,
};

use crate::cli::{FrameSelector, RunArgs};
use crate::study_bundle::sha256_file;

/// A saved frame that is ready to run.
pub(crate) struct StartFrame {
    pub snapshot: ParticleSnapshot,
    pub provenance: StartFrameProvenance,
    has_box: bool,
    has_velocities: bool,
}

/// The frame that a run continues from, if one was named.
pub(crate) fn start_frame(
    args: &RunArgs,
    cfg: &mut SimulationConfig,
    overrides: &RuntimeOverrides,
) -> Result<Option<StartFrame>> {
    let Some(path) = &args.start_from else {
        return Ok(None);
    };
    refuse_overwriting(path, args.out_xyz.as_deref())?;
    let frame = load_start_frame(path, args.start_frame, cfg, args.seed)?;
    refuse_ignored_overrides(overrides, &frame)?;
    println!(
        "Starting from frame {} (step {}) of {}",
        frame.provenance.frame,
        frame.provenance.step,
        path.display()
    );
    let s = &cfg.simulation;
    if s.integrator == IntegratorMode::VelocityVerlet && s.thermostat == ThermostatMode::NoseHoover
    {
        eprintln!(
            "Warning: a frame does not hold the state of the Nose-Hoover thermostat, which starts anew. To continue the same run, use --checkpoint and --resume."
        );
    }
    Ok(Some(frame))
}

/// The frame decides about these settings, so an override would be recorded without any effect.
fn refuse_ignored_overrides(overrides: &RuntimeOverrides, frame: &StartFrame) -> Result<()> {
    let decided_by_frame = |path: &str| {
        path == "simulation.count"
            || (path.starts_with("particles.") && path.ends_with(".distribution"))
            || (frame.has_box && path.starts_with("simulation.size."))
            || (frame.has_velocities && path == "simulation.initTemperature")
    };
    let ignored = overrides.params.keys().find(|path| decided_by_frame(path));
    ensure!(
        ignored.is_none(),
        "--set {} has no effect together with --start-from, because the frame decides it",
        ignored.map_or("", String::as_str)
    );
    Ok(())
}

/// A new trajectory replaces its file, so it must not be written to the one it continues.
fn refuse_overwriting(start: &Path, output: Option<&Path>) -> Result<()> {
    let same = output.is_some_and(|output| {
        matches!(
            (start.canonicalize(), output.canonicalize()),
            (Ok(a), Ok(b)) if a == b
        )
    });
    ensure!(
        !same,
        "--out-xyz would overwrite {}, the file given to --start-from; choose another name",
        start.display()
    );
    Ok(())
}

/// Reads one frame and adapts `cfg` to it. The particles, the box and the step come from the
/// frame. Interactions, masses and all run settings stay as configured.
fn load_start_frame(
    path: &Path,
    selector: FrameSelector,
    cfg: &mut SimulationConfig,
    seed: u64,
) -> Result<StartFrame> {
    let wanted = match selector {
        FrameSelector::Index(index) => Some(index),
        FrameSelector::Last => None,
    };
    let (count, mut frame) = read_extended_xyz_frame(path, wanted)
        .with_context(|| format!("reading the start frame from {}", path.display()))?;
    let index = selector.resolve(count)?;
    align_frames_to_config(std::slice::from_mut(&mut frame), cfg)?;
    ensure!(
        !frame.has_mixed_boundary,
        "the start frame is periodic in only some directions, which is not supported"
    );
    let (has_box, has_boundary) = (frame.has_box, frame.has_boundary);
    let mut snapshot = frame.snapshot;
    // These columns describe the saved configuration and would go stale with the first step.
    snapshot.cluster_ids = None;
    snapshot.local_counts.fill(0.0);
    let mut ids = HashSet::with_capacity(snapshot.len());
    ensure!(
        snapshot.orig_ids.iter().all(|id| ids.insert(*id)),
        "particle ids repeat in the start frame; remove its `id` column to number the particles anew"
    );

    if !has_boundary {
        snapshot.boundary = cfg.simulation.boundary;
    }
    adopt_geometry(&mut snapshot, has_box, cfg)?;
    ensure_valid_config(cfg)?;

    let has_velocities = frame.has_velocities;
    if !has_velocities {
        let s = &cfg.simulation;
        let dimensions = if s.three_dimensions { 3.0 } else { 2.0 };
        let temperature = s
            .init_temperature
            .unwrap_or(s.target_velocity / dimensions)
            .max(0.0);
        draw_thermal_velocities(&mut snapshot, temperature, seed);
        eprintln!(
            "The start frame has no velocities. Drew them from a Maxwell-Boltzmann distribution at T = {temperature}."
        );
    } else if snapshot.velocities.iter().all(|v| *v == [0.0; 3]) {
        eprintln!(
            "Warning: --start-from specifies zero velocities for every particle. Keeping them at rest. If these are placeholders, remove the velocity property and its columns to draw thermal velocities."
        );
    }
    let provenance = StartFrameProvenance {
        path: path.display().to_string(),
        sha256: sha256_file(path)?,
        frame: index,
        step: snapshot.step,
    };
    Ok(StartFrame {
        snapshot,
        provenance,
        has_box,
        has_velocities,
    })
}

/// Gives the frame and the configuration the same particle count, boundary and box.
fn adopt_geometry(
    snapshot: &mut ParticleSnapshot,
    has_box: bool,
    cfg: &mut SimulationConfig,
) -> Result<()> {
    let s = &mut cfg.simulation;
    ensure!(
        snapshot.is_3d == s.three_dimensions,
        "the start frame and the configuration differ in their number of dimensions"
    );
    let periodic = |mode: BoundaryMode| mode == BoundaryMode::Periodic;
    ensure!(
        periodic(snapshot.boundary) == periodic(s.boundary),
        "the start frame and the configuration disagree about periodic boundaries"
    );
    snapshot.boundary = s.boundary;
    s.count = u32::try_from(snapshot.len()).context("too many particles in the start frame")?;
    s.initial_cell = None;
    s.initial_lattice = false;
    if has_box {
        let [width, height, depth] = snapshot.box_size;
        s.size.width = width;
        s.size.height = height;
        if snapshot.is_3d {
            s.size.depth = depth;
        }
    } else {
        snapshot.box_size = s.size.as_array(s.three_dimensions);
        eprintln!("The start frame has no box. Kept the configured one.");
    }
    // Periodic coordinates are wrapped, but walls would push such particles in with huge forces.
    let axes = if snapshot.is_3d { 3 } else { 2 };
    let inside = |p: &[f32; 3]| {
        let mut edges = p.iter().zip(&snapshot.box_size).take(axes);
        edges.all(|(x, edge)| (-1e-3 * edge..=1.001 * edge).contains(x))
    };
    ensure!(
        periodic(s.boundary) || snapshot.positions.iter().all(inside),
        "particles of the start frame lie outside the walls; coordinates have to run from 0 to the length of the box"
    );
    Ok(())
}
