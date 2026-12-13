use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use hive_analytics::{compute_primary_global_order, compute_thermo, MsdTracker, ThermoHistory};
use hive_core::{ParticleSnapshot, SimulationConfig};

use crate::export_helpers::save_xyz;
use crate::orchestration::rdf_first_shell_cutoff;

use super::backend::SimBackend;

/// Configuration for the shared headless simulation stepping and sampling loop.
pub(crate) struct HeadlessDriverOptions<'a> {
    pub steps: u64,
    pub thermo_every: Option<u64>,
    pub need_thermo: bool,
    pub record_order_history: bool,
    pub max_heavy_particles: usize,
    pub out_xyz: Option<&'a Path>,
    pub xyz_stride: Option<u64>,
}

/// Time-series histories and final state collected by [`drive_headless_simulation`].
pub(crate) struct HeadlessDriverOutput {
    pub final_snap: ParticleSnapshot,
    pub final_virial: f32,
    pub history: ThermoHistory,
    pub msd: MsdTracker,
    pub order_history: Vec<[f64; 2]>,
    pub wall_secs: f64,
    pub last_xyz_step: Option<u64>,
}

pub(crate) fn resolve_thermo_stride(
    steps: u64,
    thermo_every: Option<u64>,
    need_thermo: bool,
) -> Option<u64> {
    need_thermo.then(|| {
        thermo_every
            .filter(|&k| k > 0)
            .unwrap_or_else(|| (steps / 400).max(1))
    })
}

pub(crate) fn expected_thermo_samples(steps: u64, stride: u64) -> usize {
    let stride = stride.max(1);
    let interior = steps / stride;
    let final_extra = u64::from(steps > 0 && !steps.is_multiple_of(stride));
    let total = 1u64.saturating_add(interior).saturating_add(final_extra);
    usize::try_from(total).unwrap_or(usize::MAX)
}

fn next_scheduled_step(
    done_steps: u64,
    steps: u64,
    thermo_stride: Option<u64>,
    xyz_stride: Option<u64>,
) -> u64 {
    let mut target = steps;
    if let Some(k) = thermo_stride {
        target = target.min(done_steps.saturating_add(k - (done_steps % k)));
    }
    if let Some(k) = xyz_stride {
        target = target.min(done_steps.saturating_add(k - (done_steps % k)));
    }
    target
}

/// Appends the primary order parameter at the snapshot's time, skipping oversized systems.
fn record_order_sample(
    history: &mut Vec<[f64; 2]>,
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    max_heavy: usize,
) {
    if snap.len() > max_heavy {
        return;
    }
    let cutoff = rdf_first_shell_cutoff(snap, cfg, None);
    let primary = compute_primary_global_order(snap, cutoff) as f64;
    if primary.is_finite() && history.last().is_none_or(|p| snap.sim_time > p[0] + 1e-12) {
        history.push([snap.sim_time, primary]);
    }
}

/// Drives a headless CPU or GPU simulation while recording thermodynamics, MSD, order history,
/// and optional periodic Extended XYZ frames.
pub(crate) fn drive_headless_simulation(
    sim: &mut SimBackend,
    cfg: &SimulationConfig,
    opts: &HeadlessDriverOptions<'_>,
) -> Result<HeadlessDriverOutput> {
    let thermo_stride = resolve_thermo_stride(opts.steps, opts.thermo_every, opts.need_thermo);
    let xyz_stride = opts.out_xyz.is_some().then_some(opts.xyz_stride).flatten();
    let history_cap = thermo_stride.map_or(1, |k| expected_thermo_samples(opts.steps, k));
    let mut history = ThermoHistory::new(history_cap);
    let mut msd = MsdTracker::new();
    let mut order_history: Vec<[f64; 2]> = Vec::new();
    let mut last_xyz_step: Option<u64> = None;

    if thermo_stride.is_some() || xyz_stride.is_some() {
        let snap0 = sim.snapshot()?;
        if thermo_stride.is_some() {
            history.push(compute_thermo(&snap0, cfg, sim.virial()?));
            msd.sample(&snap0);
            if opts.record_order_history {
                record_order_sample(&mut order_history, &snap0, cfg, opts.max_heavy_particles);
            }
        }
        if xyz_stride.is_some() {
            if let Some(xyz_path) = opts.out_xyz {
                save_xyz(xyz_path, &snap0, cfg, None, None, false)?;
                last_xyz_step = Some(0);
            }
        }
    }

    let t0 = Instant::now();
    let mut done_steps = 0u64;
    while done_steps < opts.steps {
        let target_step = next_scheduled_step(done_steps, opts.steps, thermo_stride, xyz_stride);
        let chunk = (target_step - done_steps).min(u32::MAX as u64) as u32;
        sim.step(chunk);
        done_steps += chunk as u64;

        let take_thermo =
            thermo_stride.is_some_and(|k| done_steps.is_multiple_of(k) || done_steps == opts.steps);
        let take_xyz = xyz_stride.is_some_and(|k| done_steps.is_multiple_of(k));
        if take_thermo || take_xyz {
            let snap = sim.snapshot()?;
            if take_thermo {
                history.push(compute_thermo(&snap, cfg, sim.virial()?));
                msd.sample(&snap);
                if opts.record_order_history {
                    record_order_sample(&mut order_history, &snap, cfg, opts.max_heavy_particles);
                }
            }
            if take_xyz {
                if let Some(xyz_path) = opts.out_xyz {
                    save_xyz(xyz_path, &snap, cfg, None, None, last_xyz_step.is_some())?;
                    last_xyz_step = Some(done_steps);
                }
            }
        }
    }

    let final_snap = sim.snapshot()?;
    let final_virial = sim.virial()?;
    let wall_secs = t0.elapsed().as_secs_f64();

    Ok(HeadlessDriverOutput {
        final_snap,
        final_virial,
        history,
        msd,
        order_history,
        wall_secs,
        last_xyz_step,
    })
}
