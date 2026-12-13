use super::backend::SimBackend;
use crate::export_helpers::save_xyz;
use crate::orchestration::rdf_first_shell_cutoff;
use anyhow::Result;
use hive_analytics::{
    compute_order_metrics, compute_thermo, compute_thermo_from_stats, dbscan_clusters,
    ClusterOptions, MsdTracker, ThermoHistory,
};
use hive_core::{ParticleSnapshot, SimulationConfig};
use std::path::Path;
use std::time::Instant;

/// Configuration for the shared headless simulation stepping and sampling loop.
pub(crate) struct HeadlessDriverOptions<'a> {
    pub steps: u64,
    pub thermo_every: Option<u64>,
    pub order_every: Option<u64>,
    pub need_thermo: bool,
    pub need_msd: bool,
    pub record_order_history: bool,
    pub max_heavy_particles: usize,
    pub out_xyz: Option<&'a Path>,
    pub xyz_stride: Option<u64>,
    pub xyz_clusters: Option<&'a ClusterOptions>,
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
    #[cfg(test)]
    pub order_cutoff_refreshes: usize,
    #[cfg(test)]
    pub full_readbacks: usize,
    #[cfg(test)]
    pub stats_only_readbacks: usize,
}

const ORDER_HISTORY_TARGET_SAMPLES: u64 = 64;
const ORDER_CUTOFF_REFRESH_EVERY: usize = 8;

pub(super) fn resolve_thermo_stride(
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

fn resolve_order_stride(
    steps: u64,
    order_every: Option<u64>,
    thermo_stride: Option<u64>,
    record_order_history: bool,
) -> Option<u64> {
    record_order_history.then(|| {
        order_every.filter(|&k| k > 0).unwrap_or_else(|| {
            let min_stride = thermo_stride.unwrap_or(1).max(1);
            let target = (steps / ORDER_HISTORY_TARGET_SAMPLES).max(min_stride);
            // Align default order sampling to thermodynamic ticks so it never triggers
            // extra snapshots or GPU readbacks.
            target.div_ceil(min_stride).saturating_mul(min_stride)
        })
    })
}

pub(super) fn expected_thermo_samples(steps: u64, stride: u64) -> usize {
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
    order_stride: Option<u64>,
    xyz_stride: Option<u64>,
) -> u64 {
    let mut target = steps;
    if let Some(k) = thermo_stride {
        target = target.min(done_steps.saturating_add(k - (done_steps % k)));
    }
    if let Some(k) = order_stride {
        target = target.min(done_steps.saturating_add(k - (done_steps % k)));
    }
    if let Some(k) = xyz_stride {
        target = target.min(done_steps.saturating_add(k - (done_steps % k)));
    }
    target
}

/// Caches the estimated first-shell cutoff across order samples and refreshes it periodically.
pub(super) struct OrderCutoffCache {
    cutoff: Option<f32>,
    samples_taken: usize,
    cutoff_refreshes: usize,
}

impl OrderCutoffCache {
    pub(super) fn new() -> Self {
        Self {
            cutoff: None,
            samples_taken: 0,
            cutoff_refreshes: 0,
        }
    }

    /// Appends the primary order parameter at the snapshot's time, skipping oversized systems.
    pub(super) fn record_sample(
        &mut self,
        history: &mut Vec<[f64; 2]>,
        snap: &ParticleSnapshot,
        max_heavy: usize,
    ) {
        if snap.len() > max_heavy {
            return;
        }
        if self
            .samples_taken
            .is_multiple_of(ORDER_CUTOFF_REFRESH_EVERY)
        {
            self.cutoff = None;
        }
        if self.cutoff.is_none() {
            self.cutoff_refreshes += 1;
        }
        let (primary, cutoff) =
            hive_analytics::order::compute_primary_global_order_with_cutoff(snap, self.cutoff);
        self.cutoff = cutoff;
        self.samples_taken += 1;
        let primary = primary as f64;
        if primary.is_finite() && history.last().is_none_or(|p| snap.sim_time > p[0] + 1e-12) {
            history.push([snap.sim_time, primary]);
        }
    }
}

fn save_xyz_frame(
    path: &Path,
    snap: &ParticleSnapshot,
    cfg: &SimulationConfig,
    clusters: Option<&ClusterOptions>,
    append: bool,
) -> Result<()> {
    if let Some(opts) = clusters {
        let cutoff = rdf_first_shell_cutoff(snap, cfg, None);
        let ord = compute_order_metrics(snap, cutoff);
        let cl = dbscan_clusters(snap, opts);
        save_xyz(path, snap, cfg, Some(&ord), Some(&cl), append)
    } else {
        save_xyz(path, snap, cfg, None, None, append)
    }
}

struct SamplingPlan {
    sample_stride: Option<u64>,
    order_stride: Option<u64>,
    xyz_stride: Option<u64>,
    scalar_fast_path: bool,
    history_cap: usize,
    msd_cap: usize,
}

impl SamplingPlan {
    fn new(cfg: &SimulationConfig, opts: &HeadlessDriverOptions<'_>) -> Self {
        let sample_stride = resolve_thermo_stride(
            opts.steps,
            opts.thermo_every,
            opts.need_thermo || opts.need_msd,
        );
        let order_stride = resolve_order_stride(
            opts.steps,
            opts.order_every,
            sample_stride,
            opts.record_order_history,
        );
        let xyz_stride = opts
            .out_xyz
            .is_some()
            .then_some(opts.xyz_stride)
            .flatten()
            .filter(|k| *k > 0);
        let scalar_fast_path = !opts.need_msd
            && !opts.record_order_history
            && xyz_stride.is_none()
            && cfg.species_count() <= 1;
        let history_cap = if opts.need_thermo {
            sample_stride.map_or(1, |k| expected_thermo_samples(opts.steps, k))
        } else {
            1
        };
        let msd_cap = if opts.need_msd {
            sample_stride.map_or(1, |k| expected_thermo_samples(opts.steps, k))
        } else {
            1
        };
        Self {
            sample_stride,
            order_stride,
            xyz_stride,
            scalar_fast_path,
            history_cap,
            msd_cap,
        }
    }
}

/// Drives a headless CPU or GPU simulation while recording thermodynamics, MSD, order history,
/// and optional periodic Extended XYZ frames.
pub(crate) fn drive_headless_simulation(
    sim: &mut SimBackend<'_>,
    cfg: &SimulationConfig,
    opts: &HeadlessDriverOptions<'_>,
) -> Result<HeadlessDriverOutput> {
    let SamplingPlan {
        sample_stride,
        order_stride,
        xyz_stride,
        scalar_fast_path,
        history_cap,
        msd_cap,
    } = SamplingPlan::new(cfg, opts);
    let mut history = ThermoHistory::new(history_cap);
    let mut msd = MsdTracker::with_capacity(msd_cap);
    let mut order_history: Vec<[f64; 2]> = Vec::new();
    let mut order_cache = OrderCutoffCache::new();
    let mut last_xyz_step: Option<u64> = None;
    #[cfg(test)]
    let mut full_readbacks = 0usize;
    #[cfg(test)]
    let mut stats_only_readbacks = 0usize;
    // At most one readback per tick, even when thermo, order, trajectory and
    // final output are due together. Release intermediate snapshots immediately.
    let mut t0 = Instant::now();
    let mut done_steps = 0u64;
    let (final_snap, final_virial) = loop {
        let finished = done_steps == opts.steps;
        let take_sample = sample_stride.is_some_and(|k| finished || done_steps.is_multiple_of(k));
        let take_order = order_stride.is_some_and(|k| finished || done_steps.is_multiple_of(k));
        let take_xyz = xyz_stride.is_some_and(|k| done_steps.is_multiple_of(k));
        if scalar_fast_path && take_sample && !finished {
            history.push(compute_thermo_from_stats(
                sim.stats()?,
                sim.step_count(),
                sim.sim_time(),
                sim.particle_count(),
                cfg,
            ));
            #[cfg(test)]
            {
                stats_only_readbacks += 1;
            }
        } else if finished || take_sample || take_order || take_xyz {
            let (snap, stats) = sim.snapshot_with_stats()?;
            #[cfg(test)]
            {
                full_readbacks += 1;
            }
            if take_sample && opts.need_thermo {
                history.push(compute_thermo(&snap, cfg, stats.sum_virial));
            }
            if take_sample && opts.need_msd {
                msd.sample(&snap);
            }
            if take_order {
                order_cache.record_sample(&mut order_history, &snap, opts.max_heavy_particles);
            }
            if take_xyz {
                if let Some(xyz_path) = opts.out_xyz {
                    save_xyz_frame(
                        xyz_path,
                        &snap,
                        cfg,
                        opts.xyz_clusters,
                        last_xyz_step.is_some(),
                    )?;
                    last_xyz_step = Some(done_steps);
                }
            }
            if finished {
                break (snap, stats.sum_virial);
            }
        }
        if done_steps == 0 {
            t0 = Instant::now();
        }
        let target_step = next_scheduled_step(
            done_steps,
            opts.steps,
            sample_stride,
            order_stride,
            xyz_stride,
        );
        let chunk = (target_step - done_steps).min(u32::MAX as u64) as u32;
        sim.step(chunk);
        done_steps += chunk as u64;
    };
    let wall_secs = t0.elapsed().as_secs_f64();

    Ok(HeadlessDriverOutput {
        final_snap,
        final_virial,
        history,
        msd,
        order_history,
        wall_secs,
        last_xyz_step,
        #[cfg(test)]
        order_cutoff_refreshes: order_cache.cutoff_refreshes,
        #[cfg(test)]
        full_readbacks,
        #[cfg(test)]
        stats_only_readbacks,
    })
}
