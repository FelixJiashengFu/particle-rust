use std::time::{Duration, Instant};

use crate::analytics_worker::{
    AnalyticsJob, AnalyticsJobOptions, AnalyticsWorker, AnalyticsWorkerPoll, TargetedFlags,
};
use crate::app_state::StudioState;
use crate::studio::sim_backend::{AsyncReadbacks, SimulationBackend};
use crate::ui::analytics_tab::heavy_analytics_paused;

use super::AnalyticsController;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeriodicReadbackPlan {
    pub snapshot: bool,
    pub stats: bool,
}

/// What the periodic readback needs this frame: stats only when analytics sample them.
pub fn periodic_readback_plan(
    paused: bool,
    frame_count: u64,
    has_selection: bool,
    elapsed_since_inspect: Duration,
    elapsed_since_analytics: Duration,
    particle_count: usize,
) -> PeriodicReadbackPlan {
    let analytics_interval = if particle_count > 20_000 {
        Duration::from_millis(450)
    } else {
        Duration::from_millis(160)
    };
    let need_inspect_live =
        has_selection && !paused && elapsed_since_inspect >= Duration::from_millis(50);
    let need_periodic_analytics =
        (!paused || frame_count == 2) && elapsed_since_analytics >= analytics_interval;
    PeriodicReadbackPlan {
        snapshot: need_inspect_live || need_periodic_analytics,
        stats: need_periodic_analytics,
    }
}

impl AnalyticsController {
    /// Polls non-blocking GPU readbacks, drains completed background analytics results
    /// (discarding any stale epochs), and flushes debounced slider refreshes.
    pub fn poll_async_readbacks_and_worker(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
    ) {
        let polled = match sim.poll_async_readbacks() {
            Ok(p) => p,
            Err(err) => {
                sim.report_lock_error(state, &err);
                return;
            }
        };
        let current_epoch = polled.sim_epoch;
        self.ingest_async_readbacks(state, polled);

        if self.worker.is_none() {
            let detail = self.worker_fault_detail.clone();
            self.handle_worker_unavailable(state, detail.as_deref());
            return;
        }

        let mut worker_disconnected = false;
        while let Some(poll) = self.worker.as_ref().map(AnalyticsWorker::try_recv) {
            match poll {
                AnalyticsWorkerPoll::Empty => break,
                AnalyticsWorkerPoll::Disconnected => {
                    worker_disconnected = true;
                    break;
                }
                AnalyticsWorkerPoll::JobPanicked(fault) => {
                    if fault.sim_epoch == current_epoch {
                        self.handle_worker_job_panic(state, fault);
                    }
                }
                AnalyticsWorkerPoll::Result(res) => {
                    if res.sim_epoch == current_epoch {
                        self.apply_worker_result(state, sim, *res);
                    }
                }
            }
        }

        if worker_disconnected {
            self.worker = None;
            self.handle_worker_unavailable(state, None);
            return;
        }

        if let Some(targets) = self.distribution_debouncer.poll_ready(Instant::now()) {
            self.dispatch_targeted(state, sim, targets);
        }
    }

    pub(crate) fn ingest_async_readbacks(&mut self, state: &StudioState, polled: AsyncReadbacks) {
        let current_buf_gen = polled.buffer_generation;
        let current_epoch = polled.sim_epoch;
        if self
            .cache
            .materials_pending
            .is_some_and(|epoch| epoch != current_epoch)
        {
            self.cache.materials_pending = None;
        }

        if let Some(lp) = polled.particle {
            if lp.buffer_generation == current_buf_gen
                && Some(lp.orig_id) == state.tool.selected_orig_id
            {
                self.inspected_particle = Some(lp);
            }
        }

        if let Some(raw) = polled.snapshot {
            let stale_step = self
                .last_committed_step
                .is_some_and(|committed| raw.step <= committed);
            if raw.buffer_generation == current_buf_gen && !stale_step {
                self.last_stats = raw.stats;
                if let Some(worker) = self.worker.as_ref().filter(|w| !w.is_disconnected()) {
                    let job_options = AnalyticsJobOptions {
                        order_cutoff: self.cache.rdf_order_cutoff(),
                        ..Self::build_analytics_options(state)
                    };
                    let extra_targets = TargetedFlags {
                        materials: (job_options.analytics_visible
                            && !heavy_analytics_paused(raw.particles.len()))
                        .then_some(state.analytics_sim.materials),
                        ..Default::default()
                    };
                    worker.submit(AnalyticsJob::FullSnapshot {
                        sim_epoch: current_epoch,
                        step: raw.step,
                        sim_time: raw.sim_time,
                        stats: raw.stats,
                        particles: raw.particles,
                        aux: raw.aux,
                        config: state.sim.effective_config().clone(),
                        options: job_options,
                        extra_targets,
                    });
                }
            }
        }
    }

    /// Requests a live single-particle readback for the inspector, if one can be queued.
    pub fn request_particle_readback(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        orig_id: u32,
    ) {
        // Neighbour counts are only computed when a colour mode needs them; the inspector
        // shows them too, so refresh them on demand for the selected particle.
        if let Err(err) = sim.ensure_local_count() {
            sim.report_lock_error(state, &err);
            return;
        }
        match sim.request_particle_readback(orig_id) {
            Ok(true) => self.last_inspect_poll = Instant::now(),
            Ok(false) => {}
            Err(err) => sim.report_lock_error(state, &err),
        }
    }

    /// Non-blocking targeted inspection (20 Hz) and periodic snapshot readback requests,
    /// then completed readbacks and worker results; keeps repainting while work is pending.
    pub fn poll_if_needed(
        &mut self,
        ctx: &egui::Context,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        cur_count: usize,
    ) {
        let elapsed_inspect = self.last_inspect_poll.elapsed();
        // While replaying, the GPU holds a recorded frame: reading it back would feed old
        // data into the live thermo and MSD series, so only worker/readback draining goes on.
        let readback_plan = if Self::is_live(state) {
            periodic_readback_plan(
                state.sim.paused,
                state.timing.frame_count(),
                state.tool.selected_orig_id.is_some(),
                elapsed_inspect,
                self.last_analytics_poll.elapsed(),
                cur_count,
            )
        } else {
            PeriodicReadbackPlan {
                snapshot: false,
                stats: false,
            }
        };
        let worker_active = self.worker.as_ref().is_some_and(|w| !w.is_disconnected());
        let need_periodic_analytics = readback_plan.stats;
        let need_inspect_live = readback_plan.snapshot
            && (!need_periodic_analytics
                || (state.tool.selected_orig_id.is_some()
                    && !state.sim.paused
                    && elapsed_inspect >= Duration::from_millis(50)));
        if need_inspect_live {
            if let Some(oid) = state.tool.selected_orig_id {
                self.request_particle_readback(state, sim, oid);
            }
        }
        if need_periodic_analytics {
            match sim.request_snapshot_readback() {
                Ok(true) => self.last_analytics_poll = Instant::now(),
                Ok(false) => {}
                Err(err) => sim.report_lock_error(state, &err),
            }
        }
        let worker_pending = self
            .worker
            .as_ref()
            .is_some_and(AnalyticsWorker::needs_poll)
            || (worker_active && self.distribution_debouncer.has_pending());
        let async_pending = (!state.runtime.has_gpu_fault() && worker_pending)
            || sim.has_inflight_readbacks().unwrap_or(false);
        if async_pending {
            ctx.request_repaint();
        }
    }
}
