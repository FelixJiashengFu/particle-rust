mod actions;
mod legend;
mod readback;
mod selection;
mod worker;

use std::sync::Arc;
use std::time::Instant;

use hive_analytics::{
    compute_order_metrics, compute_rdf, compute_thermo, compute_velocity_histogram,
};
use hive_core::{IntegratorMode, ParticleSnapshot, ThermostatMode};
use hive_gpu::{GpuStatsOut, InspectedParticle};

use crate::analytics_worker::{AnalyticsWorker, DistributionDebouncer, SLIDER_DEBOUNCE_WINDOW};
use crate::app_state::{RightTab, StudioState};
use crate::choices::ColorModeChoice;
use crate::history::SnapshotHistory;
use crate::ui::analytics_tab::{heavy_analytics_paused, AnalyticsCache};
use crate::ui::dock::{Telemetry, TimelineInfo};
use crate::ui::visuals_tab::LegendRange;

#[cfg(test)]
use readback::{periodic_readback_plan, PeriodicReadbackPlan};
pub use selection::SelectionCounts;

use selection::SelectionCacheKey;
use worker::WorkerFaultNotice;

#[cfg(test)]
use legend::{finite_min_max, legend_range_from_iter};

/// The NVE energy-drift readout measures from the first sample at or after this step.
const ENERGY_REFERENCE_STEP: u64 = 200;

/// Owns cached simulation snapshots, thermo/MSD/RDF/order/DBSCAN analytics, the background
/// analytics worker, the slider debouncer, the live inspected particle, and poll timers.
pub struct AnalyticsController {
    pub cache: AnalyticsCache,
    worker: Option<AnalyticsWorker>,
    worker_fault_notified: Option<WorkerFaultNotice>,
    worker_fault_detail: Option<String>,
    distribution_debouncer: DistributionDebouncer,
    pub cached_snapshot: Option<Arc<ParticleSnapshot>>,
    /// Bumped whenever `cached_snapshot` changes; keys the cached legend range.
    snapshot_gen: u64,
    /// `snapshot_gen` at which visible Analytics distributions were last refreshed.
    last_refreshed_snapshot_gen: u64,
    cached_legend_range: Option<((SelectionCacheKey, ColorModeChoice), LegendRange)>,
    cached_selection_counts: Option<(SelectionCacheKey, SelectionCounts)>,
    /// Latest targeted single-particle GPU readback for the selected particle.
    pub inspected_particle: Option<InspectedParticle>,
    pub last_stats: GpuStatsOut,
    last_analytics_poll: Instant,
    last_inspect_poll: Instant,
    /// Bounded ring buffer of captured frames (live rewind) or a loaded trajectory.
    pub history: SnapshotHistory,
    /// When the replay last advanced a frame (replay plays at ~30 frames per second).
    pub last_replay_tick: Instant,
    /// Temperature of the frame on screen while replaying; the thermo series is not touched.
    pub replay_temperature: Option<f32>,
}

impl AnalyticsController {
    pub fn new(state: &StudioState, snap: ParticleSnapshot, stats: GpuStatsOut) -> Self {
        let snap = Arc::new(snap);
        let mut cache = AnalyticsCache::new();
        populate_initial_analytics(&mut cache, state, &snap, stats);
        let mut history = SnapshotHistory::default();
        history.push(Arc::clone(&snap));
        let (worker, worker_fault_detail) = match AnalyticsWorker::try_new() {
            Ok(worker) => (Some(worker), None),
            Err(err) => {
                let detail = format!("{err:#}");
                log::error!("Failed to spawn background analytics worker: {detail}");
                (None, Some(detail))
            }
        };
        Self {
            cache,
            worker,
            worker_fault_notified: None,
            worker_fault_detail,
            distribution_debouncer: DistributionDebouncer::new(SLIDER_DEBOUNCE_WINDOW),
            cached_snapshot: Some(snap),
            snapshot_gen: 1,
            last_refreshed_snapshot_gen: 1,
            cached_legend_range: None,
            cached_selection_counts: None,
            inspected_particle: None,
            last_stats: stats,
            last_analytics_poll: Instant::now(),
            last_inspect_poll: Instant::now(),
            history,
            last_replay_tick: Instant::now(),
            replay_temperature: None,
        }
    }

    /// Points the worker at `sim_epoch`, using the cached snapshot as the MSD origin.
    pub fn attach_epoch(&self, sim_epoch: u64) {
        if let (Some(worker), Some(snap)) = (&self.worker, &self.cached_snapshot) {
            worker.reset_for_epoch(sim_epoch, Arc::clone(snap));
        }
    }

    /// Fresh analytics for a just-(re)initialised simulation: thermo, MSD origin and velocity
    /// histogram. (The drift readout takes its reference once the start-up has relaxed.)
    /// Stale worker jobs, debounced refreshes and the live inspection are dropped.
    pub fn restart_analytics(
        &mut self,
        state: &StudioState,
        snap: Arc<ParticleSnapshot>,
        stats: GpuStatsOut,
        sim_epoch: u64,
    ) {
        self.inspected_particle = None;
        self.distribution_debouncer.clear();
        populate_initial_analytics(&mut self.cache, state, &snap, stats);
        self.last_stats = stats;
        if self
            .worker
            .as_ref()
            .is_none_or(AnalyticsWorker::is_disconnected)
        {
            match AnalyticsWorker::try_new() {
                Ok(worker) => {
                    self.worker = Some(worker);
                    self.worker_fault_notified = None;
                    self.worker_fault_detail = None;
                }
                Err(err) => {
                    let detail = format!("{err:#}");
                    log::error!("Failed to respawn background analytics worker: {detail}");
                    self.worker = None;
                    self.worker_fault_detail = Some(detail);
                    self.worker_fault_notified = None;
                }
            }
        } else {
            self.worker_fault_notified = None;
            self.worker_fault_detail = None;
        }
        if let Some(worker) = &self.worker {
            worker.reset_for_epoch(sim_epoch, Arc::clone(&snap));
        }
        // A fresh run starts a fresh timeline.
        self.history.clear();
        self.history.push(Arc::clone(&snap));
        self.replay_temperature = None;
        self.set_cached_snapshot(snap);
        self.last_refreshed_snapshot_gen = self.snapshot_gen;
    }

    /// Live frames feed the rewind buffer at its capture stride; frames shown while replaying
    /// never do (they are already in the buffer).
    fn capture_for_history(&mut self, state: &StudioState, snap: &Arc<ParticleSnapshot>) {
        if Self::is_live(state) && self.history.should_capture(snap.step) {
            self.history.push(Arc::clone(snap));
        }
    }

    /// Whether the viewport is showing the live run (not a buffered or loaded frame).
    pub fn is_live(state: &StudioState) -> bool {
        state.sim.is_live()
    }

    /// Replaces the cached snapshot and invalidates everything derived from it.
    pub fn set_cached_snapshot(&mut self, snap: Arc<ParticleSnapshot>) {
        self.cache.active_sim_time = Some(snap.sim_time);
        self.cached_snapshot = Some(snap);
        self.snapshot_gen = self.snapshot_gen.wrapping_add(1);
        self.cached_legend_range = None;
        self.cached_selection_counts = None;
    }

    /// Whether the Analytics inspector tab is currently open and active.
    pub fn is_analytics_visible(state: &StudioState) -> bool {
        state.chrome.panels.inspector.open && state.chrome.right_tab == RightTab::Analytics
    }

    pub fn telemetry(
        &self,
        state: &StudioState,
        step: u64,
        time: f64,
        count: usize,
        selection: SelectionCounts,
    ) -> Telemetry {
        let live = Self::is_live(state);
        let nve = state.sim.effective_config().simulation.integrator
            == IntegratorMode::VelocityVerlet
            && state.sim.effective_config().simulation.thermostat == ThermostatMode::None
            && !state.sim.annealing_enabled;
        Telemetry {
            step,
            time,
            count,
            visible_count: state
                .has_any_selection_filter()
                .then_some(selection.visible),
            temperature: if live {
                self.cache.thermo_history.latest().map(|p| p.temperature)
            } else {
                self.replay_temperature
            },
            energy_drift: if nve && live {
                self.cache.energy_drift()
            } else {
                None
            },
            timeline: TimelineInfo {
                mode: state.sim.playback_mode(),
                frame_index: self.history.cursor(),
                frame_count: self.history.len(),
                bytes_used: self.history.bytes_used(),
                max_bytes: self.history.max_bytes(),
                capture_stride: self.history.stride(),
            },
        }
    }
}

/// Initial analytics for a fresh simulation: thermo, MSD origin, velocity histogram, density
/// and, within the heavy-analytics limit, RDF and (with auto order) order parameters.
fn populate_initial_analytics(
    cache: &mut AnalyticsCache,
    state: &StudioState,
    snap: &ParticleSnapshot,
    stats: GpuStatsOut,
) {
    cache.clear_all();
    cache.active_sim_time = Some(snap.sim_time);
    cache.push_thermo(compute_thermo(
        snap,
        state.sim.effective_config(),
        stats.sum_virial,
    ));
    cache.reset_msd(snap);
    cache.set_velocity_hist(Some(compute_velocity_histogram(
        snap,
        state.analytics.velocity_bins.max(8),
    )));
    cache.n_particles = snap.len();
    cache.set_density(
        snap,
        state.analytics_sim.density_axis,
        state.analytics.density_bins,
    );
    if !heavy_analytics_paused(snap.len()) {
        let rdf = compute_rdf(
            snap,
            state.sim.effective_config(),
            state.analytics_sim.rdf_r_max,
            state.analytics.rdf_bins,
        );
        cache.set_rdf(rdf, snap);
        if state.analytics.auto_order && state.visuals.color_mode != ColorModeChoice::Order {
            let ord = compute_order_metrics(snap, cache.rdf_order_cutoff());
            cache.set_order(ord, snap);
        }
        if let Ok(mat) =
            crate::analytics_worker::analyze_materials(snap, state.analytics_sim.materials)
        {
            cache.materials = Some(mat.morphology);
            cache.mixing = mat.mixing;
            cache.materials_error = None;
        }
    }
}

#[cfg(test)]
mod tests;
