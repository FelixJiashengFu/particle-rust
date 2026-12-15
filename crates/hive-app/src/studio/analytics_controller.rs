use std::sync::Arc;
use std::time::{Duration, Instant};

use hive_analytics::{
    compute_order_metrics, compute_rdf, compute_thermo, compute_velocity_histogram,
};
use hive_core::{IntegratorMode, ParticleSnapshot, ThermostatMode};
use hive_gpu::{GpuStatsOut, InspectedParticle};

use crate::analytics_worker::{
    AnalyticsJob, AnalyticsJobOptions, AnalyticsWorker, AnalyticsWorkerPoll, DistributionDebouncer,
    TargetedFlags, SLIDER_DEBOUNCE_WINDOW,
};
use crate::ui::i18n::Msg;

use crate::app_state::{RightTab, StudioState};
use crate::choices::ColorModeChoice;
use crate::history::{PlaybackMode, SnapshotHistory};
use crate::studio::io_worker::DialogKind;
use crate::studio::sim_backend::SimulationBackend;
use crate::studio::viewport_controller::ViewportController;
use crate::ui::analytics_tab::{heavy_analytics_paused, AnalyticsAction, AnalyticsCache};
use crate::ui::dock::{Telemetry, TimelineInfo};
use crate::ui::visuals_tab::LegendRange;

/// Cached CPU particle counts derived from `cached_snapshot` without GPU readbacks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SelectionCounts {
    /// Particles visible in the viewport (species, hidden-sites, slab, cluster, scalar-hide).
    pub visible: usize,
    /// Visible particles matching the active linked 2D plot brush (0 when no brush is active).
    pub brushed: usize,
    /// Particles matching the active selection (`visible`, non-dimmed, and matching any plot brush).
    pub selected: usize,
    /// Total particles in the cached snapshot.
    pub total: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SelectionCacheKey {
    snapshot_gen: u64,
    order_gen: u64,
    cluster_gen: u64,
    show_hidden_sites: bool,
    sphere_scale_bits: u32,
    species_visibility_mask: u64,
    scalar_filter_mode: u32,
    scalar_filter_metric: u32,
    scalar_filter_min_bits: u32,
    scalar_filter_max_bits: u32,
    hide_cluster_noise: bool,
    isolate_cluster_id: Option<u32>,
    slab_axis_mask: u32,
    slab_min_bits: [u32; 3],
    slab_max_bits: [u32; 3],
    plot_brush_mode: u32,
    plot_brush_min_bits: u32,
    plot_brush_max_bits: u32,
}

impl SelectionCacheKey {
    fn from_options(
        snapshot_gen: u64,
        order_gen: u64,
        cluster_gen: u64,
        vis: &hive_gpu::VisualOptions,
    ) -> Self {
        Self {
            snapshot_gen,
            order_gen,
            cluster_gen,
            show_hidden_sites: vis.show_hidden_sites,
            sphere_scale_bits: vis.sphere_scale.to_bits(),
            species_visibility_mask: vis.species_visibility_mask,
            scalar_filter_mode: vis.scalar_filter_mode.as_u32(),
            scalar_filter_metric: vis.scalar_filter_metric.as_u32(),
            scalar_filter_min_bits: vis.scalar_filter_min.to_bits(),
            scalar_filter_max_bits: vis.scalar_filter_max.to_bits(),
            hide_cluster_noise: vis.hide_cluster_noise,
            isolate_cluster_id: vis.isolate_cluster_id,
            slab_axis_mask: vis.slab_axis_mask,
            slab_min_bits: vis.slab_min.map(f32::to_bits),
            slab_max_bits: vis.slab_max.map(f32::to_bits),
            plot_brush_mode: vis.plot_brush_mode.as_u32(),
            plot_brush_min_bits: vis.plot_brush_min.to_bits(),
            plot_brush_max_bits: vis.plot_brush_max.to_bits(),
        }
    }
}

/// The NVE energy-drift readout measures from the first sample at or after this step.
const ENERGY_REFERENCE_STEP: u64 = 200;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerFaultNotice {
    JobPanicked,
    Unavailable,
}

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

    fn unavailable_message(&self, state: &StudioState) -> String {
        let prefix = state
            .chrome
            .lang
            .tr(Msg::AnalyticsWorkerUnavailableResetToRetry);
        match self.worker_fault_detail.as_deref() {
            Some(detail) if !detail.is_empty() => format!("{prefix} ({detail})"),
            _ => prefix.to_string(),
        }
    }

    /// Emits a localized error toast and logs once per fault incident so repeated faults
    /// never flood the status banner every frame.
    fn report_worker_fault(
        &mut self,
        state: &mut StudioState,
        detail: Option<&str>,
        unavailable: bool,
    ) {
        let notice = if unavailable {
            WorkerFaultNotice::Unavailable
        } else {
            WorkerFaultNotice::JobPanicked
        };
        if self.worker_fault_notified == Some(notice) {
            return;
        }
        self.worker_fault_notified = Some(notice);
        let msg = if unavailable {
            let prefix = state
                .chrome
                .lang
                .tr(Msg::AnalyticsWorkerUnavailableResetToRetry);
            match detail.filter(|s| !s.is_empty()) {
                Some(d) => format!("{prefix} ({d})"),
                None => prefix.to_string(),
            }
        } else {
            let prefix = state.chrome.lang.tr(Msg::AnalyticsWorkerJobFailed);
            match detail.filter(|s| !s.is_empty()) {
                Some(d) => format!("{prefix}: {d}"),
                None => prefix.to_string(),
            }
        };
        log::error!("Background analytics worker fault: {msg}");
        state.set_status(msg, true);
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
        state.sim.playback_mode == PlaybackMode::Live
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

    /// Dispatches a step/scrub refresh and records `last_refreshed_snapshot_gen` when
    /// `RightTab::Analytics` is visible and the worker job was submitted.
    pub fn dispatch_step_refresh(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        targets: TargetedFlags,
    ) -> bool {
        let submitted = self.try_submit_targeted(state, sim, targets).is_some();
        if submitted && Self::is_analytics_visible(state) {
            self.last_refreshed_snapshot_gen = self.snapshot_gen;
        }
        submitted
    }

    /// Dispatches `step_refresh_targets` for the cached snapshot when `RightTab::Analytics`
    /// is visible and `snapshot_gen` has advanced since the last refresh.
    pub fn refresh_if_stale(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
    ) -> bool {
        if !Self::is_analytics_visible(state)
            || self.last_refreshed_snapshot_gen == self.snapshot_gen
        {
            return false;
        }
        let Some(n_particles) = self.cached_snapshot.as_ref().map(|s| s.len()) else {
            return false;
        };
        let targets = Self::step_refresh_targets(state, n_particles);
        self.dispatch_step_refresh(state, sim, targets)
    }

    /// Cached CPU particle counts (`visible`, `brushed`, `selected`, `total`) computed from
    /// `cached_snapshot` keyed by snapshot, order, cluster, filter, slab, and brush state.
    pub fn selection_counts(&mut self, state: &StudioState) -> SelectionCounts {
        let vis = ViewportController::build_visual_options_for_state(
            state,
            1.0,
            None,
            self.cache.clusters.as_ref(),
        );
        let key = SelectionCacheKey::from_options(
            self.snapshot_gen,
            self.cache.order_gen,
            self.cache.cluster_gen,
            &vis,
        );
        if let Some((cached_key, counts)) = self.cached_selection_counts {
            if cached_key == key {
                return counts;
            }
        }
        let Some(snap) = &self.cached_snapshot else {
            return SelectionCounts::default();
        };
        let clusters_by_orig_id = self
            .cache
            .clusters
            .as_ref()
            .map(|c| c.assignments_by_orig_id.as_slice());
        let order_by_orig_id = &self.cache.order_by_orig_id;
        let has_brush = vis.plot_brush_mode != hive_gpu::PlotBrushMode::None;

        let mut visible = 0usize;
        let mut brushed = 0usize;
        let mut selected = 0usize;
        for idx in 0..snap.len() {
            let order_val = snap
                .orig_ids
                .get(idx)
                .and_then(|&oid| order_by_orig_id.get(oid as usize).copied());
            if vis.is_particle_visible_with_clusters(snap, idx, order_val, clusters_by_orig_id) {
                visible += 1;
                if has_brush && vis.matches_plot_brush(snap, idx, clusters_by_orig_id) {
                    brushed += 1;
                }
                if vis.matches_active_selection(snap, idx, order_val, clusters_by_orig_id) {
                    selected += 1;
                }
            }
        }
        let counts = SelectionCounts {
            visible,
            brushed,
            selected,
            total: snap.len(),
        };
        self.cached_selection_counts = Some((key, counts));
        counts
    }

    /// The live data range of the current colour mode over visible particles only, cached per
    /// snapshot, order, cluster, filter, slab, brush, and colour mode.
    pub fn legend_range(&mut self, state: &StudioState) -> LegendRange {
        let v = &state.filters;
        let mode = state.visuals.color_mode;
        match mode {
            ColorModeChoice::Type => return LegendRange::Species,
            ColorModeChoice::Cluster => return LegendRange::Discrete,
            _ => {}
        }
        if v.range_lock {
            return LegendRange::Locked(v.range_min, v.range_max);
        }
        let vis = ViewportController::build_visual_options_for_state(
            state,
            1.0,
            None,
            self.cache.clusters.as_ref(),
        );
        let sel_key = SelectionCacheKey::from_options(
            self.snapshot_gen,
            self.cache.order_gen,
            self.cache.cluster_gen,
            &vis,
        );
        let key = (sel_key, mode);
        if let Some((cached_key, cached_range)) = self.cached_legend_range {
            if cached_key == key {
                return cached_range;
            }
        }
        let Some(snap) = &self.cached_snapshot else {
            return LegendRange::Unknown;
        };
        if mode == ColorModeChoice::Order && self.cache.order.is_none() {
            return LegendRange::Unknown;
        }
        let clusters_by_orig_id = self
            .cache
            .clusters
            .as_ref()
            .map(|c| c.assignments_by_orig_id.as_slice());
        let order_by_orig_id = &self.cache.order_by_orig_id;
        let mag = |a: [f32; 3]| (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();

        let mut visible_count = 0usize;
        let visible_vals = (0..snap.len()).filter_map(|idx| {
            let order_val = snap
                .orig_ids
                .get(idx)
                .and_then(|&oid| order_by_orig_id.get(oid as usize).copied());
            if !vis.is_particle_visible_with_clusters(snap, idx, order_val, clusters_by_orig_id) {
                return None;
            }
            visible_count += 1;
            let val = match mode {
                ColorModeChoice::Type | ColorModeChoice::Cluster => 0.0,
                ColorModeChoice::Speed => {
                    mag(snap.velocities.get(idx).copied().unwrap_or([0.0; 3]))
                }
                ColorModeChoice::Force => mag(snap.forces.get(idx).copied().unwrap_or([0.0; 3])),
                ColorModeChoice::Energy => snap.potential_energies.get(idx).copied().unwrap_or(0.0),
                ColorModeChoice::Neighbors => snap.local_counts.get(idx).copied().unwrap_or(0.0),
                ColorModeChoice::Order => order_val.unwrap_or(0.0),
            };
            Some(val)
        });
        let mut range = legend_range_from_iter(mode, visible_vals);
        if visible_count == 0 && !snap.is_empty() {
            range = LegendRange::Auto(0.0, 1.0);
        }
        self.cached_legend_range = Some((key, range));
        range
    }

    fn build_analytics_options(state: &StudioState) -> AnalyticsJobOptions {
        let analytics_visible = Self::is_analytics_visible(state);
        let need_order_filter = state.filters.scalar_filter_mode != hive_gpu::ScalarFilterMode::Off
            && state.filters.scalar_filter_metric == ColorModeChoice::Order;
        let need_order = (state.analytics.auto_order && analytics_visible)
            || state.visuals.color_mode == ColorModeChoice::Order
            || need_order_filter
            || state.tool.selected_orig_id.is_some();
        AnalyticsJobOptions {
            analytics_visible,
            velocity_bins: state.analytics.velocity_bins.max(8),
            rdf_r_max: state.analytics_sim.rdf_r_max,
            rdf_bins: state.analytics.rdf_bins,
            density_axis: state.analytics_sim.density_axis,
            density_bins: state.analytics.density_bins,
            need_order,
            dbscan_auto: state.analytics_sim.dbscan_auto,
            dbscan_species: state.analytics_sim.dbscan_species,
            dbscan_radius: state.analytics_sim.dbscan_radius,
            dbscan_min_points: state.analytics_sim.dbscan_min_points,
            order_cutoff: None,
        }
    }

    fn current_epoch(state: &mut StudioState, sim: &dyn SimulationBackend) -> Option<u64> {
        match sim.sim_epoch() {
            Ok(epoch) => Some(epoch),
            Err(err) => {
                sim.report_lock_error(state, &err);
                None
            }
        }
    }

    /// Targeted recomputation on the cached snapshot (slider, buttons, colour mode switch).
    pub fn dispatch_targeted(
        &self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        targets: TargetedFlags,
    ) {
        self.try_submit_targeted(state, sim, targets);
    }

    fn try_submit_targeted(
        &self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        targets: TargetedFlags,
    ) -> Option<u64> {
        if targets.is_empty() {
            return None;
        }
        let worker = self.worker.as_ref().filter(|w| !w.is_disconnected())?;
        let snapshot = self.cached_snapshot.clone()?;
        let sim_epoch = Self::current_epoch(state, sim)?;
        worker.submit(AnalyticsJob::Targeted {
            sim_epoch,
            snapshot,
            config: state.sim.effective_config.clone(),
            options: AnalyticsJobOptions {
                order_cutoff: self.cache.rdf_order_cutoff(),
                ..Self::build_analytics_options(state)
            },
            targets,
        });
        Some(sim_epoch)
    }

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
            if raw.buffer_generation == current_buf_gen {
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
                        config: state.sim.effective_config.clone(),
                        options: job_options,
                        extra_targets,
                    });
                }
            }
        }

        if self.worker.is_none() {
            if self.cache.materials_pending.is_some() {
                self.cache.materials_pending = None;
                self.cache.materials_error = Some(self.unavailable_message(state));
            }
            self.distribution_debouncer.clear();
            let detail = self.worker_fault_detail.clone();
            self.report_worker_fault(state, detail.as_deref(), true);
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
                    if fault.sim_epoch != current_epoch {
                        continue;
                    }
                    if fault.materials_requested {
                        self.cache.materials_pending = None;
                        let prefix = state.chrome.lang.tr(Msg::AnalyticsWorkerJobFailed);
                        self.cache.materials_error =
                            Some(format!("{prefix}: {}", fault.panic_summary));
                    }
                    self.report_worker_fault(state, Some(&fault.panic_summary), false);
                }
                AnalyticsWorkerPoll::Result(res) => {
                    let res = *res;
                    if res.sim_epoch != current_epoch {
                        continue;
                    }
                    if let Some(snap) = res.snapshot {
                        self.capture_for_history(state, &snap);
                        self.set_cached_snapshot(snap);
                        if res.velocity_hist.is_some() || res.density.is_some() {
                            self.last_refreshed_snapshot_gen = self.snapshot_gen;
                        }
                    }
                    if let Some((point, step, n_particles)) = res.thermo {
                        // Random starts overlap and relax violently (forces are clipped, so energy is not
                        // conserved then): the NVE drift is measured from the first sample after that.
                        if self.cache.energy_reference.is_none() && step >= ENERGY_REFERENCE_STEP {
                            self.cache.energy_reference = Some(point.total_energy as f64);
                        }
                        self.cache.push_thermo(point);
                        self.cache.last_sample_step = step;
                        self.cache.n_particles = n_particles;
                    }
                    if let Some(msd_pt) = res.msd_point {
                        self.cache.push_msd_sample(msd_pt);
                    }
                    if let Some(vh) = res.velocity_hist {
                        self.cache.set_velocity_hist(Some(vh));
                    }
                    if let Some(bundle) = res.rdf {
                        self.cache
                            .set_rdf_precomputed(bundle.rdf, bundle.shells, bundle.structure);
                    }
                    if let Some(materials) = res.materials {
                        self.cache.materials_pending = None;
                        match materials {
                            Ok(result) => {
                                self.cache.materials = Some(result.morphology);
                                self.cache.mixing = result.mixing;
                                self.cache.materials_error = None;
                            }
                            Err(error) => {
                                self.cache.materials = None;
                                self.cache.mixing = None;
                                self.cache.materials_error = Some(error);
                            }
                        }
                    }
                    if let Some(density) = res.density {
                        self.cache.set_density_profile(density);
                    }
                    let still_current =
                        || sim.sim_epoch().is_ok_and(|epoch| epoch == res.sim_epoch);
                    if let Some(ord_res) = res.order {
                        if still_current() {
                            if let Err(err) = sim.upload_order_params(&ord_res.primary_by_orig_id) {
                                sim.report_lock_error(state, &err);
                            }
                        }
                        self.cache.set_order_precomputed(
                            ord_res.order,
                            ord_res.orig_ids,
                            ord_res.sim_time,
                            ord_res.is_3d,
                            Self::is_live(state),
                        );
                    }
                    if let Some(clusters) = res.clusters {
                        if still_current() {
                            if let Err(err) = sim.upload_clusters(&clusters.assignments_by_orig_id)
                            {
                                sim.report_lock_error(state, &err);
                            }
                        }
                        self.cache.set_clusters(Some(clusters));
                    }
                }
            }
        }

        if worker_disconnected {
            self.worker = None;
            self.cache.materials_pending = None;
            self.cache.materials_error = Some(self.unavailable_message(state));
            self.distribution_debouncer.clear();
            self.report_worker_fault(state, None, true);
            return;
        }

        if let Some(targets) = self.distribution_debouncer.poll_ready(Instant::now()) {
            self.dispatch_targeted(state, sim, targets);
        }
    }

    /// Order and cluster colouring need their data computed asynchronously on the worker.
    pub fn on_color_mode_changed(&mut self, state: &mut StudioState, sim: &dyn SimulationBackend) {
        match state.visuals.color_mode {
            ColorModeChoice::Order => self.dispatch_targeted(
                state,
                sim,
                TargetedFlags {
                    order: true,
                    ..Default::default()
                },
            ),
            ColorModeChoice::Cluster => self.dispatch_targeted(
                state,
                sim,
                Self::cluster_color_targets(self.cached_snapshot.as_ref().map_or(0, |s| s.len())),
            ),
            _ => {}
        }
    }

    /// Color refreshes are automatic; explicit Calculate remains unrestricted.
    pub fn cluster_color_targets(n_particles: usize) -> TargetedFlags {
        TargetedFlags {
            clusters: !heavy_analytics_paused(n_particles),
            ..Default::default()
        }
    }

    /// Dispatches background cluster and/or order computation when a user enables those filters.
    pub fn on_filter_analytics_needed(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        need_clusters: bool,
        need_order: bool,
    ) {
        let n_particles = self.cached_snapshot.as_ref().map_or(0, |s| s.len());
        let targets = TargetedFlags {
            clusters: need_clusters && !heavy_analytics_paused(n_particles),
            order: need_order,
            ..Default::default()
        };
        if !targets.is_empty() {
            self.dispatch_targeted(state, sim, targets);
        }
    }

    /// Handles an analytics UI action. Returns the export dialog the user asked for, if any
    /// and if there is data to export.
    pub fn handle_analytics_action(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        action: AnalyticsAction,
    ) -> Option<DialogKind> {
        match action {
            AnalyticsAction::None | AnalyticsAction::SeekTime(_) => {}
            AnalyticsAction::ClearThermo => {
                self.cache.clear_thermo();
            }
            AnalyticsAction::RefreshDistribution { target, debounced } => {
                let materials = Some(state.analytics_sim.materials);
                if debounced {
                    self.distribution_debouncer
                        .schedule(target, materials, Instant::now());
                } else {
                    let targets = self.distribution_debouncer.flush_now(target, materials);
                    self.dispatch_targeted(state, sim, targets);
                }
            }
            AnalyticsAction::ResetMsd => {
                if let Some(snap) = self.cached_snapshot.clone() {
                    if let Some(epoch) = Self::current_epoch(state, sim) {
                        self.cache.reset_msd(&snap);
                        if let Some(worker) = &self.worker {
                            worker.reset_msd(epoch, snap);
                        }
                    }
                }
            }
            AnalyticsAction::ComputeOrder => self.dispatch_targeted(
                state,
                sim,
                TargetedFlags {
                    order: true,
                    ..Default::default()
                },
            ),
            AnalyticsAction::ComputeClusters => self.dispatch_targeted(
                state,
                sim,
                TargetedFlags {
                    clusters: true,
                    ..Default::default()
                },
            ),
            AnalyticsAction::ComputeMaterials => {
                if self.cache.materials_pending.is_none() {
                    self.cache.materials_error = None;
                    if self
                        .worker
                        .as_ref()
                        .is_none_or(AnalyticsWorker::is_disconnected)
                    {
                        self.cache.materials_error = Some(self.unavailable_message(state));
                        let detail = self.worker_fault_detail.clone();
                        self.report_worker_fault(state, detail.as_deref(), true);
                    } else {
                        self.cache.materials_pending = self.try_submit_targeted(
                            state,
                            sim,
                            TargetedFlags {
                                materials: Some(state.analytics_sim.materials),
                                ..Default::default()
                            },
                        );
                        if self.cache.materials_pending.is_none() {
                            self.cache.materials_error = Some(
                                state
                                    .chrome
                                    .lang
                                    .tr(Msg::WaitingForAParticleSnapshot)
                                    .to_string(),
                            );
                        }
                    }
                }
            }
            AnalyticsAction::SaveMaterialsCsv => {
                return self
                    .cache
                    .materials
                    .as_ref()
                    .filter(|r| r.options == state.analytics_sim.materials)
                    .map(|_| DialogKind::ExportMaterialsCsv);
            }
            AnalyticsAction::SaveClustersCsv => {
                return self
                    .cache
                    .clusters
                    .is_some()
                    .then_some(DialogKind::ExportClustersCsv);
            }
            AnalyticsAction::SaveThermoCsv => {
                return (!self.cache.thermo_history.is_empty()).then_some(DialogKind::ExportCsv);
            }
            AnalyticsAction::SaveSpeedsCsv => {
                return self
                    .cache
                    .velocity_hist
                    .is_some()
                    .then_some(DialogKind::ExportSpeedsCsv);
            }
            AnalyticsAction::SaveRdfCsv => {
                return self.cache.rdf.is_some().then_some(DialogKind::ExportRdfCsv);
            }
            AnalyticsAction::SaveMsdCsv => {
                return (!self.cache.msd_tracker.history().is_empty())
                    .then_some(DialogKind::ExportMsdCsv);
            }
            AnalyticsAction::SaveOrderHistoryCsv => {
                return (!self.cache.order_history.is_empty())
                    .then_some(DialogKind::ExportOrderHistoryCsv);
            }
            AnalyticsAction::SaveStructureFactorCsv => {
                return self
                    .cache
                    .structure
                    .is_some()
                    .then_some(DialogKind::ExportStructureFactorCsv);
            }
            AnalyticsAction::SaveDensityProfileCsv => {
                return self
                    .cache
                    .density
                    .is_some()
                    .then_some(DialogKind::ExportDensityProfileCsv);
            }
        }
        None
    }

    /// What a single (paused) step refreshes: distributions, materials, and order / auto-DBSCAN
    /// when shown, with RDF, order, auto-DBSCAN, and materials skipped above the heavy-analytics limit.
    pub fn step_refresh_targets(state: &StudioState, n_particles: usize) -> TargetedFlags {
        let options = Self::build_analytics_options(state);
        let within_limit = !heavy_analytics_paused(n_particles);
        let cluster_filter_active =
            state.filters.hide_cluster_noise || state.filters.isolate_cluster_id.is_some();
        TargetedFlags {
            velocity: options.analytics_visible,
            rdf: options.analytics_visible && within_limit,
            density: options.analytics_visible,
            order: options.need_order && within_limit,
            clusters: ((options.dbscan_auto && options.analytics_visible) || cluster_filter_active)
                && within_limit,
            materials: (options.analytics_visible && within_limit)
                .then_some(state.analytics_sim.materials),
        }
    }

    /// What picking a particle refreshes: order and auto-DBSCAN clusters (within the limit),
    /// when missing or stale for the cached snapshot (always stale while paused).
    pub fn picked_targets(&self, state: &StudioState) -> TargetedFlags {
        let Some(snap) = &self.cached_snapshot else {
            return TargetedFlags::default();
        };
        let within_limit = !heavy_analytics_paused(snap.len());
        let stale = state.sim.paused
            || self.cache.last_sample_step != snap.step
            || self.cache.order_orig_ids != snap.orig_ids;
        TargetedFlags {
            order: within_limit && (self.cache.order.is_none() || stale),
            clusters: state.analytics_sim.dbscan_auto
                && within_limit
                && (self.cache.clusters.is_none() || stale),
            ..Default::default()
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
                state.timing.frame_count,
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
        let async_pending = (!state.runtime.gpu_fault && worker_pending)
            || sim.has_inflight_readbacks().unwrap_or(false);
        if async_pending {
            ctx.request_repaint();
        }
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
        let nve = state.sim.effective_config.simulation.integrator
            == IntegratorMode::VelocityVerlet
            && state.sim.effective_config.simulation.thermostat == ThermostatMode::None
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
                mode: state.sim.playback_mode,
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
        &state.sim.effective_config,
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
            &state.sim.effective_config,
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

/// Folds finite `(min, max)` directly over an iterator without intermediate allocations.
fn finite_min_max(values: impl IntoIterator<Item = f32>) -> Option<(f32, f32)> {
    let (lo, hi) = values
        .into_iter()
        .filter(|x| x.is_finite())
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x), hi.max(x))
        });
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

fn legend_range_from_iter(
    mode: ColorModeChoice,
    values: impl IntoIterator<Item = f32>,
) -> LegendRange {
    let Some((lo, hi)) = finite_min_max(values) else {
        return LegendRange::Unknown;
    };
    // The shader keeps order parameters on 0..1 when they fit in it.
    if mode == ColorModeChoice::Order && lo >= 0.0 && hi <= 1.0 {
        return LegendRange::Auto(0.0, 1.0);
    }
    LegendRange::Auto(lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::sim_backend::mock::MockSimBackend;
    use crate::ui::i18n::UiLang;
    use hive_core::builtin_presets;

    #[test]
    fn initial_analytics_populate_rdf_and_order_within_limit_and_skip_above() {
        use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.analytics.auto_order = true;
        state.visuals.color_mode = ColorModeChoice::Speed;

        let small = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 25, 0);
        let ctrl = AnalyticsController::new(&state, small, GpuStatsOut::default());
        assert!(ctrl.cache.rdf.is_some());
        assert!(ctrl.cache.order.is_some());

        let large = MockSimBackend::snapshot_for_config(
            &state.sim.effective_config,
            HEAVY_ANALYTICS_LIMIT + 1,
            0,
        );
        let ctrl = AnalyticsController::new(&state, large, GpuStatsOut::default());
        assert_eq!(ctrl.cache.n_particles, HEAVY_ANALYTICS_LIMIT + 1);
        assert!(
            ctrl.cache.rdf.is_none(),
            "automatic RDF is skipped above the limit"
        );
        assert!(
            ctrl.cache.order.is_none(),
            "automatic order is skipped above the limit"
        );
    }

    #[test]
    fn step_and_pick_refresh_targets_respect_visibility_and_limit() {
        use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.chrome.panels.inspector.open = true;
        state.chrome.right_tab = RightTab::Analytics;
        state.analytics.auto_order = true;
        state.analytics_sim.dbscan_auto = true;

        let t = AnalyticsController::step_refresh_targets(&state, 25);
        assert!(t.velocity && t.rdf && t.density && t.order && t.clusters);
        let t = AnalyticsController::step_refresh_targets(&state, HEAVY_ANALYTICS_LIMIT + 1);
        assert!(t.velocity && t.density);
        assert!(!t.rdf && !t.order && !t.clusters);

        state.sim.paused = true;
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 25, 5);
        let ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let t = ctrl.picked_targets(&state);
        assert!(
            t.order && t.clusters,
            "paused picking refreshes order and clusters"
        );

        let large_snap = MockSimBackend::snapshot_for_config(
            &state.sim.effective_config,
            HEAVY_ANALYTICS_LIMIT + 1,
            5,
        );
        let large_ctrl = AnalyticsController::new(&state, large_snap, GpuStatsOut::default());
        let t = large_ctrl.picked_targets(&state);
        assert!(
            !t.order && !t.clusters,
            "picking above heavy analytics limit must skip order and auto-DBSCAN clusters"
        );
    }

    #[test]
    fn live_frames_are_captured_at_the_stride_and_replayed_frames_never_are() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let cfg = state.sim.effective_config.clone();
        let first = MockSimBackend::snapshot_for_config(&cfg, 12, 0);
        let mut ctrl = AnalyticsController::new(&state, first, GpuStatsOut::default());
        let stride = ctrl.history.stride();
        assert_eq!(ctrl.history.len(), 1, "the initial frame is buffered");

        ctrl.capture_for_history(
            &state,
            &Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, stride - 1)),
        );
        assert_eq!(ctrl.history.len(), 1, "inside the stride: skipped");

        let captured = Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, stride));
        ctrl.capture_for_history(&state, &captured);
        assert_eq!(ctrl.history.len(), 2);
        assert_eq!(ctrl.history.last_step(), Some(stride));
        assert!(Arc::ptr_eq(&ctrl.history.current().unwrap(), &captured));

        state.sim.playback_mode = PlaybackMode::Replay;
        ctrl.capture_for_history(
            &state,
            &Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, stride * 5)),
        );
        assert_eq!(ctrl.history.len(), 2, "replayed frames are not re-captured");
    }

    #[test]
    fn restart_analytics_starts_a_fresh_timeline() {
        let preset = &builtin_presets()[0];
        let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let cfg = state.sim.effective_config.clone();
        let mut ctrl = AnalyticsController::new(
            &state,
            MockSimBackend::snapshot_for_config(&cfg, 12, 0),
            GpuStatsOut::default(),
        );
        ctrl.history
            .push(Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, 50)));
        ctrl.replay_temperature = Some(1.0);
        assert_eq!(ctrl.history.len(), 2);

        let restarted = Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, 0));
        ctrl.restart_analytics(&state, Arc::clone(&restarted), GpuStatsOut::default(), 2);

        assert_eq!(ctrl.history.len(), 1);
        assert_eq!(ctrl.history.cursor(), 0);
        assert!(ctrl.replay_temperature.is_none());
        assert!(Arc::ptr_eq(&ctrl.history.current().unwrap(), &restarted));
        assert!(Arc::ptr_eq(
            ctrl.cached_snapshot.as_ref().unwrap(),
            &restarted
        ));
    }

    #[test]
    fn telemetry_reports_the_timeline_and_replay_temperature() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let cfg = state.sim.effective_config.clone();
        let mut ctrl = AnalyticsController::new(
            &state,
            MockSimBackend::snapshot_for_config(&cfg, 12, 0),
            GpuStatsOut::default(),
        );
        ctrl.history
            .push(Arc::new(MockSimBackend::snapshot_for_config(&cfg, 12, 50)));
        let live = ctrl.telemetry(&state, 50, 0.1, 12, SelectionCounts::default());
        assert_eq!(live.timeline.mode, PlaybackMode::Live);
        assert_eq!(live.timeline.frame_count, 2);
        assert_eq!(live.timeline.frame_index, 1);
        assert!(live.timeline.bytes_used > 0);

        state.sim.playback_mode = PlaybackMode::Replay;
        ctrl.replay_temperature = Some(0.75);
        let replay = ctrl.telemetry(&state, 50, 0.1, 12, SelectionCounts::default());
        assert_eq!(replay.timeline.mode, PlaybackMode::Replay);
        assert_eq!(replay.temperature, Some(0.75));
        assert!(
            replay.energy_drift.is_none(),
            "no drift readout on a recorded frame"
        );
    }

    #[test]
    fn finite_min_max_handles_finite_non_finite_and_empty() {
        assert_eq!(finite_min_max([]), None);
        assert_eq!(
            finite_min_max([f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            None
        );
        assert_eq!(
            finite_min_max([f32::NAN, -2.5, f32::INFINITY, 4.0, 1.25, f32::NEG_INFINITY]),
            Some((-2.5, 4.0))
        );
        assert_eq!(finite_min_max([3.5]), Some((3.5, 3.5)));
    }

    #[test]
    fn legend_range_from_iter_clamps_order_and_handles_non_finite() {
        assert_eq!(
            legend_range_from_iter(ColorModeChoice::Order, [0.1, 0.4, 0.85]),
            LegendRange::Auto(0.0, 1.0)
        );
        assert_eq!(
            legend_range_from_iter(ColorModeChoice::Order, [0.0, 1.0]),
            LegendRange::Auto(0.0, 1.0)
        );
        assert_eq!(
            legend_range_from_iter(ColorModeChoice::Order, [-0.2, 0.8]),
            LegendRange::Auto(-0.2, 0.8)
        );
        assert_eq!(
            legend_range_from_iter(ColorModeChoice::Order, [0.2, 1.5]),
            LegendRange::Auto(0.2, 1.5)
        );
        assert_eq!(
            legend_range_from_iter(ColorModeChoice::Speed, [0.1, 0.85]),
            LegendRange::Auto(0.1, 0.85)
        );
        assert_eq!(
            legend_range_from_iter(ColorModeChoice::Energy, [f32::NAN, f32::INFINITY]),
            LegendRange::Unknown
        );
    }

    #[test]
    fn legend_range_returns_species_and_discrete_even_when_range_lock_is_true() {
        let preset = &hive_core::builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, crate::ui::i18n::UiLang::En)
                .expect("preset");
        let snap = crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
            &state.sim.effective_config,
            8,
            0,
        );
        let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        state.filters.range_lock = true;
        state.filters.range_min = 0.5;
        state.filters.range_max = 2.5;

        state.visuals.color_mode = ColorModeChoice::Type;
        assert_eq!(analytics.legend_range(&state), LegendRange::Species);

        state.visuals.color_mode = ColorModeChoice::Cluster;
        assert_eq!(analytics.legend_range(&state), LegendRange::Discrete);

        state.visuals.color_mode = ColorModeChoice::Speed;
        assert_eq!(
            analytics.legend_range(&state),
            LegendRange::Locked(0.5, 2.5)
        );
    }

    #[test]
    fn ordinary_unpaused_frame_skips_stats_and_snapshot_readback() {
        let plan = periodic_readback_plan(
            false,
            10,
            false,
            Duration::from_millis(16),
            Duration::from_millis(16),
            20_000,
        );
        assert_eq!(
            plan,
            PeriodicReadbackPlan {
                snapshot: false,
                stats: false
            }
        );
    }

    #[test]
    fn inspect_only_poll_skips_stats_readback() {
        let plan = periodic_readback_plan(
            false,
            10,
            true,
            Duration::from_millis(60),
            Duration::from_millis(60),
            20_000,
        );
        assert_eq!(
            plan,
            PeriodicReadbackPlan {
                snapshot: true,
                stats: false
            }
        );
    }

    #[test]
    fn periodic_analytics_poll_reads_stats_at_particle_count_thresholds() {
        let below_limit = periodic_readback_plan(
            false,
            10,
            false,
            Duration::from_millis(10),
            Duration::from_millis(160),
            20_000,
        );
        assert_eq!(
            below_limit,
            PeriodicReadbackPlan {
                snapshot: true,
                stats: true
            }
        );
        let large_too_soon = periodic_readback_plan(
            false,
            10,
            false,
            Duration::from_millis(10),
            Duration::from_millis(200),
            20_001,
        );
        assert_eq!(
            large_too_soon,
            PeriodicReadbackPlan {
                snapshot: false,
                stats: false
            }
        );
        let large_due = periodic_readback_plan(
            false,
            10,
            false,
            Duration::from_millis(10),
            Duration::from_millis(450),
            20_001,
        );
        assert_eq!(
            large_due,
            PeriodicReadbackPlan {
                snapshot: true,
                stats: true
            }
        );
    }

    #[test]
    fn paused_frame_only_reads_stats_on_initial_warmup_frame() {
        let paused_normal = periodic_readback_plan(
            true,
            10,
            true,
            Duration::from_millis(500),
            Duration::from_millis(500),
            5_000,
        );
        assert_eq!(
            paused_normal,
            PeriodicReadbackPlan {
                snapshot: false,
                stats: false
            }
        );
        let paused_warmup = periodic_readback_plan(
            true,
            2,
            false,
            Duration::from_millis(0),
            Duration::from_millis(160),
            5_000,
        );
        assert_eq!(
            paused_warmup,
            PeriodicReadbackPlan {
                snapshot: true,
                stats: true
            }
        );
    }

    #[test]
    fn materials_worker_keeps_request_parameters_and_exports_only_matching_results() {
        let preset = &builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
        let snapshot = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 11);
        let backend = MockSimBackend::new(snapshot.clone());
        let mut ctrl = AnalyticsController::new(&state, snapshot, GpuStatsOut::default());
        let requested = state.analytics_sim.materials;
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        assert!(ctrl.cache.materials_pending.is_some());
        state.analytics_sim.materials.cutoff *= 2.;
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(2));
        }
        let result = ctrl
            .cache
            .materials
            .as_ref()
            .expect("background measurement");
        assert_eq!(result.options, requested);
        assert_eq!(result.step, 11);
        assert_eq!(
            ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::SaveMaterialsCsv),
            None
        );
        state.analytics_sim.materials = requested;
        assert_eq!(
            ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::SaveMaterialsCsv),
            Some(DialogKind::ExportMaterialsCsv)
        );
        ctrl.cache.materials_pending = Some(backend.sim_epoch().unwrap().wrapping_add(1));
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert!(
            ctrl.cache.materials_pending.is_none(),
            "a reset simulation epoch cannot leave a pending request stuck"
        );
    }

    #[test]
    fn cluster_color_refresh_respects_automatic_particle_guard() {
        use crate::ui::analytics_tab::HEAVY_ANALYTICS_LIMIT;
        assert!(AnalyticsController::cluster_color_targets(HEAVY_ANALYTICS_LIMIT).clusters);
        assert!(!AnalyticsController::cluster_color_targets(HEAVY_ANALYTICS_LIMIT + 1).clusters);
    }

    #[test]
    fn targeted_jobs_upload_order_and_clusters_for_current_generation() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.chrome.panels.inspector.open = true;
        state.chrome.right_tab = RightTab::Analytics;

        let init_snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 0);
        let backend = MockSimBackend::new(init_snap.clone());
        let mut ctrl = AnalyticsController::new(&state, init_snap, GpuStatsOut::default());
        ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

        ctrl.dispatch_targeted(
            &mut state,
            &backend,
            TargetedFlags {
                order: true,
                clusters: true,
                ..Default::default()
            },
        );

        let deadline = Instant::now() + Duration::from_secs(5);
        while (ctrl.cache.clusters.is_none() || ctrl.cache.order.is_none())
            && Instant::now() < deadline
        {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(5));
        }

        assert!(ctrl.cache.order.is_some());
        assert!(ctrl.cache.clusters.is_some());
        let (_, _, order_uploads, cluster_uploads, _) = backend.log_snapshot();
        assert_eq!(order_uploads, 1);
        assert_eq!(cluster_uploads, 1);
    }

    #[test]
    fn periodic_poll_requests_async_snapshot_and_live_particle_readbacks() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.tool.selected_orig_id = Some(3);

        let init_snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 0);
        let backend = MockSimBackend::new(init_snap.clone());
        let mut ctrl = AnalyticsController::new(&state, init_snap, GpuStatsOut::default());
        ctrl.last_analytics_poll = Instant::now() - Duration::from_secs(1);
        ctrl.last_inspect_poll = Instant::now() - Duration::from_secs(1);

        let ctx = egui::Context::default();
        ctrl.poll_if_needed(&ctx, &mut state, &backend, 16);

        let (snapshot_requests, particle_requests) = backend.readback_requests();
        assert_eq!(snapshot_requests, 1);
        assert_eq!(particle_requests, vec![3]);
    }

    #[test]
    fn step_refresh_targets_and_debouncer_include_materials_within_heavy_limit() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.chrome.panels.inspector.open = true;
        state.chrome.right_tab = RightTab::Analytics;

        let targets = AnalyticsController::step_refresh_targets(&state, 64);
        assert_eq!(targets.materials, Some(state.analytics_sim.materials));

        let heavy_targets = AnalyticsController::step_refresh_targets(&state, 50_000);
        assert_eq!(heavy_targets.materials, None);

        state.chrome.right_tab = RightTab::Appearance;
        let hidden_targets = AnalyticsController::step_refresh_targets(&state, 64);
        assert_eq!(hidden_targets.materials, None);

        // Debounced RefreshDistribution for Materials updates cache.materials automatically.
        state.chrome.right_tab = RightTab::Analytics;
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 24, 5);
        let backend = MockSimBackend::new(snap.clone());
        let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

        state.analytics_sim.materials.cutoff = 2.75;
        state.analytics_sim.materials.bins = 12;
        ctrl.handle_analytics_action(
            &mut state,
            &backend,
            AnalyticsAction::RefreshDistribution {
                target: crate::ui::analytics_tab::DistributionTarget::Materials,
                debounced: false,
            },
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            if ctrl
                .cache
                .materials
                .as_ref()
                .is_some_and(|m| m.options == state.analytics_sim.materials)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let updated = ctrl
            .cache
            .materials
            .as_ref()
            .expect("updated materials morphology");
        assert_eq!(updated.options, state.analytics_sim.materials);
        assert_eq!(updated.step, 5);
    }

    #[test]
    fn compute_materials_worker_panic_clears_pending_sets_error_and_emits_single_toast() {
        use crate::analytics_worker::execute_job;
        use crate::ui::toasts::ToastKind;

        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 7);
        let backend = MockSimBackend::new(snap.clone());
        let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());

        let mut panic_count = 0usize;
        ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
            if panic_count < 2 {
                panic_count += 1;
                panic!("materials boom #{panic_count}");
            }
            execute_job(job)
        }));
        ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

        // First ComputeMaterials panics in worker_loop.
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        assert!(ctrl.cache.materials_pending.is_some());

        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(2));
        }

        assert!(
            ctrl.cache.materials_pending.is_none(),
            "materials_pending must clear after a worker job panic"
        );
        let err = ctrl
            .cache
            .materials_error
            .as_deref()
            .expect("materials_error must be set after panic");
        assert!(err.contains("materials boom #1"));
        assert_eq!(state.chrome.toasts.len(), 1);
        assert_eq!(state.chrome.toasts[0].kind, ToastKind::Error);
        assert!(state.chrome.toasts[0].text.contains("materials boom #1"));

        // Second panic must still clear materials_pending and update materials_error,
        // without flooding toasts.
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(ctrl
            .cache
            .materials_error
            .as_deref()
            .is_some_and(|e| e.contains("materials boom #2")));
        assert_eq!(
            state.chrome.toasts.len(),
            1,
            "repeated worker panics must not flood the status toast banner"
        );

        // Third ComputeMaterials succeeds on the same surviving worker thread.
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(ctrl.cache.materials_error.is_none());
        assert!(ctrl.cache.materials.is_some());
    }

    #[test]
    fn paused_studio_repaints_to_deliver_an_already_completed_materials_job() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.sim.paused = true;
        state.timing.frame_count = 10;

        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 3);
        let backend = MockSimBackend::new(snap.clone());
        let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        assert!(ctrl.cache.materials_pending.is_some());

        // Complete the job after the frame's drain but before its repaint decision.
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.worker.as_ref().unwrap().is_busy() {
            assert!(Instant::now() < deadline, "worker did not finish");
            std::thread::sleep(Duration::from_millis(2));
        }
        let ctx = egui::Context::default();
        for _ in 0..2 {
            ctx.run_ui(egui::RawInput::default(), |_| {})
                .textures_delta
                .clear();
        }
        let out = ctx.run_ui(egui::RawInput::default(), |ui| {
            ctrl.poll_if_needed(ui.ctx(), &mut state, &backend, 16);
        });
        assert_eq!(
            out.viewport_output[&egui::ViewportId::ROOT].repaint_delay,
            Duration::ZERO
        );

        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(ctrl.cache.materials.is_some());
        assert!(!ctrl.worker.as_ref().unwrap().needs_poll());
    }

    #[test]
    fn disconnected_worker_breaks_repaint_loop_and_recovers_on_restart_analytics() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.sim.paused = true;
        state.timing.frame_count = 10;

        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 3);
        let backend = MockSimBackend::new(snap.clone());
        let mut ctrl = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());
        ctrl.worker = Some(AnalyticsWorker::disconnected_for_test());
        ctrl.worker_fault_notified = Some(WorkerFaultNotice::JobPanicked);
        ctrl.cache.materials_pending = Some(backend.sim_epoch().expect("sim_epoch"));

        assert!(
            !ctrl.worker.as_ref().unwrap().is_busy(),
            "disconnected worker must report is_busy() == false"
        );

        let ctx = egui::Context::default();
        // Warm up egui's initial frames so the baseline repaint delay is idle.
        for _ in 0..2 {
            let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
            out.textures_delta.clear();
        }
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            ctrl.poll_if_needed(ui.ctx(), &mut state, &backend, 16);
        });
        out.textures_delta.clear();
        let repaint_delay = out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("root viewport output")
            .repaint_delay;
        assert_eq!(
            repaint_delay,
            Duration::ZERO,
            "one frame must be scheduled to observe a disconnected worker"
        );

        // Polling detects disconnect, clears materials_pending, sets error and one-time toast.
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert!(ctrl.worker.is_none());
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(ctrl.cache.materials_error.is_some());
        assert_eq!(state.chrome.toasts.len(), 1);
        assert!(ctrl.worker_fault_notified == Some(WorkerFaultNotice::Unavailable));

        // Restarting analytics spawns a replacement worker and clears the one-time fault flag.
        let next_epoch = backend.sim_epoch().expect("sim_epoch");
        ctrl.restart_analytics(&state, Arc::new(snap), GpuStatsOut::default(), next_epoch);
        assert!(ctrl.worker.as_ref().is_some_and(|w| !w.is_disconnected()));
        assert!(ctrl.worker_fault_notified.is_none());

        // Verify the recovered worker actually executes jobs.
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        assert!(ctrl.cache.materials_pending.is_some());
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(ctrl.cache.materials_error.is_none());
        assert!(ctrl.cache.materials.is_some());
    }

    #[test]
    fn missing_worker_handles_submit_poll_and_compute_materials_safely() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        state.sim.paused = true;
        state.timing.frame_count = 10;

        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 16, 4);
        let backend = MockSimBackend::new(snap.clone());
        let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        ctrl.worker = None;
        ctrl.worker_fault_detail = Some("simulated OS thread limit".to_string());
        ctrl.worker_fault_notified = None;

        // Submit targeted work safely does nothing.
        ctrl.dispatch_targeted(
            &mut state,
            &backend,
            TargetedFlags {
                order: true,
                clusters: true,
                ..Default::default()
            },
        );

        // ComputeMaterials safely sets localized error and emits one-time fault toast.
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(ctrl
            .cache
            .materials_error
            .as_deref()
            .is_some_and(|e| e.contains("simulated OS thread limit")));
        assert_eq!(state.chrome.toasts.len(), 1);

        // Polling safely handles None worker without panicking or duplicating toasts.
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert_eq!(state.chrome.toasts.len(), 1);

        // poll_if_needed does not request repaint when worker is missing.
        let ctx = egui::Context::default();
        for _ in 0..2 {
            let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
            out.textures_delta.clear();
        }
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            ctrl.poll_if_needed(ui.ctx(), &mut state, &backend, 16);
        });
        out.textures_delta.clear();
        let repaint_delay = out
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .expect("root viewport output")
            .repaint_delay;
        assert_eq!(
            repaint_delay,
            Duration::MAX,
            "missing worker must not trigger a repaint spin loop"
        );
    }

    #[test]
    fn stale_snapshot_gen_refreshes_when_analytics_becomes_visible() {
        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 7, UiLang::En).expect("state");
        state.chrome.panels.inspector.open = false;
        state.chrome.right_tab = RightTab::Visuals;

        let snap0 = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 20, 0);
        let snap1 = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 20, 40);
        let backend = MockSimBackend::new(snap0.clone());
        let mut ctrl = AnalyticsController::new(&state, snap0, GpuStatsOut::default());
        ctrl.attach_epoch(backend.sim_epoch().expect("epoch"));
        ctrl.history.push(Arc::new(snap1));

        // Scrub while Analytics is hidden: distributions are cleared and snapshot_gen advances.
        crate::studio::replay::seek_to_frame(&mut state, &backend, &mut ctrl, 1);
        assert!(ctrl.cache.velocity_hist.is_none());
        assert!(ctrl.cache.materials.is_none());
        assert!(
            !ctrl.refresh_if_stale(&mut state, &backend),
            "hidden Analytics must not dispatch a refresh"
        );

        // Open Inspector on RightTab::Analytics: refresh_if_stale dispatches once.
        state.chrome.panels.inspector.open = true;
        state.chrome.right_tab = RightTab::Analytics;
        assert!(ctrl.refresh_if_stale(&mut state, &backend));
        assert!(
            !ctrl.refresh_if_stale(&mut state, &backend),
            "already-refreshed generation must not re-dispatch"
        );

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            if ctrl.cache.velocity_hist.is_some()
                && ctrl.cache.density.is_some()
                && ctrl.cache.materials.as_ref().is_some_and(|m| m.step == 40)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(ctrl.cache.velocity_hist.is_some());
        assert!(ctrl.cache.density.is_some());
        assert_eq!(ctrl.cache.materials.as_ref().map(|m| m.step), Some(40));
    }

    #[test]
    fn spawn_reallocation_preserves_msd_continuity_diffusion_fit_and_csv() {
        use hive_core::{init_particles, AuxParticleGpu, ParticleGpu};
        use hive_gpu::{build_particle_snapshot, RawSnapshotReadback};

        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let mut init = init_particles(&state.sim.effective_config, 7);
        let initial_count = init.particles.len();
        assert!(
            initial_count >= 96,
            "built-in preset should have >= 96 particles"
        );
        let snap0 = build_particle_snapshot(
            init.particles.clone(),
            init.aux.clone(),
            &state.sim.effective_config,
            0,
            0.0,
        );
        let backend = MockSimBackend::new(snap0.clone());
        let mut ctrl = AnalyticsController::new(&state, snap0, GpuStatsOut::default());
        ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

        let push_frame = |ctrl: &mut AnalyticsController,
                          state: &mut StudioState,
                          backend: &MockSimBackend,
                          step: u64,
                          sim_time: f64,
                          particles: &[ParticleGpu],
                          aux: &[AuxParticleGpu],
                          expected_len: usize| {
            backend.enqueue_async_snapshot(RawSnapshotReadback {
                buffer_generation: backend.current_buffer_generation(),
                step,
                sim_time,
                stats: GpuStatsOut::default(),
                particles: particles.to_vec(),
                aux: aux.to_vec(),
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while ctrl.cache.msd_tracker.history().len() < expected_len && Instant::now() < deadline
            {
                ctrl.poll_async_readbacks_and_worker(state, backend);
                std::thread::sleep(Duration::from_millis(2));
            }
            assert_eq!(ctrl.cache.msd_tracker.history().len(), expected_len);
        };

        // Pre-spawn frames with monotonic displacement growth along X: dx = 1, 2, 3 -> MSD = 1, 4, 9.
        for (idx, (step, time)) in [(10u64, 0.1), (20, 0.2), (30, 0.3)].into_iter().enumerate() {
            for aux in &mut init.aux {
                aux.unwrapped_local[0] += 1.0;
            }
            push_frame(
                &mut ctrl,
                &mut state,
                &backend,
                step,
                time,
                &init.particles,
                &init.aux,
                idx + 1,
            );
        }

        // Simulate GPU buffer reallocation caused by spawn_particle: buffer_generation bumps,
        // sim_epoch stays unchanged, and a new particle with a fresh orig_id is appended.
        let epoch_before = backend.sim_epoch().unwrap();
        let buf_gen_before = backend.current_buffer_generation();
        let buf_gen_after = backend.simulate_spawn_reallocation();
        assert_ne!(buf_gen_after, buf_gen_before);
        assert_eq!(backend.sim_epoch().unwrap(), epoch_before);

        init.particles.push(ParticleGpu {
            pos_radius: [4.0, 4.0, 0.0, 1.0],
            vel_inv_mass: [0.0, 0.0, 0.0, 1.0],
            force_pot: [0.0; 4],
            meta: [0, initial_count as u32, u32::MAX, 0],
        });
        init.aux.push(AuxParticleGpu {
            unwrapped_local: [4.0, 4.0, 0.0, 0.0],
        });

        // Post-spawn frames: original particles continue displacing (dx = 4, 5, 6 -> MSD = 16, 25, 36).
        for (offset, (step, time)) in [(40u64, 0.4), (50, 0.5), (60, 0.6)].into_iter().enumerate() {
            for aux in &mut init.aux[..initial_count] {
                aux.unwrapped_local[0] += 1.0;
            }
            push_frame(
                &mut ctrl,
                &mut state,
                &backend,
                step,
                time,
                &init.particles,
                &init.aux,
                4 + offset,
            );
        }

        let msd_values: Vec<f32> = ctrl
            .cache
            .msd_tracker
            .history()
            .iter()
            .map(|p| p.msd)
            .collect();
        assert_eq!(msd_values.len(), 6);
        for (actual, expected) in msd_values.iter().zip([1.0f32, 4.0, 9.0, 16.0, 25.0, 36.0]) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "expected continuous MSD {expected}, got {actual} (series: {msd_values:?})"
            );
        }
        assert_eq!(ctrl.cache.msd_tracker.origin_time(), 0.0);
        let is_3d = state.sim.effective_config.simulation.three_dimensions;
        let fit = ctrl
            .cache
            .diffusion_fit(is_3d, 0.0)
            .expect("diffusion fit should remain valid across spawn reallocation");
        assert!(
            fit.d > 0.0,
            "diffusion coefficient must stay positive across spawn reallocation"
        );
    }

    #[test]
    fn spawn_reallocation_keeps_inflight_materials_job_alive_while_reset_discards_it() {
        use std::sync::mpsc;

        use crate::analytics_worker::execute_job;

        let preset = &builtin_presets()[0];
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 24, 5);
        let backend = MockSimBackend::new(snap.clone());
        let mut ctrl = AnalyticsController::new(&state, snap.clone(), GpuStatsOut::default());

        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = std::sync::Mutex::new(release_rx);
        ctrl.worker = Some(AnalyticsWorker::with_executor_for_test(move |job| {
            let _ = started_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
            execute_job(job)
        }));
        ctrl.attach_epoch(backend.sim_epoch().expect("sim_epoch"));

        // 1. Start ComputeMaterials and wait until it is in-flight on the worker thread.
        ctrl.cache.materials = None;
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        let pending_epoch = ctrl
            .cache
            .materials_pending
            .expect("materials_pending should be set");
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker started first materials job");

        // 2. Simulate spawn reallocation while the job is in flight.
        let buf_gen_before = backend.current_buffer_generation();
        let buf_gen_after = backend.simulate_spawn_reallocation();
        assert_ne!(buf_gen_after, buf_gen_before);
        assert_eq!(backend.sim_epoch().unwrap(), pending_epoch);

        // Polling must NOT prematurely clear materials_pending.
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert_eq!(
            ctrl.cache.materials_pending,
            Some(pending_epoch),
            "spawn reallocation must not cancel in-flight ComputeMaterials"
        );

        // Release the worker and verify the result arrives cleanly.
        release_tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while ctrl.cache.materials_pending.is_some() && Instant::now() < deadline {
            ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(ctrl.cache.materials_pending.is_none());
        assert!(
            ctrl.cache.materials.is_some(),
            "ComputeMaterials result must populate cache after spawn reallocation"
        );

        // 3. Now start another ComputeMaterials job and perform a real simulation reset
        // (reload_config) while it is in flight: pending must clear and stale result must drop.
        ctrl.cache.materials = None;
        ctrl.handle_analytics_action(&mut state, &backend, AnalyticsAction::ComputeMaterials);
        assert!(ctrl.cache.materials_pending.is_some());
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker started second materials job");

        let _ = backend
            .reload_config(
                &state.sim.effective_config,
                &hive_core::RuntimeOverrides::default(),
                2,
            )
            .expect("reload");
        assert_ne!(backend.sim_epoch().unwrap(), pending_epoch);

        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert!(
            ctrl.cache.materials_pending.is_none(),
            "simulation reset must clear stale materials_pending"
        );

        release_tx.send(()).unwrap();
        while ctrl.worker.as_ref().unwrap().is_busy() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        ctrl.poll_async_readbacks_and_worker(&mut state, &backend);
        assert!(
            ctrl.cache.materials.is_none(),
            "stale ComputeMaterials result from prior sim_epoch must be discarded"
        );
    }

    #[test]
    fn selection_counts_visible_only_legend_range_and_telemetry() {
        let yaml = r#"
simulation:
  count: 3
  minGridSize: 8.0
  dT: 0.002
  threeDimensions: false
  boundary: periodic
  integrator: velocityVerlet
  thermostat: none
  size: { width: 40, height: 40, depth: 40 }
particles:
  A: { color: "38bdf8", radius: 1.0, mass: 1.0, distribution: 2 }
  B: { color: "f97316", radius: 1.0, mass: 1.0, distribution: 1 }
"#;
        let mut state = StudioState::from_yaml(yaml, None, None, 1, UiLang::En).expect("state");
        state.visuals.color_mode = ColorModeChoice::Speed;

        let snap = ParticleSnapshot {
            step: 10,
            sim_time: 1.0,
            box_size: [40.0, 40.0, 40.0],
            is_3d: false,
            boundary: hive_core::BoundaryMode::Periodic,
            positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
            unwrapped_positions: vec![[5.0, 20.0, 0.0], [8.0, 20.0, 0.0], [35.0, 20.0, 0.0]],
            velocities: vec![[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [20.0, 0.0, 0.0]],
            forces: vec![[0.0; 3]; 3],
            types: vec![0, 0, 1],
            cluster_ids: None,
            species_names: vec!["A".into(), "B".into()].into(),
            species_masses: vec![1.0, 1.0].into(),
            species_radii: vec![1.0, 1.0].into(),
            orig_ids: vec![0, 1, 2],
            potential_energies: vec![-1.0, -2.0, -5.0],
            local_counts: vec![1.0, 2.0, 3.0],
        };
        let mut ctrl = AnalyticsController::new(&state, snap, GpuStatsOut::default());

        // 1. Unfiltered: visible=3, selected=3, total=3, legend=[1, 20], telemetry.visible_count=None.
        let counts = ctrl.selection_counts(&state);
        assert_eq!(
            counts,
            SelectionCounts {
                visible: 3,
                brushed: 0,
                selected: 3,
                total: 3,
            }
        );
        assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 20.0));
        let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
        assert_eq!(tel.visible_count, None);

        // 2. Species filter hiding B -> visible=2, selected=2, legend=[1, 3], telemetry shows 2.
        state.filters.toggle_species(1);
        let counts = ctrl.selection_counts(&state);
        assert_eq!(counts.visible, 2);
        assert_eq!(counts.selected, 2);
        assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 3.0));
        let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
        assert_eq!(tel.visible_count, Some(2));
        state.filters.reset_species_visibility();

        // 3. Slab slice x in [0, 20] -> visible=2, selected=2, legend=[1, 3].
        state.filters.slab_enabled[0] = true;
        state.filters.slab_min[0] = 0.0;
        state.filters.slab_max[0] = 20.0;
        let counts = ctrl.selection_counts(&state);
        assert_eq!(counts.visible, 2);
        assert_eq!(counts.selected, 2);
        assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 3.0));
        state.filters.reset_slab([40.0, 40.0, 40.0]);

        // 4. ScalarFilterMode::Dim keeps dimmed outlier visible (visible=3, legend=[1, 20]),
        //    but excludes it from active selection (selected=2).
        state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Dim;
        state.filters.scalar_filter_metric = ColorModeChoice::Speed;
        state.filters.scalar_filter_min = 0.0;
        state.filters.scalar_filter_max = 5.0;
        let counts = ctrl.selection_counts(&state);
        assert_eq!(counts.visible, 3);
        assert_eq!(counts.selected, 2);
        assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(1.0, 20.0));
        state.filters.scalar_filter_mode = hive_gpu::ScalarFilterMode::Off;

        // 5. Plot brush Velocity [0, 5] -> visible=3, brushed=2, selected=2.
        state.analytics_sim.active_brush =
            Some(crate::app_state::ActivePlotBrush::Velocity { min: 0.0, max: 5.0 });
        let counts = ctrl.selection_counts(&state);
        assert_eq!(counts.visible, 3);
        assert_eq!(counts.brushed, 2);
        assert_eq!(counts.selected, 2);
        let tel = ctrl.telemetry(&state, 10, 1.0, 3, counts);
        assert_eq!(tel.visible_count, Some(3));
        state.analytics_sim.active_brush = None;

        // 6. Zero visible particles -> safe [0.0, 1.0] legend fallback.
        state.filters.species_visibility_mask = 0;
        let counts = ctrl.selection_counts(&state);
        assert_eq!(counts.visible, 0);
        assert_eq!(counts.selected, 0);
        assert_eq!(ctrl.legend_range(&state), LegendRange::Auto(0.0, 1.0));
    }
}
