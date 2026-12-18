use crate::analytics_worker::{
    AnalyticsJob, AnalyticsJobFault, AnalyticsJobOptions, AnalyticsWorkerResult, TargetedFlags,
};
use crate::app_state::StudioState;
use crate::choices::ColorModeChoice;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::analytics_tab::heavy_analytics_paused;
use crate::ui::i18n::Msg;

use super::{AnalyticsController, ENERGY_REFERENCE_STEP};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WorkerFaultNotice {
    JobPanicked,
    Unavailable,
}

impl AnalyticsController {
    pub(super) fn unavailable_message(&self, state: &StudioState) -> String {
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
    pub(super) fn report_worker_fault(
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

    pub(super) fn build_analytics_options(state: &StudioState) -> AnalyticsJobOptions {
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
            order_cutoff_override: state.analytics_sim.order_cutoff_override,
            order_species: state.analytics_sim.order_species,
            order_min_neighbors: state.analytics_sim.order_min_neighbors,
        }
    }

    pub(super) fn current_epoch(
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
    ) -> Option<u64> {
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

    pub(super) fn try_submit_targeted(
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
            config: state.sim.effective_config().clone(),
            options: AnalyticsJobOptions {
                order_cutoff: self.cache.rdf_order_cutoff(),
                ..Self::build_analytics_options(state)
            },
            targets,
        });
        Some(sim_epoch)
    }

    pub(super) fn apply_worker_result(
        &mut self,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        res: AnalyticsWorkerResult,
    ) {
        if let Some(snap) = &res.snapshot {
            if Self::is_live(state)
                && self
                    .last_committed_step
                    .is_some_and(|committed| snap.step <= committed)
            {
                if res.materials.is_some() && self.cache.materials_pending == Some(res.sim_epoch) {
                    self.cache.materials_pending = None;
                }
                return;
            }
        }
        if let Some(snap) = res.snapshot {
            if Self::is_live(state) {
                self.record_committed_step(snap.step);
            }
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
            if res.msd_gen == Some(self.msd_gen) {
                self.cache.push_msd_sample(msd_pt);
            }
        }
        if let Some(vh) = res.velocity_hist {
            self.cache.set_velocity_hist(Some(vh));
        }
        if let Some(bundle) = res.rdf {
            self.cache.set_rdf_precomputed(
                bundle.rdf,
                bundle.shells,
                bundle.pair_shells,
                bundle.structure,
                bundle.pair_structure,
            );
        }
        if let Some(materials) = res.materials {
            self.cache.materials_pending = None;
            match materials {
                Ok(result) => {
                    if Self::is_live(state) {
                        if let Some(Ok(ref readout)) = result.mixing {
                            self.cache.record_mixing_sample(
                                &readout.frame,
                                result.morphology.options.cutoff,
                            );
                        }
                    }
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
        let still_current = || sim.sim_epoch().is_ok_and(|epoch| epoch == res.sim_epoch);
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
                if let Err(err) = sim.upload_clusters(&clusters.assignments_by_orig_id) {
                    sim.report_lock_error(state, &err);
                }
            }
            self.cache.set_clusters(Some(clusters));
        }
    }

    pub(super) fn handle_worker_job_panic(
        &mut self,
        state: &mut StudioState,
        fault: AnalyticsJobFault,
    ) {
        if fault.materials_requested {
            self.cache.materials_pending = None;
            let prefix = state.chrome.lang.tr(Msg::AnalyticsWorkerJobFailed);
            self.cache.materials_error = Some(format!("{prefix}: {}", fault.panic_summary));
        }
        self.report_worker_fault(state, Some(&fault.panic_summary), false);
    }

    pub(super) fn handle_worker_unavailable(
        &mut self,
        state: &mut StudioState,
        detail: Option<&str>,
    ) {
        if self.cache.materials_pending.is_some() || detail.is_none() {
            self.cache.materials_pending = None;
            self.cache.materials_error = Some(self.unavailable_message(state));
        }
        self.distribution_debouncer.clear();
        self.report_worker_fault(state, detail, true);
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
}
