use std::time::Instant;

use crate::analytics_worker::{AnalyticsWorker, TargetedFlags};
use crate::app_state::StudioState;
use crate::choices::ColorModeChoice;
use crate::studio::io_worker::DialogKind;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::analytics_tab::{heavy_analytics_paused, AnalyticsAction};
use crate::ui::i18n::Msg;

use super::AnalyticsController;

impl AnalyticsController {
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
                if target == crate::ui::analytics_tab::DistributionTarget::Materials {
                    self.cache
                        .clear_mixing_if_cutoff_changed(state.analytics_sim.materials.cutoff);
                }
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
                        let msd_gen = self.bump_msd_gen();
                        if let Some(worker) = &self.worker {
                            worker.reset_msd(epoch, msd_gen, snap);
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
            AnalyticsAction::ComputeMaterials => self.handle_compute_materials(state, sim),
            other => return self.export_dialog_for_action(state, other),
        }
        None
    }

    fn handle_compute_materials(&mut self, state: &mut StudioState, sim: &dyn SimulationBackend) {
        if self.cache.materials_pending.is_some() {
            return;
        }
        self.cache
            .clear_mixing_if_cutoff_changed(state.analytics_sim.materials.cutoff);
        self.cache.materials_error = None;
        if self
            .worker
            .as_ref()
            .is_none_or(AnalyticsWorker::is_disconnected)
        {
            self.cache.materials_error = Some(self.unavailable_message(state));
            let detail = self.worker_fault_detail.clone();
            self.report_worker_fault(state, detail.as_deref(), true);
            return;
        }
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

    fn export_dialog_for_action(
        &self,
        state: &StudioState,
        action: AnalyticsAction,
    ) -> Option<DialogKind> {
        match action {
            AnalyticsAction::SaveMaterialsCsv => self
                .cache
                .materials
                .as_ref()
                .filter(|r| r.options == state.analytics_sim.materials)
                .map(|_| DialogKind::ExportMaterialsCsv),
            AnalyticsAction::SaveMixingCsv => (!self.cache.mixing_history.is_empty()
                || matches!(&self.cache.mixing, Some(Ok(_))))
            .then_some(DialogKind::ExportMixingCsv),
            AnalyticsAction::SaveClustersCsv => self
                .cache
                .clusters
                .is_some()
                .then_some(DialogKind::ExportClustersCsv),
            AnalyticsAction::SaveThermoCsv => {
                (!self.cache.thermo_history.is_empty()).then_some(DialogKind::ExportCsv)
            }
            AnalyticsAction::SaveSpeedsCsv => self
                .cache
                .velocity_hist
                .is_some()
                .then_some(DialogKind::ExportSpeedsCsv),
            AnalyticsAction::SaveRdfCsv => {
                self.cache.rdf.is_some().then_some(DialogKind::ExportRdfCsv)
            }
            AnalyticsAction::SaveMsdCsv => {
                (!self.cache.msd_tracker.history().is_empty()).then_some(DialogKind::ExportMsdCsv)
            }
            AnalyticsAction::SaveOrderHistoryCsv => {
                (!self.cache.order_history.is_empty()).then_some(DialogKind::ExportOrderHistoryCsv)
            }
            AnalyticsAction::SaveStructureFactorCsv => self
                .cache
                .structure
                .is_some()
                .then_some(DialogKind::ExportStructureFactorCsv),
            AnalyticsAction::SaveDensityProfileCsv => self
                .cache
                .density
                .is_some()
                .then_some(DialogKind::ExportDensityProfileCsv),
            _ => None,
        }
    }
}
