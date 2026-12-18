mod readback;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use hive_core::ParticleSnapshot;

use crate::app_state::StudioState;
use crate::export_helpers::selection::{self, ExportSelectionContext};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::export_worker::{
    BundleExportContext, ExportJob, ExportSnapshotSource, ExportTask,
};
use crate::studio::io_worker::DialogKind;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::toasts::ToastKind;

use readback::queue_readback_export;
pub(super) use readback::{
    apply_export_outcome, error_msg_for_kind, poll_pending_readback_exports,
};

pub(super) enum PendingReadbackKind {
    Xyz {
        selection: Box<ExportSelectionContext>,
        include_order: bool,
        include_clusters: bool,
    },
    TrajectoryXyz {
        frames: Vec<Arc<ParticleSnapshot>>,
        is_live: bool,
        selection: Box<ExportSelectionContext>,
    },
    SummaryOrBundle {
        bundle_ctx: Box<BundleExportContext>,
    },
}

pub(super) struct PendingReadbackExport {
    pub kind: DialogKind,
    pub path: PathBuf,
    pub sim_epoch: u64,
    pub ctx: egui::Context,
    pub fallback_snapshot: Option<Arc<ParticleSnapshot>>,
    pub payload: PendingReadbackKind,
}

fn current_epoch_or_report<B: SimulationBackend>(state: &mut StudioState, sim: &B) -> Option<u64> {
    match sim.sim_epoch() {
        Ok(epoch) => Some(epoch),
        Err(err) => {
            sim.report_lock_error(state, &err);
            None
        }
    }
}

/// Returns a reusable snapshot when in replay mode or paused with a fresh `cached_snapshot`,
/// avoiding any GPU readback. Returns `Some(None)` when a live async GPU readback is needed,
/// and `None` if querying the backend failed with a lock error.
fn reusable_snapshot<B: SimulationBackend>(
    state: &mut StudioState,
    sim: &B,
    analytics: &AnalyticsController,
) -> Option<Option<Arc<ParticleSnapshot>>> {
    if !state.sim.is_live() {
        return Some(
            analytics
                .history
                .current()
                .or_else(|| analytics.cached_snapshot.clone()),
        );
    }
    if state.sim.paused {
        let (cur_step, _, cur_count) = match sim.telemetry_counters() {
            Ok(counters) => counters,
            Err(err) => {
                sim.report_lock_error(state, &err);
                return None;
            }
        };
        if let Some(snap) = analytics.cached_snapshot.as_ref() {
            if snap.step == cur_step && snap.len() == cur_count {
                return Some(Some(Arc::clone(snap)));
            }
        }
    }
    Some(None)
}

pub(super) fn apply_save_yaml<B: SimulationBackend>(
    path: PathBuf,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
) {
    if session.io.pending_exports.contains(&DialogKind::SaveYaml) {
        return;
    }
    let sim_epoch = session.sim.sim_epoch().unwrap_or(0);
    let job = ExportJob {
        kind: DialogKind::SaveYaml,
        sim_epoch,
        ctx: ctx.clone(),
        task: ExportTask::SaveYaml {
            path,
            dirty: session.state.yaml.is_dirty(),
            yaml_text: session.state.yaml.text.clone(),
            config: Box::new(session.state.sim.effective_config().clone()),
        },
    };
    session.io.submit_export_job(job, &mut session.state);
}

pub(super) fn apply_image_capture<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
    lang: UiLang,
    render_rgba: impl FnOnce(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        [u32; 2],
    ) -> Result<Vec<u8>>,
) {
    if kind == DialogKind::SaveStudioScreenshot {
        session.io.request_studio_screenshot(ctx, path);
        return;
    }
    if session.io.pending_exports.contains(&DialogKind::SavePng) {
        return;
    }
    let size = [1920, 1080];
    match render_rgba(
        &session.state,
        &session.sim,
        session.analytics.cache.clusters.as_ref(),
        size,
    ) {
        Ok(pixels) => {
            let job = ExportJob {
                kind: DialogKind::SavePng,
                sim_epoch: session.sim.sim_epoch().unwrap_or(0),
                ctx: ctx.clone(),
                task: ExportTask::SavePng {
                    path,
                    width: size[0],
                    height: size[1],
                    pixels,
                },
            };
            session.io.submit_export_job(job, &mut session.state);
        }
        Err(e) => session
            .state
            .set_status(format!("{}: {e}", lang.tr(Msg::PngSaveFailed)), true),
    }
}

pub(super) fn apply_trajectory_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
) {
    if session.io.pending_exports.contains(&kind) {
        return;
    }
    let Some(sim_epoch) = current_epoch_or_report(&mut session.state, &session.sim) else {
        return;
    };
    let Some(reusable) = reusable_snapshot(&mut session.state, &session.sim, &session.analytics)
    else {
        return;
    };
    let cur_count = match reusable.as_ref() {
        Some(snap) => snap.len(),
        None => match session.sim.telemetry_counters() {
            Ok((_, _, count)) => count,
            Err(err) => {
                session.sim.report_lock_error(&mut session.state, &err);
                return;
            }
        },
    };
    if kind == DialogKind::ExportTrajectoryXyz {
        dispatch_trajectory_xyz(path, sim_epoch, reusable, cur_count, ctx, session);
        return;
    }

    if !selection::can_export(&mut session.state, cur_count) {
        return;
    }
    let sel = Box::new(ExportSelectionContext::from_state(&session.state));
    let include_order =
        session.analytics.cache.order.is_some() || (sel.use_selection && sel.needs_order());
    let include_clusters =
        session.analytics.cache.clusters.is_some() || (sel.use_selection && sel.needs_clusters());
    if let Some(snap) = reusable {
        let job = ExportJob {
            kind,
            sim_epoch,
            ctx: ctx.clone(),
            task: ExportTask::ExportXyz {
                path,
                source: ExportSnapshotSource::Snapshot(snap),
                selection: sel,
                include_order,
                include_clusters,
            },
        };
        session.io.submit_export_job(job, &mut session.state);
    } else {
        queue_readback_export(
            kind,
            path,
            sim_epoch,
            ctx,
            session,
            PendingReadbackKind::Xyz {
                selection: sel,
                include_order,
                include_clusters,
            },
        );
    }
}

fn dispatch_trajectory_xyz<B: SimulationBackend>(
    path: PathBuf,
    sim_epoch: u64,
    reusable: Option<Arc<ParticleSnapshot>>,
    cur_count: usize,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
) {
    let kind = DialogKind::ExportTrajectoryXyz;
    let frames = session.analytics.history.frames_vec();
    let max_len = frames
        .iter()
        .map(|f| f.len())
        .max()
        .unwrap_or(0)
        .max(cur_count);
    if !selection::can_export(&mut session.state, max_len) {
        return;
    }
    let is_live = AnalyticsController::is_live(&session.state);
    let sel = Box::new(ExportSelectionContext::from_state(&session.state));
    if let Some(snap) = reusable {
        let job = ExportJob {
            kind,
            sim_epoch,
            ctx: ctx.clone(),
            task: ExportTask::ExportTrajectoryXyz {
                path,
                frames,
                tip: Some(ExportSnapshotSource::Snapshot(snap)),
                is_live,
                selection: sel,
            },
        };
        session.io.submit_export_job(job, &mut session.state);
    } else if !is_live && !frames.is_empty() {
        let job = ExportJob {
            kind,
            sim_epoch,
            ctx: ctx.clone(),
            task: ExportTask::ExportTrajectoryXyz {
                path,
                frames,
                tip: None,
                is_live,
                selection: sel,
            },
        };
        session.io.submit_export_job(job, &mut session.state);
    } else {
        queue_readback_export(
            kind,
            path,
            sim_epoch,
            ctx,
            session,
            PendingReadbackKind::TrajectoryXyz {
                frames,
                is_live,
                selection: sel,
            },
        );
    }
}

pub(super) fn apply_analytics_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
    lang: UiLang,
) {
    if session.io.pending_exports.contains(&kind) {
        return;
    }
    if matches!(kind, DialogKind::ExportJson | DialogKind::ExportBundle) {
        apply_summary_or_bundle_export(kind, path, ctx, session);
        return;
    }
    let Some(path) = super::analytics_csv::route_synchronous_csv_export(kind, path, session, lang)
    else {
        return;
    };
    let sim_epoch = session.sim.sim_epoch().unwrap_or(0);
    let task = match kind {
        DialogKind::ExportCsv => Some(ExportTask::ExportThermoCsv {
            path,
            history: session.analytics.cache.thermo_history.clone(),
            species_names: session.state.sim.effective_config().species_names(),
        }),
        DialogKind::ExportClustersCsv => session
            .analytics
            .cache
            .clusters
            .clone()
            .map(|clusters| ExportTask::ExportClustersCsv { path, clusters }),
        DialogKind::ExportSpeedsCsv => {
            session
                .analytics
                .cache
                .velocity_hist
                .clone()
                .map(|velocity_hist| ExportTask::ExportSpeedsCsv {
                    path,
                    velocity_hist,
                })
        }
        DialogKind::ExportRdfCsv => session
            .analytics
            .cache
            .rdf
            .clone()
            .map(|rdf| ExportTask::ExportRdfCsv { path, rdf }),
        DialogKind::ExportMsdCsv => Some(ExportTask::ExportMsdCsv {
            path,
            history: session.analytics.cache.msd_tracker.history().to_vec(),
            species_names: session.state.sim.effective_config().species_names(),
        }),
        DialogKind::ExportOrderHistoryCsv => Some(ExportTask::ExportOrderHistoryCsv {
            path,
            history: session.analytics.cache.order_history.clone(),
            is_3d: session
                .state
                .sim
                .effective_config()
                .simulation
                .three_dimensions,
        }),
        DialogKind::ExportStructureFactorCsv => {
            let cache = &session.analytics.cache;
            cache
                .structure
                .clone()
                .map(|structure| ExportTask::ExportStructureFactorCsv {
                    path,
                    structure,
                    pair_structure: cache.pair_structure.clone(),
                })
        }
        DialogKind::ExportMaterialsCsv => session
            .io
            .materials_to_export
            .take()
            .map(|morphology| ExportTask::ExportMaterialsCsv { path, morphology }),
        _ => session
            .analytics
            .cache
            .density
            .clone()
            .map(|profile| ExportTask::ExportDensityProfileCsv { path, profile }),
    };
    match task {
        Some(task) => {
            let job = ExportJob {
                kind,
                sim_epoch,
                ctx: ctx.clone(),
                task,
            };
            session.io.submit_export_job(job, &mut session.state);
        }
        None => session.state.notify(
            format!(
                "{}: {}",
                lang.tr(error_msg_for_kind(kind)),
                lang.tr(Msg::NoData)
            ),
            ToastKind::Info,
        ),
    }
}

fn apply_summary_or_bundle_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
) {
    let Some(sim_epoch) = current_epoch_or_report(&mut session.state, &session.sim) else {
        return;
    };
    let Some(reusable) = reusable_snapshot(&mut session.state, &session.sim, &session.analytics)
    else {
        return;
    };
    let cur_count = match reusable.as_ref() {
        Some(snap) => snap.len(),
        None => match session.sim.telemetry_counters() {
            Ok((_, _, count)) => count,
            Err(err) => {
                session.sim.report_lock_error(&mut session.state, &err);
                return;
            }
        },
    };
    if !selection::can_export(&mut session.state, cur_count) {
        return;
    }
    let bundle_ctx = Box::new(BundleExportContext::from_studio(
        &session.state,
        &session.analytics.cache,
        session.analytics.last_stats.sum_virial,
    ));
    if let Some(snap) = reusable {
        let job = ExportJob {
            kind,
            sim_epoch,
            ctx: ctx.clone(),
            task: ExportTask::ExportSummaryOrBundle {
                kind,
                path,
                source: ExportSnapshotSource::Snapshot(snap),
                bundle_ctx,
            },
        };
        session.io.submit_export_job(job, &mut session.state);
    } else {
        queue_readback_export(
            kind,
            path,
            sim_epoch,
            ctx,
            session,
            PendingReadbackKind::SummaryOrBundle { bundle_ctx },
        );
    }
}
