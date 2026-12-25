use std::path::PathBuf;

use hive_analytics::DEFAULT_MAX_HEAVY_PARTICLES;

use crate::app_state::StudioState;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::export_worker::{
    ExportError, ExportJob, ExportOutcome, ExportSnapshotSource, ExportSuccess, ExportTask,
};
use crate::studio::io_worker::{DialogKind, IoWorker};
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::i18n::Msg;
use crate::ui::toasts::ToastKind;

use super::{PendingReadbackExport, PendingReadbackKind};

pub(super) fn queue_readback_export<B: SimulationBackend>(
    kind: DialogKind,
    path: PathBuf,
    sim_epoch: u64,
    ctx: &egui::Context,
    session: &mut StudioSession<B>,
    payload: PendingReadbackKind,
) {
    if session.io.pending_exports.contains(&kind) {
        return;
    }
    if let Err(err) = session.sim.request_snapshot_readback() {
        session.sim.report_lock_error(&mut session.state, &err);
        return;
    }
    session.io.pending_exports.insert(kind);
    session
        .io
        .pending_readback_exports
        .push(PendingReadbackExport {
            kind,
            path,
            sim_epoch,
            ctx: ctx.clone(),
            fallback_snapshot: session.analytics.cached_snapshot.clone(),
            payload,
        });
    ctx.request_repaint();
}

fn pending_to_job(
    kind: DialogKind,
    path: PathBuf,
    sim_epoch: u64,
    ctx: egui::Context,
    payload: PendingReadbackKind,
    source: ExportSnapshotSource,
) -> ExportJob {
    let task = match payload {
        PendingReadbackKind::Xyz {
            selection,
            include_order,
            include_clusters,
        } => ExportTask::ExportXyz {
            path,
            source,
            selection,
            include_order,
            include_clusters,
        },
        PendingReadbackKind::TrajectoryXyz {
            frames,
            is_live,
            selection,
        } => ExportTask::ExportTrajectoryXyz {
            path,
            frames,
            tip: Some(source),
            is_live,
            selection,
        },
        PendingReadbackKind::SummaryOrBundle { bundle_ctx } => ExportTask::ExportSummaryOrBundle {
            kind,
            path,
            source,
            bundle_ctx,
        },
    };
    ExportJob {
        kind,
        sim_epoch,
        ctx,
        task,
    }
}

pub(in crate::studio::io_worker) fn error_msg_for_kind(kind: DialogKind) -> Msg {
    match kind {
        DialogKind::SaveYaml => Msg::SaveFailed,
        DialogKind::SavePng => Msg::PngSaveFailed,
        DialogKind::ExportXyz => Msg::XyzExportFailed,
        DialogKind::ExportTrajectoryXyz => Msg::TrajectoryExportFailed,
        DialogKind::ExportCsv => Msg::CsvExportFailed,
        DialogKind::ExportJson => Msg::JsonExportFailed,
        DialogKind::ExportBundle => Msg::BundleExportFailed,
        DialogKind::ExportClustersCsv => Msg::ClustersCsvFailed,
        DialogKind::ExportSpeedsCsv => Msg::SpeedsCsvFailed,
        DialogKind::ExportRdfCsv => Msg::RdfCsvFailed,
        DialogKind::ExportMsdCsv => Msg::MsdCsvFailed,
        DialogKind::ExportOrderHistoryCsv => Msg::OrderHistoryCsvFailed,
        DialogKind::ExportStructureFactorCsv => Msg::SQCsvFailed,
        DialogKind::ExportMaterialsCsv => Msg::MaterialsCsvFailed,
        _ => Msg::DensityCsvFailed,
    }
}

pub(in crate::studio::io_worker) fn apply_export_outcome<B: SimulationBackend>(
    outcome: ExportOutcome,
    state: &mut StudioState,
    sim: &B,
    analytics: &mut AnalyticsController,
) {
    let lang = state.chrome.lang;
    let epoch_matches = sim
        .sim_epoch()
        .is_ok_and(|epoch| epoch == outcome.sim_epoch);
    if epoch_matches {
        if let Some(stats) = outcome.stats {
            analytics.last_stats = stats;
        }
        if let Some(refreshed) = outcome.refreshed_bundle {
            if state.sim.is_live() {
                let cache = &mut analytics.cache;
                cache.set_velocity_hist(Some(refreshed.velocity_hist));
                if let Some(rdf) = refreshed.rdf {
                    cache.set_rdf(rdf, &refreshed.snapshot);
                }
                if let Some(density) = refreshed.density_profile {
                    cache.set_density_profile(Some(density));
                }
                if let Some(ord) = refreshed.order {
                    cache.set_order(ord, &refreshed.snapshot);
                }
                if let Some(cl) = refreshed.clusters {
                    cache.set_clusters(Some(cl));
                }
                if let Some(mat) = refreshed.materials {
                    cache.materials = Some(mat);
                    cache.materials_error = None;
                }
                cache.last_heavy_step = Some(refreshed.snapshot.step);
            }
        }
    }
    if outcome.empty_selection_warning {
        state.notify(
            lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
            ToastKind::Info,
        );
    }
    match outcome.result {
        Ok(ExportSuccess::SavedYaml) => {
            if epoch_matches {
                state.sim.active_file_path = Some(outcome.path.clone());
            }
            state.notify(
                format!("{}: {}", lang.tr(Msg::Saved), outcome.path.display()),
                ToastKind::Success,
            );
        }
        Ok(ExportSuccess::SavedPng) => state.notify(
            format!("{}: {}", lang.tr(Msg::SavedPng), outcome.path.display()),
            ToastKind::Success,
        ),
        Ok(ExportSuccess::ExportedFile) => state.notify(
            format!("{}: {}", lang.tr(Msg::Exported), outcome.path.display()),
            ToastKind::Success,
        ),
        Ok(ExportSuccess::ExportedTrajectory { frames }) => state.notify(
            format!(
                "{}: {} ({} {})",
                lang.tr(Msg::ExportedTrajectory),
                outcome.path.display(),
                frames,
                lang.tr(Msg::Frames)
            ),
            ToastKind::Success,
        ),
        Ok(ExportSuccess::ExportedBundle { files }) => state.notify(
            format!(
                "{} ({} {}): {}",
                lang.tr(Msg::ExportedAnalyticsBundle),
                files,
                lang.tr(Msg::Files),
                outcome.path.display()
            ),
            ToastKind::Success,
        ),
        Err(ExportError::SelectionLimitExceeded) => state.set_status(
            lang.tr(Msg::ExportSelectionLimit)
                .replace("{limit}", &DEFAULT_MAX_HEAVY_PARTICLES.to_string()),
            true,
        ),
        Err(ExportError::Message(e)) => state.set_status(
            format!("{}: {e}", lang.tr(error_msg_for_kind(outcome.kind))),
            true,
        ),
    }
}

pub(in crate::studio::io_worker) fn poll_pending_readback_exports<B: SimulationBackend>(
    io: &mut IoWorker,
    ctx: &egui::Context,
    state: &mut StudioState,
    sim: &B,
    analytics: &mut AnalyticsController,
) {
    if io.pending_readback_exports.is_empty() {
        return;
    }
    let polled = match sim.poll_async_readbacks() {
        Ok(p) => p,
        Err(err) => {
            sim.report_lock_error(state, &err);
            drop_pending_readback_exports(io);
            return;
        }
    };
    let current_epoch = polled.sim_epoch;
    let current_buf_gen = polled.buffer_generation;

    let drained = std::mem::take(&mut io.pending_readback_exports);
    let mut still_current = Vec::new();
    for pending in drained {
        if pending.sim_epoch != current_epoch {
            if let Some(snap) = pending.fallback_snapshot {
                let job = pending_to_job(
                    pending.kind,
                    pending.path,
                    pending.sim_epoch,
                    pending.ctx,
                    pending.payload,
                    ExportSnapshotSource::Snapshot(snap),
                );
                io.submit_export_job(job, state);
            } else {
                io.pending_exports.remove(&pending.kind);
            }
        } else {
            still_current.push(pending);
        }
    }
    io.pending_readback_exports = still_current;

    if let Some(ref raw) = polled.snapshot {
        if raw.buffer_generation == current_buf_gen && !io.pending_readback_exports.is_empty() {
            let ready = std::mem::take(&mut io.pending_readback_exports);
            for pending in ready {
                let job = pending_to_job(
                    pending.kind,
                    pending.path,
                    pending.sim_epoch,
                    pending.ctx,
                    pending.payload,
                    ExportSnapshotSource::Raw(raw.clone()),
                );
                io.submit_export_job(job, state);
            }
        }
    }
    analytics.ingest_async_readbacks(state, polled);

    if !io.pending_readback_exports.is_empty() {
        if state.runtime.has_gpu_fault() {
            // No snapshot will come, and the status bar already tells why.
            drop_pending_readback_exports(io);
            return;
        }
        if !sim.has_inflight_readbacks().unwrap_or(false) {
            if let Err(err) = sim.request_snapshot_readback() {
                sim.report_lock_error(state, &err);
                drop_pending_readback_exports(io);
                return;
            }
        }
        ctx.request_repaint();
    }
}

fn drop_pending_readback_exports(io: &mut IoWorker) {
    for pending in io.pending_readback_exports.drain(..) {
        io.pending_exports.remove(&pending.kind);
    }
}
