//! Staged async snapshot readback entries and dialog-to-worker dispatch logic.
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use hive_core::{serialize_yaml_config, ParticleSnapshot};
use hive_gpu::RawSnapshotReadback;

use super::jobs::{ExportJob, ExportJobEnvelope};
use super::ExportWorker;
use crate::app_state::StudioState;
use crate::export_helpers::{SelectionSnapshot, StudioBundleSnapshot};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::io_worker::DialogKind;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::toasts::ToastKind;

pub(super) enum StagedSnapshotExport {
    Xyz {
        path: PathBuf,
        sim_epoch: u64,
        selection: SelectionSnapshot,
        had_cached_order: bool,
        had_cached_clusters: bool,
        ctx: egui::Context,
    },
    TrajectoryXyz {
        path: PathBuf,
        sim_epoch: u64,
        frames: Vec<Arc<ParticleSnapshot>>,
        is_live: bool,
        selection: SelectionSnapshot,
        ctx: egui::Context,
    },
    Json {
        path: PathBuf,
        sim_epoch: u64,
        bundle_input: Box<StudioBundleSnapshot>,
        ctx: egui::Context,
    },
    Bundle {
        path: PathBuf,
        sim_epoch: u64,
        bundle_input: Box<StudioBundleSnapshot>,
        ctx: egui::Context,
    },
}

impl StagedSnapshotExport {
    pub(super) fn path(&self) -> &PathBuf {
        match self {
            Self::Xyz { path, .. }
            | Self::TrajectoryXyz { path, .. }
            | Self::Json { path, .. }
            | Self::Bundle { path, .. } => path,
        }
    }

    pub(super) fn sim_epoch(&self) -> u64 {
        match self {
            Self::Xyz { sim_epoch, .. }
            | Self::TrajectoryXyz { sim_epoch, .. }
            | Self::Json { sim_epoch, .. }
            | Self::Bundle { sim_epoch, .. } => *sim_epoch,
        }
    }

    pub(super) fn fail_msg(&self) -> Msg {
        match self {
            Self::Xyz { .. } => Msg::XyzExportFailed,
            Self::TrajectoryXyz { .. } => Msg::TrajectoryExportFailed,
            Self::Json { .. } => Msg::JsonExportFailed,
            Self::Bundle { .. } => Msg::BundleExportFailed,
        }
    }

    pub(super) fn into_envelope(self, raw: RawSnapshotReadback) -> ExportJobEnvelope {
        match self {
            Self::Xyz {
                path,
                selection,
                had_cached_order,
                had_cached_clusters,
                ctx,
                ..
            } => ExportJobEnvelope {
                job: ExportJob::ExportXyz {
                    path,
                    raw,
                    selection,
                    had_cached_order,
                    had_cached_clusters,
                },
                ctx,
            },
            Self::TrajectoryXyz {
                path,
                frames,
                is_live,
                selection,
                ctx,
                ..
            } => ExportJobEnvelope {
                job: ExportJob::ExportTrajectoryXyz {
                    path,
                    raw,
                    frames,
                    is_live,
                    selection,
                },
                ctx,
            },
            Self::Json {
                path,
                sim_epoch,
                bundle_input,
                ctx,
            } => ExportJobEnvelope {
                job: ExportJob::ExportJson {
                    path,
                    sim_epoch,
                    raw,
                    bundle_input,
                },
                ctx,
            },
            Self::Bundle {
                path,
                sim_epoch,
                bundle_input,
                ctx,
            } => ExportJobEnvelope {
                job: ExportJob::ExportBundle {
                    path,
                    sim_epoch,
                    raw,
                    bundle_input,
                },
                ctx,
            },
        }
    }
}

impl ExportWorker {
    /// Dispatches a save or export dialog selection asynchronously off the UI thread.
    pub fn dispatch_dialog_export<B: SimulationBackend>(
        kind: DialogKind,
        path: PathBuf,
        ctx: &egui::Context,
        session: &mut StudioSession<B>,
        render_rgba: impl FnOnce(
            &StudioState,
            &B,
            Option<&hive_analytics::ClusterResult>,
            [u32; 2],
        ) -> Result<Vec<u8>>,
    ) {
        let lang = session.state.chrome.lang;
        match kind {
            DialogKind::SaveYaml => {
                if !session.io.exports.reserve_slot(&path, &mut session.state) {
                    return;
                }
                let text = if session.state.yaml.is_dirty() {
                    session.state.yaml.text.clone()
                } else {
                    serialize_yaml_config(session.state.sim.effective_config())
                        .unwrap_or_else(|_| session.state.yaml.text.clone())
                };
                session.io.exports.enqueue_job(
                    path.clone(),
                    ExportJob::SaveYaml { path, text },
                    ctx,
                    &mut session.state,
                    Msg::Saving,
                    Msg::SaveFailed,
                );
            }
            DialogKind::SavePng => {
                if !session.io.exports.reserve_slot(&path, &mut session.state) {
                    return;
                }
                let size = [1920, 1080];
                let pixels = match render_rgba(
                    &session.state,
                    &session.sim,
                    session.analytics.cache.clusters.as_ref(),
                    size,
                ) {
                    Ok(pixels) => pixels,
                    Err(err) => {
                        session.io.exports.release_path(&path);
                        session
                            .state
                            .set_status(format!("{}: {err}", lang.tr(Msg::PngSaveFailed)), true);
                        return;
                    }
                };
                session.io.exports.enqueue_job(
                    path.clone(),
                    ExportJob::SavePng {
                        path,
                        width: size[0],
                        height: size[1],
                        pixels,
                    },
                    ctx,
                    &mut session.state,
                    Msg::Saving,
                    Msg::PngSaveFailed,
                );
            }
            DialogKind::ExportXyz
            | DialogKind::ExportTrajectoryXyz
            | DialogKind::ExportJson
            | DialogKind::ExportBundle => {
                Self::stage_snapshot_export(kind, path, ctx, session);
            }
            _ => Self::dispatch_csv_export(kind, path, ctx, session, lang),
        }
    }

    fn stage_snapshot_export<B: SimulationBackend>(
        kind: DialogKind,
        path: PathBuf,
        ctx: &egui::Context,
        session: &mut StudioSession<B>,
    ) {
        let sim_epoch = match session.sim.sim_epoch() {
            Ok(epoch) => epoch,
            Err(err) => {
                session.sim.report_lock_error(&mut session.state, &err);
                return;
            }
        };
        if !session.io.exports.reserve_slot(&path, &mut session.state) {
            return;
        }
        let staged = match kind {
            DialogKind::ExportXyz => StagedSnapshotExport::Xyz {
                path: path.clone(),
                sim_epoch,
                selection: SelectionSnapshot::from_state(&session.state),
                had_cached_order: session.analytics.cache.order.is_some(),
                had_cached_clusters: session.analytics.cache.clusters.is_some(),
                ctx: ctx.clone(),
            },
            DialogKind::ExportTrajectoryXyz => StagedSnapshotExport::TrajectoryXyz {
                path: path.clone(),
                sim_epoch,
                frames: session.analytics.history.frames_vec(),
                is_live: AnalyticsController::is_live(&session.state),
                selection: SelectionSnapshot::from_state(&session.state),
                ctx: ctx.clone(),
            },
            DialogKind::ExportJson => StagedSnapshotExport::Json {
                path: path.clone(),
                sim_epoch,
                bundle_input: Box::new(StudioBundleSnapshot::capture(
                    &session.state,
                    &session.analytics.cache,
                )),
                ctx: ctx.clone(),
            },
            DialogKind::ExportBundle => StagedSnapshotExport::Bundle {
                path: path.clone(),
                sim_epoch,
                bundle_input: Box::new(StudioBundleSnapshot::capture(
                    &session.state,
                    &session.analytics.cache,
                )),
                ctx: ctx.clone(),
            },
            _ => return,
        };
        if let Err(err) = session.sim.request_snapshot_readback() {
            session.io.exports.release_path(&path);
            session.sim.report_lock_error(&mut session.state, &err);
            return;
        }
        let lang = session.state.chrome.lang;
        session.io.exports.push_staged(staged);
        session.state.notify(
            format!("{}: {}", lang.tr(Msg::Exporting), path.display()),
            ToastKind::Info,
        );
        ctx.request_repaint();
    }

    fn dispatch_csv_export<B: SimulationBackend>(
        kind: DialogKind,
        path: PathBuf,
        ctx: &egui::Context,
        session: &mut StudioSession<B>,
        lang: UiLang,
    ) {
        let (job, fail_msg) = build_csv_export_job(kind, &path, session);
        let Some(job) = job else {
            session.state.notify(
                format!("{}: {}", lang.tr(fail_msg), lang.tr(Msg::NoData)),
                ToastKind::Info,
            );
            return;
        };
        if !session.io.exports.reserve_slot(&path, &mut session.state) {
            return;
        }
        session.io.exports.enqueue_job(
            path,
            job,
            ctx,
            &mut session.state,
            Msg::Exporting,
            fail_msg,
        );
    }
}

fn build_csv_export_job<B: SimulationBackend>(
    kind: DialogKind,
    path: &std::path::Path,
    session: &mut StudioSession<B>,
) -> (Option<ExportJob>, Msg) {
    let path = path.to_path_buf();
    let cfg = session.state.sim.effective_config();
    let is_3d = cfg.simulation.three_dimensions;
    let cache = &session.analytics.cache;
    match kind {
        DialogKind::ExportCsv => (
            Some(ExportJob::ExportCsv {
                path,
                history: cache.thermo_history.clone(),
                species_names: cfg.species_names(),
            }),
            Msg::CsvExportFailed,
        ),
        DialogKind::ExportClustersCsv => (
            cache
                .clusters
                .clone()
                .map(|clusters| ExportJob::ExportClustersCsv { path, clusters }),
            Msg::ClustersCsvFailed,
        ),
        DialogKind::ExportSpeedsCsv => (
            cache
                .velocity_hist
                .clone()
                .map(|hist| ExportJob::ExportSpeedsCsv { path, hist }),
            Msg::SpeedsCsvFailed,
        ),
        DialogKind::ExportRdfCsv => (
            cache
                .rdf
                .clone()
                .map(|rdf| ExportJob::ExportRdfCsv { path, rdf }),
            Msg::RdfCsvFailed,
        ),
        DialogKind::ExportMsdCsv => (
            Some(ExportJob::ExportMsdCsv {
                path,
                history: cache.msd_tracker.history().to_vec(),
                species_names: cfg.species_names(),
            }),
            Msg::MsdCsvFailed,
        ),
        DialogKind::ExportOrderHistoryCsv => (
            Some(ExportJob::ExportOrderHistoryCsv {
                path,
                history: cache.order_history.clone(),
                is_3d,
            }),
            Msg::OrderHistoryCsvFailed,
        ),
        DialogKind::ExportStructureFactorCsv => (
            cache
                .structure
                .clone()
                .map(|sq| ExportJob::ExportStructureFactorCsv { path, sq }),
            Msg::SQCsvFailed,
        ),
        DialogKind::ExportMaterialsCsv => (
            session
                .io
                .materials_to_export
                .take()
                .map(|morphology| ExportJob::ExportMaterialsCsv { path, morphology }),
            Msg::MaterialsCsvFailed,
        ),
        DialogKind::ExportMixingCsv => (
            session
                .io
                .mixing_to_export
                .take()
                .map(|mixing| ExportJob::ExportMixingCsv { path, mixing }),
            Msg::MixingCsvFailed,
        ),
        _ => (
            cache
                .density
                .clone()
                .map(|profile| ExportJob::ExportDensityProfileCsv { path, profile }),
            Msg::DensityCsvFailed,
        ),
    }
}
