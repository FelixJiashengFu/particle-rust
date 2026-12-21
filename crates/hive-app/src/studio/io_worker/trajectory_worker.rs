//! Background worker thread for Extended XYZ trajectories and `hive-study/2` bundles.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};

use anyhow::Result;
use hive_analytics::ConfigMismatchPolicy;
use hive_core::SimulationConfig;

use crate::studio::bundle::{self, BundleLoadResult, BundleRunSelection};
use crate::studio::replay;

use super::TrajectoryLoadOutcome;

/// Workspace redirect produced when a `hive-study/2` bundle belongs to Materials Lab or ZAO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleWorkspaceDispatch {
    OpenLab(PathBuf),
    OpenZao(PathBuf),
}

/// Completed Studio payload returned by the background trajectory/bundle worker.
pub enum LoadedStudioData {
    Trajectory(Box<replay::PreparedTrajectory>),
    AnalyticsBundle(Box<bundle::PreparedAnalyticsBundle>),
}

pub(super) enum TrajectoryLoadSource {
    File(PathBuf),
    Bundle {
        dir: PathBuf,
        selection: Option<BundleRunSelection>,
    },
}

pub(super) struct TrajectoryLoadRequest {
    pub(super) max_bytes: usize,
    pub(super) thermo_capacity: usize,
    pub(super) generation: u64,
    pub(super) source: TrajectoryLoadSource,
    pub(super) active_config: Option<SimulationConfig>,
    pub(super) ctx: egui::Context,
}

pub(super) fn spawn_trajectory_worker(
    out_tx: mpsc::Sender<TrajectoryLoadOutcome>,
    ws_tx: mpsc::Sender<(u64, BundleWorkspaceDispatch)>,
    latest_gen: Arc<AtomicU64>,
) -> Result<mpsc::Sender<TrajectoryLoadRequest>> {
    let (req_tx, req_rx) = mpsc::channel::<TrajectoryLoadRequest>();
    std::thread::Builder::new()
        .name("hive-trajectory-loader".to_string())
        .spawn(move || {
            while let Ok(req) = req_rx.recv() {
                if req.generation != latest_gen.load(Ordering::Acquire) {
                    continue;
                }
                let outcome = match req.source {
                    TrajectoryLoadSource::File(ref path) => replay::prepare_trajectory_from_path(
                        path,
                        req.max_bytes,
                        req.thermo_capacity,
                        req.active_config.as_ref(),
                        ConfigMismatchPolicy::FallbackToSynthesized,
                    )
                    .map(|p| BundleLoadResult::Trajectory(Box::new(p))),
                    TrajectoryLoadSource::Bundle { ref dir, selection } => {
                        bundle::prepare_bundle_run(
                            dir,
                            selection,
                            req.max_bytes,
                            req.thermo_capacity,
                            req.active_config.as_ref(),
                            ConfigMismatchPolicy::FallbackToSynthesized,
                        )
                    }
                };
                if req.generation != latest_gen.load(Ordering::Acquire) {
                    continue;
                }
                match outcome {
                    Ok(BundleLoadResult::Trajectory(prepared)) => {
                        let _ = out_tx.send(TrajectoryLoadOutcome {
                            generation: req.generation,
                            result: Ok(LoadedStudioData::Trajectory(prepared)),
                        });
                    }
                    Ok(BundleLoadResult::AnalyticsOnly(prepared)) => {
                        let _ = out_tx.send(TrajectoryLoadOutcome {
                            generation: req.generation,
                            result: Ok(LoadedStudioData::AnalyticsBundle(prepared)),
                        });
                    }
                    Ok(BundleLoadResult::OpenLab(dir)) => {
                        let _ = ws_tx.send((req.generation, BundleWorkspaceDispatch::OpenLab(dir)));
                    }
                    Ok(BundleLoadResult::OpenZao(dir)) => {
                        let _ = ws_tx.send((req.generation, BundleWorkspaceDispatch::OpenZao(dir)));
                    }
                    Err(err) => {
                        let _ = out_tx.send(TrajectoryLoadOutcome {
                            generation: req.generation,
                            result: Err(err),
                        });
                    }
                }
                req.ctx.request_repaint();
            }
        })?;
    Ok(req_tx)
}

pub(crate) fn handle_dropped_paths<B: crate::studio::sim_backend::SimulationBackend>(
    ctx: &egui::Context,
    session: &mut crate::studio::session::StudioSession<B>,
) {
    let lang = session.state.chrome.lang;
    let dropped: Vec<PathBuf> = ctx.input(|i| {
        i.raw
            .dropped_files
            .iter()
            .map(|f| f.path().to_path_buf())
            .collect()
    });
    let Some(path) = dropped.into_iter().find(|p| {
        p.is_dir()
            || replay::is_trajectory_path(p)
            || p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("yml") || e.eq_ignore_ascii_case("yaml"))
    }) else {
        return;
    };
    if path.is_dir() {
        session
            .io
            .enqueue_bundle_load(path, None, ctx, &mut session.state, &session.analytics);
    } else if replay::is_trajectory_path(&path) {
        session
            .io
            .enqueue_trajectory_load(path, ctx, &mut session.state, &session.analytics);
    } else {
        match crate::config_io::read_yaml_file_bounded(&path) {
            Ok(text) => {
                if crate::studio::input::reload_simulation_from_yaml(
                    session,
                    &text,
                    None,
                    Some(path.clone()),
                    true,
                ) {
                    session.io.invalidate_trajectory_loads();
                    session.state.notify(
                        format!(
                            "{}: {}",
                            lang.tr(crate::ui::i18n::Msg::LoadedDropped),
                            path.display()
                        ),
                        crate::ui::toasts::ToastKind::Success,
                    );
                }
            }
            Err(e) => session.state.set_status(
                format!("{}: {e}", lang.tr(crate::ui::i18n::Msg::DropReadFailed)),
                true,
            ),
        }
    }
}
