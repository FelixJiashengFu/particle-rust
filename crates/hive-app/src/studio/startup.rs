use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use hive_analytics::ConfigMismatchPolicy;
use hive_core::{ParticleSnapshot, SimulationConfig};
use hive_gpu::GpuSimulation;

use crate::app_state::StudioState;
use crate::cli::GuiArgs;
use crate::config_io::{load_config_source, LoadedConfig};
use crate::history::DEFAULT_HISTORY_MAX_BYTES;
use crate::studio::bundle::{self, BundleLoadResult, PreparedAnalyticsBundle};
use crate::studio::io_worker::LoadedStudioData;
use crate::studio::replay::{self, PreparedTrajectory};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::toasts::ToastKind;

const STARTUP_THERMO_CAPACITY: usize = 2048;

/// Resolved startup payload before entering `eframe::run_native`.
pub struct ResolvedStartup {
    pub loaded: Option<LoadedConfig>,
    pub prepared: Option<PreparedTrajectory>,
    pub prepared_analytics_bundle: Option<PreparedAnalyticsBundle>,
    pub pending_lab_bundle: Option<PathBuf>,
    pub gui_args: GuiArgs,
}

/// Resolves startup trajectory or `hive-study/2` bundle (including `Lab`/`Zao` dispatch).
pub fn resolve_launch_payload(
    mut loaded: Option<LoadedConfig>,
    startup_trajectory: Option<PathBuf>,
    startup_bundle: Option<PathBuf>,
    mut gui_args: GuiArgs,
) -> Result<ResolvedStartup> {
    if let Some(bundle_dir) = startup_bundle {
        let outcome = bundle::prepare_bundle_run(
            &bundle_dir,
            None,
            DEFAULT_HISTORY_MAX_BYTES,
            STARTUP_THERMO_CAPACITY,
            loaded.as_ref().map(|l| &l.config),
            ConfigMismatchPolicy::Error,
        )
        .map_err(|err| anyhow::anyhow!(err))?;
        return match outcome {
            BundleLoadResult::Trajectory(prepared) => Ok(ResolvedStartup {
                loaded,
                prepared: Some(*prepared),
                prepared_analytics_bundle: None,
                pending_lab_bundle: None,
                gui_args,
            }),
            BundleLoadResult::AnalyticsOnly(prepared) => {
                if loaded.is_none() && prepared.config.is_none() {
                    loaded = Some(load_config_source(None, None, "01_morse_liquids")?);
                }
                Ok(ResolvedStartup {
                    loaded,
                    prepared: None,
                    prepared_analytics_bundle: Some(*prepared),
                    pending_lab_bundle: None,
                    gui_args,
                })
            }
            BundleLoadResult::OpenLab(dir) => {
                gui_args.lab = true;
                if loaded.is_none() {
                    loaded = Some(load_config_source(None, None, "21_graphene")?);
                }
                Ok(ResolvedStartup {
                    loaded,
                    prepared: None,
                    prepared_analytics_bundle: None,
                    pending_lab_bundle: Some(dir),
                    gui_args,
                })
            }
            BundleLoadResult::OpenZao(dir) => {
                gui_args.zao_bundle = Some(dir);
                if loaded.is_none() {
                    loaded = Some(load_config_source(None, None, "01_morse_liquids")?);
                }
                Ok(ResolvedStartup {
                    loaded,
                    prepared: None,
                    prepared_analytics_bundle: None,
                    pending_lab_bundle: None,
                    gui_args,
                })
            }
        };
    }

    let prepared = startup_trajectory
        .as_deref()
        .map(|p| prepare_startup_trajectory(p, loaded.as_ref().map(|l| &l.config)))
        .transpose()?;
    Ok(ResolvedStartup {
        loaded,
        prepared,
        prepared_analytics_bundle: None,
        pending_lab_bundle: None,
        gui_args,
    })
}

/// Parses and hydrates a CLI startup trajectory before opening the GUI window.
/// Fails fast when an explicit `--config` or `--preset` does not match the trajectory species.
pub fn prepare_startup_trajectory(
    path: &Path,
    explicit_config: Option<&SimulationConfig>,
) -> Result<PreparedTrajectory> {
    replay::prepare_trajectory_from_path(
        path,
        DEFAULT_HISTORY_MAX_BYTES,
        STARTUP_THERMO_CAPACITY,
        explicit_config,
        ConfigMismatchPolicy::Error,
    )
    .map_err(|err| anyhow::anyhow!(err))
}

/// Builds the initial `StudioState` from a hydrated startup trajectory, analytics-only bundle,
/// or loaded YAML config.
pub fn build_startup_state(
    loaded: Option<LoadedConfig>,
    prepared: Option<&PreparedTrajectory>,
    prepared_analytics: Option<&PreparedAnalyticsBundle>,
    lang: UiLang,
) -> Result<StudioState> {
    match (prepared, prepared_analytics, loaded) {
        (Some(p), _, _) => {
            let seed = p.bundle.as_ref().map_or(42, |b| b.seed);
            let mut state = StudioState::from_config(
                p.hydrated.config.clone(),
                Some(p.path.clone()),
                seed,
                lang,
            )?;
            state.sim.used_fallback_config = p.hydrated.used_fallback_config;
            Ok(state)
        }
        (None, Some(ab), _) if ab.config.is_some() => StudioState::from_config(
            ab.config.clone().expect("checked above"),
            Some(ab.bundle_dir.clone()),
            ab.bundle.seed,
            lang,
        ),
        (None, _, Some(l)) => {
            StudioState::from_yaml(&l.yaml_text, l.preset_id, l.file_path, 42, lang)
        }
        (None, _, None) => anyhow::bail!("No startup configuration or trajectory provided"),
    }
}

/// Initializes the initial `GpuSimulation` and frame-0 snapshot from a prepared trajectory or YAML state.
pub fn init_startup_gpu(
    rs: &egui_wgpu::RenderState,
    state: &StudioState,
    prepared: Option<&PreparedTrajectory>,
) -> Result<(GpuSimulation, ParticleSnapshot)> {
    match prepared {
        Some(p) => {
            let gpu_sim = GpuSimulation::from_snapshot_with_device(
                Arc::new(rs.device.clone()),
                Arc::new(rs.queue.clone()),
                state.sim.effective_config(),
                &p.hydrated.frames[0],
            )?;
            Ok((gpu_sim, (*p.hydrated.frames[0]).clone()))
        }
        None => {
            let gpu_sim = GpuSimulation::new_with_device(
                Arc::new(rs.device.clone()),
                Arc::new(rs.queue.clone()),
                state.sim.effective_config(),
                state.sim.seed,
            )?;
            let snap = gpu_sim
                .readback_snapshot()
                .context("initial GPU snapshot readback failed")?;
            Ok((gpu_sim, snap))
        }
    }
}

/// Applies a trajectory-free study bundle to `AnalyticsCache` without disturbing the live 3D
/// GPU viewport, pausing live simulation readback into `ThermoHistory`.
pub(crate) fn apply_analytics_bundle(
    state: &mut StudioState,
    analytics: &mut crate::studio::analytics_controller::AnalyticsController,
    prepared: PreparedAnalyticsBundle,
) {
    let lang = state.chrome.lang;
    let study_name = prepared.bundle.study_name.clone();
    analytics
        .cache
        .apply_analytics_bundle(prepared.thermo_history, prepared.bundle);
    state.sim.pause();
    state.notify(
        format!("{}: {study_name}", lang.tr(Msg::BundleLoadedAnalyticsOnly)),
        ToastKind::Success,
    );
}

/// Attaches a hydrated startup trajectory or analytics-only bundle (or refreshes color mode for a
/// normal YAML launch).
pub fn finalize_startup_trajectory(
    state: &mut StudioState,
    sim: &dyn crate::studio::sim_backend::SimulationBackend,
    camera: &mut crate::studio::camera_controller::CameraController,
    analytics: &mut crate::studio::analytics_controller::AnalyticsController,
    prepared: Option<PreparedTrajectory>,
    prepared_analytics: Option<PreparedAnalyticsBundle>,
) {
    if let Some(p) = prepared {
        analytics.cache.bundle = p.bundle;
        replay::attach_hydrated_trajectory(
            state, sim, camera, analytics, None, &p.path, p.hydrated,
        );
    } else if let Some(ab) = prepared_analytics {
        analytics.on_color_mode_changed(state, sim);
        apply_analytics_bundle(state, analytics, ab);
    } else {
        analytics.on_color_mode_changed(state, sim);
    }
}

pub(crate) fn poll_background_io_if_studio_active<
    B: crate::studio::sim_backend::SimulationBackend,
>(
    session: &mut crate::studio::session::StudioSession<B>,
    ctx: &egui::Context,
    render_rgba: impl FnMut(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        [u32; 2],
    ) -> Result<Vec<u8>>,
) -> bool {
    if session.state.runtime.workspace_open() {
        return false;
    }
    poll_background_io_with_backend(session, ctx, render_rgba);
    true
}

pub(crate) fn poll_background_io_with_backend<B: crate::studio::sim_backend::SimulationBackend>(
    session: &mut crate::studio::session::StudioSession<B>,
    ctx: &egui::Context,
    render_rgba: impl FnMut(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        [u32; 2],
    ) -> Result<Vec<u8>>,
) {
    crate::studio::io_worker::IoWorker::poll_dialog_and_export_io(session, ctx, render_rgba);
    for outcome in session.io.poll_trajectory_loads() {
        match outcome.result {
            Ok(LoadedStudioData::Trajectory(prepared)) => {
                replay::commit_prepared_trajectory(
                    &mut session.state,
                    &session.sim,
                    &mut session.camera,
                    &mut session.analytics,
                    session.panels.layout.as_ref(),
                    *prepared,
                );
            }
            Ok(LoadedStudioData::AnalyticsBundle(prepared)) => {
                apply_analytics_bundle(&mut session.state, &mut session.analytics, *prepared);
            }
            Err(detail) => {
                replay::report_trajectory_load_failed(&mut session.state, &detail);
            }
        }
    }
}
