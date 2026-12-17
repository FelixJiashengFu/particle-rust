use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use hive_analytics::ConfigMismatchPolicy;
use hive_core::{GpuStatsOut, ParticleSnapshot, SimulationConfig};
use hive_gpu::GpuSimulation;

use crate::app_state::StudioState;
use crate::config_io::LoadedConfig;
use crate::history::DEFAULT_HISTORY_MAX_BYTES;
use crate::studio::replay::{self, PreparedTrajectory};
use crate::ui::i18n::UiLang;

const STARTUP_THERMO_CAPACITY: usize = 2048;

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

/// Builds the initial `StudioState` from either a hydrated startup trajectory or a loaded YAML config.
pub fn build_startup_state(
    loaded: Option<LoadedConfig>,
    prepared: Option<&PreparedTrajectory>,
    lang: UiLang,
) -> Result<StudioState> {
    match (prepared, loaded) {
        (Some(p), _) => {
            let mut state = StudioState::from_config(
                p.hydrated.config.clone(),
                Some(p.path.clone()),
                42,
                lang,
            )?;
            state.sim.used_fallback_config = p.hydrated.used_fallback_config;
            Ok(state)
        }
        (None, Some(l)) => StudioState::from_yaml(&l.yaml_text, l.preset_id, l.file_path, 42, lang),
        (None, None) => anyhow::bail!("No startup configuration or trajectory provided"),
    }
}

/// Initializes the initial `GpuSimulation`, frame-0 snapshot, and GPU stats from a prepared
/// trajectory or YAML state.
pub fn init_startup_gpu(
    rs: &egui_wgpu::RenderState,
    state: &StudioState,
    prepared: Option<&PreparedTrajectory>,
) -> Result<(GpuSimulation, ParticleSnapshot, GpuStatsOut)> {
    match prepared {
        Some(p) => {
            let gpu_sim = GpuSimulation::from_snapshot_with_device(
                Arc::new(rs.device.clone()),
                Arc::new(rs.queue.clone()),
                state.sim.effective_config(),
                &p.hydrated.frames[0],
            )?;
            let stats = gpu_sim
                .readback_stats()
                .context("initial GPU stats readback failed")?;
            Ok((gpu_sim, (*p.hydrated.frames[0]).clone(), stats))
        }
        None => {
            let mut gpu_sim = GpuSimulation::new_with_device(
                Arc::new(rs.device.clone()),
                Arc::new(rs.queue.clone()),
                state.sim.effective_config(),
                state.sim.seed,
            )?;
            let (snap, stats) = gpu_sim
                .readback_snapshot_with_stats()
                .context("initial GPU snapshot/stats readback failed")?;
            Ok((gpu_sim, snap, stats))
        }
    }
}

/// Attaches a hydrated startup trajectory (or refreshes color mode for a normal YAML launch).
pub fn finalize_startup_trajectory(
    state: &mut StudioState,
    sim: &dyn crate::studio::sim_backend::SimulationBackend,
    camera: &mut crate::studio::camera_controller::CameraController,
    analytics: &mut crate::studio::analytics_controller::AnalyticsController,
    prepared: Option<PreparedTrajectory>,
) {
    if let Some(p) = prepared {
        replay::attach_hydrated_trajectory(
            state, sim, camera, analytics, None, &p.path, p.hydrated,
        );
    } else {
        analytics.on_color_mode_changed(state, sim);
    }
}
