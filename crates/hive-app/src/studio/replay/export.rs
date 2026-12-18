use std::sync::Arc;

use hive_core::ParticleSnapshot;

#[cfg(test)]
use crate::app_state::StudioState;
#[cfg(test)]
use crate::studio::analytics_controller::AnalyticsController;
#[cfg(test)]
use crate::studio::sim_backend::{readback_or_report, SimulationBackend};
#[cfg(test)]
use crate::ui::i18n::Msg;

/// Pure CPU assembly and optional per-frame selection filtering for trajectory exports.
/// Returns `Err(limit)` when active selection filters exceed the heavy-particle guard.
pub fn assemble_trajectory_frames_for_export(
    mut frames: Vec<Arc<ParticleSnapshot>>,
    tip: Option<ParticleSnapshot>,
    is_live: bool,
    selection: &crate::export_helpers::SelectionSnapshot,
) -> Result<Vec<Arc<ParticleSnapshot>>, usize> {
    if let Some(tip) = tip {
        let extends_history = frames
            .last()
            .is_some_and(|last| is_live && tip.step > last.step && tip.len() == last.len());
        if frames.is_empty() || extends_history {
            frames.push(Arc::new(tip));
        }
    }
    if selection.use_active_selection {
        let max_count = frames.iter().map(|f| f.len()).max().unwrap_or(0);
        if selection.exceeds_heavy_limit(max_count) {
            return Err(hive_analytics::DEFAULT_MAX_HEAVY_PARTICLES);
        }
        frames = frames
            .into_iter()
            .map(|frame| Arc::new(selection.filtered_snapshot(&frame)))
            .collect();
    }
    Ok(frames)
}

/// The frames to export as a trajectory: the buffered history, extended by the live tip when
/// the run has advanced past the last captured frame (and the tip is compatible).
/// When `ExportScope::ActiveSelection` is enabled with active filters/brush, each frame is
/// filtered using the unified CPU selection predicate.
#[cfg(test)]
pub fn trajectory_frames_for_export(
    state: &mut StudioState,
    sim: &dyn SimulationBackend,
    analytics: &AnalyticsController,
) -> Option<Vec<Arc<ParticleSnapshot>>> {
    let frames = analytics.history.frames_vec();
    let tip = readback_or_report(state, sim, sim.readback_snapshot())?;
    let selection = crate::export_helpers::SelectionSnapshot::from_state(state);
    match assemble_trajectory_frames_for_export(
        frames,
        Some(tip),
        AnalyticsController::is_live(state),
        &selection,
    ) {
        Ok(frames) => Some(frames),
        Err(limit) => {
            state.set_status(
                state
                    .chrome
                    .lang
                    .tr(Msg::ExportSelectionLimit)
                    .replace("{limit}", &limit.to_string()),
                true,
            );
            None
        }
    }
}
