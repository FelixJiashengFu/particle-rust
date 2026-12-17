//! Applies completed background export outcomes on the UI thread, emitting localized toasts
//! and performing epoch/step-guarded `AnalyticsController::cache` synchronization.
use super::jobs::{BundleCacheSync, ExportError, ExportOutcome, ExportSuccess};
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::i18n::Msg;
use crate::ui::toasts::ToastKind;

pub(super) fn apply_export_outcome<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    outcome: ExportOutcome,
) {
    let lang = session.state.chrome.lang;
    if outcome.empty_selection_warning {
        session.state.notify(
            lang.tr(Msg::ExportEmptySelectionWarning).to_string(),
            ToastKind::Info,
        );
    }
    if let Some(sync) = outcome.cache_sync {
        sync_bundle_cache_if_current(session, sync);
    }
    match outcome.result {
        Ok(ExportSuccess::SavedYaml) => {
            session.state.sim.active_file_path = Some(outcome.path.clone());
            session.state.notify(
                format!("{}: {}", lang.tr(Msg::Saved), outcome.path.display()),
                ToastKind::Success,
            );
        }
        Ok(ExportSuccess::SavedPng) => session.state.notify(
            format!("{}: {}", lang.tr(Msg::SavedPng), outcome.path.display()),
            ToastKind::Success,
        ),
        Ok(ExportSuccess::ExportedFile) => session.state.notify(
            format!("{}: {}", lang.tr(Msg::Exported), outcome.path.display()),
            ToastKind::Success,
        ),
        Ok(ExportSuccess::ExportedTrajectory { frame_count }) => session.state.notify(
            format!(
                "{}: {} ({} {})",
                lang.tr(Msg::ExportedTrajectory),
                outcome.path.display(),
                frame_count,
                lang.tr(Msg::Frames)
            ),
            ToastKind::Success,
        ),
        Ok(ExportSuccess::ExportedBundle { file_count }) => session.state.notify(
            format!(
                "{} ({} {}): {}",
                lang.tr(Msg::ExportedAnalyticsBundle),
                file_count,
                lang.tr(Msg::Files),
                outcome.path.display()
            ),
            ToastKind::Success,
        ),
        Err(ExportError::SelectionLimit(limit)) => session.state.set_status(
            lang.tr(Msg::ExportSelectionLimit)
                .replace("{limit}", &limit.to_string()),
            true,
        ),
        Err(ExportError::Io { fail_msg, detail }) => session
            .state
            .set_status(format!("{}: {detail}", lang.tr(fail_msg)), true),
    }
}

fn sync_bundle_cache_if_current<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    sync: BundleCacheSync,
) {
    if !session.state.sim.is_live() || session.state.export_uses_active_selection() {
        return;
    }
    let epoch_matches = session.sim.sim_epoch().ok() == Some(sync.sim_epoch);
    let step_matches = session.sim.step_count().ok() == Some(sync.step);
    if !epoch_matches || !step_matches {
        return;
    }
    let cache = &mut session.analytics.cache;
    cache.set_velocity_hist(Some(sync.velocity_hist));
    if let Some(rdf) = sync.rdf {
        cache.set_rdf(rdf, &sync.snapshot);
    }
    if let Some(density) = sync.density_profile {
        cache.set_density_profile(Some(density));
    }
    if let Some(ord) = sync.order {
        cache.set_order(ord, &sync.snapshot);
    }
    if let Some(cl) = sync.clusters {
        cache.set_clusters(Some(cl));
    }
    if let Some(mat) = sync.materials {
        cache.materials = Some(mat);
        cache.materials_error = None;
    }
    cache.last_heavy_step = Some(sync.step);
}
