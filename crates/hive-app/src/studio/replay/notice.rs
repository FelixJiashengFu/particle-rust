//! Load-notice formatting for Studio trajectory imports.

use std::path::Path;

use crate::ui::i18n::{Msg, UiLang};
use crate::ui::toasts::ToastKind;

pub(super) fn format_trajectory_load_notice(
    lang: UiLang,
    path: &Path,
    frame_count: usize,
    used_fallback: bool,
    used_synthetic_timestamps: bool,
    reconstructed_unwrapped_positions: bool,
) -> (String, ToastKind) {
    let summary = format!(
        "{}: {} ({frame_count} {})",
        lang.tr(Msg::LoadedTrajectory),
        path.display(),
        lang.tr(Msg::Frames)
    );
    let mut notes = Vec::new();
    if used_fallback {
        notes.push(lang.tr(Msg::TrajectoryFallbackNoForces));
    }
    if used_synthetic_timestamps {
        notes.push(lang.tr(Msg::TrajectorySyntheticTimestamps));
    }
    if reconstructed_unwrapped_positions {
        notes.push(lang.tr(Msg::TrajectoryReconstructedUnwrapped));
    }
    let notice = if notes.is_empty() {
        summary
    } else {
        format!("{summary} — {}", notes.join("; "))
    };
    let kind = if used_fallback {
        ToastKind::Error
    } else {
        ToastKind::Success
    };
    (notice, kind)
}
