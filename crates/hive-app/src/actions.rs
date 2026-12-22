//! Everything the studio can be asked to do, from the dock, the command palette or the keyboard.

use hive_core::PresetInfo;

use crate::app_state::{InteractiveTool, SingleKeyShortcutMode};
use crate::choices::ColorModeChoice;
use crate::ui::panels::{DockSide, LayoutPreset, PanelId};
use crate::ui::themes::ThemePreset;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraAction {
    Iso,
    Xy,
    Xz,
    Yz,
    Fit,
    ToggleOrthographic,
    /// Discrete orbit step in `(yaw_steps, pitch_steps)`.
    OrbitStep(i8, i8),
    /// Discrete screen-space pan step in `(right_steps, up_steps)`.
    PanStep(i8, i8),
    /// Discrete zoom step (`> 0` zooms in, `< 0` zooms out).
    ZoomStep(i8),
    /// Discrete screen-plane roll step (`> 0` clockwise, `< 0` counter-clockwise).
    RollStep(i8),
    /// Reset screen-plane roll to 0 degrees.
    ResetRoll,
}

#[derive(Clone, Copy)]
pub enum StudioAction {
    None,
    TogglePlay,
    StepOnce,
    StepBack,
    SeekFrame(usize),
    ReturnToLive,
    SetReplaySpeed(f32),
    ToggleReplayLoop,
    SetCaptureStride(u64),
    SetHistoryMaxBytes(usize),
    ResetSim,
    PassesChanged,
    SelectPreset(&'static PresetInfo),
    OpenYaml,
    OpenTrajectory,
    OpenBundle,
    SaveYaml,
    SavePng,
    SaveStudioScreenshot,
    ExportXyz,
    ExportTrajectoryXyz,
    ExportCsv,
    ExportJson,
    ExportBundle,
    Camera(CameraAction),
    /// Cycle the selected particle forward (`> 0`) or backward (`< 0`).
    CycleParticle(i8),
    ToggleLanguage,
    ToggleLeft,
    ToggleRight,
    SetTool(InteractiveTool),
    /// Move the viewport brush reticle by discrete `(right_steps, up_steps)`.
    MoveBrushReticle(i8, i8),
    /// Reset the viewport brush reticle to the viewport center.
    CenterBrushReticle,
    /// Apply the active brush once (spawn a particle or emit a brief force pulse) at the reticle.
    ApplyBrushOnce,
    /// Toggle continuous latched application for force brushes at the reticle.
    ToggleBrushLatch,
    ToggleAutoRotate,
    ToggleFollow,
    ToggleRecording,
    OpenPalette,
    OpenLab,
    OpenZao,
    OpenEnergy,
    OpenDeepmd,
    OpenUmbrella,
    ToggleHelp,
    ToggleTransparency,
    SetSingleKeyShortcutMode(SingleKeyShortcutMode),
    CycleSingleKeyShortcutMode,
    SetColorMode(ColorModeChoice),
    /// Open the inspector on its Appearance tab.
    OpenAppearance,
    SetTheme(&'static ThemePreset),
    /// Flip the panels between light and dark.
    ToggleTone,
    ApplyLayout(LayoutPreset),
    DockPanel(PanelId, DockSide),
    /// Resize a panel by discrete `(width_steps, height_steps)`.
    ResizePanel(PanelId, i8, i8),
    /// Reset a panel's size to its default.
    ResetPanelSize(PanelId),
    /// Adjust the shared-edge split ratio by discrete steps.
    AdjustSplit(i8),
    /// Reset the shared-edge split ratio to 50/50.
    ResetSplit,
}

impl StudioAction {
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Keeps the first action asked for in a frame.
    pub fn or(self, other: Self) -> Self {
        if self.is_none() {
            other
        } else {
            self
        }
    }
}
