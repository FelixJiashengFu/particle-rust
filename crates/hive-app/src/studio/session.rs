use crate::app_state::StudioState;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::io_worker::IoWorker;
use crate::studio::panel_controller::PanelController;
use crate::studio::sim_backend::SimulationBackend;
use crate::ui::palette::{ModalFocusState, PaletteState};

/// Bundles all non-GPU Studio controllers and state for a simulation session.
///
/// Generic over [`SimulationBackend`] so both the desktop `eframe` shell (`GpuSimHandle`)
/// and headless unit tests (`MockSimBackend`) share the exact same controller dispatch paths
/// without depending on `wgpu` or `eframe::CreationContext`.
pub struct StudioSession<B: SimulationBackend> {
    pub sim: B,
    pub state: StudioState,
    pub camera: CameraController,
    pub panels: PanelController,
    pub analytics: AnalyticsController,
    pub io: IoWorker,
    pub palette: PaletteState,
    pub help_focus: ModalFocusState,
}
