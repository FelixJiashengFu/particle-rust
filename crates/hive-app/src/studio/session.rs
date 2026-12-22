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

impl<B: SimulationBackend> StudioSession<B> {
    /// Stops any active recording and switches into the Materials Lab workspace.
    pub fn open_lab(&mut self, ctx: &egui::Context) {
        self.enter_modal_workspace(ctx, true);
    }

    /// Stops any active recording and switches into the ZAO workspace.
    pub fn open_zao(&mut self, ctx: &egui::Context) {
        self.enter_modal_workspace(ctx, false);
    }

    pub fn open_energy(&mut self, ctx: &egui::Context) {
        self.prepare_workspace();
        self.state.runtime.energy_focus.on_open(ctx);
        self.state.runtime.energy_open = true;
        ctx.request_repaint();
    }

    pub fn open_deepmd(&mut self, ctx: &egui::Context) {
        self.prepare_workspace();
        self.state.runtime.deepmd_focus.on_open(ctx);
        self.state.runtime.deepmd_open = true;
        ctx.request_repaint();
    }

    pub fn open_umbrella(&mut self, ctx: &egui::Context) {
        self.prepare_workspace();
        self.state.runtime.open_umbrella(ctx);
    }

    fn prepare_workspace(&mut self) {
        self.state.tool.clear_brush_actuation();
        self.io.stop_recording(&mut self.state);
    }

    fn enter_modal_workspace(&mut self, ctx: &egui::Context, lab: bool) {
        self.prepare_workspace();
        if lab {
            self.state.runtime.lab_open = true;
            ctx.request_repaint();
        } else {
            // Saves the focused Studio widget so closing ZAO hands focus back.
            self.state.runtime.open_zao(ctx);
        }
    }
}
