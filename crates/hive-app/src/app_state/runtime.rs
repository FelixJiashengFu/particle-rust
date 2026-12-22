use std::path::PathBuf;

use crate::ui::palette::ModalFocusState;

/// A PNG frame sequence being written while the simulation runs.
#[derive(Debug, Clone)]
pub struct RecordingState {
    pub dir: PathBuf,
    /// Write one frame every `every` rendered frames.
    pub every: u32,
    pub frames_written: u32,
    pub frame_counter: u32,
    /// Stop after this many frames (0 = until stopped).
    pub max_frames: u32,
}

/// Per-simulation / transient runtime flags reset on YAML reload.
#[derive(Debug, Clone, Default)]
pub struct RuntimeStatusState {
    /// Keep the camera centred on the selected particle.
    pub follow_selected: bool,
    pub help_open: bool,
    pub lab_open: bool,
    pub deepmd_open: bool,
    pub deepmd_focus: ModalFocusState,
    pub umbrella_open: bool,
    pub umbrella_focus: ModalFocusState,
    pub energy_open: bool,
    pub energy_focus: ModalFocusState,
    pub zao_open: bool,
    pub zao_focus: ModalFocusState,
    recording: Option<RecordingState>,
    /// The GPU simulation lock was poisoned (a panic mid-update): stepping is paused until
    /// "Reset simulation" clears the poison and reinitialises the engine.
    gpu_fault: bool,
}

impl RuntimeStatusState {
    pub fn workspace_open(&self) -> bool {
        self.lab_open || self.zao_open || self.energy_open || self.deepmd_open || self.umbrella_open
    }

    pub fn open_umbrella(&mut self, ctx: &egui::Context) {
        self.umbrella_focus.on_open(ctx);
        self.umbrella_open = true;
        ctx.request_repaint();
    }

    pub fn close_umbrella(&mut self, ctx: &egui::Context) {
        self.umbrella_open = false;
        self.umbrella_focus.on_close(ctx);
        ctx.request_repaint();
    }

    pub fn has_gpu_fault(&self) -> bool {
        self.gpu_fault
    }

    pub fn mark_gpu_fault(&mut self) {
        self.gpu_fault = true;
    }

    pub fn clear_gpu_fault(&mut self) {
        self.gpu_fault = false;
    }

    pub fn recording(&self) -> Option<&RecordingState> {
        self.recording.as_ref()
    }

    pub fn recording_mut(&mut self) -> Option<&mut RecordingState> {
        self.recording.as_mut()
    }

    pub fn is_recording(&self) -> bool {
        self.recording.is_some()
    }

    pub fn start_recording(&mut self, state: RecordingState) {
        self.recording = Some(state);
    }

    pub fn stop_recording(&mut self) -> Option<RecordingState> {
        self.recording.take()
    }

    /// Opens the ZAO workspace, saving the currently focused Studio widget for restoration on exit.
    pub fn open_zao(&mut self, ctx: &egui::Context) {
        self.zao_focus.on_open(ctx);
        self.zao_open = true;
        ctx.request_repaint();
    }

    /// Closes the ZAO workspace and restores focus to the saved Studio widget.
    pub fn close_zao(&mut self, ctx: &egui::Context) {
        self.zao_open = false;
        self.zao_focus.on_close(ctx);
        ctx.request_repaint();
    }

    /// Clears transient per-run state (recording, GPU fault, follow target) on simulation reset.
    pub fn clear_for_reset(&mut self) {
        self.recording = None;
        self.clear_gpu_fault();
        self.follow_selected = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_fault_and_recording_lifecycle() {
        let mut rt = RuntimeStatusState::default();
        assert!(!rt.has_gpu_fault());
        assert!(!rt.is_recording());

        rt.mark_gpu_fault();
        assert!(rt.has_gpu_fault());

        rt.start_recording(RecordingState {
            dir: PathBuf::from("/tmp/rec"),
            every: 2,
            frames_written: 0,
            frame_counter: 0,
            max_frames: 10,
        });
        assert!(rt.is_recording());
        assert_eq!(rt.recording().unwrap().every, 2);
        rt.recording_mut().unwrap().frames_written = 3;
        assert_eq!(rt.recording().unwrap().frames_written, 3);

        let stopped = rt.stop_recording();
        assert!(stopped.is_some());
        assert!(!rt.is_recording());

        rt.follow_selected = true;
        rt.start_recording(RecordingState {
            dir: PathBuf::from("/tmp/rec2"),
            every: 1,
            frames_written: 1,
            frame_counter: 1,
            max_frames: 0,
        });
        rt.clear_for_reset();
        assert!(!rt.has_gpu_fault());
        assert!(!rt.is_recording());
        assert!(!rt.follow_selected);
    }
}
