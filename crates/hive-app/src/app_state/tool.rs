/// Interactive viewport tool mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractiveTool {
    Orbit,
    Inspect,
    Attract,
    Repel,
    Vortex,
    Heat,
    Freeze,
    Spawn,
}

impl InteractiveTool {
    pub const ALL: [Self; 8] = [
        Self::Orbit,
        Self::Inspect,
        Self::Attract,
        Self::Repel,
        Self::Vortex,
        Self::Heat,
        Self::Freeze,
        Self::Spawn,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::Inspect => "Inspect",
            Self::Attract => "Attract",
            Self::Repel => "Repel",
            Self::Vortex => "Vortex",
            Self::Heat => "Heat",
            Self::Freeze => "Freeze",
            Self::Spawn => "Spawn",
        }
    }

    pub fn shortcut(self) -> &'static str {
        match self {
            Self::Orbit => "1",
            Self::Inspect => "2",
            Self::Attract => "3",
            Self::Repel => "4",
            Self::Vortex => "5",
            Self::Heat => "6",
            Self::Freeze => "7",
            Self::Spawn => "8",
        }
    }

    pub fn is_brush(self) -> bool {
        matches!(
            self,
            Self::Attract | Self::Repel | Self::Vortex | Self::Heat | Self::Freeze | Self::Spawn
        )
    }
}

/// Interactive viewport tool, brush parameters, and particle selection.
pub struct ToolState {
    pub active_tool: InteractiveTool,
    pub brush_radius: f32,
    pub brush_strength: f32,
    pub spawn_species_idx: usize,
    pub selected_orig_id: Option<u32>,
    /// Normalized viewport coordinates `[u, v]` in `[0, 1]^2` for the steerable brush reticle.
    pub brush_cursor_uv: [f32; 2],
    /// Whether a force brush is continuously latched on at the reticle.
    pub brush_latched: bool,
    /// Remaining frames for a single-trigger brush pulse (or `1` pending spawn trigger).
    pub brush_pulse_frames: u8,
}

impl ToolState {
    /// Initializes tool defaults sized to the simulation box in `cfg`.
    pub fn for_config(cfg: &hive_core::SimulationConfig) -> Self {
        let box_arr = cfg
            .simulation
            .size
            .as_array(cfg.simulation.three_dimensions);
        let box_min = if cfg.simulation.three_dimensions {
            box_arr[0].min(box_arr[1]).min(box_arr[2])
        } else {
            box_arr[0].min(box_arr[1])
        };
        Self::for_box(box_min)
    }

    /// Initializes tool defaults with a brush radius scaled to the simulation box minimum axis.
    fn for_box(raw_box_min: f32) -> Self {
        let box_min = if raw_box_min.is_finite() {
            raw_box_min
        } else {
            16.0
        };
        Self {
            active_tool: InteractiveTool::Orbit,
            brush_radius: (box_min * 0.14).clamp(4.0, 40.0),
            brush_strength: 25.0,
            spawn_species_idx: 0,
            selected_orig_id: None,
            brush_cursor_uv: [0.5, 0.5],
            brush_latched: false,
            brush_pulse_frames: 0,
        }
    }

    /// Stops any active keyboard/button brush actuation (latched hold or timed pulse).
    pub fn clear_brush_actuation(&mut self) {
        self.brush_latched = false;
        self.brush_pulse_frames = 0;
    }

    /// Clears particle selection and any active brush actuation on simulation reset.
    pub fn reset_for_sim_reset(&mut self) {
        self.selected_orig_id = None;
        self.clear_brush_actuation();
    }

    /// Selects a viewport tool, clearing any brush actuation if the tool changes.
    pub fn select_tool(&mut self, tool: InteractiveTool) {
        if self.active_tool != tool {
            self.active_tool = tool;
            self.clear_brush_actuation();
        }
    }

    /// Nudges the keyboard-steerable brush reticle by `(dx, dy)` steps.
    pub fn nudge_brush_reticle(&mut self, dx: i8, dy: i8) {
        const BRUSH_RETICLE_STEP_UV: f32 = 0.05;
        self.brush_cursor_uv[0] =
            (self.brush_cursor_uv[0] + f32::from(dx) * BRUSH_RETICLE_STEP_UV).clamp(0.0, 1.0);
        self.brush_cursor_uv[1] =
            (self.brush_cursor_uv[1] - f32::from(dy) * BRUSH_RETICLE_STEP_UV).clamp(0.0, 1.0);
    }

    /// Centers the brush reticle at the middle of the viewport.
    pub fn center_brush_reticle(&mut self) {
        self.brush_cursor_uv = [0.5, 0.5];
    }

    /// Scales the brush radius by `factor`, clamped to `[1.0, 200.0]`.
    pub fn scale_brush_radius(&mut self, factor: f32) {
        self.brush_radius = (self.brush_radius * factor).clamp(1.0, 200.0);
    }

    /// Triggers a single brush pulse (1 frame for Spawn, 6 frames for force brushes).
    pub fn trigger_brush_pulse(&mut self) -> bool {
        const FORCE_BRUSH_PULSE_FRAMES: u8 = 6;
        if !self.active_tool.is_brush() {
            return false;
        }
        if self.active_tool == InteractiveTool::Spawn {
            self.brush_pulse_frames = 1;
        } else {
            self.brush_pulse_frames = self.brush_pulse_frames.max(FORCE_BRUSH_PULSE_FRAMES);
        }
        true
    }

    /// Consumes one frame of an active brush pulse.
    pub fn consume_brush_pulse_frame(&mut self) {
        self.brush_pulse_frames = self.brush_pulse_frames.saturating_sub(1);
    }

    /// Toggles continuous latch for force brushes; returns `Some(new_latched)` or `None` if not applicable.
    pub fn toggle_brush_latch(&mut self) -> Option<bool> {
        if self.active_tool.is_brush() && self.active_tool != InteractiveTool::Spawn {
            self.brush_latched = !self.brush_latched;
            Some(self.brush_latched)
        } else {
            self.brush_latched = false;
            None
        }
    }
}
