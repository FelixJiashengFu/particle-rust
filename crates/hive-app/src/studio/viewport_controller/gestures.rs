use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Vec2};

use crate::app_state::{InteractiveTool, RuntimeStatusState, ToolState};
use crate::studio::camera_controller::CameraController;

/// Camera movement and brush sizing from one viewport input event.
#[derive(Debug, PartialEq)]
pub(super) enum ViewportMotion {
    Pan(Vec2),
    Orbit(Vec2),
    Roll(f32),
    Zoom(f32),
    ResizeBrush(f32),
}

impl ViewportMotion {
    pub(super) fn from_gesture(event: &Event, viewport_height: f32, brush: bool) -> Option<Self> {
        match *event {
            Event::Zoom(magnification) if magnification.is_finite() && magnification > 0.0 => {
                Some(Self::Zoom(magnification.recip()))
            }
            Event::Rotate(radians) if radians.is_finite() => Some(Self::Roll(radians)),
            Event::MouseWheel {
                unit,
                delta,
                source,
                modifiers,
                ..
            } if delta != Vec2::ZERO => {
                let precise = match source {
                    MouseWheelSource::Trackpad | MouseWheelSource::Momentum => true,
                    MouseWheelSource::Wheel => false,
                    MouseWheelSource::Unknown => unit == MouseWheelUnit::Point,
                };
                let points = delta
                    * match unit {
                        MouseWheelUnit::Point => 1.0,
                        MouseWheelUnit::Line => 40.0,
                        MouseWheelUnit::Page => viewport_height,
                    };
                // Also accept platforms that convey pinch as Ctrl+wheel.
                if modifiers.ctrl || modifiers.command {
                    Some(Self::Zoom((-points.y * 0.0022).exp()))
                } else if precise {
                    Some(Self::Pan(points))
                } else if brush {
                    Some(Self::ResizeBrush((-points.y * 0.002).exp()))
                } else {
                    Some(Self::Zoom((-points.y * 0.0022).exp()))
                }
            }
            _ => None,
        }
    }

    pub(super) fn apply(
        self,
        camera: &mut CameraController,
        runtime: &mut RuntimeStatusState,
        tool: &mut ToolState,
        size: Vec2,
    ) {
        match self {
            Self::Pan(points) => {
                runtime.follow_selected = false;
                camera
                    .camera
                    .pan_screen(points.x / size.x, points.y / size.y, size.x / size.y);
            }
            Self::Orbit(points) => {
                // Orbit axes are world-aligned. Undo the current screen roll so a drag
                // still turns the model in the direction of the pointer.
                let (sin, cos) = camera.camera.roll.sin_cos();
                let dx = cos * points.x + sin * points.y;
                let dy = cos * points.y - sin * points.x;
                camera.camera.orbit(-dx * 0.008, dy * 0.008);
            }
            Self::Roll(radians) => camera.camera.roll += radians,
            Self::Zoom(factor) => camera.camera.zoom(factor),
            Self::ResizeBrush(factor) => {
                tool.scale_brush_radius(factor);
                return;
            }
        }
        camera.cancel_glide();
    }
}

/// The scene fills the window behind the floating controls. Only the uncovered viewport
/// owns wheel/pinch/rotate events; scrolling a YAML editor must not also move the camera.
pub(super) fn handle_viewport_gestures(
    response: &egui::Response,
    camera: &mut CameraController,
    runtime: &mut RuntimeStatusState,
    tool: &mut ToolState,
    size: Vec2,
) {
    if response.hovered() {
        response.ctx.input(|input| {
            for event in &input.events {
                if let Some(motion) =
                    ViewportMotion::from_gesture(event, size.y, tool.active_tool.is_brush())
                {
                    motion.apply(camera, runtime, tool, size);
                }
            }
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum CameraDrag {
    Orbit,
    Pan,
    Zoom,
    Roll,
}

impl CameraDrag {
    pub(super) fn from_modifiers(modifiers: Modifiers) -> Option<Self> {
        match (modifiers.shift, modifiers.alt) {
            (true, true) => Some(Self::Roll),
            (true, false) => Some(Self::Pan),
            (false, true) => Some(Self::Zoom),
            (false, false) => None,
        }
    }

    pub(super) fn from_button(
        button: PointerButton,
        tool: InteractiveTool,
        is_3d: bool,
        primary_override: Option<Self>,
    ) -> Option<Self> {
        match button {
            PointerButton::Primary => primary_override.or(match tool {
                InteractiveTool::Orbit if is_3d => Some(Self::Orbit),
                InteractiveTool::Orbit | InteractiveTool::Inspect => Some(Self::Pan),
                _ => None,
            }),
            PointerButton::Secondary if tool.is_brush() && is_3d => Some(Self::Orbit),
            PointerButton::Secondary | PointerButton::Middle => Some(Self::Pan),
            _ => None,
        }
    }

    pub(super) fn motion(self, delta: Vec2) -> ViewportMotion {
        match self {
            Self::Orbit => ViewportMotion::Orbit(delta),
            Self::Pan => ViewportMotion::Pan(delta),
            Self::Zoom => ViewportMotion::Zoom((delta.y * 0.01).exp()),
            Self::Roll => ViewportMotion::Roll(delta.x * 0.008),
        }
    }
}
