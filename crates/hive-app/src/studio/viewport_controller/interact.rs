use std::time::{Duration, Instant};

use egui::{Event, PointerButton, Rect, Vec2};
use hive_gpu::{BrushMode, BrushPreview, BrushState};

use crate::app_state::{InteractiveTool, StudioState};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::sim_backend::SimulationBackend;

use super::gestures::{handle_viewport_gestures, CameraDrag};
use super::ViewportController;

/// Per-frame geometry and response context shared across viewport interaction helpers.
struct ViewportFrame<'a> {
    resp: &'a egui::Response,
    rect: Rect,
    size: Vec2,
    aspect: f32,
    is_3d: bool,
}

impl ViewportController {
    pub(super) fn input_response(
        &mut self,
        ui: &mut egui::Ui,
        modal_owns_input: bool,
    ) -> Option<egui::Response> {
        let suspended = modal_owns_input || self.suspend_until_release;
        self.suspend_until_release = suspended && ui.input(|i| i.pointer.any_down());
        if suspended {
            self.primary_override = None;
            return None;
        }
        Some(ui.allocate_rect(ui.max_rect(), egui::Sense::click_and_drag()))
    }

    pub(super) fn interact(
        &mut self,
        resp: &egui::Response,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        camera: &mut CameraController,
        analytics: &mut AnalyticsController,
    ) -> (Option<BrushPreview>, BrushState) {
        let rect = resp.rect;
        let size = rect.size().max(Vec2::splat(1.0));
        let frame = ViewportFrame {
            resp,
            rect,
            size,
            aspect: size.x / size.y,
            is_3d: state.sim.effective_config().simulation.three_dimensions,
        };
        if let Some(modifiers) = resp.ctx.input(|i| {
            i.events.iter().rev().find_map(|event| match event {
                Event::PointerButton {
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers,
                    ..
                } => Some(*modifiers),
                _ => None,
            })
        }) {
            self.primary_override = CameraDrag::from_modifiers(modifiers);
        }

        handle_viewport_gestures(resp, camera, &mut state.runtime, &mut state.tool, size);

        let (primary_down, pointer_delta) = resp
            .ctx
            .input(|i| (i.pointer.primary_down(), i.pointer.delta()));
        let pointer_brush_active = self.primary_override.is_none()
            && ((primary_down && (resp.is_pointer_button_down_on() || resp.dragged()))
                || resp.clicked());

        self.update_pointer_uv(&frame, pointer_delta, pointer_brush_active, state);
        let brush_result = self.actuate_brush(&frame, state, sim, camera, pointer_brush_active);
        self.handle_camera_drag(&frame, state, camera);
        self.pick_particle_at_click(&frame, state, sim, camera, analytics);

        brush_result
    }

    fn update_pointer_uv(
        &mut self,
        frame: &ViewportFrame<'_>,
        pointer_delta: Vec2,
        pointer_brush_active: bool,
        state: &mut StudioState,
    ) {
        let resp = frame.resp;
        let rect = frame.rect;
        if let Some(pointer_pos) = resp.hover_pos().or_else(|| {
            pointer_brush_active
                .then(|| resp.interact_pointer_pos())
                .flatten()
        }) {
            let moved = pointer_delta != Vec2::ZERO || self.last_pointer_pos != Some(pointer_pos);
            self.last_pointer_pos = Some(pointer_pos);
            if moved || pointer_brush_active {
                let tool = &mut state.tool;
                tool.brush_cursor_uv = [
                    ((pointer_pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
                    ((pointer_pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0),
                ];
            }
        } else if !resp.ctx.input(|i| i.pointer.has_pointer()) {
            self.last_pointer_pos = None;
        }
    }

    fn actuate_brush(
        &mut self,
        frame: &ViewportFrame<'_>,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        camera: &CameraController,
        pointer_brush_active: bool,
    ) -> (Option<BrushPreview>, BrushState) {
        let mut active_brush = BrushState::default();
        if !state.tool.active_tool.is_brush() {
            return (None, active_brush);
        }
        let Some(hit) =
            camera
                .camera
                .brush_plane_hit(state.tool.brush_cursor_uv, frame.aspect, frame.is_3d)
        else {
            return (None, active_brush);
        };
        let gpu_mode = match state.tool.active_tool {
            InteractiveTool::Attract => BrushMode::Attract,
            InteractiveTool::Repel => BrushMode::Repel,
            InteractiveTool::Vortex => BrushMode::Vortex,
            InteractiveTool::Heat => BrushMode::Heat,
            InteractiveTool::Freeze => BrushMode::Freeze,
            _ => BrushMode::Off,
        };
        let brush_preview = Some(BrushPreview {
            active: true,
            mode: gpu_mode,
            position: hit,
            radius: state.tool.brush_radius,
            strength: state.tool.brush_strength,
        });

        let pulse_active = state.tool.brush_pulse_frames > 0;
        let latched_active =
            state.tool.brush_latched && state.tool.active_tool != InteractiveTool::Spawn;

        if state.sim.is_replaying() {
            if pulse_active || frame.resp.clicked() {
                let msg = state
                    .chrome
                    .lang
                    .tr(crate::ui::i18n::Msg::ReplayBrushReadOnly);
                state.notify(msg, crate::ui::toasts::ToastKind::Info);
            }
            state.tool.clear_brush_actuation();
        } else if state.tool.active_tool == InteractiveTool::Spawn {
            if pulse_active {
                state.tool.clear_brush_actuation();
                if let Err(err) = sim.spawn_particle(state.tool.spawn_species_idx, hit, [0.0; 3]) {
                    sim.report_lock_error(state, &err);
                }
                self.last_spawn_time = Instant::now();
            } else if pointer_brush_active
                && (frame.resp.clicked()
                    || self.last_spawn_time.elapsed() >= Duration::from_millis(45))
            {
                if let Err(err) = sim.spawn_particle(state.tool.spawn_species_idx, hit, [0.0; 3]) {
                    sim.report_lock_error(state, &err);
                }
                self.last_spawn_time = Instant::now();
            }
        } else {
            if pointer_brush_active || pulse_active || latched_active {
                let (view_dir, _, _, _) = camera.camera.basis();
                active_brush = BrushState {
                    mode: gpu_mode,
                    position: hit,
                    direction: [view_dir.x, view_dir.y, view_dir.z],
                    radius: state.tool.brush_radius,
                    strength: state.tool.brush_strength,
                };
            }
            if pulse_active {
                state.tool.consume_brush_pulse_frame();
            }
            if state.tool.brush_pulse_frames > 0 || latched_active {
                frame.resp.ctx.request_repaint();
            }
        }

        (brush_preview, active_brush)
    }

    fn handle_camera_drag(
        &self,
        frame: &ViewportFrame<'_>,
        state: &mut StudioState,
        camera: &mut CameraController,
    ) {
        let drag = frame.resp.drag_delta();
        if drag == Vec2::ZERO {
            return;
        }
        if let Some(button) = [
            PointerButton::Secondary,
            PointerButton::Middle,
            PointerButton::Primary,
        ]
        .into_iter()
        .find(|&button| frame.resp.dragged_by(button))
        {
            if let Some(mode) = CameraDrag::from_button(
                button,
                state.tool.active_tool,
                frame.is_3d,
                self.primary_override,
            ) {
                mode.motion(drag)
                    .apply(camera, &mut state.runtime, &mut state.tool, frame.size);
            }
        }
    }

    fn pick_particle_at_click(
        &self,
        frame: &ViewportFrame<'_>,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        camera: &CameraController,
        analytics: &mut AnalyticsController,
    ) {
        if !(frame.resp.clicked()
            && self.primary_override.is_none()
            && matches!(
                state.tool.active_tool,
                InteractiveTool::Orbit | InteractiveTool::Inspect
            ))
        {
            return;
        }
        let Some(pos) = frame.resp.interact_pointer_pos() else {
            return;
        };
        let uv = [
            ((pos.x - frame.rect.left()) / frame.rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pos.y - frame.rect.top()) / frame.rect.height().max(1.0)).clamp(0.0, 1.0),
        ];
        let Some(snap) = analytics.cached_snapshot.clone() else {
            return;
        };
        let vis_pick = self.build_visual_options(state, None, analytics.cache.clusters.as_ref());
        let picked = camera.camera.pick_particle_with_filters(
            uv,
            frame.aspect,
            &snap,
            &vis_pick,
            analytics.cache.order_by_orig_id_slice(),
            analytics
                .cache
                .clusters
                .as_ref()
                .map(|c| c.assignments_by_orig_id.as_slice()),
        );
        if picked != state.tool.selected_orig_id {
            state.runtime.follow_selected = false;
            analytics.inspected_particle = None;
        }
        state.tool.selected_orig_id = picked;
        if let Some(oid) = picked {
            analytics.request_particle_readback(state, sim, oid);
            let targets = analytics.picked_targets(state);
            analytics.dispatch_targeted(state, sim, targets);
        }
    }
}
