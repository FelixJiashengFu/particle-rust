use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use egui::{Event, Modifiers, MouseWheelSource, MouseWheelUnit, PointerButton, Vec2};
use hive_gpu::{
    BrushMode, BrushPreview, BrushState, Camera3D, GlassCompositor, GlassFrame, GlassShape,
    OffscreenRenderContext, SceneRenderer, VisualOptions,
};

use crate::app_state::{InteractiveTool, RuntimeStatusState, StudioState, ToolState};
use crate::orchestration::{
    backdrop_from_appearance, build_visual_options as build_shared_visual_options,
};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::sim_backend::{GpuSimHandle, SimulationBackend};
use crate::ui::glass;

/// GPU objects of the studio, kept in egui_wgpu's callback resources.
pub struct StudioGpu {
    pub scene: SceneRenderer,
    pub glass: GlassCompositor,
}

/// Renders the scene to the whole window, then the liquid glass of this frame over it.
pub struct ScenePaintCallback {
    sim: GpuSimHandle,
    camera: Camera3D,
    visual: VisualOptions,
    glass: Vec<GlassShape>,
    pixels_per_point: f32,
    frost_taps: u32,
    surface: [f32; 3],
}

impl egui_wgpu::CallbackTrait for ScenePaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let [w, h] = screen.size_in_pixels;
        let (w, h) = (w.max(1), h.max(1));
        if let Some(gpu) = callback_resources.get_mut::<StudioGpu>() {
            let _ = self.sim.with_sim("render_to_offscreen", |sim| {
                gpu.scene.render_to_offscreen(OffscreenRenderContext {
                    device,
                    queue,
                    encoder: egui_encoder,
                    sim,
                    camera: &self.camera,
                    visual: &self.visual,
                    width: w,
                    height: h,
                });
            });
            let frame = GlassFrame {
                target_px: [w, h],
                scene_rect_px: [0.0, 0.0, w as f32, h as f32],
                pixels_per_point: self.pixels_per_point,
                surface: self.surface,
                frost_taps: self.frost_taps,
            };
            gpu.glass.prepare(
                device,
                queue,
                egui_encoder,
                gpu.scene.color_texture(),
                &frame,
                &self.glass,
            );
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(gpu) = callback_resources.get::<StudioGpu>() {
            gpu.scene.blit_to_pass(render_pass);
            gpu.glass.paint(render_pass);
        }
    }
}

/// Camera movement and brush sizing from one viewport input event.
#[derive(Debug, PartialEq)]
enum ViewportMotion {
    Pan(Vec2),
    Orbit(Vec2),
    Roll(f32),
    Zoom(f32),
    ResizeBrush(f32),
}

impl ViewportMotion {
    fn from_gesture(event: &Event, viewport_height: f32, brush: bool) -> Option<Self> {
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

    fn apply(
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
fn handle_viewport_gestures(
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
enum CameraDrag {
    Orbit,
    Pan,
    Zoom,
    Roll,
}

impl CameraDrag {
    fn from_modifiers(modifiers: Modifiers) -> Option<Self> {
        match (modifiers.shift, modifiers.alt) {
            (true, true) => Some(Self::Roll),
            (true, false) => Some(Self::Pan),
            (false, true) => Some(Self::Zoom),
            (false, false) => None,
        }
    }

    fn from_button(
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

    fn motion(self, delta: Vec2) -> ViewportMotion {
        match self {
            Self::Orbit => ViewportMotion::Orbit(delta),
            Self::Pan => ViewportMotion::Pan(delta),
            Self::Zoom => ViewportMotion::Zoom((delta.y * 0.01).exp()),
            Self::Roll => ViewportMotion::Roll(delta.x * 0.008),
        }
    }
}

/// Owns `egui_wgpu` render state, viewport interaction, visual options, and offscreen PNG export.
pub struct ViewportController {
    render_state: Option<egui_wgpu::RenderState>,
    /// Of the last frame: the backdrop's patterns are drawn in physical pixels.
    pub pixels_per_point: f32,
    last_spawn_time: Instant,
    /// Latch camera modifiers at mouse-down so releasing one cannot start painting mid-drag.
    primary_override: Option<CameraDrag>,
    /// A button held during a modal must be released before the scene can use it again.
    suspend_until_release: bool,
    /// Last pointer position observed over the viewport, so a stationary cursor does not
    /// overwrite keyboard or popover reticle nudges on subsequent frames.
    last_pointer_pos: Option<egui::Pos2>,
}

impl ViewportController {
    pub fn new(render_state: Option<egui_wgpu::RenderState>, pixels_per_point: f32) -> Self {
        Self {
            render_state,
            pixels_per_point,
            last_spawn_time: Instant::now(),
            primary_override: None,
            suspend_until_release: false,
            last_pointer_pos: None,
        }
    }

    pub fn build_visual_options(
        &self,
        state: &StudioState,
        brush_preview: Option<BrushPreview>,
        clusters: Option<&hive_analytics::ClusterResult>,
    ) -> VisualOptions {
        Self::build_visual_options_for_state(state, self.pixels_per_point, brush_preview, clusters)
    }

    /// Builds `VisualOptions` from `StudioState` with all active species, cluster, slab, and
    /// independent scalar filters forwarded regardless of the active `ColorModeChoice`.
    pub fn build_visual_options_for_state(
        state: &StudioState,
        pixels_per_point: f32,
        brush_preview: Option<BrushPreview>,
        clusters: Option<&hive_analytics::ClusterResult>,
    ) -> VisualOptions {
        let (bg_color, bg) = backdrop_from_appearance(&state.appearance, pixels_per_point);
        let is_3d = state.sim.effective_config().simulation.three_dimensions;
        let base = build_shared_visual_options(
            &state.visuals,
            is_3d,
            bg_color,
            bg,
            state.tool.selected_orig_id,
            brush_preview,
        );
        let v = &state.filters;
        let (plot_brush_mode, plot_brush_min, plot_brush_max) =
            resolve_plot_brush(state.analytics_sim.active_brush, clusters);
        VisualOptions {
            color_range_min: v.range_lock.then_some(v.range_min),
            color_range_max: v.range_lock.then_some(v.range_max),
            species_visibility_mask: v.species_visibility_mask,
            scalar_filter_mode: v.scalar_filter_mode,
            scalar_filter_metric: v.scalar_filter_metric.to_gpu(),
            scalar_filter_min: v.scalar_filter_min,
            scalar_filter_max: v.scalar_filter_max,
            hide_cluster_noise: v.hide_cluster_noise,
            isolate_cluster_id: v.isolate_cluster_id,
            slab_axis_mask: v.slab_axis_mask(is_3d),
            slab_min: v.slab_min,
            slab_max: v.slab_max,
            plot_brush_mode,
            plot_brush_min,
            plot_brush_max,
            ..base
        }
    }

    /// Renders the scene offscreen at `size` and returns tightly packed RGBA8 pixels.
    pub fn render_scene_rgba(
        &self,
        state: &StudioState,
        sim: &GpuSimHandle,
        camera: Camera3D,
        clusters: Option<&hive_analytics::ClusterResult>,
        size: [u32; 2],
    ) -> Result<Vec<u8>> {
        let vis = self.build_visual_options(state, None, clusters);
        let rs = self.render_state.as_ref().context("No render_state")?;
        let mut guard = rs.renderer.write();
        let gpu = guard
            .callback_resources
            .get_mut::<StudioGpu>()
            .context("Studio GPU resources missing")?;
        sim.with_sim("render_scene_rgba", |s| {
            gpu.scene.render_to_rgba(s, &camera, &vis, size[0], size[1])
        })
        .map_err(|e| anyhow::anyhow!("{e}"))?
    }

    /// Renders the scene offscreen at `size` and writes it to `path`.
    pub fn render_scene_png(
        &self,
        state: &StudioState,
        sim: &GpuSimHandle,
        camera: Camera3D,
        clusters: Option<&hive_analytics::ClusterResult>,
        path: &Path,
        size: [u32; 2],
    ) -> Result<()> {
        let vis = self.build_visual_options(state, None, clusters);
        let rs = self.render_state.as_ref().context("No render_state")?;
        let mut guard = rs.renderer.write();
        let gpu = guard
            .callback_resources
            .get_mut::<StudioGpu>()
            .context("Studio GPU resources missing")?;
        sim.with_sim("render_scene_png", |s| {
            gpu.scene
                .render_to_png(s, &camera, &vis, size[0], size[1], path)
        })
        .map_err(|e| anyhow::anyhow!("{e}"))?
    }

    fn input_response(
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

    /// Viewport interaction (camera, brushes, picking) over the whole window, under the glass.
    pub fn viewport(
        &mut self,
        ui: &mut egui::Ui,
        modal_owns_input: bool,
        state: &mut StudioState,
        sim: &GpuSimHandle,
        camera: &mut CameraController,
        analytics: &mut AnalyticsController,
    ) {
        let rect = ui.max_rect();
        let (brush_preview, active_brush) = self
            .input_response(ui, modal_owns_input)
            .map(|response| self.interact(&response, state, sim, camera, analytics))
            .unwrap_or_default();
        if let Err(err) = sim.set_brush(active_brush) {
            sim.report_lock_error(state, &err);
        }
        let glass_layer = glass::take_layer(ui.ctx());
        let ppp = ui.ctx().pixels_per_point();
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            ScenePaintCallback {
                sim: sim.clone(),
                camera: camera.camera,
                visual: self.build_visual_options(
                    state,
                    brush_preview,
                    analytics.cache.clusters.as_ref(),
                ),
                glass: glass_layer.to_shapes(&state.chrome.glass, ppp),
                pixels_per_point: ppp,
                frost_taps: state.chrome.glass.frost_taps,
                surface: state.appearance.backdrop().stops[1],
            },
        ));
    }

    fn interact(
        &mut self,
        resp: &egui::Response,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        camera: &mut CameraController,
        analytics: &mut AnalyticsController,
    ) -> (Option<BrushPreview>, BrushState) {
        let rect = resp.rect;
        let size = rect.size().max(Vec2::splat(1.0));
        let aspect = size.x / size.y;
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

        let is_3d = state.sim.effective_config().simulation.three_dimensions;
        handle_viewport_gestures(resp, camera, &mut state.runtime, &mut state.tool, size);

        let (primary_down, pointer_delta) = resp
            .ctx
            .input(|i| (i.pointer.primary_down(), i.pointer.delta()));
        let pointer_brush_active = self.primary_override.is_none()
            && ((primary_down && (resp.is_pointer_button_down_on() || resp.dragged()))
                || resp.clicked());

        self.update_pointer_uv(resp, rect, pointer_delta, pointer_brush_active, state);
        let brush_result = self.actuate_brush(
            resp,
            state,
            sim,
            camera,
            aspect,
            is_3d,
            pointer_brush_active,
        );
        self.handle_camera_drag(resp, state, camera, size, is_3d);
        self.pick_particle_at_click(resp, rect, aspect, state, sim, camera, analytics);

        brush_result
    }

    fn update_pointer_uv(
        &mut self,
        resp: &egui::Response,
        rect: egui::Rect,
        pointer_delta: Vec2,
        pointer_brush_active: bool,
        state: &mut StudioState,
    ) {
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

    #[allow(clippy::too_many_arguments)]
    fn actuate_brush(
        &mut self,
        resp: &egui::Response,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        camera: &CameraController,
        aspect: f32,
        is_3d: bool,
        pointer_brush_active: bool,
    ) -> (Option<BrushPreview>, BrushState) {
        let mut active_brush = BrushState::default();
        if !state.tool.active_tool.is_brush() {
            return (None, active_brush);
        }
        let Some(hit) = camera
            .camera
            .brush_plane_hit(state.tool.brush_cursor_uv, aspect, is_3d)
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
            if pulse_active || resp.clicked() {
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
                && (resp.clicked() || self.last_spawn_time.elapsed() >= Duration::from_millis(45))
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
                resp.ctx.request_repaint();
            }
        }

        (brush_preview, active_brush)
    }

    fn handle_camera_drag(
        &self,
        resp: &egui::Response,
        state: &mut StudioState,
        camera: &mut CameraController,
        size: Vec2,
        is_3d: bool,
    ) {
        let drag = resp.drag_delta();
        if drag == Vec2::ZERO {
            return;
        }
        if let Some(button) = [
            PointerButton::Secondary,
            PointerButton::Middle,
            PointerButton::Primary,
        ]
        .into_iter()
        .find(|&button| resp.dragged_by(button))
        {
            if let Some(mode) = CameraDrag::from_button(
                button,
                state.tool.active_tool,
                is_3d,
                self.primary_override,
            ) {
                mode.motion(drag)
                    .apply(camera, &mut state.runtime, &mut state.tool, size);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_particle_at_click(
        &self,
        resp: &egui::Response,
        rect: egui::Rect,
        aspect: f32,
        state: &mut StudioState,
        sim: &dyn SimulationBackend,
        camera: &CameraController,
        analytics: &mut AnalyticsController,
    ) {
        if !(resp.clicked()
            && self.primary_override.is_none()
            && matches!(
                state.tool.active_tool,
                InteractiveTool::Orbit | InteractiveTool::Inspect
            ))
        {
            return;
        }
        let Some(pos) = resp.interact_pointer_pos() else {
            return;
        };
        let uv = [
            ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0),
            ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0),
        ];
        let Some(snap) = analytics.cached_snapshot.clone() else {
            return;
        };
        let vis_pick = self.build_visual_options(state, None, analytics.cache.clusters.as_ref());
        let picked = camera.camera.pick_particle_with_filters(
            uv,
            aspect,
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

/// Maps the UI's active 2D plot brush selection to GPU shader uniform parameters.
fn resolve_plot_brush(
    brush: Option<crate::app_state::ActivePlotBrush>,
    clusters: Option<&hive_analytics::ClusterResult>,
) -> (hive_gpu::PlotBrushMode, f32, f32) {
    use crate::app_state::ActivePlotBrush;
    use hive_gpu::PlotBrushMode;
    match brush {
        None => (PlotBrushMode::None, 0.0, 0.0),
        Some(ActivePlotBrush::Velocity { min, max }) => {
            (PlotBrushMode::Speed, min.min(max), min.max(max))
        }
        Some(ActivePlotBrush::Density { axis, min, max }) => {
            let mode = match axis {
                0 => PlotBrushMode::PosX,
                1 => PlotBrushMode::PosY,
                _ => PlotBrushMode::PosZ,
            };
            (mode, min.min(max), min.max(max))
        }
        Some(ActivePlotBrush::ClusterSize { min_size, max_size }) => {
            let lo_sz = min_size.min(max_size);
            let hi_sz = min_size.max(max_size);
            if let Some(cl) = clusters {
                // `cl.sizes` is sorted descending by cluster size, so any contiguous size
                // interval maps to a single contiguous range of cluster IDs `[cid_lo, cid_hi]`.
                let mut cid_lo: Option<usize> = None;
                let mut cid_hi: Option<usize> = None;
                for (cid, &sz) in cl.sizes.iter().enumerate() {
                    let s = sz as f32;
                    if s >= lo_sz && s <= hi_sz {
                        cid_lo.get_or_insert(cid);
                        cid_hi = Some(cid);
                    }
                }
                if let (Some(lo), Some(hi)) = (cid_lo, cid_hi) {
                    (PlotBrushMode::ClusterIdRange, lo as f32, hi as f32)
                } else {
                    // Empty match while brush is active -> dims all particles.
                    (PlotBrushMode::ClusterIdRange, 1.0, 0.0)
                }
            } else {
                (PlotBrushMode::None, 0.0, 0.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wheel(unit: MouseWheelUnit, source: MouseWheelSource, delta: Vec2) -> Event {
        Event::MouseWheel {
            unit,
            delta,
            source,
            phase: egui::TouchPhase::Move,
            modifiers: Modifiers::NONE,
        }
    }

    #[test]
    fn native_gestures_only_move_the_uncovered_viewport() {
        use crate::ui::i18n::UiLang;
        use egui::{pos2, vec2, Area, Context, Pos2, RawInput, Rect, Sense};

        let ctx = Context::default();
        let size = vec2(640.0, 480.0);
        let screen = Rect::from_min_size(Pos2::ZERO, size);
        let mut state = StudioState::from_yaml(
            hive_core::builtin_presets()[0].yaml,
            None,
            None,
            1,
            UiLang::En,
        )
        .unwrap();
        state.tool.active_tool = InteractiveTool::Attract;
        state.runtime.follow_selected = true;
        let mut camera = CameraController::new([50.0, 50.0, 0.0], false);
        let mut viewport = ViewportController::new(None, 1.0);
        let mut frame =
            |events, modal: bool, camera: &mut CameraController, state: &mut StudioState| {
                let input = RawInput {
                    events,
                    screen_rect: Some(screen),
                    ..Default::default()
                };
                let mut accepts_input = false;
                let mut output = ctx.run_ui(input, |ui| {
                    Area::new(egui::Id::unique("controls"))
                        .order(egui::Order::Foreground)
                        .fixed_pos(pos2(20.0, 20.0))
                        .show(ui.ctx(), |panel| {
                            panel.allocate_exact_size(vec2(200.0, 200.0), Sense::click_and_drag());
                        });
                    egui::CentralPanel::no_frame().show(ui, |ui| {
                        if let Some(response) = viewport.input_response(ui, modal) {
                            accepts_input = true;
                            handle_viewport_gestures(
                                &response,
                                camera,
                                &mut state.runtime,
                                &mut state.tool,
                                size,
                            );
                        }
                    });
                });
                output.textures_delta.clear();
                accepts_input
            };
        let covered = Event::PointerMoved(pos2(50.0, 50.0));
        frame(vec![covered.clone()], false, &mut camera, &mut state);
        frame(vec![covered.clone()], false, &mut camera, &mut state);
        let before = camera.camera;
        let radius = state.tool.brush_radius;
        let pan = wheel(
            MouseWheelUnit::Point,
            MouseWheelSource::Trackpad,
            vec2(12.0, -7.0),
        );
        frame(
            vec![covered, Event::Zoom(2.0), Event::Rotate(0.3), pan.clone()],
            false,
            &mut camera,
            &mut state,
        );
        assert_eq!(camera.camera, before);

        let free = Event::PointerMoved(pos2(400.0, 300.0));
        let button = |pressed| Event::PointerButton {
            pos: pos2(400.0, 300.0),
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        // The pointer is outside the card. A modal still owns the entire window,
        // including a held drag and release after it closes.
        assert!(!frame(
            vec![
                free.clone(),
                button(true),
                Event::Zoom(2.0),
                Event::Rotate(0.3),
                pan.clone()
            ],
            true,
            &mut camera,
            &mut state
        ));
        assert!(!frame(
            vec![Event::PointerMoved(pos2(425.0, 300.0))],
            false,
            &mut camera,
            &mut state
        ));
        assert!(!frame(vec![button(false)], false, &mut camera, &mut state));
        assert_eq!(camera.camera, before);

        frame(vec![free.clone()], false, &mut camera, &mut state);
        frame(
            vec![free, Event::Zoom(2.0), Event::Rotate(0.3), pan],
            false,
            &mut camera,
            &mut state,
        );
        let mut expected = before;
        expected.zoom(0.5);
        expected.roll = 0.3;
        expected.pan_screen(12.0 / size.x, -7.0 / size.y, size.x / size.y);
        assert_eq!(camera.camera, expected);
        assert!(!state.runtime.follow_selected);
        assert_eq!(state.tool.brush_radius, radius);
    }

    #[test]
    fn wheel_and_drag_keep_brush_and_camera_controls_distinct() {
        let scroll = egui::vec2(0.0, 1.0);
        let wheel_tick = wheel(MouseWheelUnit::Line, MouseWheelSource::Unknown, scroll);
        assert!(
            matches!(ViewportMotion::from_gesture(&wheel_tick, 500.0, true), Some(ViewportMotion::ResizeBrush(f)) if f < 1.0)
        );
        assert!(
            matches!(ViewportMotion::from_gesture(&wheel_tick, 500.0, false), Some(ViewportMotion::Zoom(f)) if f < 1.0)
        );
        assert_eq!(
            ViewportMotion::from_gesture(
                &wheel(MouseWheelUnit::Point, MouseWheelSource::Unknown, scroll),
                500.0,
                false
            ),
            Some(ViewportMotion::Pan(scroll))
        );

        let primary = PointerButton::Primary;
        let orbit = InteractiveTool::Orbit;
        let brush = InteractiveTool::Spawn;
        assert_eq!(
            CameraDrag::from_button(primary, orbit, true, None),
            Some(CameraDrag::Orbit)
        );
        assert_eq!(
            CameraDrag::from_button(primary, orbit, false, None),
            Some(CameraDrag::Pan)
        );
        assert_eq!(CameraDrag::from_button(primary, brush, true, None), None);
        assert_eq!(
            CameraDrag::from_button(PointerButton::Secondary, brush, true, None),
            Some(CameraDrag::Orbit)
        );
        assert_eq!(
            CameraDrag::from_button(PointerButton::Middle, brush, true, None),
            Some(CameraDrag::Pan)
        );
        for (modifiers, mode) in [
            (Modifiers::SHIFT, CameraDrag::Pan),
            (Modifiers::ALT, CameraDrag::Zoom),
            (Modifiers::SHIFT | Modifiers::ALT, CameraDrag::Roll),
        ] {
            let drag = CameraDrag::from_modifiers(modifiers);
            assert_eq!(
                CameraDrag::from_button(primary, brush, false, drag),
                Some(mode)
            );
        }
    }

    #[test]
    fn build_visual_options_preserves_cluster_and_scalar_filters_across_all_color_modes() {
        use crate::choices::ColorModeChoice;
        use crate::ui::i18n::UiLang;
        use hive_gpu::{ColorMode, ScalarFilterMode};

        let mut state = StudioState::from_yaml(
            hive_core::builtin_presets()[0].yaml,
            None,
            None,
            1,
            UiLang::En,
        )
        .unwrap();
        state.filters.range_lock = false;
        state.filters.hide_cluster_noise = true;
        state.filters.isolate_cluster_id = Some(3);
        state.filters.scalar_filter_mode = ScalarFilterMode::Hide;
        state.filters.scalar_filter_metric = ColorModeChoice::Energy;
        state.filters.scalar_filter_min = -4.0;
        state.filters.scalar_filter_max = 1.25;
        state.filters.species_visibility_mask = 0b101;

        let viewport = ViewportController::new(None, 1.0);
        for mode in ColorModeChoice::ALL {
            state.visuals.color_mode = mode;
            let vis = viewport.build_visual_options(&state, None, None);
            assert_eq!(vis.color_mode, mode.to_gpu());
            assert_eq!(vis.species_visibility_mask, 0b101);
            assert!(vis.hide_cluster_noise, "mode={mode:?}");
            assert_eq!(vis.isolate_cluster_id, Some(3), "mode={mode:?}");
            assert_eq!(
                vis.scalar_filter_mode,
                ScalarFilterMode::Hide,
                "mode={mode:?}"
            );
            assert_eq!(
                vis.scalar_filter_metric,
                ColorMode::PotentialEnergy,
                "mode={mode:?}"
            );
            assert_eq!(vis.scalar_filter_min, -4.0, "mode={mode:?}");
            assert_eq!(vis.scalar_filter_max, 1.25, "mode={mode:?}");
        }
    }

    #[test]
    fn resolve_plot_brush_maps_cluster_sizes_to_contiguous_cid_range() {
        use crate::app_state::ActivePlotBrush;
        use hive_gpu::PlotBrushMode;

        let cl = hive_analytics::ClusterResult {
            assignments_by_orig_id: vec![],
            // Descending order as guaranteed by dbscan_clusters
            sizes: vec![50, 50, 20, 12, 12, 5, 3],
            num_clusters: 7,
            noise_count: 0,
            size_histogram: vec![(3, 1), (5, 1), (12, 2), (20, 1), (50, 2)],
            mean_size: 21.7,
            largest_cluster: 50,
        };
        assert_eq!(
            resolve_plot_brush(
                Some(ActivePlotBrush::ClusterSize {
                    min_size: 11.5,
                    max_size: 12.5,
                }),
                Some(&cl),
            ),
            (PlotBrushMode::ClusterIdRange, 3.0, 4.0)
        );
        assert_eq!(
            resolve_plot_brush(
                Some(ActivePlotBrush::ClusterSize {
                    min_size: 10.0,
                    max_size: 25.0,
                }),
                Some(&cl),
            ),
            (PlotBrushMode::ClusterIdRange, 2.0, 4.0)
        );
        // Empty size range returns inverted bounds so all particles dim cleanly.
        assert_eq!(
            resolve_plot_brush(
                Some(ActivePlotBrush::ClusterSize {
                    min_size: 30.0,
                    max_size: 40.0,
                }),
                Some(&cl),
            ),
            (PlotBrushMode::ClusterIdRange, 1.0, 0.0)
        );
        assert_eq!(
            resolve_plot_brush(Some(ActivePlotBrush::Velocity { min: 2.5, max: 1.0 }), None,),
            (PlotBrushMode::Speed, 1.0, 2.5)
        );
        assert_eq!(
            resolve_plot_brush(
                Some(ActivePlotBrush::Density {
                    axis: 2,
                    min: 10.0,
                    max: 20.0,
                }),
                None,
            ),
            (PlotBrushMode::PosZ, 10.0, 20.0)
        );
    }

    #[test]
    fn species_visibility_toggle_and_isolate_roundtrip() {
        let mut vis = crate::app_state::VisualFilterState::default();
        assert!(!vis.any_species_hidden(3));
        vis.toggle_species(1);
        assert!(vis.is_species_visible(0));
        assert!(!vis.is_species_visible(1));
        assert!(vis.is_species_visible(2));
        assert!(vis.any_species_hidden(3));

        // Alt-click isolate species 2
        vis.isolate_species(2, 3);
        assert!(!vis.is_species_visible(0));
        assert!(!vis.is_species_visible(1));
        assert!(vis.is_species_visible(2));

        // Alt-click species 2 again restores all
        vis.isolate_species(2, 3);
        assert!(!vis.any_species_hidden(3));
    }

    #[test]
    fn brush_reticle_previews_spawns_and_latches_without_pointer_hover() {
        use crate::studio::sim_backend::mock::MockSimBackend;
        use crate::ui::i18n::UiLang;
        use egui::{pos2, vec2, Context, Pos2, RawInput, Rect};
        use hive_gpu::GpuStatsOut;

        let ctx = Context::default();
        let size = vec2(640.0, 480.0);
        let screen = Rect::from_min_size(Pos2::ZERO, size);
        let preset_3d = hive_core::find_preset("06_stillinger_weber_3d").unwrap();
        let mut state =
            StudioState::from_yaml(preset_3d.yaml, None, None, 1, UiLang::En).expect("state");
        let snap = MockSimBackend::snapshot_for_config(state.sim.effective_config(), 8, 0);
        let sim = MockSimBackend::new(snap.clone());
        let box_arr = state.sim.effective_config().simulation.size.as_array(true);
        let mut camera = CameraController::new(box_arr, true);
        let mut analytics = AnalyticsController::new(&state, snap, GpuStatsOut::default());
        let mut viewport = ViewportController::new(None, 1.0);
        let expected_hit = camera
            .camera
            .brush_plane_hit([0.65, 0.35], size.x / size.y, true)
            .expect("brush plane hit");

        let mut run_interact = |events: Vec<Event>, state: &mut StudioState| {
            let input = RawInput {
                events,
                screen_rect: Some(screen),
                ..Default::default()
            };
            let mut result = (None, BrushState::default());
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    if let Some(resp) = viewport.input_response(ui, false) {
                        result = viewport.interact(&resp, state, &sim, &mut camera, &mut analytics);
                    }
                });
            });
            out.textures_delta.clear();
            result
        };

        // All six brush tools render BrushPreview at brush_cursor_uv with no pointer events.
        state.tool.brush_cursor_uv = [0.65, 0.35];
        for tool in [
            InteractiveTool::Attract,
            InteractiveTool::Repel,
            InteractiveTool::Vortex,
            InteractiveTool::Heat,
            InteractiveTool::Freeze,
            InteractiveTool::Spawn,
        ] {
            state.tool.active_tool = tool;
            let (preview, active) = run_interact(vec![], &mut state);
            let preview = preview.expect("BrushPreview should render without hover");
            assert!(preview.active);
            for k in 0..3 {
                assert!((preview.position[k] - expected_hit[k]).abs() < 1e-3);
            }
            assert_eq!(active.mode, BrushMode::Off);
        }

        // Stationary pointer over the viewport does not overwrite a keyboard reticle nudge.
        state.tool.active_tool = InteractiveTool::Attract;
        let _ = run_interact(vec![Event::PointerMoved(pos2(100.0, 100.0))], &mut state);
        assert!((state.tool.brush_cursor_uv[0] - 100.0 / 640.0).abs() < 1e-3);
        // Simulate keyboard nudge while pointer stays stationary.
        state.tool.brush_cursor_uv = [0.75, 0.25];
        let _ = run_interact(vec![], &mut state);
        assert_eq!(state.tool.brush_cursor_uv, [0.75, 0.25]);

        // Force brush single pulse activates BrushState and counts down to Off.
        state.tool.brush_pulse_frames = 2;
        let (_, b1) = run_interact(vec![], &mut state);
        assert_eq!(b1.mode, BrushMode::Attract);
        assert_eq!(state.tool.brush_pulse_frames, 1);
        let (_, b2) = run_interact(vec![], &mut state);
        assert_eq!(b2.mode, BrushMode::Attract);
        assert_eq!(state.tool.brush_pulse_frames, 0);
        let (_, b3) = run_interact(vec![], &mut state);
        assert_eq!(b3.mode, BrushMode::Off);

        // Latched force brush stays active across frames until cleared.
        state.tool.brush_latched = true;
        let (_, bl1) = run_interact(vec![], &mut state);
        assert_eq!(bl1.mode, BrushMode::Attract);
        let (_, bl2) = run_interact(vec![], &mut state);
        assert_eq!(bl2.mode, BrushMode::Attract);
        state.tool.clear_brush_actuation();
        let (_, bl3) = run_interact(vec![], &mut state);
        assert_eq!(bl3.mode, BrushMode::Off);

        // Spawn tool spawns a single particle at the reticle when pulsed, without hover.
        state.tool.active_tool = InteractiveTool::Spawn;
        state.tool.brush_cursor_uv = [0.5, 0.5];
        state.tool.brush_pulse_frames = 1;
        let (_, b_spawn) = run_interact(vec![], &mut state);
        assert_eq!(b_spawn.mode, BrushMode::Off);
        assert_eq!(state.tool.brush_pulse_frames, 0);
        assert_eq!(sim.spawn_positions().len(), 1);
        // Next frame without pulse does not spawn again.
        let _ = run_interact(vec![], &mut state);
        assert_eq!(sim.spawn_positions().len(), 1);
    }
}
