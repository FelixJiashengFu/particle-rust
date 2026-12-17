mod gestures;
mod interact;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use hive_gpu::{
    BrushPreview, Camera3D, GlassCompositor, GlassFrame, GlassShape, OffscreenRenderContext,
    SceneRenderer, TrailReplaySeed, VisualOptions,
};

use crate::app_state::StudioState;
use crate::orchestration::{
    backdrop_from_appearance, build_visual_options as build_shared_visual_options,
};
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::camera_controller::CameraController;
use crate::studio::replay::ReplayTrailSeedCache;
use crate::studio::sim_backend::{GpuSimHandle, SimulationBackend};
use crate::ui::glass;

use gestures::CameraDrag;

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
    replay_trail_seed: Option<Arc<TrailReplaySeed>>,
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
                    replay_trail_seed: self.replay_trail_seed.as_deref(),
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
    replay_trail_cache: ReplayTrailSeedCache,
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
            replay_trail_cache: ReplayTrailSeedCache::default(),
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
        let replay_trail_seed = self.replay_trail_cache.resolve(state, &analytics.history);
        let visual =
            self.build_visual_options(state, brush_preview, analytics.cache.clusters.as_ref());
        ui.painter().add(egui_wgpu::Callback::new_paint_callback(
            rect,
            ScenePaintCallback {
                sim: sim.clone(),
                camera: camera.camera,
                visual,
                replay_trail_seed,
                glass: glass_layer.to_shapes(&state.chrome.glass, ppp),
                pixels_per_point: ppp,
                frost_taps: state.chrome.glass.frost_taps,
                surface: state.appearance.backdrop().stops[1],
            },
        ));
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
mod tests;
