//! Non-blocking viewport frame capture and staging-ring coordination for Studio recording.

use std::path::Path;

use hive_gpu::{
    Camera3D, CompletedFrame, GlassFrame, GlassShape, OffscreenRenderContext, TrailReplaySeed,
    VisualOptions,
};

use crate::app_state::StudioState;
use crate::png_worker::{EnqueueOutcome, PngEncodeJob, PngEncodeWorker};
use crate::studio::sim_backend::GpuSimHandle;
use crate::studio::viewport_controller::StudioGpu;

/// Capture parameters attached to a [`crate::studio::viewport_controller::ScenePaintCallback`]
/// when the current frame is due to be recorded.
#[derive(Debug, Clone, Copy)]
pub struct FrameCaptureRequest {
    pub export_camera: Camera3D,
}

/// Returns `true` when two cameras represent the same framing within floating-point tolerance.
pub fn cameras_match(a: &Camera3D, b: &Camera3D) -> bool {
    a.orthographic == b.orthographic
        && a.target.distance_squared(b.target) <= 1e-8
        && (a.yaw - b.yaw).abs() <= 1e-5
        && (a.pitch - b.pitch).abs() <= 1e-5
        && (a.roll - b.roll).abs() <= 1e-5
        && (a.distance - b.distance).abs() <= 1e-4
        && (a.fov_y_rad - b.fov_y_rad).abs() <= 1e-5
        && (a.ortho_half_height - b.ortho_half_height).abs() <= 1e-4
}

/// Parameters for preparing the scene, optional non-blocking capture copy, and liquid glass pass.
pub struct ScenePrepareParams<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub egui_encoder: &'a mut wgpu::CommandEncoder,
    pub gpu: &'a mut StudioGpu,
    pub sim: &'a GpuSimHandle,
    pub camera: &'a Camera3D,
    pub visual: &'a VisualOptions,
    pub replay_trail_seed: Option<&'a TrailReplaySeed>,
    pub capture: Option<FrameCaptureRequest>,
    pub width: u32,
    pub height: u32,
    pub glass_frame: &'a GlassFrame,
    pub glass_shapes: &'a [GlassShape],
}

/// Renders the scene for the viewport and, when `capture` is requested, copies the rendered
/// `Rgba8Unorm` texture into `gpu.frame_ring` without blocking the UI thread.
///
/// - Fast path (`export_camera` matches `camera` and no brush preview is active): renders the
///   scene once into `gpu.scene.color_texture()` and encodes `copy_texture_to_buffer` into
///   `egui_encoder` (zero extra render passes).
/// - Fallback path (`export_camera` differs or a brush preview is active): renders the clean
///   export view on a separate submitted encoder into `gpu.frame_ring`, then renders the
///   interactive viewport view into `egui_encoder`.
pub fn prepare_scene_with_capture(params: ScenePrepareParams<'_>) {
    let ScenePrepareParams {
        device,
        queue,
        egui_encoder,
        gpu,
        sim,
        camera,
        visual,
        replay_trail_seed,
        capture,
        width,
        height,
        glass_frame,
        glass_shapes,
    } = params;

    let reuse_viewport_texture = capture.is_some_and(|req| {
        cameras_match(camera, &req.export_camera) && visual.brush_preview.is_none()
    });

    if let Some(req) = capture {
        if !reuse_viewport_texture {
            let mut clean_visual = visual.clone();
            clean_visual.brush_preview = None;
            let mut clean_encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("recording_clean_camera_capture"),
                });
            let render_ok = sim
                .with_sim("render_to_offscreen_clean_capture", |s| {
                    gpu.scene.render_to_offscreen(OffscreenRenderContext {
                        device,
                        queue,
                        encoder: &mut clean_encoder,
                        sim: s,
                        camera: &req.export_camera,
                        visual: &clean_visual,
                        width,
                        height,
                        replay_trail_seed,
                    });
                })
                .is_ok();
            if render_ok {
                let [tex_w, tex_h] = gpu.scene.offscreen_size();
                if let Err(err) = gpu.frame_ring.encode_copy(
                    device,
                    &mut clean_encoder,
                    gpu.scene.color_texture(),
                    tex_w,
                    tex_h,
                ) {
                    gpu.frame_ring.record_error(format!("{err:#}"));
                }
                queue.submit(Some(clean_encoder.finish()));
            }
        }
    }

    let viewport_ok = sim
        .with_sim("render_to_offscreen", |s| {
            gpu.scene.render_to_offscreen(OffscreenRenderContext {
                device,
                queue,
                encoder: egui_encoder,
                sim: s,
                camera,
                visual,
                width,
                height,
                replay_trail_seed,
            });
        })
        .is_ok();

    if viewport_ok && reuse_viewport_texture {
        let [tex_w, tex_h] = gpu.scene.offscreen_size();
        if let Err(err) = gpu.frame_ring.encode_copy(
            device,
            egui_encoder,
            gpu.scene.color_texture(),
            tex_w,
            tex_h,
        ) {
            gpu.frame_ring.record_error(format!("{err:#}"));
        }
    }

    gpu.glass.prepare(
        device,
        queue,
        egui_encoder,
        gpu.scene.color_texture(),
        glass_frame,
        glass_shapes,
    );
}

/// Invokes [`prepare_scene_with_capture`] from `ScenePaintCallback::prepare`.
pub fn prepare_scene_callback(
    cb: &crate::studio::viewport_controller::ScenePaintCallback,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    screen: &egui_wgpu::ScreenDescriptor,
    egui_encoder: &mut wgpu::CommandEncoder,
    callback_resources: &mut egui_wgpu::CallbackResources,
) {
    let [w, h] = screen.size_in_pixels;
    let (w, h) = (w.max(1), h.max(1));
    if let Some(gpu) = callback_resources.get_mut::<StudioGpu>() {
        let glass_frame = GlassFrame {
            target_px: [w, h],
            scene_rect_px: [0.0, 0.0, w as f32, h as f32],
            pixels_per_point: cb.pixels_per_point,
            surface: cb.surface,
            frost_taps: cb.frost_taps,
        };
        prepare_scene_with_capture(ScenePrepareParams {
            device,
            queue,
            egui_encoder,
            gpu,
            sim: &cb.sim,
            camera: &cb.camera,
            visual: &cb.visual,
            replay_trail_seed: cb.replay_trail_seed.as_deref(),
            capture: cb.capture,
            width: w,
            height: h,
            glass_frame: &glass_frame,
            glass_shapes: &cb.glass,
        });
    }
}

/// Polls `StudioGpu::frame_ring` non-blockingly (`PollType::Poll`) and returns
/// `(completed_frames, capture_error, has_inflight)`.
pub fn poll_frame_ring(
    render_state: Option<&egui_wgpu::RenderState>,
) -> (Vec<CompletedFrame>, Option<String>, bool) {
    let Some(rs) = render_state else {
        return (Vec::new(), None, false);
    };
    let mut guard = rs.renderer.write();
    let Some(gpu) = guard.callback_resources.get_mut::<StudioGpu>() else {
        return (Vec::new(), None, false);
    };
    let err = gpu.frame_ring.take_error();
    let frames = gpu.frame_ring.poll(&rs.device);
    let inflight = gpu.frame_ring.has_inflight();
    (frames, err, inflight)
}

/// Returns `(inflight_count, has_idle_slot)` for `StudioGpu::frame_ring`.
pub fn frame_ring_status(render_state: Option<&egui_wgpu::RenderState>) -> (usize, bool) {
    let Some(rs) = render_state else {
        return (0, false);
    };
    let guard = rs.renderer.read();
    let Some(gpu) = guard.callback_resources.get::<StudioGpu>() else {
        return (0, false);
    };
    (
        gpu.frame_ring.inflight_count(),
        gpu.frame_ring.has_idle_slot(),
    )
}

/// Drains all in-flight `PendingMap`/`Mapping` slots from `StudioGpu::frame_ring` and releases
/// its staging buffers. Intended for recording stop, finalization, and app exit.
pub fn drain_frame_ring(render_state: Option<&egui_wgpu::RenderState>) -> Vec<CompletedFrame> {
    let Some(rs) = render_state else {
        return Vec::new();
    };
    let mut guard = rs.renderer.write();
    let Some(gpu) = guard.callback_resources.get_mut::<StudioGpu>() else {
        return Vec::new();
    };
    gpu.frame_ring.drain(&rs.device)
}

/// Releases all `StudioGpu::frame_ring` staging buffers without returning frames.
pub fn clear_frame_ring(render_state: Option<&egui_wgpu::RenderState>) {
    let Some(rs) = render_state else {
        return;
    };
    let mut guard = rs.renderer.write();
    if let Some(gpu) = guard.callback_resources.get_mut::<StudioGpu>() {
        gpu.frame_ring.clear();
    }
}

/// Builds sequential [`PngEncodeJob`] items from drained frames, preserving `frame_00000.png`
/// naming and stopping at `max_frames` (when non-zero).
pub fn build_tail_encode_jobs(
    drained: Vec<CompletedFrame>,
    dir: Option<&Path>,
    frames_enqueued: &mut u32,
    max_frames: u32,
) -> Vec<PngEncodeJob> {
    let Some(dir_ref) = dir else {
        return Vec::new();
    };
    let mut jobs = Vec::with_capacity(drained.len());
    for frame in drained {
        if max_frames > 0 && *frames_enqueued >= max_frames {
            break;
        }
        let path = dir_ref.join(format!("frame_{:05}.png", *frames_enqueued));
        *frames_enqueued = frames_enqueued.saturating_add(1);
        jobs.push(PngEncodeJob {
            path,
            width: frame.width,
            height: frame.height,
            pixels: frame.pixels,
        });
    }
    jobs
}

/// Result of checking whether a frame should be captured on the current tick.
pub enum CaptureGate {
    Capture,
    Skip,
    Abort(String),
}

/// Evaluates recording cadence, `max_frames`, worker capacity for in-flight ring slots, and
/// staging-ring availability.
pub fn evaluate_capture_gate(
    state: &mut StudioState,
    worker: Option<&PngEncodeWorker>,
    size: [u32; 2],
    ring_inflight: usize,
    ring_has_idle: bool,
) -> CaptureGate {
    if !state.runtime.is_recording() {
        return CaptureGate::Skip;
    }
    if let Some(err) = worker.and_then(PngEncodeWorker::take_error) {
        return CaptureGate::Abort(err);
    }
    if size[0] == 0 || size[1] == 0 || state.sim.paused || !ring_has_idle {
        return CaptureGate::Skip;
    }
    if worker.is_some_and(|w| !w.has_capacity_for(ring_inflight.saturating_add(1))) {
        return CaptureGate::Skip;
    }
    let Some(rec) = state.runtime.recording_mut() else {
        return CaptureGate::Skip;
    };
    if rec.max_frames > 0
        && rec.frames_written.saturating_add(ring_inflight as u32) >= rec.max_frames
    {
        return CaptureGate::Skip;
    }
    rec.frame_counter += 1;
    if rec.frame_counter % rec.every.max(1) == 0 {
        CaptureGate::Capture
    } else {
        CaptureGate::Skip
    }
}

/// Outcome of enqueueing polled frames into `PngEncodeWorker`.
pub enum EnqueueBatchOutcome {
    Continue,
    ReachedCap,
    Abort(String),
}

/// Enqueues completed frames into `worker`, updating `RecordingState::frames_written` and
/// counting any frames dropped due to `EnqueueOutcome::QueueFull`.
pub fn enqueue_completed_batch(
    state: &mut StudioState,
    worker: Option<&PngEncodeWorker>,
    frames_enqueued: &mut u32,
    frames_dropped: &mut u32,
    frames: Vec<CompletedFrame>,
    capture_error: Option<String>,
) -> EnqueueBatchOutcome {
    if let Some(err) = capture_error {
        return if state.runtime.is_recording() {
            EnqueueBatchOutcome::Abort(err)
        } else {
            EnqueueBatchOutcome::Continue
        };
    }
    if !state.runtime.is_recording() {
        return EnqueueBatchOutcome::Continue;
    }
    if let Some(err) = worker.and_then(PngEncodeWorker::take_error) {
        return EnqueueBatchOutcome::Abort(err);
    }
    for frame in frames {
        let Some(path) = state
            .runtime
            .recording()
            .map(|rec| rec.dir.join(format!("frame_{:05}.png", rec.frames_written)))
        else {
            break;
        };
        let res = match worker {
            Some(w) => w.try_enqueue(PngEncodeJob {
                path,
                width: frame.width,
                height: frame.height,
                pixels: frame.pixels,
            }),
            None => Err(anyhow::anyhow!("PNG encoder worker not initialized")),
        };
        match res {
            Ok(EnqueueOutcome::Enqueued) => {
                *frames_enqueued = frames_enqueued.saturating_add(1);
                let reached_cap = state.runtime.recording_mut().is_some_and(|rec| {
                    rec.frames_written += 1;
                    rec.max_frames > 0 && rec.frames_written >= rec.max_frames
                });
                if reached_cap {
                    return EnqueueBatchOutcome::ReachedCap;
                }
            }
            Ok(EnqueueOutcome::QueueFull) => {
                *frames_dropped = frames_dropped.saturating_add(1);
            }
            Err(e) => return EnqueueBatchOutcome::Abort(format!("{e:#}")),
        }
    }
    EnqueueBatchOutcome::Continue
}

/// Polls the frame ring, enqueues completed frames, and requests a repaint if slots remain in-flight.
pub fn poll_and_enqueue_recording<B: crate::studio::sim_backend::SimulationBackend>(
    ctx: &egui::Context,
    render_state: Option<&egui_wgpu::RenderState>,
    session: &mut crate::studio::session::StudioSession<B>,
) {
    let (captured, capture_err, ring_inflight) = poll_frame_ring(render_state);
    session
        .io
        .enqueue_captured_frames(&mut session.state, captured, capture_err);
    if ring_inflight && session.state.runtime.is_recording() {
        ctx.request_repaint();
    }
}

/// Builds a [`FrameCaptureRequest`] when the current frame should be captured into the staging ring.
pub fn next_capture_request<B: crate::studio::sim_backend::SimulationBackend>(
    ctx: &egui::Context,
    screen: egui::Rect,
    render_state: Option<&egui_wgpu::RenderState>,
    session: &mut crate::studio::session::StudioSession<B>,
) -> Option<FrameCaptureRequest> {
    let ppp = ctx.pixels_per_point();
    let size = [
        (screen.width().max(0.0) * ppp).round() as u32,
        (screen.height().max(0.0) * ppp).round() as u32,
    ];
    let (inflight, has_idle) = frame_ring_status(render_state);
    session
        .io
        .should_capture_frame(&mut session.state, size, inflight, has_idle)
        .then(|| FrameCaptureRequest {
            export_camera: session.camera.export_camera(session.panels.layout.as_ref()),
        })
}

#[cfg(test)]
mod tests;
