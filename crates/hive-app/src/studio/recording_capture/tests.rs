use std::time::{Duration, Instant};

use hive_core::builtin_presets;
use hive_gpu::{
    BrushMode, BrushPreview, Camera3D, FrameReadbackRing, GlassCompositor, GlassFrame,
    GpuSimulation, SceneRenderer, VisualOptions,
};

use super::{cameras_match, prepare_scene_with_capture, FrameCaptureRequest, ScenePrepareParams};
use crate::app_state::{RecordingState, StudioState};
use crate::png_worker::{EnqueueOutcome, PngEncodeJob, PngEncodeWorker};
use crate::studio::io_worker::{DialogKind, DialogOutcome, IoWorker};
use crate::studio::sim_backend::GpuSimHandle;
use crate::studio::viewport_controller::StudioGpu;
use crate::ui::i18n::UiLang;

fn headless_studio_gpu() -> Option<(wgpu::Device, wgpu::Queue, GpuSimHandle, StudioGpu)> {
    let preset = &builtin_presets()[0];
    let cfg = hive_core::parse_yaml_config(preset.yaml).ok()?;
    let gpu_sim = GpuSimulation::new_headless(&cfg, 1).ok()?;
    let device = (**gpu_sim.device()).clone();
    let queue = (**gpu_sim.queue()).clone();
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let studio_gpu = StudioGpu {
        scene: SceneRenderer::new(&device, format),
        glass: GlassCompositor::new(&device, format),
        frame_ring: FrameReadbackRing::new(),
    };
    Some((device, queue, GpuSimHandle::new(gpu_sim), studio_gpu))
}

#[test]
fn fast_path_runs_one_render_pass_and_zero_per_frame_allocations() {
    let Some((device, queue, sim, mut gpu)) = headless_studio_gpu() else {
        eprintln!("Skipping recording_capture GPU test: no suitable GPU adapter available");
        return;
    };

    let (w, h) = (320u32, 180u32);
    let camera = Camera3D::default();
    let visual = VisualOptions::default();
    let glass_frame = GlassFrame {
        target_px: [w, h],
        scene_rect_px: [0.0, 0.0, w as f32, h as f32],
        pixels_per_point: 1.0,
        surface: [0.0, 0.0, 0.0],
        frost_taps: 0,
    };

    let tmp_dir = tempfile::tempdir().expect("temp dir");
    let worker = PngEncodeWorker::spawn(6).expect("spawn worker");
    let mut written = 0u32;

    for frame_idx in 0..4u32 {
        let mut encoder = device.create_command_encoder(&Default::default());
        prepare_scene_with_capture(ScenePrepareParams {
            device: &device,
            queue: &queue,
            egui_encoder: &mut encoder,
            gpu: &mut gpu,
            sim: &sim,
            camera: &camera,
            visual: &visual,
            replay_trail_seed: None,
            capture: Some(FrameCaptureRequest {
                export_camera: camera,
            }),
            width: w,
            height: h,
            glass_frame: &glass_frame,
            glass_shapes: &[],
        });
        queue.submit(Some(encoder.finish()));

        // Exactly one offscreen render pass per frame on the fast path.
        assert_eq!(
            gpu.scene.frame_stats().offscreen_render_count,
            u64::from(frame_idx + 1)
        );
        assert_eq!(gpu.frame_ring.allocation_count(), 1);

        // Bound the loop by poll rounds instead of wall-clock time: software
        // adapters (Windows WARP, lavapipe) can take seconds per frame, so between
        // non-blocking polls the test waits for queued GPU work to finish.
        let mut rounds = 0;
        loop {
            let frames = gpu.frame_ring.poll(&device);
            if !frames.is_empty() {
                for f in frames {
                    assert_eq!((f.width, f.height), (w, h));
                    assert_eq!(f.pixels.len(), (w * h * 4) as usize);
                    let path = tmp_dir.path().join(format!("frame_{written:05}.png"));
                    let outcome = worker
                        .try_enqueue(PngEncodeJob {
                            path,
                            width: f.width,
                            height: f.height,
                            pixels: f.pixels,
                        })
                        .expect("enqueue");
                    assert_eq!(outcome, EnqueueOutcome::Enqueued);
                    written += 1;
                }
                break;
            }
            rounds += 1;
            assert!(
                rounds < 64,
                "frame never completed after {rounds} poll rounds"
            );
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }
    }

    let summary = worker.finish();
    assert_eq!(summary.error, None);
    assert_eq!(summary.frames_written, 4);
    for i in 0..4u32 {
        let img = image::open(tmp_dir.path().join(format!("frame_{i:05}.png")))
            .expect("open recorded png")
            .to_rgba8();
        assert_eq!(img.dimensions(), (w, h));
    }
}

#[test]
fn fallback_path_triggers_on_export_camera_or_brush_preview() {
    let Some((device, queue, sim, mut gpu)) = headless_studio_gpu() else {
        eprintln!("Skipping recording_capture GPU test: no suitable GPU adapter available");
        return;
    };

    let (w, h) = (160u32, 90u32);
    let viewport_cam = Camera3D::default();
    let mut export_cam = viewport_cam;
    export_cam.yaw += 0.5;
    assert!(!cameras_match(&viewport_cam, &export_cam));

    let glass_frame = GlassFrame {
        target_px: [w, h],
        scene_rect_px: [0.0, 0.0, w as f32, h as f32],
        pixels_per_point: 1.0,
        surface: [0.0, 0.0, 0.0],
        frost_taps: 0,
    };

    // Case 1: differing export_camera runs clean pass + viewport pass (2 passes) into frame_ring.
    let mut enc1 = device.create_command_encoder(&Default::default());
    prepare_scene_with_capture(ScenePrepareParams {
        device: &device,
        queue: &queue,
        egui_encoder: &mut enc1,
        gpu: &mut gpu,
        sim: &sim,
        camera: &viewport_cam,
        visual: &VisualOptions::default(),
        replay_trail_seed: None,
        capture: Some(FrameCaptureRequest {
            export_camera: export_cam,
        }),
        width: w,
        height: h,
        glass_frame: &glass_frame,
        glass_shapes: &[],
    });
    queue.submit(Some(enc1.finish()));
    assert_eq!(gpu.scene.frame_stats().offscreen_render_count, 2);

    // Case 2: active brush_preview with matching camera also uses clean fallback pass.
    let visual_with_brush = VisualOptions {
        brush_preview: Some(BrushPreview {
            active: true,
            mode: BrushMode::Attract,
            position: [10.0, 10.0, 0.0],
            radius: 5.0,
            strength: 1.0,
        }),
        ..VisualOptions::default()
    };
    let mut enc2 = device.create_command_encoder(&Default::default());
    prepare_scene_with_capture(ScenePrepareParams {
        device: &device,
        queue: &queue,
        egui_encoder: &mut enc2,
        gpu: &mut gpu,
        sim: &sim,
        camera: &viewport_cam,
        visual: &visual_with_brush,
        replay_trail_seed: None,
        capture: Some(FrameCaptureRequest {
            export_camera: viewport_cam,
        }),
        width: w,
        height: h,
        glass_frame: &glass_frame,
        glass_shapes: &[],
    });
    queue.submit(Some(enc2.finish()));
    assert_eq!(gpu.scene.frame_stats().offscreen_render_count, 4);

    // Drain collects both clean-camera frames and releases staging buffers.
    let drained = gpu.frame_ring.drain(&device);
    assert_eq!(drained.len(), 2);
    assert_eq!(gpu.frame_ring.slot_count(), 0);
}

#[test]
fn io_worker_backpressure_cadence_and_drain_on_stop() {
    let preset = &builtin_presets()[0];
    let state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).unwrap();
    let tmp_dir = tempfile::tempdir().expect("temp dir");
    let rec_dir = tmp_dir.path().to_path_buf();

    let io = IoWorker::new();
    // Start recording via the same helper path used by the directory picker.
    let snap = crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
        state.sim.effective_config(),
        8,
        0,
    );
    let sim = crate::studio::sim_backend::mock::MockSimBackend::new(snap.clone());
    let analytics = crate::studio::analytics_controller::AnalyticsController::new(
        &state,
        snap,
        hive_gpu::GpuStatsOut::default(),
    );
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
    let mut session = crate::studio::session::StudioSession {
        sim,
        state,
        camera: crate::studio::camera_controller::CameraController::new(box_arr, is_3d),
        panels: crate::studio::panel_controller::PanelController::default(),
        analytics,
        io,
        palette: crate::ui::palette::PaletteState::default(),
        help_focus: crate::ui::palette::ModalFocusState::default(),
    };
    IoWorker::apply_dialog_outcome(
        DialogOutcome::Selected {
            kind: DialogKind::PickRecordingDir,
            path: rec_dir.clone(),
        },
        &egui::Context::default(),
        &mut session,
        |_, _, _, _| Ok(Vec::new()),
    );
    let mut state = session.state;
    let mut io = session.io;

    // Configure every = 2, max_frames = 2.
    state.runtime.start_recording(RecordingState {
        dir: rec_dir.clone(),
        every: 2,
        frames_written: 0,
        frame_counter: 0,
        max_frames: 2,
    });
    state.sim.paused = false;

    // Ring saturated -> skipped without advancing frame_counter.
    assert!(!io.should_capture_frame(&mut state, [16, 16], 2, false));
    assert_eq!(state.runtime.recording().unwrap().frame_counter, 0);

    // Cadence every = 2: frame 1 skipped, frame 2 captured.
    assert!(!io.should_capture_frame(&mut state, [16, 16], 0, true));
    assert!(io.should_capture_frame(&mut state, [16, 16], 0, true));

    // When frames_written + ring_inflight >= max_frames, skip capture.
    assert!(!io.should_capture_frame(&mut state, [16, 16], 2, true));

    // Enqueue 2 completed frames -> hits max_frames and stops recording cleanly.
    let frame = hive_gpu::CompletedFrame {
        width: 4,
        height: 4,
        pixels: [120u8, 180, 240, 255].repeat(16),
    };
    io.enqueue_captured_frames(&mut state, vec![frame.clone(), frame], None);
    assert!(!state.runtime.is_recording());
    // Stopping hands the PNG worker off to a non-blocking drain; wait for it.
    let (ctx, deadline) = (
        egui::Context::default(),
        Instant::now() + Duration::from_secs(5),
    );
    while io.has_draining_recordings() {
        assert!(Instant::now() < deadline, "timed out draining recording");
        io.poll_draining_recordings(&mut state.chrome, &ctx);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(rec_dir.join("frame_00000.png").exists());
    assert!(rec_dir.join("frame_00001.png").exists());
    assert!(!rec_dir.join("frame_00002.png").exists());
}

#[test]
fn evaluate_capture_gate_reserves_worker_capacity_for_inflight_ring_slots() {
    let mut state =
        StudioState::from_yaml(builtin_presets()[0].yaml, None, None, 1, UiLang::En).unwrap();
    let tmp_dir = tempfile::tempdir().expect("temp dir");
    state.runtime.start_recording(RecordingState {
        dir: tmp_dir.path().to_path_buf(),
        every: 1,
        frames_written: 0,
        frame_counter: 0,
        max_frames: 10,
    });
    state.sim.paused = false;

    let (worker, gate) = PngEncodeWorker::spawn_paused(3).expect("spawn paused worker");
    let job = PngEncodeJob {
        path: tmp_dir.path().join("q0.png"),
        width: 2,
        height: 2,
        pixels: [10u8, 20, 30, 255].repeat(4),
    };
    assert_eq!(worker.try_enqueue(job).unwrap(), EnqueueOutcome::Enqueued);
    // Worker has 1 in flight of 3 -> 2 free slots; ring_inflight=2 requires 3 -> Skip.
    assert!(matches!(
        super::evaluate_capture_gate(&mut state, Some(&worker), [16, 16], 2, true),
        super::CaptureGate::Skip
    ));
    assert_eq!(state.runtime.recording().unwrap().frame_counter, 0);
    // With ring_inflight=1, reserving 1+1=2 fits in capacity 3 -> Capture.
    assert!(matches!(
        super::evaluate_capture_gate(&mut state, Some(&worker), [16, 16], 1, true),
        super::CaptureGate::Capture
    ));
    assert_eq!(state.runtime.recording().unwrap().frame_counter, 1);

    drop(gate);
    let _ = worker.finish();
}

#[test]
fn enqueue_completed_batch_counts_queue_full_drops_and_tail_jobs_respect_cap() {
    let mut state =
        StudioState::from_yaml(builtin_presets()[0].yaml, None, None, 1, UiLang::En).unwrap();
    let tmp_dir = tempfile::tempdir().expect("temp dir");
    state.runtime.start_recording(RecordingState {
        dir: tmp_dir.path().to_path_buf(),
        every: 1,
        frames_written: 0,
        frame_counter: 0,
        max_frames: 5,
    });

    let (worker, gate) = PngEncodeWorker::spawn_paused(1).expect("spawn paused worker");
    let frame = hive_gpu::CompletedFrame {
        width: 2,
        height: 2,
        pixels: [40u8, 80, 120, 255].repeat(4),
    };
    let (mut enqueued, mut dropped) = (0u32, 0u32);
    let outcome = super::enqueue_completed_batch(
        &mut state,
        Some(&worker),
        &mut enqueued,
        &mut dropped,
        vec![frame.clone(), frame.clone(), frame.clone()],
        None,
    );
    assert!(matches!(outcome, super::EnqueueBatchOutcome::Continue));
    assert_eq!((enqueued, dropped), (1, 2));
    assert_eq!(state.runtime.recording().unwrap().frames_written, 1);

    // Tail job builder produces sequential frame names and stops at max_frames = 2.
    let tail = super::build_tail_encode_jobs(
        vec![frame.clone(), frame],
        Some(tmp_dir.path()),
        &mut enqueued,
        2,
    );
    assert_eq!(tail.len(), 1);
    assert_eq!(tail[0].path, tmp_dir.path().join("frame_00001.png"));
    assert_eq!(enqueued, 2);

    drop(gate);
    let summary = worker.finish_with_tail(tail);
    assert_eq!(summary.error, None);
    assert_eq!(summary.frames_written, 2);
    assert!(tmp_dir.path().join("frame_00000.png").exists());
    assert!(tmp_dir.path().join("frame_00001.png").exists());
    assert!(!tmp_dir.path().join("frame_00002.png").exists());
}

#[test]
#[ignore = "manual 1080p before/after latency benchmark"]
fn benchmark_1080p_sync_vs_staging_ring() {
    let Some((device, queue, sim, mut gpu)) = headless_studio_gpu() else {
        eprintln!("Skipping benchmark: no suitable GPU adapter available");
        return;
    };
    let (w, h) = (1920u32, 1080u32);
    let camera = Camera3D::default();
    let visual = VisualOptions::default();
    let glass_frame = GlassFrame {
        target_px: [w, h],
        scene_rect_px: [0.0, 0.0, w as f32, h as f32],
        pixels_per_point: 1.0,
        surface: [0.0, 0.0, 0.0],
        frost_taps: 0,
    };
    let frames = 12usize;

    // Warmup
    let _ = sim.with_sim("warmup", |s| {
        gpu.scene.render_to_rgba(s, &camera, &visual, w, h)
    });

    // Legacy path (before): viewport render + synchronous render_to_rgba (second render + alloc + wait_indefinitely)
    let mut sync_times = Vec::with_capacity(frames);
    for _ in 0..frames {
        let t0 = Instant::now();
        let mut enc = device.create_command_encoder(&Default::default());
        prepare_scene_with_capture(ScenePrepareParams {
            device: &device,
            queue: &queue,
            egui_encoder: &mut enc,
            gpu: &mut gpu,
            sim: &sim,
            camera: &camera,
            visual: &visual,
            replay_trail_seed: None,
            capture: None,
            width: w,
            height: h,
            glass_frame: &glass_frame,
            glass_shapes: &[],
        });
        queue.submit(Some(enc.finish()));
        let pixels = sim
            .with_sim("legacy_sync_rgba", |s| {
                gpu.scene.render_to_rgba(s, &camera, &visual, w, h)
            })
            .unwrap()
            .unwrap();
        assert_eq!(pixels.len(), (w * h * 4) as usize);
        sync_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // New path (after): single viewport render + non-blocking FrameReadbackRing copy + PollType::Poll
    let mut ring_times = Vec::with_capacity(frames);
    let mut completed = 0usize;
    let alloc_before = gpu.frame_ring.allocation_count();
    let passes_before = gpu.scene.frame_stats().offscreen_render_count;
    for _ in 0..frames {
        let t0 = Instant::now();
        completed += gpu.frame_ring.poll(&device).len();
        let mut enc = device.create_command_encoder(&Default::default());
        prepare_scene_with_capture(ScenePrepareParams {
            device: &device,
            queue: &queue,
            egui_encoder: &mut enc,
            gpu: &mut gpu,
            sim: &sim,
            camera: &camera,
            visual: &visual,
            replay_trail_seed: None,
            capture: Some(FrameCaptureRequest {
                export_camera: camera,
            }),
            width: w,
            height: h,
            glass_frame: &glass_frame,
            glass_shapes: &[],
        });
        queue.submit(Some(enc.finish()));
        ring_times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    completed += gpu.frame_ring.drain(&device).len();
    let allocs = gpu.frame_ring.allocation_count() - alloc_before;
    let passes = gpu.scene.frame_stats().offscreen_render_count - passes_before;

    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    let mut sync_sorted = sync_times.clone();
    let mut ring_sorted = ring_times.clone();
    sync_sorted.sort_by(f64::total_cmp);
    ring_sorted.sort_by(f64::total_cmp);
    let p95 = |xs: &[f64]| {
        xs[((xs.len() as f64 * 0.95).ceil() as usize)
            .saturating_sub(1)
            .min(xs.len() - 1)]
    };

    println!(
        "1080p Recording UI-thread latency ({frames} frames): \
         BEFORE(sync render_to_rgba) mean={:.2}ms p95={:.2}ms | \
         AFTER(FrameReadbackRing) mean={:.2}ms p95={:.2}ms | \
         passes={passes}/{frames} allocs={allocs} completed={completed}",
        mean(&sync_times),
        p95(&sync_sorted),
        mean(&ring_times),
        p95(&ring_sorted),
    );
    assert_eq!(passes, frames as u64);
    assert_eq!(allocs, 1);
}
