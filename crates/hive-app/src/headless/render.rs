use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use hive_core::{ensure_valid_config, ParticleSnapshot, SimulationConfig};
use hive_gpu::{Camera3D, CameraPreset, GpuSimulation, SceneRenderer};

use crate::app_state::VisualSettingsState;
use crate::choices::{BackdropChoice, CameraPresetChoice, ColorModeChoice};
use crate::cli::RenderArgs;
use crate::experiment::parse_and_validate_set_overrides;
use crate::orchestration::{
    backdrop_from_choice, build_visual_options, default_cluster_options, rdf_first_shell_cutoff,
    resolve_theme_backdrop, step_chunked, sync_color_mode_analytics,
};

use super::backend::SimBackend;

pub fn to_gpu_camera_preset(p: CameraPresetChoice) -> CameraPreset {
    match p {
        CameraPresetChoice::Iso => CameraPreset::Iso,
        CameraPresetChoice::Xy => CameraPreset::TopXY,
        CameraPresetChoice::Xz => CameraPreset::FrontXZ,
        CameraPresetChoice::Yz => CameraPreset::SideYZ,
    }
}

/// Parameters for rendering a simulation state to an offscreen PNG image.
pub(crate) struct OffscreenRenderRequest<'a> {
    pub cfg: &'a SimulationConfig,
    pub out_path: &'a Path,
    pub width: u32,
    pub height: u32,
    pub camera: Option<CameraPresetChoice>,
    pub backdrop: BackdropChoice,
    pub theme: Option<&'a str>,
    pub vis_settings: VisualSettingsState,
}

/// Shared offscreen PNG rendering helper used by both `cmd_render` and `cmd_run --render-png`.
pub(crate) fn render_gpu_to_png(
    sim: &mut GpuSimulation,
    req: &OffscreenRenderRequest<'_>,
) -> Result<()> {
    let is_3d = req.cfg.simulation.three_dimensions;
    let box_arr = req.cfg.simulation.size.as_array(is_3d);
    let mut cam = Camera3D::for_box(box_arr, is_3d);
    if let Some(cp) = req.camera {
        cam.apply_preset(to_gpu_camera_preset(cp), box_arr, is_3d);
    }

    let (bg_color, bg) = match req.theme {
        Some(id) => resolve_theme_backdrop(id, req.height)?,
        None => backdrop_from_choice(req.backdrop),
    };
    let vis = build_visual_options(&req.vis_settings, is_3d, bg_color, bg, None, None);

    let mut renderer = SceneRenderer::new(sim.device(), wgpu::TextureFormat::Rgba8Unorm);
    renderer.render_to_png(sim, &cam, &vis, req.width, req.height, req.out_path)
}

/// Renders either an active GPU backend or a CPU snapshot uploaded to a headless GPU instance.
pub(crate) fn render_backend_to_png(
    sim: &mut SimBackend,
    final_snap: &ParticleSnapshot,
    req: &OffscreenRenderRequest<'_>,
) -> Result<()> {
    match sim {
        SimBackend::Gpu(gs) => render_gpu_to_png(gs, req),
        SimBackend::Cpu(_) => {
            let mut gs = GpuSimulation::new_headless_from_snapshot(req.cfg, final_snap)?;
            render_gpu_to_png(&mut gs, req)
        }
    }
}

/// Executes the `render` subcommand producing a high-resolution offscreen PNG.
pub fn cmd_render(args: RenderArgs) -> Result<()> {
    let loaded = args
        .source
        .require_and_load("render", "18_oled_host_guest")?;
    let overrides = parse_and_validate_set_overrides(&args.set, &loaded.config)?;
    let cfg = loaded.config.apply_overrides(&overrides);
    ensure_valid_config(&cfg)?;

    let mut sim = GpuSimulation::new_headless(&cfg, args.seed)?;
    sim.update_overrides(&overrides);
    let t0 = Instant::now();
    step_chunked(args.steps, |c| sim.step(c));

    if matches!(
        args.color_mode,
        ColorModeChoice::Cluster | ColorModeChoice::Order
    ) {
        let snap = sim.readback_snapshot()?;
        let cluster_opts = default_cluster_options(&cfg);
        let order_cutoff = (args.color_mode == ColorModeChoice::Order)
            .then(|| rdf_first_shell_cutoff(&snap, &cfg, None))
            .flatten();
        sync_color_mode_analytics(
            &mut sim,
            &snap,
            args.color_mode,
            &cluster_opts,
            order_cutoff,
        );
    }

    render_gpu_to_png(
        &mut sim,
        &OffscreenRenderRequest {
            cfg: &cfg,
            out_path: &args.out,
            width: args.width,
            height: args.height,
            camera: args.camera,
            backdrop: args.backdrop,
            theme: args.theme.as_deref(),
            vis_settings: VisualSettingsState {
                color_mode: args.color_mode,
                colormap: args.colormap,
                show_bonds: args.bonds,
                show_box: true,
                ..Default::default()
            },
        },
    )?;

    println!(
        "Rendered `{}` ({}x{}, N={}, steps={}, mode={:?}, bonds={}) -> {} in {:.2}s on `{}`",
        cfg.name,
        args.width,
        args.height,
        sim.particle_count(),
        sim.step_count(),
        args.color_mode,
        args.bonds,
        args.out.display(),
        t0.elapsed().as_secs_f64(),
        sim.adapter_name(),
    );
    Ok(())
}
