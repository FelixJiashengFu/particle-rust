use std::path::Path;
use std::time::Instant;

use crate::config_io::load_config_source;
use anyhow::{bail, Result};
use hive_analytics::{
    adapt_config_to_trajectory_frame, config_from_trajectory_frame, read_extended_xyz_frames,
};
use hive_core::{ensure_valid_config, ParticleSnapshot, SimulationConfig};
use hive_gpu::{Camera3D, CameraPreset, GpuSimulation, SceneRenderer};

use crate::app_state::VisualSettingsState;
use crate::choices::{BackdropChoice, CameraPresetChoice, ColorModeChoice};
use crate::cli::{FrameSelector, RenderArgs};
use crate::config_io::parse_and_validate_set_overrides;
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
    // The engine knows the live box, which moves at constant pressure.
    let live = &sim.config().simulation;
    let is_3d = live.three_dimensions;
    let box_arr = live.size.as_array(is_3d);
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
    sim: &mut SimBackend<'_>,
    final_snap: &ParticleSnapshot,
    req: &OffscreenRenderRequest<'_>,
) -> Result<()> {
    if let Some(gs) = sim.as_gpu_mut() {
        render_gpu_to_png(gs, req)
    } else {
        let mut gs = GpuSimulation::new_headless_from_snapshot(req.cfg, final_snap)?;
        render_gpu_to_png(&mut gs, req)
    }
}

/// Executes the `render` subcommand producing a high-resolution offscreen PNG.
pub fn cmd_render(args: RenderArgs) -> Result<()> {
    if let Some(theme_id) = args.theme.as_deref() {
        let _ = resolve_theme_backdrop(theme_id, args.height)?;
    }
    let config_path = args
        .source
        .config
        .as_deref()
        .or(args.config_file.as_deref());
    let (cfg, mut sim, t0) = if let Some(xyz_path) = &args.from_xyz {
        let mut parsed_frames = read_extended_xyz_frames(xyz_path)?;
        let frame_idx = args
            .frame
            .unwrap_or(FrameSelector::Last)
            .resolve(parsed_frames.len())?;
        let snap = &parsed_frames[frame_idx].snapshot;
        let cfg = if config_path.is_some() || args.source.preset.is_some() {
            let loaded = load_config_source(
                config_path,
                args.source.preset.as_deref(),
                "01_morse_liquids",
            )?;
            let cfg = adapt_config_to_trajectory_frame(&loaded.config, snap)?;
            hive_analytics::hydrate::align_frames_to_config(
                &mut parsed_frames[frame_idx..=frame_idx],
                &cfg,
            )?;
            cfg
        } else {
            let name = xyz_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("trajectory.xyz")
                .to_string();
            let cfg = config_from_trajectory_frame(snap, name);
            ensure_valid_config(&cfg)?;
            cfg
        };
        let snap = &parsed_frames[frame_idx].snapshot;
        let t0 = Instant::now();
        let mut sim = GpuSimulation::new_headless_from_snapshot(&cfg, snap)?;
        prepare_colors(&mut sim, &cfg, args.color_mode, Some(snap))?;
        (cfg, sim, t0)
    } else {
        if config_path.is_none() && args.source.preset.is_none() {
            bail!("`render` requires <CONFIG_YML>, --preset <id>, or --from-xyz <path>.");
        }
        let loaded = load_config_source(
            config_path,
            args.source.preset.as_deref(),
            "18_oled_host_guest",
        )?;
        let overrides = parse_and_validate_set_overrides(&args.set, &loaded.config)?;
        let cfg = loaded.config.apply_overrides(&overrides);
        ensure_valid_config(&cfg)?;

        let mut sim = GpuSimulation::new_headless(&cfg, args.seed)?;
        sim.update_overrides(&overrides)?;
        let t0 = Instant::now();
        step_chunked(args.steps, |c| sim.step(c));

        prepare_colors(&mut sim, &cfg, args.color_mode, None)?;
        (cfg, sim, t0)
    };

    if args.bonds && cfg.bond_rules.is_empty() {
        eprintln!(
            "Warning: `--bonds` was enabled, but `{}` defines no `bond_rules`; no bonds will be drawn.",
            cfg.name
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

fn prepare_colors(
    sim: &mut GpuSimulation,
    cfg: &SimulationConfig,
    mode: ColorModeChoice,
    loaded_frame: Option<&ParticleSnapshot>,
) -> Result<()> {
    if !matches!(mode, ColorModeChoice::Cluster | ColorModeChoice::Order) {
        return Ok(());
    }
    let readback;
    let snap = match loaded_frame {
        Some(frame) => frame,
        None => {
            readback = sim.readback_snapshot()?;
            &readback
        }
    };
    let cutoff = (mode == ColorModeChoice::Order)
        .then(|| rdf_first_shell_cutoff(snap, cfg, None))
        .flatten();
    sync_color_mode_analytics(sim, snap, mode, &default_cluster_options(cfg), cutoff);
    Ok(())
}
