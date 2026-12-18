use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use egui::ViewportCommand;
use hive_gpu::{FrameReadbackRing, GlassCompositor, SceneRenderer};

use crate::app_state::{StudioState, UiPrefs};
use crate::choices::UiDemo;
use crate::cli::GuiArgs;
use crate::config_io::LoadedConfig;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::automation::{apply_startup_overrides, AutomationController};
use crate::studio::camera_controller::CameraController;
use crate::studio::input::invalid_config_message;
use crate::studio::io_worker::IoWorker;
use crate::studio::panel_controller::PanelController;
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::GpuSimHandle;
use crate::studio::startup;
use crate::studio::viewport_controller::{StudioGpu, ViewportController};
use crate::ui::i18n::studio_window_title;
use crate::ui::palette::{ModalFocusState, PaletteState};
use crate::ui::theme::install_fonts;
use crate::ui::themes::InterfaceFont;

use super::StudioApp;

static APP_ICON_PNG: &[u8] = include_bytes!("../../assets/icon.png");

pub(super) fn load_app_icon() -> Result<egui::IconData> {
    let img = image::load_from_memory(APP_ICON_PNG)
        .context("Failed to decode embedded assets/icon.png")?
        .to_rgba8();
    let (width, height) = img.dimensions();
    Ok(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

pub(super) fn initialize_interface(ctx: &egui::Context, use_saved: bool, font: InterfaceFont) {
    if !use_saved {
        ctx.memory_mut(|m| *m = egui::Memory::default());
    }
    // set_fonts queues its definitions in egui memory until the first layout pass.
    install_fonts(ctx, font);
}

struct InitializedUi {
    state: StudioState,
    palette: PaletteState,
    help_focus: ModalFocusState,
    applied_font: InterfaceFont,
}

fn init_studio_state(
    cc: &eframe::CreationContext<'_>,
    loaded: Option<LoadedConfig>,
    prepared: Option<&replay::PreparedTrajectory>,
    gui_args: &GuiArgs,
) -> Result<InitializedUi> {
    let use_saved = !gui_args.fresh && gui_args.exit_after_frames.is_none();
    let saved: Option<UiPrefs> = if use_saved {
        cc.storage
            .and_then(|s| eframe::get_value(s, UiPrefs::STORAGE_KEY))
    } else {
        None
    };
    let lang = gui_args.lang;
    cc.egui_ctx.send_viewport_cmd(ViewportCommand::Title(
        studio_window_title(lang).to_string(),
    ));

    let mut state = startup::build_startup_state(loaded, prepared, lang)?;
    if !state.yaml_can_apply() {
        anyhow::bail!(invalid_config_message(&state));
    }
    if let Some(prefs) = &saved {
        prefs.apply_to(&mut state);
    }
    let applied_font = state.appearance.interface_font;
    initialize_interface(&cc.egui_ctx, use_saved, applied_font);
    let mut palette = PaletteState::default();
    let mut help_focus = ModalFocusState::default();
    apply_startup_overrides(
        &cc.egui_ctx,
        &mut state,
        &mut palette,
        &mut help_focus,
        gui_args,
    );
    Ok(InitializedUi {
        state,
        palette,
        help_focus,
        applied_font,
    })
}

fn init_gpu_session(
    ctx: &egui::Context,
    rs: &egui_wgpu::RenderState,
    ui: InitializedUi,
    prepared: Option<replay::PreparedTrajectory>,
    gui_args: &GuiArgs,
) -> Result<StudioSession<GpuSimHandle>> {
    let InitializedUi {
        mut state,
        palette,
        help_focus,
        ..
    } = ui;
    let (gpu_sim, snap) = startup::init_startup_gpu(rs, &state, prepared.as_ref())?;
    let stats = gpu_sim
        .readback_stats()
        .context("initial GPU stats readback failed")?;
    let initial_epoch = gpu_sim.sim_epoch();
    if gui_args.ui_demo == Some(UiDemo::Inspect) && !snap.is_empty() {
        state.tool.selected_orig_id = Some(snap.orig_ids[snap.len() / 2]);
    }

    rs.renderer.write().callback_resources.insert(StudioGpu {
        scene: SceneRenderer::new(&rs.device, rs.target_format),
        glass: GlassCompositor::new(&rs.device, rs.target_format),
        frame_ring: FrameReadbackRing::new(),
    });

    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
    let sim = GpuSimHandle::new(gpu_sim);
    let mut camera = CameraController::new(box_arr, is_3d);
    let mut analytics = AnalyticsController::new(&state, snap, stats);
    analytics.attach_epoch(initial_epoch);
    startup::finalize_startup_trajectory(&mut state, &sim, &mut camera, &mut analytics, prepared);
    if gui_args.ui_demo == Some(UiDemo::Materials) {
        analytics.handle_analytics_action(
            &mut state,
            &sim,
            crate::ui::analytics_tab::AnalyticsAction::ComputeMaterials,
        );
    }

    state.runtime.lab_open |= gui_args.lab;
    let _ = (gui_args.zao || gui_args.zao_bundle.is_some()).then(|| state.runtime.open_zao(ctx));
    let mut io = IoWorker::new();
    io.attach_render_state(rs.clone());
    Ok(StudioSession {
        sim,
        state,
        camera,
        panels: PanelController::default(),
        analytics,
        io,
        palette,
        help_focus,
    })
}

impl StudioApp {
    pub fn launch(
        loaded: Option<LoadedConfig>,
        startup_trajectory: Option<PathBuf>,
        gui_args: GuiArgs,
    ) -> Result<()> {
        let mut viewport = egui::ViewportBuilder::default()
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title(studio_window_title(gui_args.lang))
            .with_app_id("particle-hive-rs")
            .with_drag_and_drop(true);
        if let Ok(icon) = load_app_icon() {
            viewport = viewport.with_icon(Arc::new(icon));
        }

        let persist = !gui_args.fresh && gui_args.exit_after_frames.is_none();
        // eframe loads saved window geometry even when persist_window disables writes.
        // Keep fresh and automated runs on an empty settings file until the window closes.
        let isolated = (!persist)
            .then(tempfile::tempdir)
            .transpose()
            .context("creating temporary Studio settings directory")?;
        let mut native_options = eframe::NativeOptions {
            viewport,
            renderer: eframe::Renderer::Wgpu,
            persist_window: persist,
            persistence_path: isolated.as_ref().map(|dir| dir.path().join("app.ron")),
            ..Default::default()
        };
        if let egui_wgpu::WgpuSetup::CreateNew(ref mut create_new) =
            native_options.wgpu_options.wgpu_setup
        {
            create_new.power_preference = wgpu::PowerPreference::HighPerformance;
        }

        let prepared = startup_trajectory
            .as_deref()
            .map(|p| startup::prepare_startup_trajectory(p, loaded.as_ref().map(|l| &l.config)))
            .transpose()?;

        eframe::run_native(
            "particle-hive-rs",
            native_options,
            Box::new(move |cc| {
                let app = StudioApp::new(cc, loaded, prepared, gui_args)
                    .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
                Ok(Box::new(app))
            }),
        )
        .map_err(|e| anyhow::anyhow!("eframe native runtime error: {e}"))?;
        Ok(())
    }

    fn new(
        cc: &eframe::CreationContext<'_>,
        loaded: Option<LoadedConfig>,
        prepared: Option<replay::PreparedTrajectory>,
        gui_args: GuiArgs,
    ) -> Result<Self> {
        let rs = cc
            .wgpu_render_state
            .clone()
            .context("eframe CreationContext did not provide wgpu_render_state")?;
        let ui = init_studio_state(cc, loaded, prepared.as_ref(), &gui_args)?;
        let applied_font = ui.applied_font;
        let session = init_gpu_session(&cc.egui_ctx, &rs, ui, prepared, &gui_args)?;
        let zao = crate::zao::view::Panel::from_gui_args(&gui_args);
        let lab_demo = gui_args.ui_demo == Some(UiDemo::LabScan);

        Ok(Self {
            session,
            laboratory: None,
            lab_focus: ModalFocusState::default(),
            lab_was_open: false,
            zao,
            lab_demo,
            viewport: ViewportController::new(Some(rs), cc.egui_ctx.pixels_per_point()),
            automation: AutomationController::new(gui_args),
            applied_palette: None,
            applied_font,
        })
    }
}
