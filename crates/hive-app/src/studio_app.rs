use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use egui::{Rect, ViewportCommand};
use hive_core::MAX_PASSES_PER_FRAME;
use hive_gpu::{GlassCompositor, GpuSimulation, SceneRenderer};

use crate::app_state::{StudioState, UiPrefs};
use crate::choices::UiDemo;
use crate::cli::GuiArgs;
use crate::config_io::LoadedConfig;
use crate::history::PlaybackMode;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::automation::{apply_startup_overrides, AutomationController};
use crate::studio::camera_controller::{CameraController, FollowSources};
use crate::studio::input::{
    apply_action, apply_panel_events, invalid_config_message, process_global_inputs,
    sync_overrides_to_gpu,
};
use crate::studio::io_worker::IoWorker;
use crate::studio::panel_controller::PanelController;
use crate::studio::replay;
use crate::studio::sim_backend::{GpuSimHandle, SimulationBackend};
use crate::studio::viewport_controller::{StudioGpu, ViewportController};
use crate::ui::glass;
use crate::ui::i18n::{studio_window_title, UiLang};
use crate::ui::palette::{ModalFocusState, PaletteState};
use crate::ui::theme::{apply_palette, install_fonts};
use crate::ui::themes::Palette;

static APP_ICON_PNG: &[u8] = include_bytes!("../assets/icon.png");

fn load_app_icon() -> Result<egui::IconData> {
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

/// Interactive `eframe` + `wgpu` Liquid Glass Studio application shell.
pub struct StudioApp {
    sim: GpuSimHandle,
    laboratory: Option<crate::lab::view::Laboratory>,
    lab_demo: bool,
    state: StudioState,
    camera: CameraController,
    panels: PanelController,
    viewport: ViewportController,
    analytics: AnalyticsController,
    io: IoWorker,
    automation: AutomationController,
    palette: PaletteState,
    help_focus: ModalFocusState,
    /// The palette egui was last styled with (restyled only when the theme changes).
    applied_palette: Option<Palette>,
    applied_font: crate::ui::themes::InterfaceFont,
}

fn initialize_interface(
    ctx: &egui::Context,
    use_saved: bool,
    font: crate::ui::themes::InterfaceFont,
) {
    if !use_saved {
        ctx.memory_mut(|m| *m = egui::Memory::default());
    }
    // set_fonts queues its definitions in egui memory until the first layout pass.
    install_fonts(ctx, font);
}

impl StudioApp {
    pub fn launch(loaded: LoadedConfig, gui_args: GuiArgs, lang: Option<UiLang>) -> Result<()> {
        let title_lang = lang.unwrap_or_else(UiLang::detect_system);
        let mut viewport = egui::ViewportBuilder::default()
            .with_inner_size([1480.0, 920.0])
            .with_min_inner_size([960.0, 620.0])
            .with_title(studio_window_title(title_lang))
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

        let initial_yaml = loaded.yaml_text;
        let initial_preset = loaded.preset_id;
        let initial_file = loaded.file_path;

        eframe::run_native(
            "particle-hive-rs",
            native_options,
            Box::new(move |cc| {
                let app = StudioApp::new(
                    cc,
                    &initial_yaml,
                    initial_preset,
                    initial_file,
                    gui_args,
                    lang,
                )
                .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { e.into() })?;
                Ok(Box::new(app))
            }),
        )
        .map_err(|e| anyhow::anyhow!("eframe native runtime error: {e}"))?;
        Ok(())
    }

    fn new(
        cc: &eframe::CreationContext<'_>,
        yaml: &str,
        preset_id: Option<String>,
        file_path: Option<PathBuf>,
        gui_args: GuiArgs,
        lang: Option<UiLang>,
    ) -> Result<Self> {
        let rs = cc
            .wgpu_render_state
            .clone()
            .context("eframe CreationContext did not provide wgpu_render_state")?;

        let use_saved = !gui_args.fresh && gui_args.exit_after_frames.is_none();
        let saved: Option<UiPrefs> = if use_saved {
            cc.storage
                .and_then(|s| eframe::get_value(s, UiPrefs::STORAGE_KEY))
        } else {
            None
        };
        let lang = lang
            .or_else(|| saved.as_ref().and_then(UiPrefs::saved_lang))
            .unwrap_or_else(UiLang::detect_system);
        cc.egui_ctx.send_viewport_cmd(ViewportCommand::Title(
            studio_window_title(lang).to_string(),
        ));

        let mut state = StudioState::from_yaml(yaml, preset_id, file_path, 42, lang)?;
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
            &gui_args,
        );

        let gpu_sim = GpuSimulation::new_with_device(
            Arc::new(rs.device.clone()),
            Arc::new(rs.queue.clone()),
            &state.sim.effective_config,
            state.sim.seed,
        )?;
        let snap = gpu_sim
            .readback_snapshot()
            .context("initial GPU snapshot readback failed")?;
        let stats = gpu_sim
            .readback_stats()
            .context("initial GPU stats readback failed")?;
        let initial_generation = gpu_sim.buffer_generation();
        if gui_args.ui_demo == Some(UiDemo::Inspect) && !snap.is_empty() {
            state.tool.selected_orig_id = Some(snap.orig_ids[snap.len() / 2]);
        }

        rs.renderer.write().callback_resources.insert(StudioGpu {
            scene: SceneRenderer::new(&rs.device, rs.target_format),
            glass: GlassCompositor::new(&rs.device, rs.target_format),
        });

        let is_3d = state.sim.effective_config.simulation.three_dimensions;
        let box_arr = state.sim.effective_config.simulation.size.as_array(is_3d);
        let sim = GpuSimHandle::new(gpu_sim);
        let mut analytics = AnalyticsController::new(&state, snap, stats);
        analytics.attach_generation(initial_generation);
        analytics.on_color_mode_changed(&mut state, &sim);
        if gui_args.ui_demo == Some(UiDemo::Materials) {
            analytics.handle_analytics_action(
                &mut state,
                &sim,
                crate::ui::analytics_tab::AnalyticsAction::ComputeMaterials,
            );
        }

        state.chrome.lab_open |= gui_args.lab;
        Ok(Self {
            laboratory: None,
            lab_demo: gui_args.ui_demo == Some(UiDemo::LabScan),
            sim,
            state,
            camera: CameraController::new(box_arr, is_3d),
            panels: PanelController::default(),
            viewport: ViewportController::new(Some(rs), cc.egui_ctx.pixels_per_point()),
            analytics,
            io: IoWorker::new(),
            automation: AutomationController::new(gui_args),
            palette,
            help_focus,
            applied_palette: None,
            applied_font,
        })
    }

    /// Entering the lab freezes the live tip. Only an explicit load replaces the GPU buffers.
    fn show_laboratory(&mut self, ui: &mut egui::Ui) {
        use crate::lab::view::{Action, Laboratory};
        let ctx = ui.ctx().clone();
        if self.laboratory.is_none() {
            let live = if self.state.sim.playback_mode == PlaybackMode::Replay {
                self.analytics.history.current().cloned().map(Arc::new)
            } else if self.state.sim.effective_config.simulation.count as usize
                <= hive_analytics::local::MAX_LAB_PARTICLES
            {
                crate::studio::sim_backend::readback_or_report(
                    &mut self.state,
                    &self.sim,
                    self.sim.readback_snapshot(),
                )
                .map(Arc::new)
            } else {
                None
            };
            let mut lab = Laboratory::new(
                self.state.sim.effective_config.clone(),
                self.state.sim.active_preset_id.clone(),
                live,
                self.state.sim.seed,
            );
            lab.prepare(
                &ctx,
                self.state.chrome.lang,
                std::mem::take(&mut self.lab_demo),
            );
            self.laboratory = Some(lab);
        }
        let lab = self.laboratory.as_mut().unwrap();
        let old_lang = self.state.chrome.lang;
        let action = lab.show(ui, &mut self.state.chrome.lang, self.state.yaml.dirty);
        if self.state.chrome.lang != old_lang {
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(self.state.chrome.lang).into(),
            ));
        }
        if !lab.busy() {
            self.state.timing.frame_count = self.state.timing.frame_count.saturating_add(1);
            self.automation.handle_automated_exit_and_screenshot(
                &ctx,
                self.state.timing.frame_count,
                |_, _| anyhow::bail!("Laboratory window screenshot unavailable"),
            );
        }
        if let Action::Load(yaml, seed) = &action {
            if self.state.yaml.dirty {
                return;
            }
            let prev = std::mem::replace(&mut self.state.sim.seed, *seed);
            if !crate::studio::input::reload_simulation_from_yaml(
                &mut self.state,
                &self.sim,
                &mut self.camera,
                &mut self.analytics,
                self.panels.layout.as_ref(),
                yaml,
                None,
                None,
                true,
            ) {
                self.state.sim.seed = prev;
                lab.load_failed(self.state.chrome.lang);
                return;
            }
        }
        if !matches!(action, Action::Stay) {
            self.state.chrome.lab_open = false;
            self.state.timing.last_frame_time = None;
            self.laboratory = None;
            ctx.request_repaint();
        }
    }

    fn step_simulation(&mut self, ctx: &egui::Context) -> (u64, f64, usize) {
        let mut passes_executed = 0u32;
        if !self.state.sim.paused && !self.state.chrome.gpu_fault {
            match self.state.sim.playback_mode {
                PlaybackMode::Live => {
                    if self.state.sim.annealing_enabled && self.state.sim.annealing_stages_dirty {
                        sync_overrides_to_gpu(&mut self.state, &self.sim);
                    }
                    let passes = self
                        .state
                        .sim
                        .effective_config
                        .simulation
                        .passes_per_frame
                        .clamp(1, MAX_PASSES_PER_FRAME);
                    match self.sim.step(passes) {
                        Ok(()) => passes_executed = passes,
                        Err(err) => self.sim.report_lock_error(&mut self.state, &err),
                    }
                }
                // Replay walks the buffered frames; the GPU run is not advanced.
                PlaybackMode::Replay => {
                    replay::tick_replay(&mut self.state, &self.sim, &mut self.analytics)
                }
            }
            ctx.request_repaint();
        }
        if self.state.record_frame_timing(passes_executed) {
            sync_overrides_to_gpu(&mut self.state, &self.sim);
        }
        match self.sim.telemetry_counters() {
            Ok(counters) => counters,
            Err(err) => {
                self.sim.report_lock_error(&mut self.state, &err);
                (0, 0.0, 0)
            }
        }
    }

    fn poll_background_io(&mut self, ctx: &egui::Context) {
        self.io.poll_studio_shot(&mut self.state);
        for outcome in self.io.poll_dialog_outcomes() {
            let layout = self.panels.layout;
            let export_cam = self.camera.export_camera(layout.as_ref());
            let state = &mut self.state;
            let sim = &self.sim;
            let viewport = &self.viewport;
            self.io.apply_dialog_outcome(
                outcome,
                ctx,
                state,
                sim,
                &mut self.camera,
                &mut self.analytics,
                layout.as_ref(),
                |st, path, size| viewport.render_scene_png(st, sim, export_cam, path, size),
            );
        }
    }

    fn sync_theme_and_frame(&mut self, ctx: &egui::Context) {
        if self.applied_font != self.state.appearance.interface_font {
            self.applied_font = self.state.appearance.interface_font;
            install_fonts(ctx, self.applied_font);
            ctx.request_repaint();
        }
        let palette = self.state.appearance.palette();
        if self.applied_palette != Some(palette) {
            apply_palette(ctx, &palette);
            self.applied_palette = Some(palette);
        }
        self.viewport.pixels_per_point = ctx.pixels_per_point();
        glass::begin_frame(ctx, self.state.chrome.glass);
        self.poll_background_io(ctx);
    }

    fn render_panels_and_dock(
        &mut self,
        ctx: &egui::Context,
        layout: &crate::ui::dock::StudioLayout,
        counters: (u64, f64, usize),
        action: crate::actions::StudioAction,
        dt: f32,
    ) {
        let legend = self.analytics.legend_range(&self.state);
        let panel_events = self.panels.show_panels(
            ctx,
            &mut self.state,
            &mut self.analytics,
            layout,
            counters.0,
            legend,
        );
        apply_panel_events(
            ctx,
            panel_events,
            &mut self.state,
            &self.sim,
            &mut self.camera,
            &self.panels,
            &mut self.analytics,
            &mut self.io,
        );
        let action = PanelController::show_dock_and_overlays(
            ctx,
            &mut self.state,
            &self.analytics,
            &mut self.palette,
            &mut self.help_focus,
            layout,
            counters,
            dt,
            action,
        );
        apply_action(
            ctx,
            action,
            &mut self.state,
            &self.sim,
            &mut self.camera,
            &mut self.panels,
            &mut self.analytics,
            &mut self.io,
            &mut self.palette,
            &mut self.help_focus,
        );
    }

    fn finish_frame(&mut self, ctx: &egui::Context, screen: Rect) {
        let export_cam = self.camera.export_camera(self.panels.layout.as_ref());
        if self.state.chrome.recording.is_some() {
            let ppp = ctx.pixels_per_point();
            let size = [
                (screen.width().max(0.0) * ppp).round() as u32,
                (screen.height().max(0.0) * ppp).round() as u32,
            ];
            let state = &mut self.state;
            let sim = &self.sim;
            let viewport = &self.viewport;
            self.io.record_frame(state, size, |st, sz| {
                viewport.render_scene_rgba(st, sim, export_cam, sz)
            });
        }
        self.io.finalize_recording(&mut self.state);
        let frame_count = self.state.timing.frame_count;
        let state = &self.state;
        let sim = &self.sim;
        let viewport = &self.viewport;
        self.automation
            .handle_automated_exit_and_screenshot(ctx, frame_count, |path, sz| {
                viewport.render_scene_png(state, sim, export_cam, path, sz)
            });
    }
}

impl eframe::App for StudioApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        let c = self.applied_palette.unwrap_or_default().clear;
        [
            c.r() as f32 / 255.0,
            c.g() as f32 / 255.0,
            c.b() as f32 / 255.0,
            1.0,
        ]
    }

    fn on_exit(&mut self) {
        self.state.chrome.recording = None;
        self.io.finalize_recording(&mut self.state);
    }

    fn persist_egui_memory(&self) -> bool {
        self.automation.persist_enabled()
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        if !self.automation.persist_enabled() {
            return;
        }
        eframe::set_value(
            storage,
            UiPrefs::STORAGE_KEY,
            &UiPrefs::from_state(&self.state),
        );
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.sync_theme_and_frame(&ctx);
        if self.state.chrome.lab_open {
            self.show_laboratory(ui);
            return;
        }

        let action = process_global_inputs(
            &ctx,
            &mut self.state,
            &self.sim,
            &mut self.camera,
            &mut self.analytics,
            self.panels.layout.as_ref(),
            self.palette.open,
            self.panels.front_panel,
        );
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);
        // Poll non-blocking GPU staging rings and background analytics worker results.
        self.analytics
            .poll_async_readbacks_and_worker(&mut self.state, &self.sim);
        let counters = self.step_simulation(&ctx);

        let screen = ui.max_rect();
        let layout = self.panels.compute_layout(&ctx, &self.state, screen);
        self.camera.update_for_frame(
            &ctx,
            &mut self.state,
            &layout,
            self.panels.is_dragging(),
            FollowSources {
                snapshot: self.analytics.cached_snapshot.as_deref(),
                live_particle: self.analytics.inspected_particle.as_ref(),
            },
            dt,
        );
        // Opening and dismissal both belong to the modal. In particular its closing
        // click should not pass through to a particle or to the active brush.
        let modal_was_open = self.palette.open || self.state.chrome.help_open;
        self.render_panels_and_dock(&ctx, &layout, counters, action, dt);
        let modal_owns_input = modal_was_open || self.palette.open || self.state.chrome.help_open;

        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.viewport.viewport(
                ui,
                modal_owns_input,
                &mut self.state,
                &self.sim,
                &mut self.camera,
                &mut self.analytics,
            );
        });
        self.analytics
            .poll_if_needed(&ctx, &mut self.state, &self.sim, counters.2);
        self.finish_frame(&ctx, screen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_fonts_survive_fresh_and_restored_studio_startup() {
        for use_saved in [false, true] {
            let ctx = egui::Context::default();
            let key = egui::Id::unique("saved test preference");
            ctx.data_mut(|d| d.insert_temp(key, true));
            initialize_interface(&ctx, use_saved, Default::default());
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| {
                assert_eq!(
                    ui.data(|d| d.get_temp::<bool>(key)),
                    use_saved.then_some(true)
                );
                ui.fonts_mut(|f| {
                    let math = egui::FontFamily::Name("STIX Two Math".into());
                    assert_eq!(f.characters(&math)[&'𝑇'][0], "STIX Two Math");
                    assert_eq!(
                        f.characters(&egui::FontFamily::Proportional)[&'动'][0],
                        "LXGW WenKai"
                    );
                });
            });
            output.textures_delta.clear();
        }
    }

    #[test]
    fn embedded_app_icon_has_transparent_corners_and_opaque_center() {
        let icon = load_app_icon().expect("decode embedded app icon");
        assert_eq!(icon.width, 256);
        assert_eq!(icon.height, 256);
        assert_eq!(icon.rgba.len(), 256 * 256 * 4);
        assert_eq!(icon.rgba[3], 0, "top-left corner alpha must be 0");
        let center_alpha = icon.rgba[(128 * 256 + 128) * 4 + 3];
        assert_eq!(center_alpha, 255, "center alpha must be 255");
    }
}
