use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use egui::{Rect, ViewportCommand};
use hive_core::MAX_PASSES_PER_FRAME;
use hive_gpu::{GlassCompositor, SceneRenderer};

use crate::app_state::{StudioState, UiPrefs};
use crate::choices::UiDemo;
use crate::cli::GuiArgs;
use crate::config_io::LoadedConfig;
use crate::history::PlaybackMode;
use crate::studio::{
    analytics_controller::AnalyticsController,
    automation::{apply_startup_overrides, AutomationController},
    camera_controller::{CameraController, FollowSources},
    input::{
        apply_action, apply_panel_events, invalid_config_message, process_global_inputs,
        sync_overrides_to_gpu,
    },
    io_worker::IoWorker,
    panel_controller::{PanelController, PanelFrame},
    replay,
    session::StudioSession,
    sim_backend::{GpuSimHandle, SimulationBackend},
    startup,
    viewport_controller::{StudioGpu, ViewportController},
};
#[cfg(test)]
use crate::ui::i18n::UiLang;
use crate::ui::{
    glass,
    i18n::studio_window_title,
    palette::{ModalFocusState, PaletteState},
    theme::{apply_palette, install_fonts},
    themes::Palette,
};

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
    session: StudioSession<GpuSimHandle>,
    laboratory: Option<crate::lab::view::Laboratory>,
    lab_focus: ModalFocusState,
    lab_demo: bool,
    zao: Option<crate::zao::view::Panel>,
    viewport: ViewportController,
    automation: AutomationController,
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

        let mut state = startup::build_startup_state(loaded, prepared.as_ref(), lang)?;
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

        let (gpu_sim, snap) = startup::init_startup_gpu(&rs, &state, prepared.as_ref())?;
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
        });

        let is_3d = state.sim.effective_config().simulation.three_dimensions;
        let box_arr = state.sim.effective_config().simulation.size.as_array(is_3d);
        let sim = GpuSimHandle::new(gpu_sim);
        let mut camera = CameraController::new(box_arr, is_3d);
        let mut analytics = AnalyticsController::new(&state, snap, stats);
        analytics.attach_epoch(initial_epoch);
        startup::finalize_startup_trajectory(
            &mut state,
            &sim,
            &mut camera,
            &mut analytics,
            prepared,
        );
        if gui_args.ui_demo == Some(UiDemo::Materials) {
            analytics.handle_analytics_action(
                &mut state,
                &sim,
                crate::ui::analytics_tab::AnalyticsAction::ComputeMaterials,
            );
        }

        state.runtime.lab_open |= gui_args.lab;
        let _ = gui_args.zao.then(|| state.runtime.open_zao(&cc.egui_ctx));
        Ok(Self {
            session: StudioSession {
                sim,
                state,
                camera,
                panels: PanelController::default(),
                analytics,
                io: IoWorker::new(),
                palette,
                help_focus,
            },
            laboratory: None,
            lab_focus: ModalFocusState::default(),
            zao: gui_args.zao.then(|| {
                crate::zao::view::Panel::new(gui_args.zao_smiles.as_deref(), gui_args.zao_port)
            }),
            lab_demo: gui_args.ui_demo == Some(UiDemo::LabScan),
            viewport: ViewportController::new(Some(rs), cc.egui_ctx.pixels_per_point()),
            automation: AutomationController::new(gui_args),
            applied_palette: None,
            applied_font,
        })
    }

    /// Entering the lab freezes the live tip. Only an explicit load replaces the GPU buffers.
    fn show_laboratory(&mut self, ui: &mut egui::Ui) {
        use crate::lab::view::Action;
        let ctx = ui.ctx().clone();
        if self.laboratory.is_none() {
            self.lab_focus.on_open(&ctx);
        }
        let lab = ensure_laboratory(
            &mut self.laboratory,
            &mut self.session,
            &ctx,
            &mut self.lab_demo,
        );
        let old_lang = self.session.state.chrome.lang;
        let action = lab.show(
            ui,
            &mut self.session.state.chrome.lang,
            self.session.state.yaml.is_dirty(),
            self.lab_focus.take_pending(),
        );
        if self.session.state.chrome.lang != old_lang {
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(self.session.state.chrome.lang).into(),
            ));
        }
        if !lab.busy() {
            self.session.state.timing.bump_frame_count();
            self.automation.handle_automated_exit_and_screenshot(
                &ctx,
                self.session.state.timing.frame_count(),
                |_, _| anyhow::bail!("Laboratory window screenshot unavailable"),
            );
        }
        if let Action::Load(yaml, seed) = &action {
            if self.session.state.yaml.is_dirty() {
                return;
            }
            let prev = std::mem::replace(&mut self.session.state.sim.seed, *seed);
            if !crate::studio::input::reload_simulation_from_yaml(
                &mut self.session,
                yaml,
                None,
                None,
                true,
            ) {
                self.session.state.sim.seed = prev;
                lab.load_failed(self.session.state.chrome.lang);
                return;
            }
            self.session.io.invalidate_trajectory_loads();
        }
        if !matches!(action, Action::Stay) {
            self.session.state.runtime.lab_open = false;
            self.session.state.timing.reset_frame_timer();
            self.laboratory = None;
            self.lab_focus.on_close(&ctx);
            ctx.request_repaint();
        }
    }

    fn step_simulation(&mut self, ctx: &egui::Context) -> (u64, f64, usize) {
        let mut passes_executed = 0u32;
        if !self.session.state.sim.paused && !self.session.state.runtime.has_gpu_fault() {
            match self.session.state.sim.playback_mode() {
                PlaybackMode::Live => {
                    if self.session.state.sim.annealing_enabled
                        && self.session.state.sim.annealing_stages_dirty
                    {
                        sync_overrides_to_gpu(&mut self.session.state, &self.session.sim);
                    }
                    let passes = self
                        .session
                        .state
                        .sim
                        .effective_config()
                        .simulation
                        .passes_per_frame
                        .clamp(1, MAX_PASSES_PER_FRAME);
                    match self.session.sim.step(passes) {
                        Ok(()) => passes_executed = passes,
                        Err(err) => self
                            .session
                            .sim
                            .report_lock_error(&mut self.session.state, &err),
                    }
                }
                // Replay walks the buffered frames; the GPU run is not advanced.
                PlaybackMode::Replay => replay::tick_replay(
                    &mut self.session.state,
                    &self.session.sim,
                    &mut self.session.analytics,
                ),
            }
            ctx.request_repaint();
        }
        if self.session.state.record_frame_timing(passes_executed) {
            sync_overrides_to_gpu(&mut self.session.state, &self.session.sim);
        }
        match self.session.sim.telemetry_counters() {
            Ok(counters) => counters,
            Err(err) => {
                self.session
                    .sim
                    .report_lock_error(&mut self.session.state, &err);
                (0, 0.0, 0)
            }
        }
    }

    fn poll_background_io(&mut self, ctx: &egui::Context) {
        let export_cam = self
            .session
            .camera
            .export_camera(self.session.panels.layout.as_ref());
        let viewport = &self.viewport;
        poll_background_io_if_studio_active(
            &mut self.session,
            ctx,
            |st, sim, clusters, path, size| {
                viewport.render_scene_png(st, sim, export_cam, clusters, path, size)
            },
        );
    }

    fn sync_theme_and_frame(&mut self, ctx: &egui::Context) {
        if self.applied_font != self.session.state.appearance.interface_font {
            self.applied_font = self.session.state.appearance.interface_font;
            install_fonts(ctx, self.applied_font);
            ctx.request_repaint();
        }
        let palette = self.session.state.appearance.palette();
        if self.applied_palette != Some(palette) {
            apply_palette(ctx, &palette);
            self.applied_palette = Some(palette);
        }
        self.viewport.pixels_per_point = ctx.pixels_per_point();
        glass::begin_frame(ctx, self.session.state.chrome.glass);
    }

    fn render_panels_and_dock(
        &mut self,
        ctx: &egui::Context,
        layout: &crate::ui::dock::StudioLayout,
        counters: (u64, f64, usize),
        action: crate::actions::StudioAction,
        dt: f32,
    ) {
        let frame = PanelFrame {
            layout,
            counters,
            dt,
            legend: self.session.analytics.legend_range(&self.session.state),
            selection: self.session.analytics.selection_counts(&self.session.state),
        };
        let panel_events = self.session.panels.show_panels(
            ctx,
            &mut self.session.state,
            &mut self.session.analytics,
            frame,
        );
        apply_panel_events(ctx, panel_events, &mut self.session);
        let action = PanelController::show_dock_and_overlays(
            ctx,
            &mut self.session.state,
            &self.session.analytics,
            &mut self.session.palette,
            &mut self.session.help_focus,
            frame,
            action,
        );
        apply_action(ctx, action, &mut self.session);
    }

    fn finish_frame(&mut self, ctx: &egui::Context, screen: Rect) {
        let export_cam = self
            .session
            .camera
            .export_camera(self.session.panels.layout.as_ref());
        if self.session.state.runtime.is_recording() {
            let ppp = ctx.pixels_per_point();
            let size = [
                (screen.width().max(0.0) * ppp).round() as u32,
                (screen.height().max(0.0) * ppp).round() as u32,
            ];
            let state = &mut self.session.state;
            let sim = &self.session.sim;
            let clusters = self.session.analytics.cache.clusters.as_ref();
            let viewport = &self.viewport;
            self.session.io.record_frame(state, size, |st, sz| {
                viewport.render_scene_rgba(st, sim, export_cam, clusters, sz)
            });
        }
        self.session
            .io
            .finalize_recording(&self.session.state.runtime, &mut self.session.state.chrome);
        let frame_count = self.session.state.timing.frame_count();
        let state = &self.session.state;
        let sim = &self.session.sim;
        let clusters = self.session.analytics.cache.clusters.as_ref();
        let viewport = &self.viewport;
        self.automation
            .handle_automated_exit_and_screenshot(ctx, frame_count, |path, sz| {
                viewport.render_scene_png(state, sim, export_cam, clusters, path, sz)
            });
    }
}

fn sync_laboratory_lifecycle(
    laboratory: &mut Option<crate::lab::view::Laboratory>,
    lab_open: bool,
) {
    if !lab_open {
        *laboratory = None;
    }
}

fn ensure_laboratory<'a, B: SimulationBackend>(
    laboratory: &'a mut Option<crate::lab::view::Laboratory>,
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    lab_demo: &mut bool,
) -> &'a mut crate::lab::view::Laboratory {
    use crate::lab::view::Laboratory;
    if laboratory.is_none() {
        if session.state.runtime.is_recording() {
            session.io.stop_recording(&mut session.state);
        }
        let live = if session.state.sim.is_replaying() {
            session.analytics.history.current()
        } else if session.state.sim.effective_config().simulation.count as usize
            <= hive_analytics::local::MAX_LAB_PARTICLES
        {
            crate::studio::sim_backend::readback_or_report(
                &mut session.state,
                &session.sim,
                session.sim.readback_snapshot(),
            )
            .map(Arc::new)
        } else {
            None
        };
        let mut lab = Laboratory::new(
            session.state.sim.effective_config().clone(),
            session.state.sim.active_preset_id.clone(),
            live,
            session.state.sim.seed,
        );
        lab.prepare(ctx, session.state.chrome.lang, std::mem::take(lab_demo));
        *laboratory = Some(lab);
    }
    laboratory.as_mut().unwrap()
}

fn poll_background_io_if_studio_active<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    render_png: impl FnMut(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        &Path,
        [u32; 2],
    ) -> Result<()>,
) -> bool {
    if session.state.runtime.zao_open || session.state.runtime.lab_open {
        return false;
    }
    poll_background_io_with_backend(session, ctx, render_png);
    true
}

fn poll_background_io_with_backend<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    mut render_png: impl FnMut(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        &Path,
        [u32; 2],
    ) -> Result<()>,
) {
    session.io.poll_studio_shot(&mut session.state.chrome);
    for outcome in session.io.poll_dialog_outcomes() {
        IoWorker::apply_dialog_outcome(outcome, ctx, session, &mut render_png);
    }
    for outcome in session.io.poll_trajectory_loads() {
        match outcome.result {
            Ok(prepared) => {
                replay::commit_prepared_trajectory(
                    &mut session.state,
                    &session.sim,
                    &mut session.camera,
                    &mut session.analytics,
                    session.panels.layout.as_ref(),
                    prepared,
                );
            }
            Err(detail) => {
                replay::report_trajectory_load_failed(&mut session.state, &detail);
            }
        }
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
        self.session.state.runtime.stop_recording();
        self.session
            .io
            .finalize_recording(&self.session.state.runtime, &mut self.session.state.chrome);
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
            &UiPrefs::from_state(&self.session.state),
        );
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.sync_theme_and_frame(&ctx);
        sync_laboratory_lifecycle(&mut self.laboratory, self.session.state.runtime.lab_open);
        if self.session.state.runtime.zao_open {
            let panel = self
                .zao
                .get_or_insert_with(|| crate::zao::view::Panel::new(None, None));
            let state = &mut self.session.state;
            let lang = state.chrome.lang;
            if panel.show_with_focus(ui, &mut state.chrome.lang, &mut state.runtime.zao_focus) {
                state.runtime.close_zao(&ctx);
                state.timing.reset_frame_timer();
            }
            if lang != state.chrome.lang {
                ctx.send_viewport_cmd(ViewportCommand::Title(
                    studio_window_title(state.chrome.lang).into(),
                ));
            }
            if !panel.busy() {
                state.timing.bump_frame_count();
                self.automation.handle_automated_exit_and_screenshot(
                    &ctx,
                    state.timing.frame_count(),
                    |_, _| anyhow::bail!("ZAO panel screenshot unavailable"),
                );
            }
            return;
        }
        if self.session.state.runtime.lab_open {
            self.show_laboratory(ui);
            return;
        }

        self.poll_background_io(&ctx);
        let action = process_global_inputs(&ctx, &mut self.session);
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);
        // Poll non-blocking GPU staging rings and background analytics worker results.
        self.session
            .analytics
            .poll_async_readbacks_and_worker(&mut self.session.state, &self.session.sim);
        let counters = self.step_simulation(&ctx);

        let screen = ui.max_rect();
        let layout = self
            .session
            .panels
            .compute_layout(&ctx, &self.session.state.chrome, screen);
        self.session.camera.update_for_frame(
            &ctx,
            &mut self.session.state,
            &layout,
            self.session.panels.is_dragging(),
            FollowSources {
                snapshot: self.session.analytics.cached_snapshot.as_deref(),
                live_particle: self.session.analytics.inspected_particle.as_ref(),
            },
            dt,
        );
        // Opening and dismissal both belong to the modal. In particular its closing
        // click should not pass through to a particle or to the active brush.
        let modal_was_open = self.session.palette.open || self.session.state.runtime.help_open;
        self.render_panels_and_dock(&ctx, &layout, counters, action, dt);
        let modal_owns_input =
            modal_was_open || self.session.palette.open || self.session.state.runtime.help_open;

        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.viewport.viewport(
                ui,
                modal_owns_input,
                &mut self.session.state,
                &self.session.sim,
                &mut self.session.camera,
                &mut self.session.analytics,
            );
        });
        self.session.analytics.poll_if_needed(
            &ctx,
            &mut self.session.state,
            &self.session.sim,
            counters.2,
        );
        self.finish_frame(&ctx, screen);
    }
}

#[cfg(test)]
mod tests;
