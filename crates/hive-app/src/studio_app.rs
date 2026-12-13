use std::path::{Path, PathBuf};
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
use crate::studio::panel_controller::{PanelController, PanelFrame};
use crate::studio::replay;
use crate::studio::session::StudioSession;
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
    session: StudioSession<GpuSimHandle>,
    laboratory: Option<crate::lab::view::Laboratory>,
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
        let initial_epoch = gpu_sim.sim_epoch();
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
        analytics.attach_epoch(initial_epoch);
        analytics.on_color_mode_changed(&mut state, &sim);
        if gui_args.ui_demo == Some(UiDemo::Materials) {
            analytics.handle_analytics_action(
                &mut state,
                &sim,
                crate::ui::analytics_tab::AnalyticsAction::ComputeMaterials,
            );
        }

        state.runtime.lab_open |= gui_args.lab;
        state.runtime.zao_open = gui_args.zao;
        Ok(Self {
            session: StudioSession {
                sim,
                state,
                camera: CameraController::new(box_arr, is_3d),
                panels: PanelController::default(),
                analytics,
                io: IoWorker::new(),
                palette,
                help_focus,
            },
            laboratory: None,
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
        use crate::lab::view::{Action, Laboratory};
        let ctx = ui.ctx().clone();
        if self.laboratory.is_none() {
            if self.session.state.runtime.recording.is_some() {
                self.session.io.stop_recording(&mut self.session.state);
            }
            let live = if self.session.state.sim.playback_mode == PlaybackMode::Replay {
                self.session.analytics.history.current()
            } else if self.session.state.sim.effective_config.simulation.count as usize
                <= hive_analytics::local::MAX_LAB_PARTICLES
            {
                crate::studio::sim_backend::readback_or_report(
                    &mut self.session.state,
                    &self.session.sim,
                    self.session.sim.readback_snapshot(),
                )
                .map(Arc::new)
            } else {
                None
            };
            let mut lab = Laboratory::new(
                self.session.state.sim.effective_config.clone(),
                self.session.state.sim.active_preset_id.clone(),
                live,
                self.session.state.sim.seed,
            );
            lab.prepare(
                &ctx,
                self.session.state.chrome.lang,
                std::mem::take(&mut self.lab_demo),
            );
            self.laboratory = Some(lab);
        }
        let lab = self.laboratory.as_mut().unwrap();
        let old_lang = self.session.state.chrome.lang;
        let action = lab.show(
            ui,
            &mut self.session.state.chrome.lang,
            self.session.state.yaml.dirty,
        );
        if self.session.state.chrome.lang != old_lang {
            ctx.send_viewport_cmd(ViewportCommand::Title(
                studio_window_title(self.session.state.chrome.lang).into(),
            ));
        }
        if !lab.busy() {
            self.session.state.timing.frame_count =
                self.session.state.timing.frame_count.saturating_add(1);
            self.automation.handle_automated_exit_and_screenshot(
                &ctx,
                self.session.state.timing.frame_count,
                |_, _| anyhow::bail!("Laboratory window screenshot unavailable"),
            );
        }
        if let Action::Load(yaml, seed) = &action {
            if self.session.state.yaml.dirty {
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
            self.session.state.timing.last_frame_time = None;
            self.laboratory = None;
            ctx.request_repaint();
        }
    }

    fn step_simulation(&mut self, ctx: &egui::Context) -> (u64, f64, usize) {
        let mut passes_executed = 0u32;
        if !self.session.state.sim.paused && !self.session.state.runtime.gpu_fault {
            match self.session.state.sim.playback_mode {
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
                        .effective_config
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
        poll_background_io_with_backend(&mut self.session, ctx, |st, sim, clusters, path, size| {
            viewport.render_scene_png(st, sim, export_cam, clusters, path, size)
        });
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
        let frame = PanelFrame {
            layout,
            counters,
            dt,
            legend: self.session.analytics.legend_range(&self.session.state),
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
        if self.session.state.runtime.recording.is_some() {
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
        self.session.io.finalize_recording(&mut self.session.state);
        let frame_count = self.session.state.timing.frame_count;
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
    session.io.poll_studio_shot(&mut session.state);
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
        self.session.state.runtime.recording = None;
        self.session.io.finalize_recording(&mut self.session.state);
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
        if self.session.state.runtime.zao_open {
            let panel = self
                .zao
                .get_or_insert_with(|| crate::zao::view::Panel::new(None, None));
            let state = &mut self.session.state;
            let lang = state.chrome.lang;
            if panel.show(ui, &mut state.chrome.lang) {
                state.runtime.zao_open = false;
                state.timing.last_frame_time = None;
                ctx.request_repaint();
            }
            if lang != state.chrome.lang {
                ctx.send_viewport_cmd(ViewportCommand::Title(
                    studio_window_title(state.chrome.lang).into(),
                ));
            }
            if !panel.busy() {
                state.timing.frame_count = state.timing.frame_count.saturating_add(1);
                self.automation.handle_automated_exit_and_screenshot(
                    &ctx,
                    state.timing.frame_count,
                    |_, _| anyhow::bail!("ZAO panel screenshot unavailable"),
                );
            }
            return;
        }
        if self.session.state.runtime.lab_open {
            self.show_laboratory(ui);
            return;
        }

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
            .compute_layout(&ctx, &self.session.state, screen);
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

    fn write_test_trajectory(path: &Path, cfg: &hive_core::SimulationConfig, frames_n: u64) {
        let frames: Vec<_> = (0..frames_n)
            .map(|i| {
                let mut snap =
                    crate::studio::sim_backend::mock::MockSimBackend::snapshot_for_config(
                        cfg,
                        12,
                        i * 10,
                    );
                snap.sim_time = i as f64 * 0.25;
                snap.velocities.fill([0.5 + 0.1 * i as f32, 0.0, 0.0]);
                snap
            })
            .collect();
        hive_analytics::write_extended_xyz_trajectory(path, &frames, cfg).unwrap();
    }

    #[test]
    fn poll_background_io_ignores_stale_trajectory_after_newer_load_or_yaml_reload() {
        use crate::studio::io_worker::{DialogKind, DialogOutcome, TrajectoryLoadOutcome};
        use crate::studio::sim_backend::mock::MockSimBackend;
        use hive_core::builtin_presets;

        let preset = &builtin_presets()[0];
        let state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En)
                .unwrap();
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 12, 0);
        let sim = MockSimBackend::new(snap.clone());
        let camera = CameraController::new([20.0, 20.0, 1.0], false);
        let analytics = AnalyticsController::new(&state, snap, Default::default());
        let mut session = StudioSession {
            state,
            sim,
            camera,
            analytics,
            io: IoWorker::new(),
            panels: Default::default(),
            palette: Default::default(),
            help_focus: Default::default(),
        };
        let ctx = egui::Context::default();

        let path_a = std::env::temp_dir().join(format!(
            "hive_stale_traj_a_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        let path_b = std::env::temp_dir().join(format!(
            "hive_stale_traj_b_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        write_test_trajectory(&path_a, &session.state.sim.effective_config, 3);
        write_test_trajectory(&path_b, &session.state.sim.effective_config, 5);

        let prepared_a = replay::prepare_trajectory_from_path(
            &path_a,
            session.analytics.history.max_bytes(),
            session.analytics.cache.thermo_history.capacity(),
        )
        .unwrap();
        let prepared_b = replay::prepare_trajectory_from_path(
            &path_b,
            session.analytics.history.max_bytes(),
            session.analytics.cache.thermo_history.capacity(),
        )
        .unwrap();

        // Simulate load A starting at generation 1, then superseded by load B at generation 2.
        let gen_a = session.io.invalidate_trajectory_loads();
        let gen_b = session.io.invalidate_trajectory_loads();
        assert!(gen_b > gen_a);

        // Both outcomes arrive, with stale A first and current B second.
        session
            .io
            .trajectory_tx
            .send(TrajectoryLoadOutcome {
                generation: gen_a,
                result: Ok(prepared_a),
            })
            .unwrap();
        session
            .io
            .trajectory_tx
            .send(TrajectoryLoadOutcome {
                generation: gen_b,
                result: Ok(prepared_b),
            })
            .unwrap();

        poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _, _| Ok(()));

        assert_eq!(session.state.sim.playback_mode, PlaybackMode::Replay);
        assert_eq!(
            session.state.sim.active_file_path.as_deref(),
            Some(path_b.as_path())
        );
        assert_eq!(
            session.analytics.history.len(),
            5,
            "newer load B must win over stale A"
        );
        assert_eq!(session.sim.log_snapshot_reloads(), 1);
        assert_eq!(session.sim.log_snapshot().1, 0);
        assert_eq!(session.sim.log_snapshot_uploads(), 0);

        // Now simulate a trajectory load starting at generation 3, followed by a YAML dialog
        // reload before the trajectory finishes: the stale trajectory result must be ignored.
        let prepared_c = replay::prepare_trajectory_from_path(
            &path_a,
            session.analytics.history.max_bytes(),
            session.analytics.cache.thermo_history.capacity(),
        )
        .unwrap();
        let gen_c = session.io.invalidate_trajectory_loads();
        let yaml_path = std::env::temp_dir().join(format!(
            "hive_stale_yaml_{}_{}.yml",
            std::process::id(),
            line!()
        ));
        std::fs::write(&yaml_path, preset.yaml).unwrap();

        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::OpenYaml,
                path: yaml_path.clone(),
            },
            &ctx,
            &mut session,
            |_, _, _, _, _| Ok(()),
        );
        assert!(session.io.load_generation() > gen_c);
        assert_eq!(session.state.sim.playback_mode, PlaybackMode::Live);

        session
            .io
            .trajectory_tx
            .send(TrajectoryLoadOutcome {
                generation: gen_c,
                result: Ok(prepared_c),
            })
            .unwrap();

        poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _, _| Ok(()));

        assert_eq!(
            session.state.sim.playback_mode,
            PlaybackMode::Live,
            "stale trajectory result must not overwrite YAML reload"
        );
        assert_eq!(
            session.state.sim.active_file_path.as_deref(),
            Some(yaml_path.as_path())
        );
        assert_eq!(
            session.sim.log_snapshot_reloads(),
            1,
            "no extra snapshot reload"
        );

        let _ = std::fs::remove_file(&path_a);
        let _ = std::fs::remove_file(&path_b);
        let _ = std::fs::remove_file(&yaml_path);
    }

    #[test]
    fn dropped_trajectory_loads_asynchronously_and_commits_via_direct_snapshot_reload() {
        use crate::studio::sim_backend::mock::MockSimBackend;
        use hive_core::builtin_presets;
        use std::time::{Duration, Instant};

        let preset = &builtin_presets()[0];
        let state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En)
                .unwrap();
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 12, 0);
        let sim = MockSimBackend::new(snap.clone());
        let camera = CameraController::new([20.0, 20.0, 1.0], false);
        let analytics = AnalyticsController::new(&state, snap, Default::default());
        let mut session = StudioSession {
            state,
            sim,
            camera,
            analytics,
            io: IoWorker::new(),
            panels: Default::default(),
            palette: Default::default(),
            help_focus: Default::default(),
        };
        let ctx = egui::Context::default();

        let path = std::env::temp_dir().join(format!(
            "hive_async_drop_{}_{}.xyz",
            std::process::id(),
            line!()
        ));
        write_test_trajectory(&path, &session.state.sim.effective_config, 4);

        #[derive(Debug)]
        struct TestDroppedFile(PathBuf);

        impl egui::DroppedFile for TestDroppedFile {
            fn path(&self) -> &Path {
                &self.0
            }

            fn bytes(&self) -> std::result::Result<Vec<u8>, String> {
                std::fs::read(&self.0).map_err(|e| e.to_string())
            }
        }

        let mut raw = egui::RawInput::default();
        raw.dropped_files
            .push(Arc::new(TestDroppedFile(path.clone())));
        let mut out = ctx.run_ui(raw, |ui| {
            let _ = process_global_inputs(ui.ctx(), &mut session);
        });
        out.textures_delta.clear();

        // Immediately after drop, GUI thread did not commit synchronously.
        assert_eq!(session.io.load_generation(), 1);
        assert_eq!(session.state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(session.sim.log_snapshot_reloads(), 0);
        assert_eq!(session.sim.log_snapshot().1, 0);
        assert_eq!(session.sim.log_snapshot_uploads(), 0);

        // Wait for the background worker to finish and poll on the UI side.
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && session.state.sim.playback_mode != PlaybackMode::Replay {
            poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _, _| Ok(()));
            if session.state.sim.playback_mode != PlaybackMode::Replay {
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        let _ = std::fs::remove_file(&path);

        assert_eq!(session.state.sim.playback_mode, PlaybackMode::Replay);
        assert!(session.state.sim.paused);
        assert_eq!(session.analytics.history.len(), 4);
        assert_eq!(session.sim.log_snapshot_reloads(), 1);
        assert_eq!(session.sim.log_snapshot().1, 0);
        assert_eq!(session.sim.log_snapshot_uploads(), 0);
    }

    #[test]
    fn background_trajectory_error_reports_toast_and_leaves_simulation_untouched() {
        use crate::studio::io_worker::{DialogKind, DialogOutcome};
        use crate::studio::sim_backend::mock::MockSimBackend;
        use crate::ui::toasts::ToastKind;
        use hive_core::builtin_presets;
        use std::time::{Duration, Instant};

        let preset = &builtin_presets()[0];
        let state =
            StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 7, UiLang::En)
                .unwrap();
        let snap = MockSimBackend::snapshot_for_config(&state.sim.effective_config, 12, 0);
        let sim = MockSimBackend::new(snap.clone());
        let camera = CameraController::new([20.0, 20.0, 1.0], false);
        let analytics = AnalyticsController::new(&state, snap, Default::default());
        let mut session = StudioSession {
            state,
            sim,
            camera,
            analytics,
            io: IoWorker::new(),
            panels: Default::default(),
            palette: Default::default(),
            help_focus: Default::default(),
        };
        let ctx = egui::Context::default();

        IoWorker::apply_dialog_outcome(
            DialogOutcome::Selected {
                kind: DialogKind::OpenTrajectory,
                path: PathBuf::from("/definitely/missing/trajectory.xyz"),
            },
            &ctx,
            &mut session,
            |_, _, _, _, _| Ok(()),
        );
        assert_eq!(session.io.load_generation(), 1);

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline
            && !session
                .state
                .chrome
                .toasts
                .iter()
                .any(|t| t.kind == ToastKind::Error)
        {
            poll_background_io_with_backend(&mut session, &ctx, |_, _, _, _, _| Ok(()));
            std::thread::sleep(Duration::from_millis(5));
        }

        assert!(
            session
                .state
                .chrome
                .toasts
                .iter()
                .any(|t| t.kind == ToastKind::Error),
            "expected error toast for missing trajectory"
        );
        assert_eq!(session.state.sim.playback_mode, PlaybackMode::Live);
        assert_eq!(session.sim.log_snapshot_reloads(), 0);
        assert_eq!(session.sim.log_snapshot().1, 0);
        assert_eq!(session.sim.log_snapshot_uploads(), 0);
    }
}
