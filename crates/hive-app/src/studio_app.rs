mod init;

use anyhow::Result;
use egui::ViewportCommand;
use hive_core::MAX_PASSES_PER_FRAME;

use crate::app_state::{StudioState, UiPrefs};
use crate::history::PlaybackMode;
use crate::studio::automation::AutomationController;
use crate::studio::camera_controller::FollowSources;
use crate::studio::input::{
    apply_action, apply_panel_events, process_global_inputs, sync_overrides_to_gpu,
};
use crate::studio::io_worker::IoWorker;
use crate::studio::panel_controller::{PanelController, PanelFrame};
use crate::studio::recording_capture::{next_capture_request, poll_and_enqueue_recording};
use crate::studio::replay;
use crate::studio::session::StudioSession;
use crate::studio::sim_backend::{GpuSimHandle, SimulationBackend};
use crate::studio::viewport_controller::ViewportController;
use crate::ui::glass;
use crate::ui::i18n::studio_window_title;
use crate::ui::palette::ModalFocusState;
use crate::ui::theme::{apply_palette, install_fonts};
use crate::ui::themes::Palette;

/// Interactive `eframe` + `wgpu` Liquid Glass Studio application shell.
pub struct StudioApp {
    session: StudioSession<GpuSimHandle>,
    laboratory: Option<crate::lab::view::Laboratory>,
    lab_focus: ModalFocusState,
    lab_was_open: bool,
    lab_demo: bool,
    zao: Option<crate::zao::view::Panel>,
    viewport: ViewportController,
    automation: AutomationController,
    /// The palette egui was last styled with (restyled only when the theme changes).
    applied_palette: Option<Palette>,
    applied_font: crate::ui::themes::InterfaceFont,
}

impl StudioApp {
    /// Entering the lab freezes the live tip. Only an explicit load replaces the GPU buffers.
    fn show_laboratory(&mut self, ui: &mut egui::Ui) {
        use crate::lab::view::Action;
        let ctx = ui.ctx().clone();
        if !self.lab_was_open {
            self.lab_focus.on_open(&ctx);
            crate::lab::view::open_or_sync_from_studio(
                &mut self.laboratory,
                &mut self.session,
                &ctx,
                std::mem::take(&mut self.lab_demo),
            );
            self.lab_was_open = true;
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
            lab.mark_studio_synced(
                self.session.state.sim.effective_config(),
                self.session.state.sim.active_preset_id.as_deref(),
            );
        }
        if !matches!(action, Action::Stay) {
            self.session.state.runtime.lab_open = false;
            self.lab_was_open = false;
            self.session.state.timing.reset_frame_timer();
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
        poll_background_io_if_studio_active(&mut self.session, ctx, |st, sim, clusters, size| {
            viewport.render_scene_rgba(st, sim, export_cam, clusters, size)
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

    fn finish_frame(&mut self, ctx: &egui::Context) {
        let export_cam = self
            .session
            .camera
            .export_camera(self.session.panels.layout.as_ref());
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

/// Closing Materials Lab keeps the session (study, reference frame, view state) so it can be
/// resumed, but cancels any running lab job so no background work outlives the open workspace.
fn sync_laboratory_lifecycle(
    laboratory: &mut Option<crate::lab::view::Laboratory>,
    lab_open: bool,
) {
    if !lab_open {
        if let Some(lab) = laboratory.as_mut() {
            lab.cancel_job();
        }
    }
}

fn ensure_laboratory<'a, B: SimulationBackend>(
    laboratory: &'a mut Option<crate::lab::view::Laboratory>,
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    lab_demo: &mut bool,
) -> &'a mut crate::lab::view::Laboratory {
    if laboratory.is_none() {
        crate::lab::view::open_or_sync_from_studio(
            laboratory,
            session,
            ctx,
            std::mem::take(lab_demo),
        );
    }
    laboratory
        .as_mut()
        .expect("open_or_sync_from_studio initializes the laboratory")
}

fn poll_background_io_if_studio_active<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    render_rgba: impl FnMut(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        [u32; 2],
    ) -> Result<Vec<u8>>,
) -> bool {
    if session.state.runtime.zao_open || session.state.runtime.lab_open {
        return false;
    }
    poll_background_io_with_backend(session, ctx, render_rgba);
    true
}

fn poll_background_io_with_backend<B: SimulationBackend>(
    session: &mut StudioSession<B>,
    ctx: &egui::Context,
    render_rgba: impl FnMut(
        &StudioState,
        &B,
        Option<&hive_analytics::ClusterResult>,
        [u32; 2],
    ) -> Result<Vec<u8>>,
) {
    IoWorker::poll_dialog_and_export_io(session, ctx, render_rgba);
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
        self.session.io.flush_for_exit();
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
        self.lab_was_open = false;

        self.poll_background_io(&ctx);
        let action = process_global_inputs(&ctx, &mut self.session);
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);
        // Poll non-blocking GPU staging rings and background analytics worker results.
        self.session
            .analytics
            .poll_async_readbacks_and_worker(&mut self.session.state, &self.session.sim);
        poll_and_enqueue_recording(&ctx, self.viewport.render_state(), &mut self.session);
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

        let capture = next_capture_request(
            &ctx,
            screen,
            self.viewport.render_state(),
            &mut self.session,
        );
        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.viewport
                .viewport(ui, modal_owns_input, &mut self.session, capture);
        });
        self.session.analytics.poll_if_needed(
            &ctx,
            &mut self.session.state,
            &self.session.sim,
            counters.2,
        );
        self.finish_frame(&ctx);
    }
}

#[cfg(test)]
mod tests;
