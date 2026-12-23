use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use egui::ViewportCommand;

use crate::app_state::{InteractiveTool, LeftTab, RightTab, StudioState};
use crate::choices::UiDemo;
use crate::cli::GuiArgs;
use crate::studio::io_worker::save_color_image_png;
use crate::ui::palette::{ModalFocusState, PaletteState};
use crate::ui::themes::find_theme;

/// Applies CLI `--theme`, `--layout`, and `--ui-demo` overrides to initial studio state.
pub fn apply_startup_overrides(
    ctx: &egui::Context,
    state: &mut StudioState,
    palette: &mut PaletteState,
    help_focus: &mut ModalFocusState,
    gui_args: &GuiArgs,
) {
    let StudioState {
        appearance,
        chrome,
        runtime,
        tool,
        analytics_sim,
        ..
    } = state;
    if let Some(theme) = &gui_args.theme {
        match find_theme(theme) {
            Some(t) => appearance.theme_id = t.id.to_string(),
            None => log::warn!("unknown theme {theme:?}; see `particle-hive-rs themes`"),
        }
    }
    if let Some(layout) = gui_args.layout {
        chrome.panels.apply_preset(layout.to_preset());
    }
    match gui_args.ui_demo {
        Some(UiDemo::LabScan) => runtime.lab_open = true,
        Some(UiDemo::Params) => {
            chrome.left_tab = LeftTab::LiveParams;
            chrome.right_tab = RightTab::Analytics;
        }
        Some(UiDemo::Palette) => palette.open(ctx),
        Some(UiDemo::Help) => {
            runtime.help_open = true;
            help_focus.on_open(ctx);
        }
        Some(UiDemo::Analytics) => chrome.right_tab = RightTab::Analytics,
        Some(UiDemo::Brush) => tool.select_tool(InteractiveTool::Vortex),
        Some(UiDemo::Appearance) => chrome.right_tab = RightTab::Appearance,
        Some(UiDemo::Materials) => {
            chrome.right_tab = RightTab::Analytics;
            analytics_sim.jump_to = Some(8);
        }
        Some(UiDemo::Stats) => {
            chrome.right_tab = RightTab::Analytics;
            analytics_sim.jump_to = Some(1);
        }
        Some(UiDemo::Inspect) | None => {}
    }
}

/// Owns automated `--exit-after-frames` and `--screenshot` lifecycle state.
pub struct AutomationController {
    gui_args: GuiArgs,
    screenshot_requested: bool,
    screenshot_saved: Arc<AtomicBool>,
    exit_sent: bool,
}

impl AutomationController {
    pub fn new(gui_args: GuiArgs) -> Self {
        Self {
            gui_args,
            screenshot_requested: false,
            screenshot_saved: Arc::new(AtomicBool::new(false)),
            exit_sent: false,
        }
    }

    pub fn persist_enabled(&self) -> bool {
        !self.gui_args.fresh && self.gui_args.exit_after_frames.is_none()
    }

    pub fn handle_automated_exit_and_screenshot(
        &mut self,
        ctx: &egui::Context,
        frame_count: u64,
        fallback_render_png: impl FnOnce(&Path, [u32; 2]) -> Result<()>,
    ) {
        let Some(target_frames) = self.gui_args.exit_after_frames else {
            return;
        };
        ctx.request_repaint();

        if let Some(ref shot_path) = self.gui_args.screenshot {
            let trigger_frame = target_frames.saturating_sub(2).max(1);
            if !self.screenshot_requested && frame_count >= trigger_frame {
                self.screenshot_requested = true;
                let path = shot_path.clone();
                let flag = Arc::clone(&self.screenshot_saved);
                let ctx_c = ctx.clone();
                ctx.request_screenshot(move |img: Arc<egui::ColorImage>| {
                    if let Err(err) = save_color_image_png(&path, &img) {
                        log::error!(
                            "Failed to save GUI screenshot `{}`: {err:#}",
                            path.display()
                        );
                    } else {
                        log::info!("Saved GUI screenshot `{}`", path.display());
                        flag.store(true, Ordering::Release);
                    }
                    ctx_c.request_repaint();
                });
            }

            let saved = self.screenshot_saved.load(Ordering::Acquire);
            if !self.exit_sent
                && ((saved && frame_count >= target_frames)
                    || frame_count >= target_frames.saturating_add(45))
            {
                if !saved {
                    let _ = fallback_render_png(shot_path, [1440, 900]);
                }
                self.exit_sent = true;
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        } else if !self.exit_sent && frame_count >= target_frames {
            self.exit_sent = true;
            ctx.send_viewport_cmd(ViewportCommand::Close);
        }
    }
}
