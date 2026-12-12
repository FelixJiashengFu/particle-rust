use egui::{Id, Key, Rect, RichText, Ui, Vec2};

use crate::app_state::SingleKeyShortcutMode;
use crate::ui::glass::{self, GlassKind, SPRING_PANEL};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{accent, strong, text_muted, text_primary, text_secondary};

use super::search::{trap_modal_focus, ModalFocusState};

/// Builds the rows for the keyboard shortcut sheet according to the active single-key mode.
pub fn help_rows(mode: SingleKeyShortcutMode, lang: UiLang) -> Vec<(String, Msg)> {
    let mut candidates = keyboard_help_rows(mode);
    candidates.extend(pointer_help_rows(lang));
    candidates
        .into_iter()
        .filter(|(keys, _)| !keys.is_empty())
        .collect()
}

fn keyboard_help_rows(mode: SingleKeyShortcutMode) -> Vec<(String, Msg)> {
    let alt = if cfg!(target_os = "macos") {
        "Option"
    } else {
        "Alt"
    };
    let help_key = match mode {
        SingleKeyShortcutMode::Enabled => "F1  ?".to_string(),
        SingleKeyShortcutMode::RequireAlt => "F1  Alt+?".to_string(),
        SingleKeyShortcutMode::Disabled => "F1".to_string(),
    };
    vec![
        (mode.format_hint("Space"), Msg::PlayPause),
        (mode.format_hint("."), Msg::StepForwardOnePass),
        (
            if mode == SingleKeyShortcutMode::Enabled {
                ",".to_string()
            } else {
                String::new()
            },
            Msg::StepBackOneFrame2,
        ),
        (mode.format_hint("R"), Msg::ResetSimulation),
        (mode.format_pair_hint("1", "8", " – "), Msg::SwitchTool),
        ("← → ↑ ↓".to_string(), Msg::HelpBrushReticleMove),
        ("Enter  /  ⇧ Enter".to_string(), Msg::HelpBrushApplyOrHold),
        ("Esc".to_string(), Msg::ClearSelectionClose),
        ("Ctrl/⌘ K".to_string(), Msg::CommandPalette),
        (help_key, Msg::ThisSheet),
        (mode.format_hint("F"), Msg::FitCamera),
        ("← → ↑ ↓".to_string(), Msg::OrbitCameraPanIn2d),
        ("⇧ ← → ↑ ↓".to_string(), Msg::PanCamera),
        (format!("⇧ {alt} ← →"), Msg::RollCameraIn3d),
        (mode.format_pair_hint("+", "-", "   "), Msg::ZoomCamera),
        (
            mode.format_pair_hint("N", "⇧ N", "  /  "),
            Msg::NextPreviousParticle,
        ),
        (mode.format_hint("A"), Msg::AutoRotate),
        (mode.format_hint("G"), Msg::FollowSelectedParticle2),
        (
            mode.format_pair_hint("[", "]", "   "),
            Msg::WorkbenchInspectorPanel,
        ),
        ("Alt ← → ↑ ↓".to_string(), Msg::ResizeActivePanel),
        ("Alt ,  /  .".to_string(), Msg::AdjustSharedSplitRatio),
        (mode.format_hint("T"), Msg::LightDarkPanels),
        ("Ctrl/⌘ O".to_string(), Msg::OpenYamlXyzTrajectory),
        ("Ctrl/⌘ S".to_string(), Msg::SaveYaml),
        ("Ctrl/⌘ ⇧ S".to_string(), Msg::SaveStudioScreenshot),
    ]
}

fn pointer_help_rows(lang: UiLang) -> Vec<(String, Msg)> {
    let alt = if cfg!(target_os = "macos") {
        "Option"
    } else {
        "Alt"
    };
    let left_drag = lang.tr(Msg::LeftDrag);
    vec![
        (
            left_drag.to_string(),
            Msg::OrbitIn3dOrPanIn2dWithOrbitPanWith,
        ),
        (
            lang.tr(Msg::RightDrag).to_string(),
            Msg::PanOrOrbitWithA3dBrush,
        ),
        (lang.tr(Msg::MiddleDrag).to_string(), Msg::PanCamera),
        (format!("Shift + {left_drag}"), Msg::PanCamera),
        (format!("{alt} + {left_drag}"), Msg::DragUpOrDownToZoom),
        (
            format!("Shift + {alt} + {left_drag}"),
            Msg::DragLeftOrRightToRotateInTheScreenPlane,
        ),
        (lang.tr(Msg::MouseWheel).to_string(), Msg::ZoomBrushRadius),
        (
            lang.tr(Msg::TwoFingerTrackpadGestures).to_string(),
            Msg::SlideToPanPinchToZoomTwistToRotateIn,
        ),
        ("Drop .yml/.xyz".to_string(), Msg::LoadDroppedYamlOrXyz),
        ("Grip".to_string(), Msg::DragAPanelsGripDockToAnyEdgeOrFloat),
        ("Flick".to_string(), Msg::FlickAPanelToAnEdgePutItAway),
    ]
}

/// The keyboard shortcut sheet.
pub fn show_help(
    ctx: &egui::Context,
    screen: Rect,
    open: &mut bool,
    mode: &mut SingleKeyShortcutMode,
    focus: &mut ModalFocusState,
    lang: UiLang,
) {
    let id = Id::unique("shortcut_sheet");
    let shown = glass::spring(
        ctx,
        id.with("shown"),
        if *open { 1.0 } else { 0.0 },
        SPRING_PANEL,
    );
    if !*open && shown < 0.01 {
        return;
    }
    if *open {
        ctx.memory_mut(|m| m.move_focus(egui::FocusDirection::None));
    }
    let rows = help_rows(*mode, lang);
    let disabled_note_h = if *mode == SingleKeyShortcutMode::Disabled {
        24.0
    } else {
        0.0
    };
    let width = 540.0_f32.min(screen.width() - 40.0);
    let height = (104.0 + disabled_note_h + rows.len() as f32 * 24.0).min(screen.height() - 40.0);
    let rect = Rect::from_center_size(
        screen.center() + Vec2::new(0.0, (1.0 - shown) * 16.0),
        Vec2::new(width, height),
    );
    let mut close = false;
    let mut focus_ring: Vec<Id> = Vec::with_capacity(1 + SingleKeyShortcutMode::ALL.len());
    let card_resp = glass::card(
        ctx,
        id,
        egui::Order::Foreground,
        rect,
        24.0,
        GlassKind::Panel,
        shown,
        egui::Margin::symmetric(20, 16),
        |ui| {
            help_header(ui, *open, focus, lang, &mut focus_ring, &mut close);
            ui.add_space(6.0);
            help_mode_bar(ui, mode, lang, &mut focus_ring);
            ui.add_space(8.0);
            help_rows_scroll(ui, &rows, lang);
        },
    );
    if *open
        && ctx.input(|i| {
            i.key_pressed(Key::Escape)
                || (i.pointer.any_click()
                    && i.pointer.interact_pos().is_some_and(|p| !rect.contains(p)))
        })
    {
        close = true;
    }
    if close {
        *open = false;
        focus.on_close(ctx);
    } else if *open && !focus_ring.is_empty() {
        trap_modal_focus(ctx, card_resp.response.layer_id, &focus_ring);
    }
}

fn help_header(
    ui: &mut Ui,
    open: bool,
    focus: &mut ModalFocusState,
    lang: UiLang,
    focus_ring: &mut Vec<Id>,
    close: &mut bool,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::ShortcutsAndGestures))
                .size(17.0)
                .strong()
                .color(strong()),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let close_label = lang.tr(Msg::CloseKeyboardShortcuts);
            let close_resp = glass::icon_button_labeled(ui, 26.0, false, close_label, |p, r, c| {
                icons::paint(p, Icon::Close, r, c)
            });
            focus_ring.push(close_resp.id);
            if open && focus.take_pending() {
                close_resp.request_focus();
            }
            if close_resp.clicked() {
                *close = true;
            }
        });
    });
}

fn help_mode_bar(
    ui: &mut Ui,
    mode: &mut SingleKeyShortcutMode,
    lang: UiLang,
    focus_ring: &mut Vec<Id>,
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::SingleKeyShortcuts))
                .size(12.0)
                .color(text_secondary()),
        );
        for candidate in SingleKeyShortcutMode::ALL {
            let resp = ui.selectable_value(mode, candidate, candidate.label(lang));
            focus_ring.push(resp.id);
        }
    });
    if *mode == SingleKeyShortcutMode::Disabled {
        ui.add_space(4.0);
        ui.label(
            RichText::new(lang.tr(Msg::SingleKeyShortcutsAreDisabledCtrlCmdPlus))
                .size(11.5)
                .color(text_muted()),
        );
    }
}

fn help_rows_scroll(ui: &mut Ui, rows: &[(String, Msg)], lang: UiLang) {
    egui::ScrollArea::vertical()
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for (keys, msg) in rows {
                ui.label(RichText::new(keys).monospace().size(12.0).color(accent()));
                ui.label(
                    RichText::new(lang.tr(*msg))
                        .size(13.0)
                        .color(text_primary()),
                );
                ui.end_row();
            }
        });
}
