use egui::{Id, Key, Modifiers, Rect, RichText, Role, Sense, Ui, Vec2};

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
        (
            if mode == SingleKeyShortcutMode::Enabled {
                ".".to_string()
            } else {
                String::new()
            },
            Msg::StepForwardOnePass,
        ),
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
        ("Ctrl/⌘ L".to_string(), Msg::LabName),
        (help_key, Msg::ThisSheet),
        (mode.format_hint("F"), Msg::FitCamera),
        (mode.format_hint("O"), Msg::CameraToggleOrthographic),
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
        (format!("{alt} ← → ↑ ↓"), Msg::ResizeActivePanel),
        (format!("{alt} ,  /  ."), Msg::AdjustSharedSplitRatio),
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
        (
            match lang {
                UiLang::Zh => "拖入 .yml/.xyz",
                UiLang::Uk => "Перетягніть .yml/.xyz",
                UiLang::En => "Drop .yml/.xyz",
            }
            .to_string(),
            Msg::LoadDroppedYamlOrXyz,
        ),
        (
            match lang {
                UiLang::Zh => "面板手柄",
                UiLang::Uk => "Захоплення",
                UiLang::En => "Grip",
            }
            .to_string(),
            Msg::DragAPanelsGripDockToAnyEdgeOrFloat,
        ),
        (
            match lang {
                UiLang::Zh => "轻甩面板",
                UiLang::Uk => "Смахнути",
                UiLang::En => "Flick",
            }
            .to_string(),
            Msg::FlickAPanelToAnEdgePutItAway,
        ),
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
    let mut focus_ring: Vec<Id> = Vec::with_capacity(2 + SingleKeyShortcutMode::ALL.len());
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
            help_rows_scroll(ui, id, &rows, lang, &mut focus_ring);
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

fn help_scroll_region_label(lang: UiLang) -> &'static str {
    match lang {
        UiLang::En => "Keyboard shortcuts and gestures list",
        UiLang::Zh => "快捷键与手势列表",
        UiLang::Uk => "Список клавіатурних скорочень і жестів",
    }
}

fn help_rows_scroll(
    ui: &mut Ui,
    id: Id,
    rows: &[(String, Msg)],
    lang: UiLang,
    focus_ring: &mut Vec<Id>,
) {
    let scroll_focus_id = id.with("rows_scroll_region");
    let metrics_id = scroll_focus_id.with("metrics");
    let scroll_rect = ui.available_rect_before_wrap();
    let scroll_resp = ui.interact(
        scroll_rect,
        scroll_focus_id,
        Sense::focusable_noninteractive(),
    );
    glass::a11y_label(&scroll_resp, Role::Region, help_scroll_region_label(lang));
    focus_ring.push(scroll_resp.id);

    let (prev_offset, content_h, viewport_h) = ui
        .ctx()
        .data(|d| d.get_temp::<(f32, f32, f32)>(metrics_id))
        .unwrap_or((0.0, 0.0, scroll_rect.height()));
    let max_offset = (content_h - viewport_h).max(0.0);
    let line_step = 28.0_f32;
    let page_step = (viewport_h - line_step).max(line_step);
    let next_offset = if scroll_resp.has_focus() {
        ui.input_mut(|i| {
            if i.consume_key(Modifiers::NONE, Key::ArrowDown) {
                Some((prev_offset + line_step).clamp(0.0, max_offset))
            } else if i.consume_key(Modifiers::NONE, Key::ArrowUp) {
                Some((prev_offset - line_step).clamp(0.0, max_offset))
            } else if i.consume_key(Modifiers::NONE, Key::PageDown) {
                Some((prev_offset + page_step).clamp(0.0, max_offset))
            } else if i.consume_key(Modifiers::NONE, Key::PageUp) {
                Some((prev_offset - page_step).clamp(0.0, max_offset))
            } else if i.consume_key(Modifiers::NONE, Key::Home) {
                Some(0.0)
            } else if i.consume_key(Modifiers::NONE, Key::End) {
                Some(max_offset)
            } else {
                None
            }
        })
    } else {
        None
    };

    let mut scroll = egui::ScrollArea::vertical()
        .id_salt("help_rows_scroll")
        .auto_shrink([false, true]);
    if let Some(offset) = next_offset {
        scroll = scroll.vertical_scroll_offset(offset);
    }
    let out = scroll.show(ui, |ui| {
        egui::Grid::new("help_rows_grid")
            .num_columns(2)
            .spacing([18.0, 6.0])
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
    });
    ui.ctx().data_mut(|d| {
        d.insert_temp(
            metrics_id,
            (
                out.state.clamped_offset().y,
                out.content_size.y,
                out.inner_rect.height(),
            ),
        );
    });
    let ring_painter = ui.painter_at(scroll_rect.expand(4.0));
    glass::paint_focus_ring_rect(&ring_painter, &scroll_resp, scroll_rect, 8.0);
}
