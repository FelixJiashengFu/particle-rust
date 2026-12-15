use crate::ui::i18n::{Msg, UiLang};
use egui::{Align2, AtomExt, ComboBox, Pos2, RichText, Slider, Ui};
use hive_core::{builtin_presets, MAX_PASSES_PER_FRAME};

use crate::actions::StudioAction;
use crate::app_state::{ExportScope, SingleKeyShortcutMode, StudioState};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::glass;
use crate::ui::i18n::preset_text;
use crate::ui::icons::{self, Icon};
use crate::ui::theme::{accent, amber, rose, text_muted, text_secondary};

use super::layout_menu::layout_menu;
use super::{
    bar_pill, icon, text_button, top_bar_uses_two_rows, StudioLayout, BAR_HEIGHT, GAP, MARGIN,
};

/// The top bar: playback on the left, the preset and files in the middle, search and
/// language on the right.
pub fn show_top_bar(
    ctx: &egui::Context,
    state: &mut StudioState,
    layout: &StudioLayout,
    selection: SelectionCounts,
) -> StudioAction {
    let mut action = StudioAction::None;
    let s = layout.screen;
    let y = s.top() + MARGIN;

    let left = bar_pill(
        ctx,
        "dock_left",
        Align2::LEFT_TOP,
        Pos2::new(s.left() + MARGIN, y),
        |ui| top_bar_left(ui, state, &mut action),
    )
    .response
    .rect;
    let right = bar_pill(
        ctx,
        "dock_right",
        Align2::RIGHT_TOP,
        Pos2::new(s.right() - MARGIN, y),
        |ui| top_bar_right(ui, state, &mut action),
    )
    .response
    .rect;

    let center = if top_bar_uses_two_rows(s.width()) {
        Pos2::new(s.center().x, y + BAR_HEIGHT + GAP)
    } else {
        // Center between the measured side capsules, even when their widths differ.
        Pos2::new((left.right() + right.left()) * 0.5, y)
    };
    bar_pill(ctx, "dock_center", Align2::CENTER_TOP, center, |ui| {
        top_bar_center(ui, state, selection, &mut action);
    });

    action
}

fn top_bar_left(ui: &mut Ui, state: &mut StudioState, action: &mut StudioAction) {
    let lang = state.chrome.lang;
    let shortcut_mode = state.chrome.single_key_shortcuts;
    let workbench_tip = shortcut_mode.format_tooltip(lang.tr(Msg::WorkbenchPanel), "[");
    if icon(
        ui,
        Icon::SidebarLeft,
        state.chrome.panels.workbench.open,
        &workbench_tip,
    ) {
        *action = StudioAction::ToggleLeft;
    }
    glass::hairline_v(ui, 30.0);
    let back_tip = if shortcut_mode == SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::StepBack2)
    } else {
        lang.tr(Msg::StepBack)
    };
    if icon(ui, Icon::StepBack, false, back_tip) {
        *action = StudioAction::StepBack;
    }
    let (which, tip) = if state.sim.paused {
        (
            Icon::Play,
            if shortcut_mode == SingleKeyShortcutMode::Enabled {
                lang.tr(Msg::PlaySpace).to_string()
            } else {
                shortcut_mode.format_tooltip(lang.tr(Msg::Play), lang.tr(Msg::KeySpace))
            },
        )
    } else {
        (
            Icon::Pause,
            if shortcut_mode == SingleKeyShortcutMode::Enabled {
                lang.tr(Msg::PauseSpace).to_string()
            } else {
                shortcut_mode.format_tooltip(lang.tr(Msg::Pause), lang.tr(Msg::KeySpace))
            },
        )
    };
    if icon(ui, which, !state.sim.paused, &tip) {
        *action = StudioAction::TogglePlay;
    }
    let step_tip = if shortcut_mode == SingleKeyShortcutMode::Enabled {
        lang.tr(Msg::StepForward2)
    } else {
        lang.tr(Msg::StepForward)
    };
    if icon(ui, Icon::Step, false, step_tip) {
        *action = StudioAction::StepOnce;
    }
    let reset_tip = shortcut_mode.format_tooltip(lang.tr(Msg::ResetSimulation), "R");
    if icon(ui, Icon::Reset, false, &reset_tip) {
        *action = StudioAction::ResetSim;
    }
    let recording = state.runtime.recording.is_some();
    let rec_tip = if recording {
        lang.tr(Msg::StopRecording)
    } else {
        lang.tr(Msg::RecordAPngFrameSequence)
    };
    let rec = glass::icon_button(ui, 32.0, recording, rec_tip, |p, r, c| {
        if recording {
            icons::paint(p, Icon::Stop, r, rose());
        } else {
            icons::paint(p, Icon::Record, r, c.gamma_multiply(0.9));
        }
    })
    .on_hover_text(rec_tip);
    if rec.clicked() {
        *action = StudioAction::ToggleRecording;
    }
    glass::hairline_v(ui, 30.0);
    let passes_label = ui.label(
        RichText::new(lang.tr(Msg::Passes))
            .size(11.5)
            .color(text_secondary()),
    );
    let mut passes = state.sim.effective_config.simulation.passes_per_frame;
    ui.spacing_mut().slider_width = 96.0;
    if ui
        .add(Slider::new(&mut passes, 1..=MAX_PASSES_PER_FRAME).show_value(true))
        .labelled_by(passes_label.id)
        .on_hover_text(lang.tr(Msg::SimulationPassesPerRenderedFrame))
        .changed()
        && state.update_sim_overrides(|sim| sim.passes_per_frame = Some(passes))
    {
        *action = StudioAction::PassesChanged;
    }
}

fn top_bar_center(
    ui: &mut Ui,
    state: &mut StudioState,
    selection: SelectionCounts,
    action: &mut StudioAction,
) {
    let lang = state.chrome.lang;
    let current = state
        .sim
        .active_preset_id
        .as_deref()
        .and_then(|id| builtin_presets().iter().find(|p| p.id == id))
        .map(|p| preset_text(lang, p.id, p.name, p.summary).0)
        .unwrap_or_else(|| lang.tr(Msg::CustomYaml));
    ui.add_space(4.0);
    let preset_combo_resp = ComboBox::from_id_salt("dock_preset_combo")
        .selected_text(
            RichText::new(current)
                .strong()
                .size(13.0)
                .atom_max_width(224.0),
        )
        .truncate()
        .width(250.0)
        .height(420.0)
        .show_ui(ui, |ui| {
            for p in builtin_presets() {
                let selected = state.sim.active_preset_id.as_deref() == Some(p.id);
                let (title, summary) = preset_text(lang, p.id, p.name, p.summary);
                if ui
                    .selectable_label(selected, title)
                    .on_hover_text(summary)
                    .clicked()
                {
                    *action = StudioAction::SelectPreset(p);
                }
            }
        })
        .response
        .on_hover_text(current);
    glass::a11y_name(
        &preset_combo_resp,
        format!("{}: {current}", lang.tr(Msg::Preset)),
    );
    glass::hairline_v(ui, 30.0);
    if text_button(ui, lang.tr(Msg::Open), lang.tr(Msg::OpenYamlCtrlPlusO)) {
        *action = StudioAction::OpenYaml;
    }
    if text_button(ui, lang.tr(Msg::Save), lang.tr(Msg::SaveYamlCtrlPlusS)) {
        *action = StudioAction::SaveYaml;
    }
    ui.menu_button(RichText::new(lang.tr(Msg::Export)).size(12.5), |ui| {
        export_scope_controls(ui, state, selection);
        ui.separator();
        for (act, label) in [
            (StudioAction::SavePng, lang.tr(Msg::ScenePng19201080)),
            (
                StudioAction::SaveStudioScreenshot,
                lang.tr(Msg::StudioScreenshotCtrlPlusShiftPlusS),
            ),
            (
                StudioAction::ExportXyz,
                lang.tr(Msg::ExportExtendedXyzCurrentFrame),
            ),
            (
                StudioAction::ExportTrajectoryXyz,
                lang.tr(Msg::ExportTrajectoryExtendedXyz),
            ),
            (StudioAction::ExportCsv, lang.tr(Msg::ThermodynamicsCsvCsv)),
            (StudioAction::ExportJson, lang.tr(Msg::SummaryJsonJson)),
            (
                StudioAction::ExportBundle,
                lang.tr(Msg::AnalyticsBundleFolder),
            ),
        ] {
            if ui.button(label).clicked() {
                *action = act;
                ui.close();
            }
        }
    });
}

fn export_scope_controls(ui: &mut Ui, state: &mut StudioState, selection: SelectionCounts) {
    let lang = state.chrome.lang;
    let filter_active = state.has_any_selection_filter();
    ui.label(
        RichText::new(lang.tr(Msg::ExportScope))
            .size(11.0)
            .color(text_muted()),
    );
    ui.radio_value(
        &mut state.filters.export_scope,
        ExportScope::AllParticles,
        lang.tr(Msg::ExportAllParticles),
    );
    let sel_label = if filter_active && selection.total > 0 {
        format!(
            "{} ({} / {})",
            lang.tr(Msg::ExportActiveSelection),
            selection.selected,
            selection.total
        )
    } else {
        lang.tr(Msg::ExportActiveSelection).to_string()
    };
    ui.radio_value(
        &mut state.filters.export_scope,
        ExportScope::ActiveSelection,
        sel_label,
    );
    if state.export_uses_active_selection() && selection.total > 0 && selection.selected == 0 {
        ui.label(
            RichText::new(lang.tr(Msg::ExportEmptySelectionWarning))
                .size(10.5)
                .color(amber()),
        );
    }
}

fn top_bar_right(ui: &mut Ui, state: &mut StudioState, action: &mut StudioAction) {
    let lang = state.chrome.lang;
    let shortcut_mode = state.chrome.single_key_shortcuts;
    let search_key = if cfg!(target_os = "macos") {
        "⌘ K"
    } else {
        "Ctrl K"
    };
    let search = ui
        .add(
            egui::Button::new(
                RichText::new(format!("⌕  {}   {search_key}", lang.tr(Msg::Search)))
                    .size(12.5)
                    .color(text_secondary()),
            )
            .corner_radius(14),
        )
        .on_hover_text(lang.tr(Msg::CommandPalettePresetsToolsAndActions));
    if search.clicked() {
        *action = StudioAction::OpenPalette;
    }
    if icon(
        ui,
        Icon::Help,
        state.runtime.help_open,
        lang.tr(Msg::KeyboardShortcutsF1),
    ) {
        *action = StudioAction::ToggleHelp;
    }
    if ui
        .add(
            egui::Button::new(
                RichText::new(lang.toggle_label())
                    .strong()
                    .size(12.0)
                    .color(accent()),
            )
            .corner_radius(14),
        )
        .on_hover_text(UiLang::SWITCH_HINT)
        .clicked()
    {
        *action = StudioAction::ToggleLanguage;
    }
    let appearance_active = state.chrome.panels.inspector.open
        && state.chrome.right_tab == crate::app_state::RightTab::Appearance;
    if icon(
        ui,
        Icon::Appearance,
        appearance_active,
        lang.tr(Msg::AppearanceThemesBackdropAndAccent),
    ) {
        *action = StudioAction::OpenAppearance;
    }
    layout_menu(ui, state, action);
    glass::hairline_v(ui, 30.0);
    let inspector_tip = shortcut_mode.format_tooltip(lang.tr(Msg::InspectorPanel), "]");
    if icon(
        ui,
        Icon::SidebarRight,
        state.chrome.panels.inspector.open,
        &inspector_tip,
    ) {
        *action = StudioAction::ToggleRight;
    }
}
