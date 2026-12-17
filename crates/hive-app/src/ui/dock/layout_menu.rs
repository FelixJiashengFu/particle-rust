use egui::{RichText, Ui, Vec2};

use crate::actions::StudioAction;
use crate::app_state::UiChromeState;
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::icons::{self, Icon};
use crate::ui::panels::{
    panel_action_label, panel_reset_label, DockSide, LayoutPreset, PanelId, PanelPlacement,
    RailSide,
};
use crate::ui::theme::{labeled_compact_button, labeled_selectable, text_muted, text_secondary};

/// The Layout menu: ready-made arrangements, where each panel docks, and the rail's side.
pub(super) fn layout_menu(ui: &mut Ui, chrome: &mut UiChromeState, action: &mut StudioAction) {
    let lang = chrome.lang;
    let resp = glass::icon_button(ui, 32.0, false, lang.tr(Msg::LayoutMenu), |p, r, c| {
        icons::paint(p, Icon::Layout, r, c)
    });
    glass::accessible_popover_text_no_ring(
        ui,
        &resp,
        lang.tr(Msg::LayoutDragAPanelByItsGripToDockItTo),
    );
    egui::Popup::menu(&resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(260.0);
            layout_presets_section(ui, lang, action);
            ui.separator();
            for id in PanelId::ALL {
                panel_dock_row(ui, chrome, id, lang, action);
                let place = *chrome.panels.get(id);
                panel_size_row(ui, id, place, lang, action);
            }
            if chrome.panels.shares_edge() {
                ui.separator();
                split_controls_row(ui, chrome.panels.split, lang, action);
            }
            ui.separator();
            rail_side_row(ui, &mut chrome.panels.rail, lang);
        });
}

fn layout_presets_section(ui: &mut Ui, lang: UiLang, action: &mut StudioAction) {
    ui.label(
        RichText::new(lang.tr(Msg::Arrangements))
            .size(11.5)
            .color(text_muted()),
    );
    for preset in LayoutPreset::ALL {
        if ui.button(preset.label(lang)).clicked() {
            *action = StudioAction::ApplyLayout(preset);
            ui.close();
        }
    }
}

fn panel_dock_row(
    ui: &mut Ui,
    chrome: &UiChromeState,
    id: PanelId,
    lang: UiLang,
    action: &mut StudioAction,
) {
    ui.label(RichText::new(id.label(lang)).size(11.5).color(text_muted()));
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let current = chrome.panels.get(id).side;
        for side in [
            DockSide::Left,
            DockSide::Right,
            DockSide::Top,
            DockSide::Bottom,
            DockSide::Float,
        ] {
            let short = match side {
                DockSide::Left => lang.tr(Msg::Left),
                DockSide::Right => lang.tr(Msg::Right),
                DockSide::Top => lang.tr(Msg::PositionTop),
                DockSide::Bottom => lang.tr(Msg::PositionBottom),
                DockSide::Float => lang.tr(Msg::Float),
            };
            let a11y_name = format!("{}: {short}", id.label(lang));
            if labeled_selectable(ui, current == side, short, &a11y_name).clicked() {
                *action = StudioAction::DockPanel(id, side);
            }
        }
    });
}

fn panel_size_row(
    ui: &mut Ui,
    id: PanelId,
    place: PanelPlacement,
    lang: UiLang,
    action: &mut StudioAction,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        match place.side {
            DockSide::Left | DockSide::Right => {
                width_stepper(ui, id, lang.tr(Msg::Width), place.width, lang, action);
                reset_size_btn(ui, id, place.side, lang, action);
            }
            DockSide::Top | DockSide::Bottom => {
                height_stepper(ui, id, lang.tr(Msg::Height), place.height, lang, action);
                reset_size_btn(ui, id, place.side, lang, action);
            }
            DockSide::Float => {
                width_stepper(ui, id, lang.tr(Msg::W), place.float_size[0], lang, action);
                height_stepper(ui, id, lang.tr(Msg::H), place.float_size[1], lang, action);
                reset_size_btn(ui, id, place.side, lang, action);
            }
        }
    });
}

fn width_stepper(
    ui: &mut Ui,
    id: PanelId,
    label: &str,
    value: f32,
    lang: UiLang,
    action: &mut StudioAction,
) {
    ui.label(
        RichText::new(format!("{label} {value:.0}"))
            .size(11.0)
            .color(text_secondary()),
    );
    if labeled_compact_button(
        ui,
        "−",
        &panel_action_label(id, lang, Msg::NarrowerAltPlusLeft),
        Vec2::splat(24.0),
    )
    .clicked()
    {
        *action = StudioAction::ResizePanel(id, -1, 0);
    }
    if labeled_compact_button(
        ui,
        "+",
        &panel_action_label(id, lang, Msg::WiderAltPlusRight),
        Vec2::splat(24.0),
    )
    .clicked()
    {
        *action = StudioAction::ResizePanel(id, 1, 0);
    }
}

fn height_stepper(
    ui: &mut Ui,
    id: PanelId,
    label: &str,
    value: f32,
    lang: UiLang,
    action: &mut StudioAction,
) {
    ui.label(
        RichText::new(format!("{label} {value:.0}"))
            .size(11.0)
            .color(text_secondary()),
    );
    if labeled_compact_button(
        ui,
        "−",
        &panel_action_label(id, lang, Msg::ShorterAltPlusDown),
        Vec2::splat(24.0),
    )
    .clicked()
    {
        *action = StudioAction::ResizePanel(id, 0, -1);
    }
    if labeled_compact_button(
        ui,
        "+",
        &panel_action_label(id, lang, Msg::TallerAltPlusUp),
        Vec2::splat(24.0),
    )
    .clicked()
    {
        *action = StudioAction::ResizePanel(id, 0, 1);
    }
}

fn reset_size_btn(
    ui: &mut Ui,
    id: PanelId,
    side: DockSide,
    lang: UiLang,
    action: &mut StudioAction,
) {
    if labeled_compact_button(
        ui,
        lang.tr(Msg::Reset),
        &panel_reset_label(id, lang, side),
        Vec2::splat(24.0),
    )
    .clicked()
    {
        *action = StudioAction::ResetPanelSize(id);
    }
}

fn split_controls_row(ui: &mut Ui, split: f32, lang: UiLang, action: &mut StudioAction) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(
            RichText::new(format!(
                "{} {:.0}%",
                lang.tr(Msg::SplitRatio),
                split * 100.0
            ))
            .size(11.5)
            .color(text_muted()),
        );
        if labeled_compact_button(
            ui,
            "−",
            lang.tr(Msg::DecreaseWorkbenchShareAltPlus),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            *action = StudioAction::AdjustSplit(-1);
        }
        if labeled_compact_button(
            ui,
            "+",
            lang.tr(Msg::IncreaseWorkbenchShareAltPlus),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            *action = StudioAction::AdjustSplit(1);
        }
        if labeled_compact_button(
            ui,
            lang.tr(Msg::Reset),
            lang.tr(Msg::ResetSplitRatioTo50),
            Vec2::splat(24.0),
        )
        .clicked()
        {
            *action = StudioAction::ResetSplit;
        }
    });
}

fn rail_side_row(ui: &mut Ui, rail: &mut RailSide, lang: UiLang) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(lang.tr(Msg::ToolRail))
                .size(11.5)
                .color(text_muted()),
        );
        for (side, msg) in [(RailSide::Left, Msg::Left), (RailSide::Right, Msg::Right)] {
            let short = lang.tr(msg);
            let a11y_name = format!("{}: {short}", lang.tr(Msg::ToolRail));
            if labeled_selectable(ui, *rail == side, short, &a11y_name).clicked() {
                *rail = side;
            }
        }
    });
    ui.label(
        RichText::new(lang.tr(Msg::TipUseAltPlusArrowsToResizePanelsAndAlt))
            .size(10.5)
            .color(text_muted()),
    );
}
