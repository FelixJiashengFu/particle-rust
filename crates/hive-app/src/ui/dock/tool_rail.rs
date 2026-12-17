use crate::ui::i18n::Msg;
use egui::{Align2, Color32, CornerRadius, Id, Pos2, Rect, RichText, Slider, Vec2};

use crate::actions::StudioAction;
use crate::app_state::{InteractiveTool, SimConfigState, ToolState, UiChromeState};
use crate::ui::glass::{self, GlassKind, SPRING_PANEL};
use crate::ui::i18n::tool_label;
use crate::ui::icons::{self, Icon};
use crate::ui::panels::RailSide;
use crate::ui::theme::{
    accent, accent_dim, labeled_combo_box, labeled_compact_button, labeled_slider, strong,
    text_muted, text_primary, text_secondary,
};

use super::{StudioLayout, GAP, RAIL_CELL};

/// Returns the active brush popover's most recently rendered rect, if visible.
pub fn brush_popover_rect(ctx: &egui::Context) -> Option<Rect> {
    ctx.data(|d| d.get_temp::<Option<Rect>>(Id::unique("brush_popover_rect")))
        .flatten()
}

/// The tool rail on one side of the viewport, and the brush popover beside it.
pub fn show_tool_rail(
    ctx: &egui::Context,
    tool: &mut ToolState,
    chrome: &UiChromeState,
    sim: &SimConfigState,
    layout: &StudioLayout,
) -> (StudioAction, Rect) {
    let lang = chrome.lang;
    let mut action = StudioAction::None;
    let free = layout.free;
    let selected = InteractiveTool::ALL
        .iter()
        .position(|&t| t == tool.active_tool)
        .unwrap_or(0);
    let on_right = layout.rail == RailSide::Right;
    let rail = glass::floating(
        ctx,
        Id::unique("tool_rail"),
        if on_right {
            Align2::RIGHT_CENTER
        } else {
            Align2::LEFT_CENTER
        },
        Pos2::new(
            if on_right { free.right() } else { free.left() },
            free.center().y,
        ),
        GlassKind::Dock,
        None,
        egui::Margin::same(5),
        1.0,
        |ui| {
            glass::lens_rail(
                ui,
                Id::unique("tool_rail_lens"),
                InteractiveTool::ALL.len(),
                selected,
                RAIL_CELL,
                |p, i, r, c| icons::paint(p, Icon::for_tool(InteractiveTool::ALL[i]), r, c),
                |i| {
                    let t = InteractiveTool::ALL[i];
                    chrome
                        .single_key_shortcuts
                        .format_tooltip(tool_label(lang, t), t.shortcut())
                },
            )
        },
    );
    if let Some(i) = rail.inner {
        action = StudioAction::SetTool(InteractiveTool::ALL[i]);
    }
    let rail_rect = rail.response.rect;

    let brush_open = glass::spring(
        ctx,
        Id::unique("brush_popover_shown"),
        if tool.active_tool.is_brush() {
            1.0
        } else {
            0.0
        },
        SPRING_PANEL,
    )
    .clamp(0.0, 1.0);
    let mut popover_rect = None;
    if brush_open > 0.01 {
        let (popover_action, rect) =
            show_brush_popover(ctx, tool, chrome, sim, rail_rect, on_right, brush_open);
        action = action.or(popover_action);
        popover_rect = Some(rect);
    }
    ctx.data_mut(|d| d.insert_temp(Id::unique("brush_popover_rect"), popover_rect));
    (action, rail_rect)
}

fn show_brush_popover(
    ctx: &egui::Context,
    tool: &mut ToolState,
    chrome: &UiChromeState,
    sim: &SimConfigState,
    rail_rect: Rect,
    on_right: bool,
    brush_open: f32,
) -> (StudioAction, Rect) {
    let lang = chrome.lang;
    let slide = (1.0 - brush_open) * 12.0;
    let mut action = StudioAction::None;
    let resp = glass::floating(
        ctx,
        Id::unique("brush_popover"),
        if on_right {
            Align2::RIGHT_TOP
        } else {
            Align2::LEFT_TOP
        },
        if on_right {
            Pos2::new(rail_rect.left() - GAP + slide, rail_rect.top())
        } else {
            Pos2::new(rail_rect.right() + GAP - slide, rail_rect.top())
        },
        GlassKind::Panel,
        Some(18.0),
        egui::Margin::symmetric(12, 10),
        brush_open,
        |ui| {
            ui.set_width(196.0);
            ui.spacing_mut().slider_width = 120.0;
            ui.label(
                RichText::new(tool_label(lang, tool.active_tool))
                    .strong()
                    .size(13.5)
                    .color(strong()),
            );
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                labeled_slider(
                    ui,
                    RichText::new(lang.tr(Msg::Radius))
                        .size(12.0)
                        .color(text_secondary()),
                    Slider::new(&mut tool.brush_radius, 1.0..=100.0)
                        .clamping(egui::SliderClamping::Never),
                );
                tool.brush_radius = tool.brush_radius.clamp(0.5, 500.0);
            });
            if tool.active_tool == InteractiveTool::Spawn {
                ui.horizontal(|ui| {
                    let name = sim
                        .effective_config()
                        .particles
                        .get(tool.spawn_species_idx)
                        .map(|s| s.name.clone())
                        .unwrap_or_else(|| "default".into());
                    labeled_combo_box(
                        ui,
                        RichText::new(lang.tr(Msg::Species))
                            .size(12.0)
                            .color(text_secondary()),
                        "spawn_species_combo",
                        name,
                        Some(110.0),
                        |ui| {
                            for (idx, sp) in sim.effective_config().particles.iter().enumerate() {
                                ui.selectable_value(&mut tool.spawn_species_idx, idx, &sp.name);
                            }
                        },
                    );
                });
            } else {
                ui.horizontal(|ui| {
                    labeled_slider(
                        ui,
                        RichText::new(lang.tr(Msg::Strength2))
                            .size(12.0)
                            .color(text_secondary()),
                        Slider::new(&mut tool.brush_strength, 1.0..=150.0)
                            .clamping(egui::SliderClamping::Never),
                    );
                    tool.brush_strength = tool.brush_strength.clamp(0.0, 2000.0);
                });
            }
            ui.add_space(4.0);
            show_brush_reticle_controls(ui, tool, lang, &mut action);
            ui.add_space(2.0);
            ui.label(
                RichText::new(lang.tr(Msg::WheelBrushRadiusTwoFingerSlidePan))
                    .size(11.0)
                    .color(text_muted()),
            );
        },
    );
    (action, resp.response.rect)
}

fn show_brush_reticle_controls(
    ui: &mut egui::Ui,
    tool: &ToolState,
    lang: crate::ui::i18n::UiLang,
    action: &mut StudioAction,
) {
    ui.label(
        RichText::new(lang.tr(Msg::BrushReticleArrows))
            .size(11.5)
            .color(text_muted()),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let step = Vec2::new(34.0, 26.0);
        if labeled_compact_button(ui, "←", lang.tr(Msg::MoveBrushReticleLeft), step).clicked() {
            *action = StudioAction::MoveBrushReticle(-1, 0);
        }
        if labeled_compact_button(ui, "→", lang.tr(Msg::MoveBrushReticleRight), step).clicked() {
            *action = StudioAction::MoveBrushReticle(1, 0);
        }
        if labeled_compact_button(ui, "↑", lang.tr(Msg::MoveBrushReticleUp), step).clicked() {
            *action = StudioAction::MoveBrushReticle(0, 1);
        }
        if labeled_compact_button(ui, "↓", lang.tr(Msg::MoveBrushReticleDown), step).clicked() {
            *action = StudioAction::MoveBrushReticle(0, -1);
        }
    });
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
        let min = Vec2::new(24.0, 26.0);
        if tool.active_tool == InteractiveTool::Spawn {
            if labeled_compact_button(
                ui,
                tool_label(lang, InteractiveTool::Spawn),
                lang.tr(Msg::SpawnAtReticleTooltip),
                min,
            )
            .clicked()
            {
                *action = StudioAction::ApplyBrushOnce;
            }
        } else {
            if labeled_compact_button(
                ui,
                lang.tr(Msg::ApplyBrushOnce),
                lang.tr(Msg::ApplyBrushOnceTooltip),
                min,
            )
            .clicked()
            {
                *action = StudioAction::ApplyBrushOnce;
            }
            let latched = tool.brush_latched;
            let hold_label = lang.tr(Msg::HoldBrush);
            let hold_btn =
                egui::Button::new(RichText::new(hold_label).size(12.0).color(if latched {
                    accent()
                } else {
                    text_primary()
                }))
                .fill(if latched {
                    accent_dim()
                } else {
                    Color32::TRANSPARENT
                })
                .selected(latched)
                .corner_radius(CornerRadius::same(8))
                .min_size(min);
            let hold_resp = ui.add(hold_btn);
            glass::accessible_popover_text(ui, &hold_resp, lang.tr(Msg::HoldBrushTooltip));
            if hold_resp.clicked() {
                *action = StudioAction::ToggleBrushLatch;
            }
        }
        if labeled_compact_button(
            ui,
            lang.tr(Msg::CenterBrushReticle),
            lang.tr(Msg::CenterBrushReticleTooltip),
            min,
        )
        .clicked()
        {
            *action = StudioAction::CenterBrushReticle;
        }
    });
}
