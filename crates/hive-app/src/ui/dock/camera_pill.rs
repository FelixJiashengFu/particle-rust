use egui::{Align2, Color32, CornerRadius, Id, Pos2, Rect, RichText, Ui, Vec2};

use crate::actions::{CameraAction, StudioAction};
use crate::app_state::StudioState;
use crate::ui::glass::{self, GlassKind};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::icons::{self, Icon};
use crate::ui::panels::{DockSide, PanelId, RailSide};
use crate::ui::theme::{accent, accent_dim, text_muted, text_primary};

use super::{StudioLayout, GAP, RAIL_CELL};

const CAMERA_PADDING_X: i8 = 7;

/// Returns the camera capsule's most recently rendered rect, if any.
pub fn camera_pill_rect(ctx: &egui::Context) -> Option<Rect> {
    ctx.data(|d| d.get_temp::<Rect>(Id::unique("camera_pill_rect")))
}

/// The camera capsule at the top of the viewport, opposite the tool rail.
pub fn show_camera_pill(
    ctx: &egui::Context,
    state: &StudioState,
    layout: &StudioLayout,
    has_selection: bool,
) -> StudioAction {
    let mut action = StudioAction::None;
    // Keep the camera controls clear of the tool rail, even when wrapping into two rows.
    let rail_inset = RAIL_CELL + 10.0 + GAP;
    let mut bounds = layout.free.shrink2(Vec2::new(2.0, 0.0));
    if layout.rail == RailSide::Right {
        bounds.max.x -= rail_inset;
    } else {
        bounds.min.x += rail_inset;
    }
    let (pivot, pos) = camera_pill_anchor(ctx, layout, bounds);
    let content_width = (bounds.width() - 2.0 * f32::from(CAMERA_PADDING_X)).max(1.0);
    let pill = glass::floating(
        ctx,
        Id::unique("camera_pill"),
        pivot,
        pos,
        GlassKind::Dock,
        None,
        egui::Margin::symmetric(CAMERA_PADDING_X, 5),
        1.0,
        |ui| {
            ui.set_max_width(content_width);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                camera_view_buttons(ui, state, &mut action);
                glass::hairline_v(ui, 26.0);
                camera_action_buttons(ui, state, has_selection, &mut action);
                glass::hairline_v(ui, 26.0);
                camera_nav_popup(ui, state, &mut action);
            });
        },
    );
    let rect = pill.response.rect;
    ctx.data_mut(|d| {
        d.insert_temp(Id::unique("camera_pill_w"), rect.width());
        d.insert_temp(Id::unique("camera_pill_rect"), rect);
    });
    action
}

fn camera_pill_anchor(ctx: &egui::Context, layout: &StudioLayout, bounds: Rect) -> (Align2, Pos2) {
    let width = ctx
        .data(|d| d.get_temp::<f32>(Id::unique("camera_pill_w")))
        .unwrap_or(300.0)
        .min(bounds.width());
    let row = |x0: f32| Rect::from_min_size(Pos2::new(x0, bounds.top()), Vec2::new(width, 40.0));
    let floats: Vec<Rect> = PanelId::ALL
        .iter()
        .map(|&id| layout.frame(id))
        .filter(|f| f.side == DockSide::Float && f.shown > 0.3)
        .map(|f| f.rect.expand(GAP * 0.5))
        .collect();
    if layout.rail == RailSide::Right {
        let mut x = bounds.left();
        for _ in 0..3 {
            if let Some(r) = floats.iter().find(|r| r.intersects(row(x))) {
                x = r.right() + GAP * 0.5;
            }
        }
        (
            Align2::LEFT_TOP,
            Pos2::new(x.min(bounds.right() - width), bounds.top()),
        )
    } else {
        let mut x = bounds.right();
        for _ in 0..3 {
            if let Some(r) = floats.iter().find(|r| r.intersects(row(x - width))) {
                x = r.left() - GAP * 0.5;
            }
        }
        (
            Align2::RIGHT_TOP,
            Pos2::new(x.max(bounds.left() + width), bounds.top()),
        )
    }
}

fn camera_view_buttons(ui: &mut Ui, state: &StudioState, action: &mut StudioAction) {
    let lang = state.chrome.lang;
    for (cam, label, tip) in [
        (
            CameraAction::Iso,
            lang.tr(Msg::Iso),
            lang.tr(Msg::IsometricView),
        ),
        (CameraAction::Xy, "XY", lang.tr(Msg::TopViewOfTheXyPlane)),
        (CameraAction::Xz, "XZ", lang.tr(Msg::FrontViewOfTheXzPlane)),
        (CameraAction::Yz, "YZ", lang.tr(Msg::SideViewOfTheYzPlane)),
    ] {
        if ui
            .add(
                egui::Button::new(RichText::new(label).size(12.0))
                    .frame(false)
                    .min_size(Vec2::new(30.0, 28.0)),
            )
            .on_hover_text(tip)
            .clicked()
        {
            *action = StudioAction::Camera(cam);
        }
    }
    glass::hairline_v(ui, 26.0);
    let ortho_active = state.visuals.orthographic;
    let ortho_label = lang.tr(Msg::Ortho);
    let ortho_btn = egui::Button::new(RichText::new(ortho_label).size(12.0).color(
        if ortho_active {
            accent()
        } else {
            text_primary()
        },
    ))
    .fill(if ortho_active {
        accent_dim()
    } else {
        Color32::TRANSPARENT
    })
    .corner_radius(CornerRadius::same(10))
    .min_size(Vec2::new(42.0, 28.0));
    let ortho_tip =
        if state.chrome.single_key_shortcuts == crate::app_state::SingleKeyShortcutMode::Enabled {
            lang.tr(Msg::ToggleOrthographicPerspectiveProjectionO)
                .to_string()
        } else {
            state
                .chrome
                .single_key_shortcuts
                .format_tooltip(lang.tr(Msg::CameraToggleOrthographic), "O")
        };
    let ortho_resp = ui.add(ortho_btn).on_hover_text(ortho_tip);
    glass::a11y_selected(&ortho_resp, egui::Role::Button, ortho_active, ortho_label);
    if ortho_resp.clicked() {
        *action = StudioAction::Camera(CameraAction::ToggleOrthographic);
    }
}

fn camera_action_buttons(
    ui: &mut Ui,
    state: &StudioState,
    has_selection: bool,
    action: &mut StudioAction,
) {
    let lang = state.chrome.lang;
    let small = |ui: &mut Ui, which: Icon, active: bool, tip: &str| {
        glass::icon_button(ui, 28.0, active, tip, |p, r, c| {
            icons::paint(p, which, r, c)
        })
        .on_hover_text(tip)
        .on_disabled_hover_text(tip)
        .clicked()
    };
    let shortcut_mode = state.chrome.single_key_shortcuts;
    let fit_tip = shortcut_mode.format_tooltip(lang.tr(Msg::FitToTheFreeSpace), "F");
    if small(ui, Icon::Fit, false, &fit_tip) {
        *action = StudioAction::Camera(CameraAction::Fit);
    }
    let rotate_tip = shortcut_mode.format_tooltip(lang.tr(Msg::AutoRotate), "A");
    if small(ui, Icon::AutoRotate, state.chrome.auto_rotate, &rotate_tip) {
        *action = StudioAction::ToggleAutoRotate;
    }
    let follow_tip = if has_selection {
        shortcut_mode.format_tooltip(lang.tr(Msg::FollowTheSelectedParticle), "G")
    } else {
        lang.tr(Msg::ClickAParticleFirst).to_string()
    };
    let follow = ui.add_enabled_ui(has_selection, |ui| {
        small(ui, Icon::Follow, state.runtime.follow_selected, &follow_tip)
    });
    if follow.inner {
        *action = StudioAction::ToggleFollow;
    }
}

fn step_btn(ui: &mut Ui, label: &str, tip: &str) -> bool {
    crate::ui::theme::labeled_compact_button(ui, label, tip, Vec2::new(34.0, 26.0)).clicked()
}

fn camera_nav_popup(ui: &mut Ui, state: &StudioState, action: &mut StudioAction) {
    let lang = state.chrome.lang;
    let nav_tip = lang.tr(Msg::NavigateSingleClickOrbitPanZoomParticle);
    let nav_resp = glass::icon_button(ui, 28.0, false, nav_tip, |p, r, c| {
        icons::paint(p, Icon::Navigate, r, c)
    })
    .on_hover_text(nav_tip);
    let is_3d = state.sim.effective_config().simulation.three_dimensions;
    egui::Popup::menu(&nav_resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(196.0);
            if is_3d {
                nav_orbit_row(ui, lang, action);
                ui.add_space(4.0);
                nav_roll_row(ui, lang, action);
                ui.add_space(4.0);
            }
            nav_pan_row(ui, lang, is_3d, action);
            ui.add_space(4.0);
            nav_zoom_and_particle_rows(ui, lang, action);
        });
}

fn nav_orbit_row(ui: &mut Ui, lang: UiLang, action: &mut StudioAction) {
    ui.label(
        RichText::new(lang.tr(Msg::OrbitArrows))
            .size(11.5)
            .color(text_muted()),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if step_btn(ui, "←", lang.tr(Msg::OrbitLeftLeft)) {
            *action = StudioAction::Camera(CameraAction::OrbitStep(-1, 0));
        }
        if step_btn(ui, "→", lang.tr(Msg::OrbitRightRight)) {
            *action = StudioAction::Camera(CameraAction::OrbitStep(1, 0));
        }
        if step_btn(ui, "↑", lang.tr(Msg::OrbitUpUp)) {
            *action = StudioAction::Camera(CameraAction::OrbitStep(0, 1));
        }
        if step_btn(ui, "↓", lang.tr(Msg::OrbitDownDown)) {
            *action = StudioAction::Camera(CameraAction::OrbitStep(0, -1));
        }
    });
}

fn nav_roll_row(ui: &mut Ui, lang: UiLang, action: &mut StudioAction) {
    ui.label(
        RichText::new(lang.tr(Msg::RollShiftAltArrows))
            .size(11.5)
            .color(text_muted()),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if step_btn(ui, "↺", lang.tr(Msg::RollCcwTooltip)) {
            *action = StudioAction::Camera(CameraAction::RollStep(-1));
        }
        if step_btn(ui, "↻", lang.tr(Msg::RollCwTooltip)) {
            *action = StudioAction::Camera(CameraAction::RollStep(1));
        }
        if step_btn(ui, "0°", lang.tr(Msg::ResetCameraRoll)) {
            *action = StudioAction::Camera(CameraAction::ResetRoll);
        }
    });
}

fn nav_pan_row(ui: &mut Ui, lang: UiLang, is_3d: bool, action: &mut StudioAction) {
    ui.label(
        RichText::new(if is_3d {
            lang.tr(Msg::PanShiftPlusArrows)
        } else {
            lang.tr(Msg::PanArrows)
        })
        .size(11.5)
        .color(text_muted()),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if step_btn(ui, "←", lang.tr(Msg::PanLeftShiftPlusLeft)) {
            *action = StudioAction::Camera(CameraAction::PanStep(-1, 0));
        }
        if step_btn(ui, "→", lang.tr(Msg::PanRightShiftPlusRight)) {
            *action = StudioAction::Camera(CameraAction::PanStep(1, 0));
        }
        if step_btn(ui, "↑", lang.tr(Msg::PanUpShiftPlusUp)) {
            *action = StudioAction::Camera(CameraAction::PanStep(0, 1));
        }
        if step_btn(ui, "↓", lang.tr(Msg::PanDownShiftPlusDown)) {
            *action = StudioAction::Camera(CameraAction::PanStep(0, -1));
        }
    });
}

fn nav_zoom_and_particle_rows(ui: &mut Ui, lang: UiLang, action: &mut StudioAction) {
    ui.label(
        RichText::new(lang.tr(Msg::ZoomPlus))
            .size(11.5)
            .color(text_muted()),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if step_btn(ui, "−", lang.tr(Msg::ZoomOut)) {
            *action = StudioAction::Camera(CameraAction::ZoomStep(-1));
        }
        if step_btn(ui, "+", lang.tr(Msg::ZoomInPlus)) {
            *action = StudioAction::Camera(CameraAction::ZoomStep(1));
        }
    });
    ui.separator();
    ui.label(
        RichText::new(lang.tr(Msg::ParticleNShiftPlusN))
            .size(11.5)
            .color(text_muted()),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if step_btn(
            ui,
            lang.tr(Msg::Prev),
            lang.tr(Msg::PreviousParticleTooltip),
        ) {
            *action = StudioAction::CycleParticle(-1);
        }
        if step_btn(ui, lang.tr(Msg::Next), lang.tr(Msg::NextParticleTooltip)) {
            *action = StudioAction::CycleParticle(1);
        }
    });
}
