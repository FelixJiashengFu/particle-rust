use egui::{RichText, Slider, Ui};
use hive_gpu::BackdropPattern;

use crate::app_state::SingleKeyShortcutMode;
use crate::ui::glass::{self, GlassPrefs};
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{compact_button, labeled_row, text_muted};
use crate::ui::themes::AppearanceState;
use crate::ui::toasts::{ToastPrefs, MAX_TIMEOUT_SCALE, MIN_TIMEOUT_SCALE};
use crate::ui::visuals_tab::srgb_edit;

use super::pattern_label;

fn glow_color_a11y_name(lang: UiLang) -> &'static str {
    lang.tr(Msg::GlowColor)
}

fn glow_opacity_a11y_name(lang: UiLang) -> &'static str {
    lang.tr(Msg::GlowOpacity)
}

fn pattern_color_a11y_name(lang: UiLang) -> &'static str {
    lang.tr(Msg::PatternColor)
}

fn pattern_opacity_a11y_name(lang: UiLang) -> &'static str {
    lang.tr(Msg::PatternOpacity)
}

pub(super) fn custom_editor(ui: &mut Ui, lang: UiLang, a: &mut AppearanceState) {
    let mut b = a.backdrop();
    let mut changed = false;
    ui.label(
        RichText::new(lang.tr(Msg::ChangingAnythingHereStartsACustomBackdrop))
            .size(11.0)
            .color(text_muted()),
    );
    for (i, label) in [
        lang.tr(Msg::DockTop),
        lang.tr(Msg::Middle),
        lang.tr(Msg::DockBottom),
    ]
    .into_iter()
    .enumerate()
    {
        labeled_row(ui, label, |ui, label_id| {
            changed |= srgb_edit(ui, &mut b.stops[i])
                .labelled_by(label_id)
                .changed();
            if i == 0 {
                let flat_resp = compact_button(ui, lang.tr(Msg::Flat));
                glass::accessible_popover_text(
                    ui,
                    &flat_resp,
                    lang.tr(Msg::UseTheMiddleColourEverywhere),
                );
                if flat_resp.clicked() {
                    b.stops = [b.stops[1]; 3];
                    changed = true;
                }
            }
        });
    }
    labeled_row(ui, lang.tr(Msg::GlowLabel), |ui, _label_id| {
        let mut rgb = [b.glow[0], b.glow[1], b.glow[2]];
        let color_resp = srgb_edit(ui, &mut rgb);
        glass::a11y_name(&color_resp, glow_color_a11y_name(lang));
        if color_resp.changed() {
            b.glow[..3].copy_from_slice(&rgb);
            changed = true;
        }
        let slider_resp = ui.add(Slider::new(&mut b.glow[3], 0.0..=0.6).show_value(false));
        glass::a11y_name(&slider_resp, glow_opacity_a11y_name(lang));
        changed |= slider_resp.changed();
    });
    labeled_row(ui, lang.tr(Msg::Pattern), |ui, label_id| {
        let mut kind = b.pattern_kind();
        egui::ComboBox::from_id_salt("custom_pattern")
            .selected_text(pattern_label(kind, lang))
            .width(120.0)
            .show_ui(ui, |ui| {
                for k in BackdropPattern::ALL {
                    changed |= ui
                        .selectable_value(&mut kind, k, pattern_label(k, lang))
                        .changed();
                }
            })
            .response
            .labelled_by(label_id);
        if changed {
            b.pattern = BackdropPattern::ALL
                .iter()
                .position(|k| *k == kind)
                .unwrap_or(0) as u8;
        }
    });
    if b.pattern_kind() != BackdropPattern::None {
        labeled_row(ui, lang.tr(Msg::PatternColour), |ui, _label_id| {
            let mut rgb = [b.pattern_color[0], b.pattern_color[1], b.pattern_color[2]];
            let color_resp = srgb_edit(ui, &mut rgb);
            glass::a11y_name(&color_resp, pattern_color_a11y_name(lang));
            if color_resp.changed() {
                b.pattern_color[..3].copy_from_slice(&rgb);
                changed = true;
            }
            let slider_resp =
                ui.add(Slider::new(&mut b.pattern_color[3], 0.0..=1.0).show_value(false));
            glass::a11y_name(&slider_resp, pattern_opacity_a11y_name(lang));
            changed |= slider_resp.changed();
        });
    }
    if changed {
        a.begin_custom();
        a.custom = b.sanitized();
    }
}

pub(super) fn glass_editor(
    ui: &mut Ui,
    lang: UiLang,
    glass_prefs: &mut GlassPrefs,
    single_key_shortcuts: &mut SingleKeyShortcutMode,
) {
    let mut reduce = !glass_prefs.transparency;
    let reduce_resp = ui.checkbox(&mut reduce, lang.tr(Msg::ReduceTransparency));
    glass::accessible_popover_text(
        ui,
        &reduce_resp,
        lang.tr(Msg::NearlyOpaquePanelsForTheHighestText),
    );
    if reduce_resp.changed() {
        glass_prefs.transparency = !reduce;
    }
    let mut reduce_motion = !glass_prefs.motion;
    let motion_resp = ui.checkbox(&mut reduce_motion, lang.tr(Msg::ReduceMotion));
    glass::accessible_popover_text(
        ui,
        &motion_resp,
        lang.tr(Msg::TurnsOffSpringsAndCameraGlides),
    );
    if motion_resp.changed() {
        glass_prefs.motion = !reduce_motion;
    }
    labeled_row(ui, lang.tr(Msg::SingleKey), |ui, label_id| {
        let tip = lang.tr(Msg::ControlsSingleCharacterGlobalShortcuts);
        ui.horizontal_wrapped(|ui| {
            for mode in SingleKeyShortcutMode::ALL {
                let resp = ui
                    .selectable_value(single_key_shortcuts, mode, mode.label(lang))
                    .labelled_by(label_id);
                glass::accessible_popover_text(ui, &resp, tip);
            }
        });
    });
    ui.add_enabled_ui(glass_prefs.transparency, |ui| {
        labeled_row(ui, lang.tr(Msg::Frost), |ui, label_id| {
            ui.add(Slider::new(&mut glass_prefs.frost, 0.0..=2.5))
                .labelled_by(label_id);
        });
        labeled_row(ui, lang.tr(Msg::Tint), |ui, label_id| {
            ui.add(Slider::new(&mut glass_prefs.tint, 0.2..=0.95))
                .labelled_by(label_id);
        });
        labeled_row(ui, lang.tr(Msg::Refraction), |ui, label_id| {
            ui.add(Slider::new(&mut glass_prefs.refraction, 0.0..=2.5))
                .labelled_by(label_id);
        });
        labeled_row(ui, lang.tr(Msg::RimMirror), |ui, label_id| {
            ui.add(Slider::new(&mut glass_prefs.mirror, 0.0..=1.5))
                .labelled_by(label_id);
        });
        labeled_row(ui, lang.tr(Msg::FrostTaps), |ui, label_id| {
            let resp = ui
                .add(Slider::new(&mut glass_prefs.frost_taps, 8..=32))
                .labelled_by(label_id);
            glass::accessible_popover_text(
                ui,
                &resp,
                lang.tr(Msg::TapsPerPixelFewerIsFaster12OnWeakGpus),
            );
        });
    });
    ui.label(
        RichText::new(lang.tr(Msg::ShaderPortedFromLiquidGlassUiMitColours))
            .size(10.5)
            .color(text_muted()),
    );
}

pub(super) fn notifications_editor(ui: &mut Ui, lang: UiLang, prefs: &mut ToastPrefs) {
    let auto_resp = ui.checkbox(
        &mut prefs.auto_dismiss,
        lang.tr(Msg::AutoDismissNotifications),
    );
    glass::accessible_popover_text(
        ui,
        &auto_resp,
        lang.tr(Msg::WhenOffAllNotificationsStayVisibleUntil),
    );
    let err_resp = ui.checkbox(
        &mut prefs.persist_errors,
        lang.tr(Msg::KeepErrorNoticesUntilDismissed),
    );
    glass::accessible_popover_text(
        ui,
        &err_resp,
        lang.tr(Msg::ErrorNotificationsStayOnScreenUntilClosed),
    );
    ui.add_enabled_ui(prefs.auto_dismiss, |ui| {
        labeled_row(ui, lang.tr(Msg::Duration), |ui, label_id| {
            let resp = ui
                .add(
                    Slider::new(
                        &mut prefs.timeout_scale,
                        MIN_TIMEOUT_SCALE..=MAX_TIMEOUT_SCALE,
                    )
                    .suffix("×")
                    .fixed_decimals(1),
                )
                .labelled_by(label_id);
            glass::accessible_popover_text(
                ui,
                &resp,
                lang.tr(Msg::MultiplierForNotificationAutoDismiss),
            );
        });
    });
}
