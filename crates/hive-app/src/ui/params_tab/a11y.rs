use egui::Ui;

use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{amber, amber_dim, compact_button, pill_badge};

/// Canonical force coefficients get their conventional printed symbols. The YAML key
/// remains in the tooltip. Unknown coefficients and user-defined labels stay literal.
pub(super) fn force_symbol(key: &str) -> Option<&str> {
    Some(match key {
        "De" | "de" => "D_e",
        "r0" => "r_0",
        "re" => "r_e",
        "epsilon" => "ε",
        "sigma" => "σ",
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "kappa" => "κ",
        "lambda" => "λ",
        "lambda1" => "λ_1",
        "lambda2" => "λ_2",
        "lambda3" => "λ_3",
        "cosTheta0" => r"\mathrm{cos}(θ_0)",
        "fx" => "F_x",
        "fy" => "F_y",
        "fz" => "F_z",
        "ex" => "E_x",
        "ey" => "E_y",
        "ez" => "E_z",
        "bx" => "B_x",
        "by" => "B_y",
        "bz" => "B_z",
        "cutoff" => "r_c",
        key if key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic() => key,
        _ => return None,
    })
}

fn force_param_spoken_name(lang: UiLang, key: &str) -> Option<&'static str> {
    let msg = match key {
        "De" | "de" => Msg::SpokenDe,
        "r0" => Msg::SpokenR0,
        "re" => Msg::SpokenRe,
        "epsilon" => Msg::SpokenEpsilon,
        "sigma" => Msg::SpokenSigma,
        "alpha" => Msg::SpokenAlpha,
        "beta" => Msg::SpokenBeta,
        "gamma" => Msg::SpokenGamma,
        "kappa" => Msg::SpokenKappa,
        "lambda" => Msg::SpokenLambda,
        "lambda1" => Msg::SpokenLambda1,
        "lambda2" => Msg::SpokenLambda2,
        "lambda3" => Msg::SpokenLambda3,
        "cosTheta0" => Msg::SpokenCostheta0,
        "fx" => Msg::SpokenFx,
        "fy" => Msg::SpokenFy,
        "fz" => Msg::SpokenFz,
        "ex" => Msg::SpokenEx,
        "ey" => Msg::SpokenEy,
        "ez" => Msg::SpokenEz,
        "bx" => Msg::SpokenBx,
        "by" => Msg::SpokenBy,
        "bz" => Msg::SpokenBz,
        "cutoff" => Msg::SpokenCutoff,
        _ => return None,
    };
    Some(lang.tr(msg))
}

pub(super) fn live_param_a11y_name(lang: UiLang, label: &str, path: &str) -> String {
    if let Some((kind, key)) = label.rsplit_once('.') {
        if path.ends_with(&format!(".{label}")) {
            if let Some(spoken) = force_param_spoken_name(lang, key) {
                return format!("{kind} {spoken}");
            }
        }
    }
    let trimmed = label.trim();
    if trimmed.is_empty() {
        path.to_string()
    } else {
        trimmed.to_string()
    }
}

pub(super) fn force_field_param_a11y_name(lang: UiLang, group: &str, label: &str) -> String {
    if let Some(spoken) = force_param_spoken_name(lang, label) {
        format!("{group}: {spoken}")
    } else {
        format!("{group}: {label}")
    }
}

pub(super) fn param_reset_label(lang: UiLang, param_label: &str) -> String {
    let reset = lang.tr(Msg::Reset);
    match lang {
        UiLang::Zh => format!("{reset}{param_label}"),
        UiLang::En | UiLang::Uk | UiLang::Fr | UiLang::De => format!("{reset} {param_label}"),
    }
}

pub(super) fn override_badge_and_reset(
    ui: &mut Ui,
    lang: UiLang,
    param_label: &str,
    overridden: bool,
    reset_fn: impl FnOnce() -> bool,
) -> bool {
    if !overridden {
        return false;
    }
    pill_badge(ui, "(*)", amber(), amber_dim());
    let a11y_name = param_reset_label(lang, param_label);
    let resp = compact_button(ui, lang.tr(Msg::Reset));
    glass::a11y_label(&resp, egui::Role::Button, &a11y_name);
    glass::accessible_popover_text(ui, &resp, lang.tr(Msg::RestoreDefaultValueFromYaml));
    resp.clicked() && reset_fn()
}
