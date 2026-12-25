use egui::{RichText, Slider, Ui};
use hive_analytics::{Ensemble, SeriesStats, ThermoSummary};

use crate::app_state::{AnalyticsSimState, AnalyticsUiState, SimConfigState, UiChromeState};
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::math::{formula, formula_styled, formula_styled_focusable};
use crate::ui::theme::{
    accent, amber, card_frame, compact_button, emerald, labeled_slider, scientific_notation,
    text_muted, text_primary, text_secondary,
};

use super::cache::AnalyticsCache;
use super::{ensemble_of, format_pm, format_short, parse_percent_fraction};

/// The statistics card under the thermodynamics plot: means with block-averaged errors,
/// spreads and drifts, the heat capacity and the number of independent samples.
pub(super) fn statistics_card(
    ui: &mut Ui,
    analytics: &mut AnalyticsUiState,
    analytics_sim: &AnalyticsSimState,
    sim: &SimConfigState,
    chrome: &mut UiChromeState,
    cache: &mut AnalyticsCache,
) {
    let lang = chrome.lang;
    let is_3d = sim.effective_config().simulation.three_dimensions;
    let kinetic_only_pressure_through_step = cache.kinetic_only_pressure_through_step;
    ui.vertical(|ui| {
        let resp = labeled_slider(
            ui,
            RichText::new(lang.tr(Msg::StatisticsDiscardFirst))
                .size(11.5)
                .strong()
                .color(text_secondary()),
            Slider::new(&mut analytics.stats_discard, 0.0..=0.8)
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                .custom_parser(parse_percent_fraction),
        );
        glass::accessible_popover_text(
            ui,
            &resp,
            lang.tr(Msg::TheFirstPartIsTreatedAsEquilibrationAnd),
        );
    });
    let (ensemble, canonical) = ensemble_of(sim.effective_config(), sim.annealing_enabled);
    let n_particles = cache.n_particles.max(1);
    let Some(sum) =
        cache.thermo_summary(n_particles, is_3d, ensemble, analytics.stats_discard as f64)
    else {
        ui.label(
            RichText::new(lang.tr(Msg::NotEnoughSamplesYet4Needed))
                .size(11.0)
                .color(text_muted()),
        );
        return;
    };
    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        statistics_grid(ui, lang, sum);
        ui.add_space(3.0);
        statistics_cv_row(ui, lang, ensemble, canonical, sum);
        statistics_samples_and_copy(
            ui,
            (analytics, analytics_sim, sim),
            chrome,
            canonical,
            sum,
            kinetic_only_pressure_through_step,
        );
    });
}

pub(super) fn statistics_cv_row(
    ui: &mut Ui,
    lang: UiLang,
    ensemble: Ensemble,
    canonical: bool,
    sum: &ThermoSummary,
) {
    let ens = lang.tr(match ensemble {
        Ensemble::Nve => Msg::FluctuationsNve,
        Ensemble::Nvt => Msg::FluctuationsNvt,
        // Energy fluctuations at constant pressure do not give C_V.
        Ensemble::Npt => return,
    });
    let value = sum.cv_per_particle.filter(|_| canonical);
    let cv = value.map_or("—".to_string(), |v| format!("{v:.3}"));
    let warn = if !canonical {
        lang.tr(Msg::TheFluctuationsAreNotCanonical)
    } else if value.is_none() {
        lang.tr(Msg::HeatCapacityNeedsASteadyEnergy)
    } else {
        ""
    };
    let cv_color = if warn.is_empty() { emerald() } else { amber() };
    let cv_label = if warn.is_empty() {
        format!("C_V / (N k_B) = {cv} — {ens}")
    } else {
        format!("C_V / (N k_B) = {cv} — {ens} — {warn}")
    };
    glass::focusable_popover_group(
        ui,
        "statistics_cv_row",
        &cv_label,
        |ui| {
            formula_styled(
                ui,
                &format!(r"\frac{{C_V}}{{Nk_{{\mathrm{{B}}}}}} = {cv}"),
                14.5,
                cv_color,
            );
            ui.label(RichText::new(ens).size(11.0).color(cv_color));
            if !warn.is_empty() {
                ui.label(RichText::new(warn).size(11.0).color(amber()));
            }
        },
        |ui| {
            ui.label("NVT");
            formula(
                ui,
                r"\frac{C_V}{Nk_{\mathrm{B}}} = \frac{d}{2} + \frac{⟨(δU)^2⟩}{N(k_{\mathrm{B}}T)^2}",
            );
            ui.label("NVE");
            formula(
                ui,
                r"⟨(δK)^2⟩ = \frac{dN(k_{\mathrm{B}}T)^2}{2} (1 - \frac{dNk_{\mathrm{B}}}{2C_V})",
            );
            ui.label(lang.tr(Msg::TheBerendsenThermostatDampsEnergy));
        },
    );
}

fn statistics_samples_and_copy(
    ui: &mut Ui,
    (analytics, analytics_sim, sim): (&AnalyticsUiState, &AnalyticsSimState, &SimConfigState),
    chrome: &mut UiChromeState,
    canonical: bool,
    sum: &ThermoSummary,
    kinetic_only_pressure_through_step: Option<u64>,
) {
    let lang = chrome.lang;
    let g = sum.temperature.inefficiency.max(1.0);
    let samples_label = format!(
        "{} n = {}, {} g ≈ {g:.1}, {} n_eff ≈ {:.0}",
        lang.tr(Msg::Samples),
        sum.temperature.n,
        lang.tr(Msg::Inefficiency),
        lang.tr(Msg::EffectiveSamples),
        sum.temperature.n as f64 / g
    );
    glass::focusable_popover_group(
        ui,
        "statistics_samples_row",
        &samples_label,
        |ui| {
            for (label, value) in [
                (lang.tr(Msg::Samples), format!("n = {}", sum.temperature.n)),
                (lang.tr(Msg::Inefficiency), format!("g ≈ {g:.1}")),
                (
                    lang.tr(Msg::EffectiveSamples),
                    format!(
                        r"n_{{\mathrm{{eff}}}} ≈ {:.0}",
                        sum.temperature.n as f64 / g
                    ),
                ),
            ] {
                let item = format!(r"\text{{{label}}}\; {value}");
                formula_styled(ui, &item, 12.5, text_secondary());
            }
        },
        |ui| {
            ui.label(lang.tr(Msg::TheStandardErrorOfTheMeanUsesFlyvbjerg));
            formula(ui, r"n_{\mathrm{eff}} = \frac{n}{g}");
        },
    );
    let copy_resp = compact_button(ui, lang.tr(Msg::CopyAsTable));
    glass::accessible_popover_text(ui, &copy_resp, lang.tr(Msg::AMarkdownTableForNotesOrDrafts));
    if copy_resp.clicked() {
        let export_cfg =
            crate::export_helpers::export_config_from_ui(analytics, analytics_sim, false);
        let provenance = crate::export_helpers::provenance_from_studio(
            sim,
            &export_cfg,
            "gpu",
            kinetic_only_pressure_through_step,
        );
        let caveats = hive_analytics::ExportCaveats {
            canonical_fluctuations: canonical,
            non_canonical_reason: hive_analytics::non_canonical_reason(
                sim.effective_config(),
                sim.annealing_enabled,
            ),
            drift_significant: Some(hive_analytics::DriftSignificance::from_thermo_summary(sum)),
            omitted_reason: None,
            omitted_observables: Vec::new(),
            health: Default::default(),
        };
        let md = hive_analytics::format_thermo_markdown_table(sum, &provenance, &caveats);
        ui.ctx().copy_text(md);
        chrome.notify(
            lang.tr(Msg::CopiedMarkdownTable),
            crate::ui::toasts::ToastKind::Success,
        );
    }
}

pub(super) fn statistics_grid(ui: &mut Ui, lang: UiLang, sum: &ThermoSummary) {
    let mut rows: Vec<(&str, &str, &SeriesStats)> = vec![
        (lang.tr(Msg::Temp), "T", &sum.temperature),
        (lang.tr(Msg::Kinetic), "K", &sum.kinetic),
        (lang.tr(Msg::Potential), "U", &sum.potential),
        (
            lang.tr(Msg::TotalEnergyShort),
            r"E_{\mathrm{tot}}",
            &sum.total,
        ),
        (lang.tr(Msg::Press), "P", &sum.pressure),
    ];
    if let Some(density) = &sum.density {
        rows.push((lang.tr(Msg::Density), "ρ", density));
    }
    if ui.available_width() < 340.0 {
        for (i, (name, symbol, st)) in rows.into_iter().enumerate() {
            if i > 0 {
                ui.separator();
            }
            ui.horizontal_wrapped(|ui| {
                formula_styled(
                    ui,
                    &format!(r"\text{{{name}}}\; {symbol}"),
                    13.0,
                    text_primary(),
                );
                let mean_resp =
                    formula_styled_focusable(ui, &format_pm(st.mean, st.sem), 12.5, accent());
                glass::accessible_popover_text(ui, &mean_resp, lang.tr(Msg::MeanSem));
            });
            ui.horizontal_wrapped(|ui| {
                formula_styled(
                    ui,
                    &format!("σ = {}", format_short(st.std)),
                    12.5,
                    text_secondary(),
                );
                let drift = format!(
                    r"\text{{{}}}\; {}",
                    lang.tr(Msg::DriftRate),
                    format_short(st.drift)
                );
                drift_readout(ui, lang, st, &drift);
            });
        }
        return;
    }
    egui::Grid::new("stats_grid")
        .num_columns(4)
        .striped(true)
        .spacing([10.0, 3.0])
        .show(ui, |ui| {
            let head = |ui: &mut Ui, t: &str| {
                ui.label(RichText::new(t).size(10.5).color(text_muted()));
            };
            head(ui, "");
            head(ui, lang.tr(Msg::MeanSem));
            formula_styled(ui, "σ", 13.0, text_muted());
            head(ui, lang.tr(Msg::DriftRate));
            ui.end_row();
            for (name, symbol, st) in rows {
                formula_styled(
                    ui,
                    &format!(r"\text{{{name}}}\; {symbol}"),
                    13.0,
                    text_primary(),
                );
                formula_styled(ui, &format_pm(st.mean, st.sem), 12.5, accent());
                formula_styled(ui, &format_short(st.std), 12.5, text_primary());
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    drift_readout(ui, lang, st, &format_short(st.drift));
                });
                ui.end_row();
            }
        });
}

pub(super) fn drift_readout(ui: &mut Ui, lang: UiLang, st: &SeriesStats, expression: &str) {
    let significant = st.drift_err.is_some_and(|err| st.drift.abs() > 3.0 * err);

    let resp = formula_styled_focusable(
        ui,
        expression,
        12.5,
        if significant {
            amber()
        } else {
            text_secondary()
        },
    );
    if significant {
        let badge = lang.tr(Msg::SignificantDriftBadge);
        ui.label(
            RichText::new(format!("⚠ {badge}"))
                .size(10.5)
                .strong()
                .color(amber()),
        );
        glass::a11y_name(
            &resp,
            format!(
                "{} — {badge}: {}",
                format_short(st.drift),
                lang.tr(Msg::SignificantDriftSuggestsTheSystemMayStill)
            ),
        );
    }
    glass::accessible_popover(ui, &resp, |ui| {
        let note = match st.drift_err {
            Some(err) => {
                formula(
                    ui,
                    &format!(
                        "{} ± {}",
                        scientific_notation(st.drift, 3),
                        scientific_notation(err, 1)
                    ),
                );
                if significant {
                    lang.tr(Msg::SignificantDriftSuggestsTheSystemMayStill)
                } else {
                    lang.tr(Msg::DriftIsWithinTheNoise)
                }
            }
            None => lang.tr(Msg::TheSampleTimeSpanIsZero),
        };
        ui.label(note);
    });
}
