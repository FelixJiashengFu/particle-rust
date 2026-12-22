//! Native inspection of a validated WHAM profile and optional checks for the same data.
mod chart;
mod checks;
mod tables;
#[cfg(test)]
mod tests;

use super::tr;
use crate::ui::{i18n::UiLang, theme};
use egui::{RichText, Ui};
use serde_json::Value;

#[derive(Clone, Copy, Default)]
struct Bin {
    center: f64,
    count: u64,
    windows: u64,
    energy: Option<f64>,
    probability: Option<f64>,
    interval: Option<(f64, f64)>,
    mbar: Option<f64>,
    mbar_probability: Option<f64>,
    ess: Option<f64>,
    analytic: Option<f64>,
}

fn rows(value: &Value) -> &[Value] {
    value.as_array().map(Vec::as_slice).unwrap_or_default()
}

fn num(value: &Value) -> Option<f64> {
    value.as_f64().filter(|x| x.is_finite())
}

fn display(v: Option<f64>) -> String {
    let Some(x) = v else { return "—".into() };
    if x == 0.0 {
        return "0".into();
    }
    if !(0.001..10_000.).contains(&x.abs()) {
        return format!("{x:.3e}");
    }
    format!("{x:.5}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .into()
}

fn collect_bins(profile: &Value, mbar: &Value, analytic: &Value) -> Vec<Bin> {
    let mut bins: Vec<_> = rows(&profile["bins"])
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let count = row["count"].as_u64().unwrap_or_default();
            let center = num(&row["center"]).unwrap_or_default();
            if count == 0 {
                return Bin {
                    center,
                    ..Bin::default()
                };
            }
            let ci = &profile["bootstrap"]["intervals"][i];
            let mb = &mbar["bins"][i];
            let exact_bin = num(&mb["center"]) == Some(center) && mb["count"] == count;
            Bin {
                center,
                count,
                windows: row["contributing_windows"].as_u64().unwrap_or_default(),
                energy: num(&row["free_energy_kbt"]),
                probability: num(&row["probability"]),
                interval: num(&ci["lower_kbt"])
                    .zip(num(&ci["upper_kbt"]))
                    .filter(|(lo, hi)| lo <= hi),
                mbar: num(&mb["free_energy_kbt"]).filter(|_| exact_bin),
                mbar_probability: num(&mb["probability"]).filter(|_| exact_bin),
                ess: num(&mb["kish_ess"]).filter(|_| exact_bin),
                analytic: None,
            }
        })
        .collect();
    // Benchmarks store a subset of the grid in a different gauge. Undo
    // the fitted subtraction to place their reference on the WHAM scale.
    if let Some(offset) = num(&analytic["subtracted_offset_kbt"]) {
        for row in rows(&analytic["bins"]) {
            let Some((x, y)) = num(&row["center_nm"]).zip(num(&row["reference_kbt"])) else {
                continue;
            };
            if let Ok(i) = bins.binary_search_by(|b| b.center.total_cmp(&x)) {
                if bins[i].count > 0 && (y + offset).is_finite() {
                    bins[i].analytic = Some(y + offset);
                }
            }
        }
    }
    bins
}

pub(super) struct Results {
    probability: bool,
    band: bool,
    mbar: bool,
    analytic: bool,
    cursor: usize,
    anchor: Option<usize>,
}

impl Results {
    pub(super) fn new() -> Self {
        Self {
            probability: false,
            band: true,
            mbar: true,
            analytic: true,
            cursor: 0,
            anchor: None,
        }
    }

    fn initialize(&mut self, bins: &[Bin], profile: &Value) {
        if self
            .anchor
            .is_some_and(|i| bins.get(i).is_some_and(|b| b.count > 0))
        {
            self.cursor = self.cursor.min(bins.len() - 1);
            return;
        }
        self.anchor = profile["bootstrap"]["reference_bin"]
            .as_u64()
            .map(|i| i as usize)
            .filter(|&i| bins.get(i).is_some_and(|b| b.count > 0))
            .or_else(|| bins.iter().position(|b| b.energy == Some(0.0)))
            .or_else(|| bins.iter().position(|b| b.count > 0));
        self.cursor = (0..bins.len())
            .filter(|&i| bins[i].count > 0)
            .min_by_key(|&i| i.abs_diff(bins.len() / 2))
            .unwrap_or_default();
    }

    pub(super) fn show(
        &mut self,
        ui: &mut Ui,
        lang: UiLang,
        profile: &Value,
        mbar: Option<&Value>,
        analytic: Option<&Value>,
    ) {
        let bins = collect_bins(
            profile,
            mbar.unwrap_or(&Value::Null),
            analytic.unwrap_or(&Value::Null),
        );
        if bins.is_empty() {
            return;
        }
        self.initialize(&bins, profile);
        let unit = match profile["unit"].as_str() {
            Some("angstrom") => "Å",
            Some("1") => "",
            other => other.unwrap_or(""),
        };
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            self.controls(ui, lang, &bins);
            chart::show(ui, self, profile, &bins, unit);
            self.inspect(ui, lang, &bins, unit);
            checks::bootstrap(ui, lang, profile, &bins);
        });
        checks::warnings(ui, lang, profile);
        if let Some(mb) = mbar {
            checks::mbar(ui, lang, mb);
        }
        if let Some(reference) = analytic {
            checks::analytic(ui, lang, reference);
        }
        tables::show(ui, lang, profile, &bins, self);
    }

    fn controls(&mut self, ui: &mut Ui, l: UiLang, bins: &[Bin]) {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(
                &mut self.probability,
                false,
                tr(
                    l,
                    "Free energy",
                    "自由能",
                    "Énergie libre",
                    "Freie Energie",
                    "Вільна енергія",
                ),
            );
            ui.selectable_value(
                &mut self.probability,
                true,
                tr(
                    l,
                    "Probability mass",
                    "概率质量",
                    "Masse de probabilité",
                    "Wahrscheinlichkeit",
                    "Імовірність",
                ),
            );
            ui.add_space(6.);
            ui.colored_label(
                theme::plot_series(0),
                RichText::new(if self.probability {
                    "WHAM · P"
                } else {
                    "WHAM · F / kBT"
                })
                .strong(),
            );
            if !self.probability && bins.iter().any(|b| b.interval.is_some()) {
                ui.checkbox(&mut self.band, "95%");
            }
            if bins.iter().any(|b| b.mbar.is_some()) {
                ui.checkbox(
                    &mut self.mbar,
                    RichText::new("PyMBAR").color(theme::plot_series(1)),
                );
            }
            if !self.probability && bins.iter().any(|b| b.analytic.is_some()) {
                let name = tr(
                    l,
                    "Analytic",
                    "解析参考",
                    "Analytique",
                    "Analytisch",
                    "Аналітично",
                );
                ui.checkbox(
                    &mut self.analytic,
                    RichText::new(name).color(theme::plot_series(2)),
                );
            }
        });
    }

    fn inspect(&mut self, ui: &mut Ui, l: UiLang, bins: &[Bin], unit: &str) {
        let name = tr(l, "Bin", "分箱", "Classe", "Intervall", "Інтервал");
        ui.horizontal(|ui| {
            let label = ui.label(name);
            let mut position = self.cursor + 1;
            ui.spacing_mut().slider_width = (ui.available_width() - 96.).clamp(70., 460.);
            ui.add(egui::Slider::new(&mut position, 1..=bins.len()).integer())
                .labelled_by(label.id);
            self.cursor = position.saturating_sub(1).min(bins.len() - 1);
        });
        let b = bins[self.cursor];
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("CV   {} {unit}", display(Some(b.center))));
            if b.count == 0 {
                ui.weak(tr(
                    l,
                    "Unsampled",
                    "未采样",
                    "Non échantillonné",
                    "Keine Daten",
                    "Немає даних",
                ));
                return;
            }
            ui.colored_label(
                theme::plot_series(0),
                RichText::new(format!("F   {} kBT", display(b.energy))).strong(),
            );
            ui.monospace(format!("P  {}", display(b.probability)));
            ui.monospace(format!("N  {}", b.count));
            let windows = tr(l, "Windows", "窗口", "Fenêtres", "Fenster", "Вікна");
            ui.label(format!("{windows}  {}", b.windows));
            if let Some((lo, hi)) = b.interval {
                ui.monospace(format!(
                    "95%  [{} … {}] kBT",
                    display(Some(lo)),
                    display(Some(hi))
                ));
            }
        });
        self.comparison(ui, l, bins, unit);
        if b.mbar.is_some() || b.analytic.is_some() {
            ui.horizontal_wrapped(|ui| {
                if b.mbar.is_some() {
                    let val = if self.probability {
                        display(b.mbar_probability)
                    } else {
                        format!("{} kBT", display(b.mbar))
                    };
                    ui.colored_label(theme::plot_series(1), format!("PyMBAR  {val}"));
                    let c = if b.ess.is_some_and(|e| e < 20.) {
                        theme::amber()
                    } else {
                        theme::text_secondary()
                    };
                    ui.colored_label(c, format!("Kish ESS   {}", display(b.ess)));
                }
                if let Some((f, r)) = b.energy.zip(b.analytic) {
                    let reference = tr(
                        l,
                        "Analytic",
                        "解析参考",
                        "Analytique",
                        "Analytisch",
                        "Аналітично",
                    );
                    ui.colored_label(
                        theme::plot_series(2),
                        format!("{reference}  {} kBT", display(Some(r))),
                    );
                    ui.monospace(format!("WHAM − {reference}   {} kBT", display(Some(f - r))));
                }
            });
        }
    }

    fn comparison(&mut self, ui: &mut Ui, l: UiLang, bins: &[Bin], unit: &str) {
        let b = bins[self.cursor];
        ui.horizontal_wrapped(|ui| {
            let use_here = tr(
                l,
                "Set reference",
                "设为基准",
                "Définir la référence",
                "Als Referenz",
                "Задати опору",
            );
            if ui
                .add_enabled(b.count > 0, egui::Button::new(use_here))
                .clicked()
            {
                self.anchor = Some(self.cursor);
            }
            let Some(i) = self.anchor else { return };
            let a = bins[i];
            let name = tr(l, "Reference", "基准", "Référence", "Referenz", "Опора");
            let text = format!("{name}   {} {unit}", display(Some(a.center)));
            if ui.button(text).clicked() {
                self.cursor = i;
            }
            let delta = b.energy.zip(a.energy).map(|(f, f0)| f - f0);
            ui.colored_label(
                theme::accent(),
                RichText::new(format!("ΔF   {} kBT", display(delta))).strong(),
            );
        });
    }
}
