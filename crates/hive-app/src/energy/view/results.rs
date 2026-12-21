use super::super::{Mode, Msg, UiLang};
use super::plot;
use crate::ui::theme::*;
use egui::{RichText, Ui};
use serde_json::Value;

#[derive(Default)]
pub(super) struct Display {
    trace: Option<usize>,
    metric: usize,
    grouped: bool,
}

impl Display {
    pub(super) fn for_data(mode: Mode, data: &Value) -> Self {
        let ideal = mode == Mode::Hydrogen
            && data["runs"]
                .as_array()
                .is_some_and(|rs| rs.iter().all(|row| row["measured_h2_mmol"].is_null()));
        Self {
            metric: usize::from(ideal),
            ..Self::default()
        }
    }

    fn plot_controls(&mut self, ui: &mut Ui, l: UiLang, mode: Mode, rows: &[Value]) {
        let options = plot::metrics(mode, l);
        ui.horizontal_wrapped(|ui| {
            for (i, (_, caption)) in options.iter().enumerate() {
                ui.selectable_value(&mut self.metric, i, *caption);
            }
            let all = l.tr(Msg::EnergyAll);
            let title = self
                .trace
                .map(|i| plot::series_label(&rows[i], l, i))
                .unwrap_or_else(|| all.to_owned());
            egui::ComboBox::from_id_salt("energy-trace")
                .width(164.)
                .selected_text(title)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut self.trace, None, all);
                    egui::ScrollArea::vertical().max_height(225.).show_rows(
                        ui,
                        ui.spacing().interact_size.y,
                        rows.len(),
                        |ui, range| {
                            for i in range {
                                ui.selectable_value(
                                    &mut self.trace,
                                    Some(i),
                                    plot::series_label(&rows[i], l, i),
                                );
                            }
                        },
                    );
                });
        });
    }

    pub(super) fn show(&mut self, ui: &mut Ui, l: UiLang, mode: Mode, data: &Value) {
        let rows = data[mode.table()].as_array().expect("study table");
        let height = (ui.available_height() * 0.44).clamp(200., 420.);
        egui::ScrollArea::vertical()
            .id_salt(("energy-results", mode))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.heading(l.tr(mode.title()));
                    if data["synthetic"] == true {
                        pill_badge(ui, l.tr(Msg::EnergySample), amber(), amber_dim());
                    }
                    ui.weak(data["source_name"].as_str().unwrap_or_default());
                    if mode == Mode::Transport {
                        ui.weak(format!("{} = {}", l.tr(Msg::EnergyLag), rows[0]["n_lags"]));
                    } else {
                        ui.weak(format!("n = {}", rows.len()));
                    }
                });
                ui.add_space(6.);
                card_frame(false).show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    self.plot_controls(ui, l, mode, rows);
                    ui.add_space(6.);
                    let metric = plot::metrics(mode, l)[self.metric];
                    plot::show(ui, l, mode, data, metric, self.trace, height);
                });
                ui.add_space(8.);
                ui.horizontal_wrapped(|ui| {
                    if mode != Mode::Transport {
                        ui.selectable_value(&mut self.grouped, false, l.tr(Msg::EnergyRaw));
                        ui.selectable_value(&mut self.grouped, true, l.tr(Msg::EnergyGroups));
                    } else {
                        ui.strong(l.tr(Msg::EnergyFit));
                    }
                });
                let records = if self.grouped {
                    data["conditions"].as_array().expect("groups")
                } else {
                    rows
                };
                let records = match self.trace {
                    Some(index) if self.grouped => records
                        .iter()
                        .find(|r| r["condition"] == rows[index]["condition"])
                        .map_or(&[][..], std::slice::from_ref),
                    Some(index) => std::slice::from_ref(&rows[index]),
                    None => records.as_slice(),
                };
                let columns = columns(mode, l, self.grouped, data["options"]["project"] == true);
                table(ui, l, records, &columns);
                if let Some(warnings) = data["warnings"].as_array().filter(|w| !w.is_empty()) {
                    ui.add_space(6.);
                    ui.colored_label(amber(), l.tr(Msg::EnergyChecks));
                    for warning in warnings.iter().take(10).filter_map(Value::as_str) {
                        ui.label(super::messages::warning(l, warning));
                    }
                    if warnings.len() > 10 {
                        ui.weak(format!("+ {} · results.json", warnings.len() - 10));
                    }
                }
            });
    }
}

type Column = (&'static str, &'static str);

fn columns(mode: Mode, l: UiLang, groups: bool, project: bool) -> Vec<Column> {
    let mut cols = vec![("condition", l.tr(Msg::EnergyGroup))];
    match (mode, groups) {
        (Mode::Hydrogen, false) => cols.extend([
            ("run_id", l.tr(Msg::EnergyRun)),
            ("charge_c", "Q (C)"),
            ("energy_wh", "Wh"),
            ("ideal_h2_mmol", l.tr(Msg::EnergyIdeal)),
            ("measured_h2_mmol", l.tr(Msg::EnergyRecovered)),
            ("faradaic_efficiency_pct", "FE (%)"),
            ("measured_kwh_per_kg", "kWh/kg"),
            ("ideal_kwh_per_kg", "kWh/kg (FE 100%)"),
        ]),
        (Mode::Hydrogen, true) => cols.extend([
            ("runs", "n"),
            ("measured_runs", "n (H₂)"),
            ("positive_yield_runs", "n (H₂ > 0)"),
            ("mean_faradaic_efficiency_pct", "FE (%)"),
            ("sd_faradaic_efficiency_pct", "SD (pp)"),
            ("mean_measured_kwh_per_kg", "kWh/kg"),
            ("sd_measured_kwh_per_kg", "SD (kWh/kg)"),
            ("mean_ideal_kwh_per_kg", "kWh/kg (FE 100%)"),
        ]),
        (Mode::Battery, false) => {
            cols.extend([
                ("cell_id", l.tr(Msg::EnergyCell)),
                ("reference_ah", "Q₀ (Ah)"),
                ("last_cycle", l.tr(Msg::EnergyCycle)),
                ("last_retention_pct", l.tr(Msg::EnergyRetention)),
                ("mean_ce_pct", "CE (%)"),
                ("eol_cycle", l.tr(Msg::EnergyObserved)),
                ("interpolated_eol_cycle", "EOL (interp.)"),
            ]);
            if project {
                cols.extend([
                    ("projected_eol_cycle", l.tr(Msg::EnergyForecast)),
                    ("backtest_mae_pp", "MAE (pp)"),
                    ("projection_status", l.tr(Msg::EnergyFit)),
                ]);
            }
        }
        (Mode::Battery, true) => cols.extend([
            ("n_cells", "n"),
            ("n_observed", l.tr(Msg::EnergyObserved)),
            ("n_right_censored", l.tr(Msg::EnergyCensored)),
            ("km_median_detection_cycle", "KM 50%"),
            ("km_status", "KM"),
        ]),
        (Mode::Her, false) => cols.extend([
            ("site_id", l.tr(Msg::EnergySite)),
            ("delta_e_ev", "ΔE (eV)"),
            ("delta_g_ev", "ΔG (eV)"),
            ("lower_ev", "ΔG−u"),
            ("upper_ev", "ΔG+u"),
            ("abs_delta_g_ev", "|ΔG|"),
        ]),
        (Mode::Her, true) => cols.extend([
            ("sites", "n"),
            ("closest_site_id", l.tr(Msg::EnergySite)),
            ("closest_abs_delta_g_ev", "min |ΔG| (eV)"),
            ("nominal_ties", "n (min)"),
            ("spans_zero_sites", "n (ΔG ± u ∋ 0)"),
        ]),
        (Mode::Transport, _) => {
            cols = vec![
                ("component", l.tr(Msg::EnergyFit)),
                ("n_lags", "n"),
                ("first_lag", l.tr(Msg::EnergyFirst)),
                ("last_lag", l.tr(Msg::EnergyLast)),
                ("r_squared", "R²"),
                ("sigma", "σ"),
                ("sigma_trim_start", "σ (−25% L)"),
                ("sigma_trim_end", "σ (−25% R)"),
                ("sensitivity_pct", l.tr(Msg::EnergyChanges)),
            ]
        }
    }
    cols
}

fn table(ui: &mut Ui, l: UiLang, rows: &[Value], columns: &[Column]) {
    egui::ScrollArea::horizontal()
        .id_salt("energy-table")
        .show(ui, |ui| {
            egui::Grid::new(("energy-grid", columns))
                .striped(true)
                .spacing([16., 8.])
                .show(ui, |ui| {
                    for (_, title) in columns {
                        ui.label(RichText::new(*title).strong().color(text_secondary()));
                    }
                    ui.end_row();
                    for row in rows.iter().take(100) {
                        for (key, _) in columns {
                            let value = if *key == "component" {
                                plot::label(row, l)
                            } else if matches!(*key, "km_status" | "projection_status") {
                                super::messages::status(l, row[*key].as_str().unwrap_or("—"))
                            } else {
                                format_value(&row[*key])
                            };
                            ui.label(RichText::new(value).size(14.));
                        }
                        ui.end_row();
                    }
                });
        });
    if rows.len() > 100 {
        ui.weak(format!(
            "100 / {} · summary.csv · conditions.csv",
            rows.len()
        ));
    }
}

fn format_value(v: &Value) -> String {
    match v {
        Value::Null => "—".to_owned(),
        Value::String(s) => s.chars().take(60).collect(),
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap_or_default();
            if x != 0. && !(0.001..1e6).contains(&x.abs()) {
                format!("{x:.4e}")
            } else {
                format!("{x:.6}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_owned()
            }
        }
        _ => v.to_string(),
    }
}
