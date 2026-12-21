use super::super::{Mode, Msg, UiLang};
use crate::ui::theme::{amber, plot_series};
use egui::Ui;
use egui_plot::{HLine, Line, LineStyle, Plot, PlotUi, Points};
use serde_json::Value;

pub(super) fn label(row: &Value, l: UiLang) -> String {
    if let Some(component) = row["component"].as_str() {
        return l
            .tr(if component == "self" {
                Msg::EnergySelf
            } else {
                Msg::EnergyCollective
            })
            .into();
    }
    let name = ["run_id", "site_id", "cell_id"]
        .iter()
        .find_map(|key| row[*key].as_str())
        .unwrap_or("");
    let condition = row["condition"].as_str().unwrap_or("");
    format!("{condition} · {name}").chars().take(60).collect()
}

pub(super) fn series_label(row: &Value, l: UiLang, index: usize) -> String {
    format!("{} · {}", index + 1, label(row, l))
}

pub(super) fn metrics(mode: Mode, l: UiLang) -> Vec<(&'static str, &'static str)> {
    match mode {
        Mode::Hydrogen => vec![
            ("measured_h2_mmol", l.tr(Msg::EnergyRecovered)),
            ("ideal_h2_mmol", l.tr(Msg::EnergyIdeal)),
            ("energy_wh", l.tr(Msg::EnergyPower)),
            ("current_a", "I (A)"),
            ("stack_voltage_v", "U (V)"),
        ],
        Mode::Battery => vec![
            ("retention_pct", l.tr(Msg::EnergyRetention)),
            ("discharge_ah", l.tr(Msg::EnergyCapacity)),
            ("ce_pct", "CE (%)"),
        ],
        Mode::Her => vec![("delta_g_ev", "ΔG (eV)")],
        Mode::Transport => vec![("msd", "MSD"), ("sigma_lag", "σ(t)")],
    }
}

fn site(plot: &mut PlotUi<'_>, l: UiLang, row: &Value, index: usize) {
    let x = index as f64 + 1.;
    let v = |key: &str| row[key].as_f64().expect("validated site energy");
    let name = format!("{} · {}", index + 1, label(row, l));
    let color = plot_series(index);
    plot.line(
        Line::new(name.clone(), vec![[x, v("lower_ev")], [x, v("upper_ev")]])
            .color(color)
            .width(2.),
    );
    plot.points(
        Points::new(name, vec![[x, v("delta_g_ev")]])
            .radius(5.)
            .color(color),
    );
}

fn draw_series(
    plot: &mut PlotUi<'_>,
    row: &Value,
    keys: (&str, &str),
    l: UiLang,
    index: usize,
) -> bool {
    let Some(series) = row["series"].as_array() else {
        return false;
    };
    let mut segment = Vec::new();
    let mut singles = Vec::new();
    let name = series_label(row, l, index);
    let color = plot_series(index);
    let mut available = false;
    let mut fit = Vec::new();
    let mut event = None;
    for point in series.iter().chain(std::iter::once(&Value::Null)) {
        if let (Some(x), Some(y)) = (point[keys.0].as_f64(), point[keys.1].as_f64()) {
            segment.push([x, y]);
            available = true;
            if keys.1 == "retention_pct" && row["eol_cycle"].as_f64() == Some(x) {
                event = Some([x, y]);
            }
            if keys.1 == "msd" {
                if let Some(f) = point["fitted_msd"].as_f64() {
                    fit.push([x, f]);
                }
            }
        } else if segment.len() == 1 {
            singles.append(&mut segment);
        } else if !segment.is_empty() {
            let points = std::mem::take(&mut segment);
            plot.line(Line::new(name.clone(), points).color(color).width(2.5));
        }
    }
    if !singles.is_empty() {
        plot.points(Points::new(name.clone(), singles).color(color).radius(3.5));
    }
    if !fit.is_empty() {
        plot.line(
            Line::new(format!("{} · {name}", l.tr(Msg::EnergyFit)), fit)
                .style(LineStyle::dashed_dense())
                .color(color)
                .width(1.5),
        );
    }
    if let Some(p) = event {
        plot.points(
            Points::new(l.tr(Msg::EnergyObserved), vec![p])
                .color(amber())
                .radius(5.),
        );
    }
    available
}

pub(super) fn show(
    ui: &mut Ui,
    l: UiLang,
    mode: Mode,
    data: &Value,
    metric: (&str, &str),
    trace: Option<usize>,
    height: f32,
) {
    let rows = data[mode.table()].as_array().expect("validated results");
    let (x, x_label) = match mode {
        Mode::Hydrogen => ("elapsed_s", Msg::EnergyTime),
        Mode::Her => ("", Msg::EnergySite),
        Mode::Battery => ("cycle", Msg::EnergyCycle),
        Mode::Transport => ("lag_time", Msg::EnergyLag),
    };
    ui.horizontal_wrapped(|ui| {
        for (i, row) in rows
            .iter()
            .enumerate()
            .filter(|(i, _)| trace.is_none_or(|n| n == *i))
            .take(12)
        {
            ui.colored_label(plot_series(i), series_label(row, l, i));
            ui.add_space(6.);
        }
        if metric.0 == "retention_pct" {
            ui.colored_label(
                amber(),
                format!("{} · {}%", l.tr(Msg::EnergyObserved), data["eol_pct"]),
            );
        }
    });
    let plot = Plot::new((
        "energy-plot",
        mode,
        metric.0,
        trace,
        data["source_sha256"].as_str(),
    ))
    .height(height)
    .grid_spacing(25.0..=120.0)
    .allow_scroll(false)
    .allow_zoom(false)
    .allow_drag(false)
    .x_axis_label(l.tr(x_label))
    .y_axis_label(metric.1);
    let mut available = false;
    plot.show(ui, |p| {
        if let Some(threshold) = data["eol_pct"]
            .as_f64()
            .filter(|_| metric.0 == "retention_pct")
        {
            p.hline(
                HLine::new(format!("{threshold}%"), threshold)
                    .style(LineStyle::dashed_dense())
                    .color(amber()),
            );
        }
        if mode == Mode::Her {
            p.hline(HLine::new("ΔG = 0", 0.).color(amber()));
        }
        for (i, row) in rows
            .iter()
            .enumerate()
            .filter(|(i, _)| trace.is_none_or(|s| s == *i))
            .take(12)
        {
            if mode == Mode::Her {
                site(p, l, row, i);
                available = true;
            } else {
                available |= draw_series(p, row, (x, metric.0), l, i);
            }
        }
    });
    if !available {
        ui.weak(l.tr(Msg::EnergyEmpty));
    }
    if trace.is_none() && rows.len() > 12 {
        ui.weak(l.tr(Msg::EnergyCases));
    }
}
