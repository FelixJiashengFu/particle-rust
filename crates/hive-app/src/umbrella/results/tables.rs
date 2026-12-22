use super::{display, num, rows, theme, tr, Bin, Results, Ui, UiLang, Value};

pub(super) fn show(ui: &mut Ui, l: UiLang, profile: &Value, bins: &[Bin], results: &mut Results) {
    let windows = rows(&profile["windows"]);
    let occupied = bins.iter().filter(|b| b.count > 0).count();
    let total = bins.iter().map(|b| b.count).sum::<u64>();
    let coverage = tr(
        l,
        "Occupied bins",
        "已采样分箱",
        "Classes occupées",
        "Belegte Intervalle",
        "Заповнені інтервали",
    );
    let residual = tr(l, "Residual", "残差", "Résidu", "Residuum", "Залишок");
    ui.add_space(6.);
    ui.horizontal_wrapped(|ui| {
        ui.weak(format!(
            "{coverage}   {occupied} / {}   ·   N  {total}",
            bins.len()
        ));
        ui.weak(format!(
            "WHAM   {}   ·   {residual}  {}",
            profile["iterations"],
            display(num(&profile["residual"]))
        ));
    });
    let nearby = tr(
        l,
        "Bins near selection",
        "所选位置附近的分箱",
        "Classes proches",
        "Benachbarte Intervalle",
        "Сусідні інтервали",
    );
    ui.collapsing(nearby, |ui| {
        egui::ScrollArea::horizontal()
            .id_salt("wham-bins")
            .show(ui, |ui| {
                egui::Grid::new("wham-sample-rows")
                    .striped(true)
                    .show(ui, |ui| {
                        for label in [
                            "CV",
                            "N",
                            "P",
                            "F / kBT",
                            "95% / kBT",
                            "PyMBAR / kBT",
                            "Kish ESS",
                        ] {
                            ui.strong(label);
                        }
                        ui.end_row();
                        let start = results
                            .cursor
                            .saturating_sub(4)
                            .min(bins.len().saturating_sub(9));
                        for (i, b) in bins.iter().enumerate().skip(start).take(9) {
                            if ui
                                .selectable_label(i == results.cursor, display(Some(b.center)))
                                .clicked()
                            {
                                results.cursor = i;
                            }
                            ui.monospace(b.count.to_string());
                            ui.monospace(display(b.probability));
                            ui.monospace(display(b.energy));
                            ui.monospace(
                                b.interval
                                    .map(|(lo, hi)| {
                                        format!("{} … {}", display(Some(lo)), display(Some(hi)))
                                    })
                                    .unwrap_or_else(|| "—".into()),
                            );
                            ui.monospace(display(b.mbar));
                            ui.monospace(display(b.ess));
                            ui.end_row();
                        }
                    });
            });
    });
    let title = tr(
        l,
        "Window overlap",
        "窗口重叠度",
        "Recouvrement",
        "Fensterüberlappung",
        "Перекриття вікон",
    );
    egui::CollapsingHeader::new(format!("{title}   ·   {}", windows.len()))
        .default_open(true)
        .show(ui, |ui| window_table(ui, l, profile, windows));
}

fn window_table(ui: &mut Ui, l: UiLang, profile: &Value, windows: &[Value]) {
    let next = tr(
        l,
        "Overlap with next",
        "与下一窗口的重叠度",
        "Avec la suivante",
        "Mit nächstem Fenster",
        "З наступним вікном",
    );
    let center = tr(l, "Center", "中心", "Centre", "Zentrum", "Центр");
    let stride = tr(l, "Stride", "步幅", "Pas", "Schrittweite", "Крок");
    egui::ScrollArea::horizontal()
        .id_salt("wham-windows")
        .show(ui, |ui| {
            egui::Grid::new("wham-overlap-rows")
                .striped(true)
                .spacing(egui::vec2(16., 6.))
                .show(ui, |ui| {
                    for field in ["ID", center, next, "N", "κ", stride, "f / kBT"] {
                        ui.strong(field);
                    }
                    ui.end_row();
                    for (i, w) in windows.iter().enumerate() {
                        ui.monospace(w["label"].as_str().unwrap_or("—"));
                        ui.monospace(display(num(&w["center"])));
                        if let Some(x) = num(&profile["adjacent_overlap"][i]["coefficient"]) {
                            let color = if x < 0.1 {
                                theme::amber()
                            } else {
                                theme::plot_series(0)
                            };
                            ui.add(
                                egui::ProgressBar::new(x as f32)
                                    .desired_width(140.)
                                    .fill(color.gamma_multiply(0.42))
                                    .text(format!("{x:.3}")),
                            );
                        } else {
                            ui.weak("—");
                        }
                        ui.monospace(w["count"].to_string());
                        ui.monospace(display(num(&w["kappa"])));
                        ui.monospace(profile["sampling"][i]["stride"].to_string());
                        ui.monospace(display(num(&w["offset_kbt"])));
                        ui.end_row();
                    }
                });
        });
}
