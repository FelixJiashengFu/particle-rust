use super::*;
use crate::ui::theme::{amber, emerald, rose};
use serde_json::Value;

fn path_row(ui: &mut Ui, l: UiLang, path: &Path) {
    ui.horizontal_wrapped(|ui| {
        if ui
            .small_button(tr(
                l,
                "Copy path",
                "复制路径",
                "Copier le chemin",
                "Pfad kopieren",
                "Копіювати шлях",
            ))
            .clicked()
        {
            ui.ctx().copy_text(path.display().to_string());
        }
        ui.label(path.display().to_string());
    });
}

fn number(value: &Value) -> String {
    value
        .as_f64()
        .map_or_else(|| "—".to_owned(), |v| format!("{v:.5}"))
}

fn study(ui: &mut Ui, l: UiLang, data: &Value, path: &Path) -> Option<Event> {
    let dir = path.parent()?;
    let mut event = None;
    for row in data["cases"].as_array()? {
        let Some(case) = row["case"].as_str().filter(|c| CASES.contains(c)) else {
            continue;
        };
        ui.push_id(case, |ui| {
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.strong(case);
                if row["passed"] == true {
                    ui.colored_label(
                        emerald(),
                        tr(l, "Passed", "通过", "Réussi", "Bestanden", "Пройдено"),
                    );
                } else {
                    ui.colored_label(
                        rose(),
                        tr(
                            l,
                            "Failed",
                            "未通过",
                            "Échec",
                            "Fehlgeschlagen",
                            "Не пройдено",
                        ),
                    );
                }
                if ui
                    .small_button(tr(
                        l,
                        "Load CSV",
                        "载入 CSV",
                        "Charger CSV",
                        "CSV laden",
                        "Відкрити CSV",
                    ))
                    .clicked()
                {
                    event = Some(Event::Csv(dir.join(format!("{case}.csv"))));
                    ui.ctx().request_repaint();
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(format!(
                    "WHAM ↔ MBAR  ·  RMSE {} kBT",
                    number(&row["mbar_rmse_kbt"])
                ));
                ui.label(format!("TV {}", number(&row["total_variation"])));
                ui.label(format!(
                    "{}  ·  RMSE {} kBT",
                    tr(
                        l,
                        "Analytic",
                        "解析对照",
                        "Analytique",
                        "Analytisch",
                        "Аналітично"
                    ),
                    number(&row["analytic_rmse_kbt"])
                ));
            });
            if let Some(warnings) = row["warnings"].as_array().filter(|x| !x.is_empty()) {
                ui.colored_label(
                    amber(),
                    warnings
                        .iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join(" · "),
                );
            }
            path_row(ui, l, &dir.join(case).join("index.html"));
        });
    }
    event
}

fn surface_results(ui: &mut Ui, l: UiLang, out: &runner::Outcome, path: &Path) {
    let data = &out.summary;
    match out.task {
        Task::Coverage => {
            ui.strong(format!(
                "{}   {}/{}  ·  {}",
                tr(
                    l,
                    "Coverage across all seeds",
                    "全部种子的覆盖率",
                    "Couverture toutes graines",
                    "Abdeckung über alle Läufe",
                    "Покриття за всіма запусками"
                ),
                data["covered"],
                data["seeds"],
                number(&data["coverage"])
            ));
            ui.label(format!(
                "Wilson 95%   [{} … {}]   ·   {} {}",
                number(&data["wilson_95"][0]),
                number(&data["wilson_95"][1]),
                data["valid_intervals"],
                tr(
                    l,
                    "valid intervals",
                    "个有效区间",
                    "intervalles valides",
                    "gültige Intervalle",
                    "дійсних інтервалів"
                )
            ));
            ui.label(format!(
                "ΔF / kBT  {}   ·   RMSE / kBT  {}   ·   TV ≤ {}    {}/{}",
                number(&data["expected_delta_f_kbt"]),
                number(&data["rmse_kbt"]),
                number(&data["max_tv"]),
                data["tv_passes"],
                data["seeds"]
            ));
            path_row(ui, l, &path.with_file_name("seeds.csv"));
            path_row(ui, l, &path.with_file_name("protocol.json"));
        }
        Task::External | Task::Rotors => {
            ui.strong(format!(
                "{}  {}",
                data["frames"],
                tr(l, "frames", "帧", "images", "Bilder", "кадрів")
            ));
            for axis in ["x", "y"] {
                let a = &data[axis];
                ui.label(format!(
                    "{}   ·   max |Δ| {:.3e} {}",
                    a["label"].as_str().unwrap_or(axis),
                    a["max_abs_error"].as_f64().unwrap_or_default(),
                    a["unit"].as_str().unwrap_or_default()
                ));
            }
            if out.task == Task::Rotors {
                path_row(ui, l, &path.with_file_name("rotors.pdb"));
                path_row(ui, l, &path.with_file_name("rotors.xtc"));
            }
        }
        Task::SurfaceCheck => {
            ui.label(format!(
                "TV {}   ·   max TV {}   ·   {} / {}",
                number(&data["total_variation"]),
                number(&data["max_tv"]),
                data["supported_cells"],
                data["total_cells"]
            ));
        }
        Task::Frames => {
            for (key, name) in [("a", "A.pdb"), ("b", "B.pdb")] {
                let frame = &data["frames"][key];
                ui.strong(format!(
                    "{name}   ·   #{}    x {}    y {}",
                    frame["frame"],
                    number(&frame["x"]),
                    number(&frame["y"])
                ));
                path_row(ui, l, &path.with_file_name(name));
            }
        }
        _ => unreachable!(),
    }
}

fn summary(ui: &mut Ui, l: UiLang, out: &runner::Outcome, path: &Path) -> Option<Event> {
    let data = &out.summary;
    if data.is_null() {
        return None;
    }
    match out.task {
        Task::External | Task::Rotors | Task::SurfaceCheck | Task::Frames | Task::Coverage => {
            surface_results(ui, l, out, path)
        }
        Task::Distance => {
            ui.label(format!(
                "{}  ·  {}   ·   Δt {} ps   ·   max |Δd| {:.3e} nm",
                tr(l, "Frames", "帧数", "Images", "Bilder", "Кадри"),
                data["frames"],
                number(&data["dt"]),
                data["mdanalysis_max_abs_error_nm"]
                    .as_f64()
                    .unwrap_or_default()
            ));
        }
        Task::Study => return study(ui, l, data, path),
        Task::Mbar | Task::Thin => {
            let comparison = &data["comparison"];
            if comparison.is_object() {
                ui.label(format!(
                    "WHAM ↔ MBAR    RMSE {} kBT    TV {}",
                    number(&comparison["rmse_kbt"]),
                    number(&comparison["total_variation"])
                ));
            }
            ui.label(format!(
                "{}  ·  {}",
                tr(
                    l,
                    "MBAR overlap gap",
                    "MBAR 重叠矩阵谱隙",
                    "Écart spectral MBAR",
                    "MBAR-Spektrallücke",
                    "Спектральна щілина MBAR"
                ),
                number(&data["overlap"]["spectral_gap"])
            ));
            if out.task == Task::Thin {
                path_row(ui, l, &path.with_file_name("thinned.csv"));
            }
            if let Some(notes) = data["warnings"].as_array() {
                for warning in notes.iter().filter_map(Value::as_str) {
                    ui.weak(warning);
                }
            }
        }
        Task::Benchmark => {
            ui.label(format!(
                "RMSE {} kBT    max |ΔF| {} kBT",
                number(&data["rmse_kbt"]),
                number(&data["max_abs_kbt"])
            ));
        }
        _ => {
            if let Some(windows) = data["windows"].as_array() {
                let samples: u64 = windows
                    .iter()
                    .filter_map(|v| v["samples"].as_u64())
                    .fold(0, u64::saturating_add);
                ui.strong(format!(
                    "{}  {}   ·   {samples}  {}",
                    windows.len(),
                    tr(l, "windows", "个窗口", "fenêtres", "Fenster", "вікон"),
                    tr(l, "samples", "个样本", "échantillons", "Proben", "вибірок")
                ));
                if data["bias_checked"] == false {
                    ui.colored_label(
                        amber(),
                        tr(
                            l,
                            "No bias column checked",
                            "未核对偏置能列",
                            "Biais non vérifié",
                            "Bias nicht geprüft",
                            "Зміщення не перевірено",
                        ),
                    );
                }
            }
        }
    }
    None
}

impl Tools {
    pub(super) fn status(&mut self, ui: &mut Ui, l: UiLang) {
        if let Some(error) = &self.error {
            ui.colored_label(rose(), error);
        }
        if let Some(job) = &self.job {
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.strong(job.task.title(l));
                ui.label(format!("{} s", job.started.elapsed().as_secs()));
                if ui
                    .add_enabled(
                        !job.stopping(),
                        Button::new(tr(l, "Cancel", "取消", "Annuler", "Abbrechen", "Скасувати")),
                    )
                    .clicked()
                {
                    job.stop();
                }
            });
            if matches!(job.task, Task::Study | Task::Coverage) {
                ui.weak(tr(
                    l,
                    "Cancelling stops Python. An active native calculation may finish.",
                    "取消会停止 Python。正在执行的原生计算可能会运行至结束。",
                    "L’annulation arrête Python. Un calcul natif en cours peut se terminer.",
                    "Abbrechen stoppt Python. Ein laufender nativer Schritt kann noch enden.",
                    "Скасування зупиняє Python. Активний нативний розрахунок може завершитися.",
                ));
            }
        }
        let Some(out) = &self.last else { return };
        card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.strong(out.task.title(l));
                if out.cancelled {
                    ui.colored_label(
                        amber(),
                        tr(
                            l,
                            "Cancelled · partial outputs",
                            "已取消 · 文件可能不完整",
                            "Annulé · fichiers partiels",
                            "Abgebrochen · Teilergebnisse",
                            "Скасовано · неповні файли",
                        ),
                    );
                } else if out.ok {
                    ui.colored_label(
                        emerald(),
                        tr(
                            l,
                            "Completed",
                            "已完成",
                            "Terminé",
                            "Abgeschlossen",
                            "Завершено",
                        ),
                    );
                } else {
                    ui.colored_label(
                        rose(),
                        tr(
                            l,
                            "Check failed",
                            "未通过",
                            "Échec",
                            "Fehlgeschlagen",
                            "Помилка",
                        ),
                    );
                }
            });
            if let Some(path) = &out.path {
                if out.ok || !out.summary.is_null() {
                    path_row(ui, l, path);
                    if let Some(event) = summary(ui, l, out, path) {
                        self.pending = Some(event);
                    }
                } else if let Some(dir) = path.parent() {
                    path_row(ui, l, dir);
                }
            }
            if !out.log.is_empty() {
                if out.task == Task::Check || !out.ok {
                    ui.monospace(&out.log);
                } else {
                    ui.collapsing(
                        tr(l, "Run log", "运行日志", "Journal", "Protokoll", "Журнал"),
                        |ui| {
                            ui.monospace(&out.log);
                        },
                    );
                }
            }
        });
    }
}
