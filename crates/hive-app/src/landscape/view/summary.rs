use super::{theme, tr, Study, UiLang};
use crate::landscape::Regions;
use egui::{RichText, Ui};
use serde_json::Value;

fn metric(ui: &mut Ui, label: &str, value: impl ToString) {
    ui.horizontal_wrapped(|ui| {
        ui.weak(label);
        ui.strong(value.to_string());
    });
}

fn regions(ui: &mut Ui, l: UiLang, r: &Regions) {
    let c = r.comparison;
    ui.heading(tr(
        l,
        "Region populations",
        "区域占比",
        "Populations",
        "Populationen",
        "Частки ділянок",
    ));
    for (label, p, frame, color) in [
        ("A", c.a, r.frames.a, theme::accent()),
        ("B", c.b, r.frames.b, theme::amber()),
    ] {
        ui.add_space(6.);
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(color, RichText::new(label).strong().size(17.));
            ui.strong(format!("{:.3}%", 100. * p.probability));
            ui.weak(format!("N {} · ESS {:.1}", p.count, p.kish_ess));
        });
        ui.add(
            egui::ProgressBar::new(p.probability as f32)
                .fill(color)
                .desired_height(5.),
        );
        if let Some(idx) = frame {
            ui.small(format!(
                "{}  {idx}",
                tr(
                    l,
                    "Representative frame",
                    "代表帧",
                    "Image représentative",
                    "Repräsentativer Frame",
                    "Типовий кадр"
                )
            ));
        }
    }
    ui.add_space(10.);
    ui.weak("ΔF = −ln(PB / PA) · kBT");
    if let Some(delta) = c.delta_f_kbt {
        ui.label(RichText::new(format!("{delta:+.4} kBT")).size(23.).strong());
    } else {
        ui.colored_label(
            theme::amber(),
            tr(
                l,
                "Insufficient support",
                "选区有效样本不足",
                "Données insuffisantes",
                "Zu wenig Daten",
                "Недостатньо даних",
            ),
        );
    }
    if let Some(ci) = c.interval {
        let span = match (ci.lower_kbt, ci.upper_kbt) {
            (Some(lo), Some(hi)) => format!("[{lo:+.3}, {hi:+.3}] kBT"),
            _ => "—".to_string(),
        };
        metric(ui, "95%", span);
        ui.small(format!("{} / {} · bootstrap", ci.valid, ci.requested));
    }
}

fn sampling(ui: &mut Ui, l: UiLang, study: &Study) {
    let s = &study.surface;
    ui.heading(tr(
        l,
        "Sampling",
        "采样诊断",
        "Échantillonnage",
        "Stichprobe",
        "Вибірка",
    ));
    ui.add_space(5.);
    metric(ui, "N", s.count);
    metric(ui, "ESS", format!("{:.1}", s.kish_ess));
    metric(
        ui,
        tr(
            l,
            "Occupied cells",
            "有效网格",
            "Cases occupées",
            "Besetzte Zellen",
            "Зайняті клітинки",
        ),
        format!("{} / {}", s.occupied_cells, s.cells.len()),
    );
    metric(
        ui,
        tr(
            l,
            "Components",
            "连通区域数",
            "Composantes",
            "Komponenten",
            "Компоненти",
        ),
        s.components,
    );
    metric(
        ui,
        tr(
            l,
            "First vs last half · TV",
            "前后半段总变差",
            "Écart TV par moitié",
            "TV der Hälften",
            "TV половин",
        ),
        s.split_tv.map_or("—".into(), |t| format!("{t:.4}")),
    );
    metric(
        ui,
        tr(
            l,
            "Mass with ESS < 5",
            "ESS < 5 的概率质量",
            "Masse de faible ESS",
            "Masse mit ESS < 5",
            "Маса з ESS < 5",
        ),
        format!("{:.2}%", 100. * s.low_ess_mass),
    );
    metric(
        ui,
        tr(
            l,
            "Largest weight",
            "最大权重占比",
            "Poids maximal",
            "Größtes Gewicht",
            "Найбільша вага",
        ),
        format!("{:.3}%", 100. * s.max_weight_fraction),
    );
    ui.small(tr(
        l,
        "Weight ESS does not correct for time correlation.",
        "权重 ESS 不校正时间相关性。",
        "L’ESS ne corrige pas les corrélations temporelles.",
        "ESS ohne zeitliche Korrelationen.",
        "ESS не враховує часову кореляцію.",
    ));
    if s.components > 1
        || s.split_tv.is_none_or(|v| v > 0.2)
        || s.low_ess_mass > 0.05
        || s.max_weight_fraction > 0.1
    {
        ui.colored_label(
            theme::amber(),
            tr(
                l,
                "Inspect coverage, weights and stationarity before interpreting ΔF.",
                "请检查采样覆盖、权重和平稳性，再解释 ΔF。",
                "Vérifiez couverture, poids et stationnarité.",
                "Abdeckung, Gewichte und Stationarität prüfen.",
                "Перевірте покриття, ваги та стаціонарність.",
            ),
        );
    }
}

pub(super) fn show(ui: &mut Ui, l: UiLang, study: &Study, check: Option<&Value>) {
    if let Some(r) = &study.regions {
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            regions(ui, l, r);
        });
        ui.add_space(8.);
    }
    if let Some(doc) = check {
        theme::card_frame(false).show(ui, |ui| {
            ui.set_width(ui.available_width());
            let (label, colour) = if doc["passed"] == true {
                (
                    tr(l, "Passed", "通过", "Réussi", "Bestanden", "Пройдено"),
                    theme::emerald(),
                )
            } else {
                (
                    tr(l, "Failed", "未通过", "Échec", "Fehlgeschlagen", "Помилка"),
                    theme::rose(),
                )
            };
            ui.colored_label(
                colour,
                format!(
                    "{} · {}",
                    tr(l, "Rotors", "转子解析验证", "Rotors", "Rotoren", "Ротори"),
                    label
                ),
            );
            if let Some(tv) = doc["total_variation"].as_f64() {
                metric(ui, "TV", format!("{tv:.5}"));
            }
            if let Some(expected) = doc["regions"]["expected_delta_f_kbt"].as_f64() {
                metric(
                    ui,
                    tr(
                        l,
                        "Exact ΔF",
                        "理论 ΔF",
                        "ΔF exact",
                        "Exaktes ΔF",
                        "Точне ΔF",
                    ),
                    format!("{expected:+.4} kBT"),
                );
                let ci = study
                    .regions
                    .as_ref()
                    .and_then(|r| r.comparison.interval)
                    .and_then(|v| v.lower_kbt.zip(v.upper_kbt));
                if ci.is_some_and(|(lo, hi)| expected < lo || expected > hi) {
                    ui.colored_label(
                        theme::amber(),
                        tr(
                            l,
                            "Exact ΔF falls outside this interval.",
                            "本次区间未覆盖理论 ΔF。",
                            "ΔF exact hors de cet intervalle.",
                            "Exaktes ΔF außerhalb des Intervalls.",
                            "Точне ΔF поза інтервалом.",
                        ),
                    );
                }
            }
            if let Some(mass) = doc["expected_missing_mass"].as_f64() {
                metric(
                    ui,
                    tr(
                        l,
                        "Missing mass",
                        "未采样理论概率",
                        "Masse absente",
                        "Fehlende Masse",
                        "Відсутня маса",
                    ),
                    format!("{:.3}%", 100. * mass),
                );
            }
        });
        ui.add_space(8.);
    }
    theme::card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        sampling(ui, l, study);
    });
}
