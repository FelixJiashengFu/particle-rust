use super::*;
use egui::{ComboBox, DragValue};

fn number(ui: &mut Ui, title: &str, value: DragValue<'_>) {
    ui.horizontal_wrapped(|ui| {
        let field = ui.add(value);
        field.labelled_by(ui.label(title).id);
    });
}

fn limit(ui: &mut Ui, label: &str, v: &mut Option<f64>, default: f64, max: f64) {
    ui.horizontal_wrapped(|ui| {
        let mut active = v.is_some();
        if ui.checkbox(&mut active, label).changed() {
            *v = active.then_some(default);
        }
        if let Some(value) = v {
            ui.add(
                DragValue::new(value)
                    .range(0.0..=max)
                    .speed(0.001)
                    .max_decimals(6),
            );
        }
    });
}

impl Tools {
    pub(super) fn form(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) -> bool {
        card_frame(false)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.strong(tr(
                    l,
                    "Research task",
                    "科研任务",
                    "Tâche scientifique",
                    "Forschungsaufgabe",
                    "Наукове завдання",
                ));
                let task = &mut self.options.task;
                ComboBox::from_id_salt("umbrella-task")
                    .width(ui.available_width())
                    .selected_text(task.title(l))
                    .show_ui(ui, |ui| {
                        for item in [
                            Task::Well,
                            Task::Pair,
                            Task::Plumed,
                            Task::Distance,
                            Task::Mbar,
                            Task::Thin,
                            Task::Benchmark,
                            Task::Study,
                        ] {
                            ui.selectable_value(task, item, item.title(l));
                        }
                    });
                ui.add_space(7.);
                let available = match self.options.task {
                    Task::Pair | Task::Well => {
                        self.openmm(ui, l);
                        true
                    }
                    Task::Plumed => self.plumed(ui, l),
                    Task::Distance => self.distance(ui, l),
                    Task::Mbar | Task::Thin | Task::Benchmark => {
                        self.analysis(ui, l, input, profile, grid)
                    }
                    Task::Study => self.study(ui, l),
                    Task::Check => false,
                };
                ui.add_space(8.);
                let ready =
                    !self.options.python.is_empty() && !self.options.folder.is_empty() && available;
                let run = Button::new(
                    RichText::new(tr(
                        l,
                        "Run tool",
                        "运行工具",
                        "Exécuter",
                        "Ausführen",
                        "Запустити",
                    ))
                    .strong(),
                )
                .min_size(egui::vec2(ui.available_width(), 34.))
                .fill(accent_dim());
                ui.add_enabled(ready, run).clicked()
            })
            .inner
    }

    fn plumed(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        self.browse(
            ui,
            l,
            Picker::Manifest,
            tr(
                l,
                "Window manifest · JSON",
                "窗口清单 · JSON",
                "Manifeste · JSON",
                "Fensterliste · JSON",
                "Перелік вікон · JSON",
            ),
        );
        ui.weak(tr(
            l,
            "Static harmonic bias on one nonperiodic coordinate.",
            "仅适用单一非周期坐标上的静态简谐偏置。",
            "Biais harmonique fixe sur une coordonnée non périodique.",
            "Feste harmonische Vorspannung einer nichtperiodischen Koordinate.",
            "Сталий гармонічний потенціал однієї неперіодичної координати.",
        ));
        ui.collapsing(
            tr(
                l,
                "Example manifest",
                "清单示例",
                "Exemple",
                "Beispiel",
                "Приклад",
            ),
            |ui| {
                let sample = r#"{
  "cv": "d", "cv_unit": "nm",
  "time_unit": "ps", "dt": 0.002,
  "temperature_k": 300,
  "energy_unit": "kJ/mol",
  "bias": "restraint.bias",
  "discard": 50,
  "windows": [
    {"label":"w0","file":"A/COLVAR",
     "center":0.3,"kappa":1000},
    {"label":"w1","file":"B/COLVAR",
     "center":0.35,"kappa":1000}
  ]
}"#;
                if ui
                    .button(tr(
                        l,
                        "Copy JSON",
                        "复制 JSON",
                        "Copier le JSON",
                        "JSON kopieren",
                        "Копіювати JSON",
                    ))
                    .clicked()
                {
                    ui.ctx().copy_text(sample.into());
                }
                ui.monospace(sample);
            },
        );
        !self.options.manifest.is_empty()
    }

    fn openmm(&mut self, ui: &mut Ui, l: UiLang) {
        let pair = self.options.task == Task::Pair;
        let s = &mut self.options.simulation[usize::from(pair)];
        if pair {
            ui.weak("13 × 0.34 … 1.06 nm    ·    κ = 250 kBT/nm²");
            ui.label(tr(
                l,
                "The radial profile retains the outer wall at 1.1 nm and the 3D shell factor.",
                "径向自由能保留 1.1 nm 处的外壁和三维球壳因子。",
                "Le profil radial conserve la paroi à 1,1 nm et le facteur de coque 3D.",
                "Das radiale Profil enthält die Wand bei 1,1 nm und den 3D-Schalenfaktor.",
                "Радіальний профіль зберігає стінку при 1,1 нм і множник сферичного шару.",
            ));
        } else {
            ui.weak("13 × −1.2 … 1.2 nm    ·    κ = 24 kBT/nm²");
            ui.label("F(x) / kBT = 3 · ((x / nm)² − 1)²");
        }
        number(
            ui,
            tr(
                l,
                "First seed",
                "起始种子",
                "Première graine",
                "Startwert",
                "Початкове зерно",
            ),
            DragValue::new(&mut s.seed).range(1..=2_147_483_622u32),
        );
        number(
            ui,
            tr(
                l,
                "Samples per window",
                "每窗口采样数",
                "Échantillons par fenêtre",
                "Proben je Fenster",
                "Вибірок на вікно",
            ),
            DragValue::new(&mut s.samples).range(2..=76_923),
        );
        number(
            ui,
            tr(
                l,
                "Equilibration steps",
                "平衡步数",
                "Pas d’équilibrage",
                "Äquilibrierungsschritte",
                "Кроки врівноваження",
            ),
            DragValue::new(&mut s.equil).range(1..=1_073_741_823),
        );
        number(
            ui,
            tr(
                l,
                "Steps per sample",
                "采样步间隔",
                "Pas par échantillon",
                "Schritte je Probe",
                "Кроків на вибірку",
            ),
            DragValue::new(&mut s.stride).range(1..=1_073_741_823),
        );
        if pair {
            ui.checkbox(
                &mut s.half,
                tr(
                    l,
                    "1 fs · double both step counts",
                    "1 fs · 平衡和采样间隔步数加倍",
                    "1 fs · doubler les deux nombres de pas",
                    "1 fs · beide Schrittzahlen verdoppeln",
                    "1 фс · подвоїти обидві кількості кроків",
                ),
            );
        }
        let dt = if pair { 0.002 } else { 0.004 };
        let production = dt * f64::from(s.samples) * f64::from(s.stride);
        let fs = if s.half { 1. } else { dt * 1000. };
        ui.weak(format!(
            "300 K  ·  {fs:.0} fs  ·  {:.3} + {production:.3} ps",
            dt * f64::from(s.equil)
        ));
    }

    fn distance(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        self.browse(ui, l, Picker::Trajectory, "HIVE · XYZ / XYZ.gz");
        let s = &mut self.options;
        ui.horizontal_wrapped(|ui| {
            for (id, title) in s.ids.iter_mut().zip(["ID A", "ID B"]) {
                let label = ui.label(title).id;
                ui.add(DragValue::new(id).range(0..=i64::MAX as u64))
                    .labelled_by(label);
            }
        });
        for (field, title) in [(&mut s.nm, "nm / HIVE"), (&mut s.ps, "ps / HIVE")] {
            ui.horizontal(|ui| {
                let input = ui.add(egui::TextEdit::singleline(field).desired_width(105.));
                input.labelled_by(ui.label(title).id);
            });
        }
        number(
            ui,
            tr(
                l,
                "First step",
                "起始步",
                "Premier pas",
                "Erster Schritt",
                "Перший крок",
            ),
            DragValue::new(&mut s.start),
        );
        ui.horizontal_wrapped(|ui| {
            let mut stop = s.stop.is_some();
            if ui
                .checkbox(
                    &mut stop,
                    tr(
                        l,
                        "Last step",
                        "最后一步",
                        "Dernier pas",
                        "Letzter Schritt",
                        "Останній крок",
                    ),
                )
                .changed()
            {
                s.stop = stop.then_some(s.start.saturating_add(1000));
            }
            if let Some(end) = &mut s.stop {
                ui.add(DragValue::new(end).range(s.start..=u64::MAX));
            }
        });
        ui.weak(tr(
            l,
            "Minimum-image distance only. This adds no bias.",
            "只导出最小镜像距离，不施加偏置。",
            "Distance d’image minimale, sans biais ajouté.",
            "Minimalbild-Abstand ohne zusätzlichen Bias.",
            "Відстань за мінімальним образом без додавання зміщення.",
        ));
        !s.trajectory.is_empty() && !s.nm.is_empty() && !s.ps.is_empty()
    }

    fn analysis(
        &mut self,
        ui: &mut Ui,
        l: UiLang,
        input: Option<&Path>,
        profile: Option<&Path>,
        grid: (f64, f64, usize),
    ) -> bool {
        let Some(input) = input else {
            ui.label(tr(
                l,
                "Load or generate a window CSV first.",
                "请先导入或生成窗口 CSV。",
                "Chargez ou générez un CSV de fenêtres.",
                "Zuerst eine Fenster-CSV laden oder erzeugen.",
                "Спершу завантажте або створіть CSV вікон.",
            ));
            return false;
        };
        ui.weak(
            input
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .as_ref(),
        );
        ui.weak(format!("{} … {}    ·    N = {}", grid.0, grid.1, grid.2));
        let s = &mut self.options;
        if s.task == Task::Thin {
            ui.label(tr(l,"Keep every ceil(g)-th sample per window. Load the new CSV and repeat WHAM before comparing.","各窗口按统计低效因子 g 向上取整后抽稀。新 CSV 会自动载入，比较前请重跑 WHAM。","Conserver un point tous les ceil(g) par fenêtre. Relancer WHAM sur le nouveau CSV.","Je Fenster jede ceil(g)-te Probe behalten. WHAM mit neuer CSV wiederholen.","Зберігати кожний ceil(g)-й відлік у вікні. Повторіть WHAM на новому CSV."));
            return true;
        }
        if s.task == Task::Benchmark {
            ui.label(tr(
                l,
                "Requires the original OpenMM CSV, its .json sidecar and a native profile.",
                "需要原始 OpenMM CSV、同名 .json 元数据和原生计算结果。",
                "Nécessite le CSV OpenMM original, son .json et un profil natif.",
                "Benötigt Original-CSV, zugehöriges JSON und natives Profil.",
                "Потрібні початковий CSV OpenMM, його JSON та власний профіль.",
            ));
            number(
                ui,
                "RMSE / kBT ≤",
                DragValue::new(&mut s.analytic_rmse)
                    .speed(0.005)
                    .range(0.0..=f64::MAX),
            );
            number(
                ui,
                "|ΔF‡| / kBT ≤",
                DragValue::new(&mut s.barrier)
                    .speed(0.005)
                    .range(0.0..=f64::MAX),
            );
            return profile.is_some();
        }
        if profile.is_some() {
            ui.strong(tr(
                l,
                "Compare against current WHAM",
                "对照当前 WHAM 结果",
                "Comparer au profil WHAM",
                "Mit WHAM vergleichen",
                "Порівняти з WHAM",
            ));
            limit(ui, "RMSE / kBT ≤", &mut s.rmse, 0.05, f64::MAX);
            limit(ui, "TV ≤", &mut s.tv, 0.02, 1.);
        } else {
            ui.weak(tr(
                l,
                "Run WHAM with the current settings before comparison.",
                "请先按当前设置运行 WHAM，再做对照。",
                "Relancez WHAM avec les réglages actuels avant la comparaison.",
                "Vor dem Vergleich WHAM mit den aktuellen Einstellungen ausführen.",
                "Перед порівнянням виконайте WHAM із поточними параметрами.",
            ));
            return false;
        }
        ui.checkbox(
            &mut s.iid,
            tr(
                l,
                "Assume independent samples for standard errors",
                "假设样本独立并计算标准误",
                "Supposer des échantillons indépendants pour les erreurs types",
                "Für Standardfehler unabhängige Proben annehmen",
                "Для стандартних похибок вважати вибірки незалежними",
            ),
        );
        true
    }

    fn study(&mut self, ui: &mut Ui, l: UiLang) -> bool {
        ui.label(tr(l,"Two double-well seeds and a confined pair at 2 fs and 1 fs. Each run includes WHAM, 200 bootstrap replicates, MBAR and analytic checks.","双势阱使用两组种子，受限粒子对采用 2 fs 和 1 fs。每组执行 WHAM、200 次重采样、MBAR 和解析核验。","Deux graines du double puits et une paire confinée à 2 et 1 fs. WHAM, 200 réplications, MBAR et vérification analytique.","Zwei Doppelmuldenläufe und ein Paar bei 2 und 1 fs. WHAM, 200 Bootstrap-Läufe, MBAR und analytische Prüfung.","Два запуски подвійної ями та пара з кроками 2 і 1 фс. WHAM, 200 повторів, MBAR і аналітична перевірка."));
        let s = &mut self.options;
        let all = tr(
            l,
            "All four cases",
            "全部四组",
            "Les quatre cas",
            "Alle vier Fälle",
            "Усі чотири",
        );
        ComboBox::from_id_salt("study-case")
            .selected_text(s.case.unwrap_or(all))
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut s.case, None, all);
                for item in CASES {
                    ui.selectable_value(&mut s.case, Some(item), item);
                }
            });
        ui.checkbox(
            &mut s.reuse,
            tr(
                l,
                "Reanalyze saved windows",
                "复算已保存的窗口",
                "Réanalyser les fenêtres",
                "Gespeicherte Fenster auswerten",
                "Повторно проаналізувати вікна",
            ),
        );
        if self.options.reuse {
            self.browse(ui, l, Picker::Saved, "CSV + JSON");
            return !self.options.saved.is_empty();
        }
        true
    }
}
