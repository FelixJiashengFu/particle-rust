use super::{theme, tr, Action, Page, Picker, Settings, UiLang};
use crate::ui::i18n::Msg;
use egui::{Button, DragValue, RichText, Ui};
use hive_analytics::landscape::{Axis, Region};

fn axis(ui: &mut Ui, l: UiLang, key: &str, a: &mut Axis, locked: bool) {
    let speed = (a.max - a.min).abs().clamp(1e-9, 1e9) / 500.;
    ui.push_id(key, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(key);
            let bins = ui
                .label(tr(l, "Bins", "分箱", "Classes", "Klassen", "Інтервали"))
                .id;
            ui.add(DragValue::new(&mut a.bins).range(2..=512))
                .labelled_by(bins);
            ui.add_enabled_ui(!locked, |ui| {
                ui.checkbox(
                    &mut a.periodic,
                    tr(l, "Periodic", "周期", "Périodique", "Periodisch", "Період."),
                );
            });
        });
        ui.horizontal_wrapped(|ui| {
            let lo = ui.label("Min").id;
            ui.add(DragValue::new(&mut a.min).speed(speed).max_decimals(10))
                .labelled_by(lo);
            let hi = ui.label("Max").id;
            ui.add(DragValue::new(&mut a.max).speed(speed).max_decimals(10))
                .labelled_by(hi);
        });
    });
}

fn interval(ui: &mut Ui, key: &str, lo: &mut usize, hi: &mut usize, n: usize) {
    let label = ui.label(key).id;
    ui.add(DragValue::new(lo).range(0..=n - 1))
        .labelled_by(label);
    let to = ui.label("→").id;
    ui.add(DragValue::new(hi).range(0..=n - 1)).labelled_by(to);
}

fn region(ui: &mut Ui, key: &str, r: &mut Region, nx: usize, ny: usize) {
    ui.push_id(key, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                if key == "A" {
                    theme::accent()
                } else {
                    theme::amber()
                },
                RichText::new(key).strong(),
            );
            interval(ui, "X", &mut r.x_start, &mut r.x_end, nx);
            interval(ui, "Y", &mut r.y_start, &mut r.y_end, ny);
        })
    });
}

fn sampling(ui: &mut Ui, l: UiLang, s: &mut Settings, n: usize, locked: bool) {
    ui.collapsing(
        tr(
            l,
            "Grid & sample range",
            "网格与采样区间",
            "Grille et sélection",
            "Gitter und Bereich",
            "Сітка та вибірка",
        ),
        |ui| {
            axis(ui, l, "X", &mut s.x, locked);
            axis(ui, l, "Y", &mut s.y, locked);
            ui.horizontal_wrapped(|ui| {
                interval(
                    ui,
                    tr(
                        l,
                        "Rows · 0-based",
                        "行号 · 从 0 开始",
                        "Lignes depuis 0",
                        "Zeilen ab 0",
                        "Рядки від 0",
                    ),
                    &mut s.first,
                    &mut s.last,
                    n,
                );
            });
        },
    );
    ui.add_space(4.);
    ui.checkbox(
        &mut s.compare,
        tr(
            l,
            "Compare regions A and B",
            "比较 A、B 两个区域",
            "Comparer les régions A et B",
            "Gebiete A und B vergleichen",
            "Порівняти ділянки A і B",
        ),
    );
    if !s.compare {
        s.use_blocks = false;
        return;
    }
    ui.weak(tr(
        l,
        "Bin indices from 0. Reverse an interval to cross a periodic boundary.",
        "分箱从 0 开始。起始编号大于结束编号时跨越周期边界。",
        "Indices depuis 0. Inverser pour franchir une limite périodique.",
        "Indizes ab 0. Umgekehrte Bereiche überqueren die Periodengrenze.",
        "Індекси від 0. Зворотний інтервал перетинає періодичну межу.",
    ));
    region(ui, "A", &mut s.a, s.x.bins, s.y.bins);
    region(ui, "B", &mut s.b, s.x.bins, s.y.bins);
    bootstrap(ui, l, s);
}

fn bootstrap(ui: &mut Ui, l: UiLang, s: &mut Settings) {
    ui.add_space(4.);
    ui.checkbox(
        &mut s.use_blocks,
        tr(
            l,
            "95% interval for ΔF",
            "ΔF 的 95% 区间",
            "Intervalle à 95 % de ΔF",
            "95%-Intervall für ΔF",
            "95% інтервал ΔF",
        ),
    );
    if s.use_blocks {
        ui.horizontal_wrapped(|ui| {
            let id = ui
                .label(tr(
                    l,
                    "Draws",
                    "重采样次数",
                    "Tirages",
                    "Stichproben",
                    "Повтори",
                ))
                .id;
            ui.add(DragValue::new(&mut s.bootstrap.replicates).range(50..=1000))
                .labelled_by(id);
            let block = ui
                .label(tr(
                    l,
                    "Block length",
                    "块长",
                    "Taille de bloc",
                    "Blocklänge",
                    "Довжина блока",
                ))
                .id;
            ui.add(DragValue::new(&mut s.bootstrap.block_size).range(1..=250000))
                .labelled_by(block);
            let seed = ui
                .label(tr(l, "Seed", "种子", "Graine", "Startwert", "Зерно"))
                .id;
            ui.add(DragValue::new(&mut s.bootstrap.seed).range(0..=u32::MAX))
                .labelled_by(seed);
        });
    }
}

impl Page {
    fn data_controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            let demo = tr(
                l,
                "Coupled rotors",
                "双转子算例",
                "Rotors couplés",
                "Gekoppelte Rotoren",
                "Зв’язані ротори",
            );
            if ui
                .selectable_label(self.source.as_ref().is_some_and(|s| s.example), demo)
                .clicked()
            {
                self.load(ui.ctx(), None);
            }
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.open(ui.ctx(), Picker::Csv);
            }
        });
        if let Some(d) = &self.source {
            let source = if d.metadata["time_kind"] == "index" {
                tr(
                    l,
                    "Independent draws · no physical clock",
                    "独立平衡样本 · 无物理时间",
                    "Tirages indépendants sans temps physique",
                    "Unabhängig, keine physikalische Zeit",
                    "Незалежні вибірки без фізичного часу",
                )
            } else {
                d.metadata["source"].as_str().unwrap_or("CSV")
            };
            ui.weak(source);
            for key in ["x", "y"] {
                let a = &d.metadata[key];
                let raw = a["label"].as_str().unwrap_or(key);
                let label = if l == UiLang::Zh {
                    raw.replacen("Dihedral ", "二面角 ", 1)
                        .replacen("Angle ", "键角 ", 1)
                        .replacen("Distance ", "距离 ", 1)
                } else {
                    raw.to_string()
                };
                ui.label(format!(
                    "{}   {}  /  {}",
                    key.to_uppercase(),
                    label,
                    a["unit"].as_str().unwrap_or("1")
                ));
            }
        }
        ui.collapsing(l.tr(Msg::EnergyColumns), |ui| {
            ui.monospace("frame,time_ps,x,y,weight");
            ui.label(tr(
                l,
                "Equilibrium frames only. Use 1 for equal weights.",
                "输入等间隔的平衡样本，等权时填 1。",
                "Équilibre uniquement. Poids égaux de 1.",
                "Gleichgewichtsdaten, Einheitsgewichte 1.",
                "Рівноважні кадри, рівні ваги 1.",
            ));
        });
        if ui
            .button(tr(
                l,
                "Extract from trajectory…",
                "从轨迹提取坐标…",
                "Extraire une trajectoire…",
                "Aus Trajektorie…",
                "Із траєкторії…",
            ))
            .clicked()
        {
            self.next = Some(Action::Import);
        }
    }

    fn settings(&mut self, ui: &mut Ui, l: UiLang) {
        let (Some(data), Some(s)) = (&self.source, &mut self.draft) else {
            return;
        };
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(5.);
        let initial = Settings::initial(data);
        sampling(ui, l, s, data.observations.len(), data.sidecar.is_some());
        ui.add_space(7.);
        let run = ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong())
                    .fill(theme::accent_dim()),
            )
            .clicked();
        if ui
            .small_button(tr(
                l,
                "Restore full grid",
                "恢复初始设置",
                "Réinitialiser",
                "Zurücksetzen",
                "Скинути",
            ))
            .clicked()
        {
            *s = initial;
        }
        if run {
            self.analyze(ui.ctx());
        }
    }

    pub(super) fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.busy(), |ui| {
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.data_controls(ui, l);
            });
            ui.add_space(8.);
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.settings(ui, l);
            });
            ui.add_space(8.);
            let valid = self.profile().is_some();
            if ui
                .add_enabled(
                    valid,
                    Button::new(l.tr(Msg::EnergyExport))
                        .min_size(egui::vec2(ui.available_width(), 32.)),
                )
                .clicked()
            {
                self.open(ui.ctx(), Picker::Folder);
            }
            ui.add_space(5.);
            let available = self.active.as_ref().is_some_and(|a| {
                a.study
                    .regions
                    .as_ref()
                    .is_some_and(|r| r.frames.a.is_some() && r.frames.b.is_some())
                    && a.study.data.metadata["trajectory_sha256"].is_string()
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        valid && available,
                        Button::new(tr(
                            l,
                            "Export A/B PDB…",
                            "导出 A/B 构象…",
                            "Exporter A/B…",
                            "PDB A/B…",
                            "Експорт A/B…",
                        )),
                    )
                    .clicked()
                {
                    self.next = Some(Action::Frames);
                }
                if ui
                    .add_enabled(
                        valid,
                        Button::new(tr(
                            l,
                            "Check rotors…",
                            "转子解析验证…",
                            "Vérifier les rotors…",
                            "Rotoren prüfen…",
                            "Перевірка роторів…",
                        )),
                    )
                    .clicked()
                {
                    self.next = Some(Action::Benchmark);
                }
            });
        });
        if let Some(path) = &self.saved {
            ui.colored_label(theme::emerald(), path.display().to_string());
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
    }
}
