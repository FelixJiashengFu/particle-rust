use super::{study::UNITS, tr, Panel, Picker, Source};
use crate::ui::{
    i18n::{Msg, UiLang},
    theme,
};
use egui::{Button, DragValue, RichText, Ui};

fn number(ui: &mut Ui, label: &str, field: DragValue<'_>) {
    ui.horizontal_wrapped(|ui| {
        let id = ui.label(label).id;
        ui.add(field).labelled_by(id);
    });
}

fn well(l: UiLang) -> &'static str {
    tr(
        l,
        "Double well",
        "双势阱",
        "Double puits",
        "Doppelmulde",
        "Подвійна яма",
    )
}
fn pair(l: UiLang) -> &'static str {
    tr(
        l,
        "Confined LJ pair",
        "受限 LJ 双粒子",
        "Paire LJ confinée",
        "Begrenztes LJ-Paar",
        "Обмежена пара LJ",
    )
}

impl Panel {
    pub(super) fn source_label(&self, ui: &mut Ui, l: UiLang, source: &Source) {
        ui.horizontal_wrapped(|ui| match source {
            Source::File(path) => {
                let name = ui.strong(path.file_name().unwrap_or_default().to_string_lossy());
                crate::ui::glass::accessible_popover_text(ui, &name, &path.to_string_lossy());
            }
            _ => {
                ui.strong(if *source == Source::Well {
                    well(l)
                } else {
                    pair(l)
                });
                ui.weak(format!("{} · OpenMM 300 K", l.tr(Msg::EnergySample)));
            }
        });
    }

    fn choose_source(&mut self, ui: &mut Ui, l: UiLang) {
        ui.heading(l.tr(Msg::EnergyInput));
        ui.add_space(5.);
        ui.horizontal_wrapped(|ui| {
            for (source, name) in [(Source::Well, well(l)), (Source::Pair, pair(l))] {
                let selected = self.data.as_ref().is_some_and(|d| d.source == source);
                if ui.selectable_label(selected, name).clicked() && !selected {
                    self.load(ui.ctx(), source);
                }
            }
        });
        if let Some(data) = &self.data {
            if matches!(data.source, Source::File(_)) {
                self.source_label(ui, l, &data.source);
            } else {
                ui.weak(format!("{} · OpenMM 300 K", l.tr(Msg::EnergySample)));
            }
        }
        ui.add_space(4.);
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::EnergyBrowse)).clicked() {
                self.browse(ui, Picker::Import);
            }
            ui.weak(l.tr(Msg::EnergyDrop));
        });
        ui.collapsing(l.tr(Msg::EnergyColumns),|ui|{
            ui.monospace("window,step,cv,center,kappa");
            ui.label("U / kBT = ½ κ (CV − center)²");
            ui.label(tr(l,"One temperature and one static harmonic restraint per window. Use reduced stiffness.",
                "各窗口同温，每个窗口有一个静态谐和偏置。κ 使用 kBT / 坐标单位²。",
                "Même température, un biais harmonique fixe par fenêtre. Utiliser κ réduit.",
                "Gleiche Temperatur, ein fester harmonischer Bias pro Fenster. Reduziertes κ verwenden.",
                "Спільна температура, одна стала гармонічна умова на вікно. Використовуйте зведену κ."));
        });
    }

    fn parameters(&mut self, ui: &mut Ui, l: UiLang) {
        let Some(data) = &self.data else { return };
        ui.heading(l.tr(Msg::EnergyOptions));
        ui.add_space(6.);
        let defaults = data.settings;
        Self::grid(ui, l, &mut self.draft, data.meta.is_none());
        Self::bootstrap(ui, l, &mut self.draft);
        Self::solver(ui, l, &mut self.draft);
        ui.add_space(8.);
        if ui
            .add_sized(
                [ui.available_width(), 34.],
                Button::new(RichText::new(l.tr(Msg::EnergyApply)).strong())
                    .fill(theme::accent_dim()),
            )
            .clicked()
        {
            self.analyze(ui.ctx());
        }
        if ui
            .button(tr(
                l,
                "Reset settings",
                "重置参数",
                "Réinitialiser",
                "Zurücksetzen",
                "Скинути",
            ))
            .clicked()
        {
            self.draft = defaults;
        }
    }

    fn grid(ui: &mut Ui, l: UiLang, s: &mut super::Settings, editable: bool) {
        ui.horizontal_wrapped(|ui| {
            ui.strong(tr(
                l,
                "Coordinate",
                "坐标单位",
                "Coordonnée",
                "Koordinate",
                "Координата",
            ));
            ui.add_enabled_ui(editable, |ui| {
                egui::ComboBox::from_id_salt("cv-unit")
                    .selected_text(s.unit)
                    .width(90.)
                    .show_ui(ui, |ui| {
                        for unit in UNITS {
                            ui.selectable_value(&mut s.unit, unit, unit);
                        }
                    });
            });
        });
        let speed = (s.max - s.min).abs().clamp(1e-12, 1e9) * 0.002;
        number(
            ui,
            tr(
                l,
                "Lower edge",
                "下界",
                "Borne inf.",
                "Untergrenze",
                "Нижня межа",
            ),
            DragValue::new(&mut s.min).speed(speed).max_decimals(12),
        );
        number(
            ui,
            tr(
                l,
                "Upper edge",
                "上界",
                "Borne sup.",
                "Obergrenze",
                "Верхня межа",
            ),
            DragValue::new(&mut s.max).speed(speed).max_decimals(12),
        );
        number(
            ui,
            tr(l, "Bins", "分箱数", "Classes", "Klassen", "Інтервали"),
            DragValue::new(&mut s.bins).range(2..=16384),
        );
    }

    fn bootstrap(ui: &mut Ui, l: UiLang, s: &mut super::Settings) {
        ui.add_space(5.);
        ui.checkbox(
            &mut s.bootstrap,
            tr(
                l,
                "95% block bootstrap",
                "95% 分块重采样",
                "Bootstrap par blocs à 95 %",
                "95 % Block-Bootstrap",
                "Блочний бутстреп 95 %",
            ),
        );
        if s.bootstrap {
            number(
                ui,
                tr(
                    l,
                    "Replicates",
                    "重采样次数",
                    "Répétitions",
                    "Wiederholungen",
                    "Повтори",
                ),
                DragValue::new(&mut s.draws).range(50..=1000),
            );
            number(
                ui,
                tr(
                    l,
                    "Samples per block",
                    "每块样本数",
                    "Points par bloc",
                    "Werte pro Block",
                    "Вибірок на блок",
                ),
                DragValue::new(&mut s.block).range(1..=250000),
            );
            number(
                ui,
                tr(l, "Seed", "随机种子", "Graine", "Startwert", "Зерно"),
                DragValue::new(&mut s.seed).range(0..=u32::MAX),
            );
            ui.weak(tr(
                l,
                "Use at least four blocks per window. Check time correlations.",
                "每个窗口至少 4 块，需检查时间相关性。",
                "Au moins 4 blocs par fenêtre. Vérifier les corrélations.",
                "Mindestens 4 Blöcke pro Fenster. Korrelationen prüfen.",
                "Щонайменше 4 блоки на вікно. Перевірте кореляції.",
            ));
        }
    }

    fn solver(ui: &mut Ui, l: UiLang, s: &mut super::Settings) {
        ui.collapsing(
            tr(
                l,
                "Solver settings",
                "求解设置",
                "Solveur",
                "Löser",
                "Параметри розв’язувача",
            ),
            |ui| {
                number(
                    ui,
                    tr(
                        l,
                        "Max iterations",
                        "最大迭代数",
                        "Itérations max.",
                        "Max. Iterationen",
                        "Макс. ітерацій",
                    ),
                    DragValue::new(&mut s.iterations)
                        .range(1..=1_000_000)
                        .speed(100.),
                );
                let mut exp = (-s.tolerance.log10()).round() as i32;
                ui.horizontal_wrapped(|ui| {
                    let id = ui
                        .label(tr(
                            l,
                            "Tolerance",
                            "容差",
                            "Tolérance",
                            "Toleranz",
                            "Допуск",
                        ))
                        .id;
                    ui.monospace("10^−");
                    if ui
                        .add(DragValue::new(&mut exp).range(3..=14))
                        .labelled_by(id)
                        .changed()
                    {
                        s.tolerance = 10_f64.powi(-exp);
                    }
                });
            },
        );
    }
    pub(super) fn controls(&mut self, ui: &mut Ui, l: UiLang) {
        ui.add_enabled_ui(!self.busy(), |ui| {
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.choose_source(ui, l);
            });
            ui.add_space(8.);
            theme::card_frame(false).show(ui, |ui| {
                ui.set_width(ui.available_width());
                self.parameters(ui, l);
            });
            ui.add_space(8.);
            if ui
                .add_enabled(
                    self.current() && !self.busy(),
                    Button::new(l.tr(Msg::EnergyExport))
                        .min_size(egui::vec2(ui.available_width(), 32.)),
                )
                .clicked()
            {
                self.browse(ui, Picker::Export);
            }
            ui.weak(tr(
                l,
                "Includes the input CSV, checks and offline HTML.",
                "包含输入 CSV、复算结果及离线 HTML。",
                "Inclut CSV source, contrôles et HTML hors ligne.",
                "Enthält Eingabe-CSV, Prüfungen und Offline-HTML.",
                "Включає вхідний CSV, перевірки й офлайн-HTML.",
            ));
        });
        if let Some(path) = &self.saved {
            ui.colored_label(theme::emerald(), path.display().to_string());
            if ui.button(l.tr(Msg::EnergyCopypath)).clicked() {
                ui.ctx().copy_text(path.display().to_string());
            }
        }
    }
}
