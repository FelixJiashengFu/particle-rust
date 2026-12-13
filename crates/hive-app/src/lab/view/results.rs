use super::super::reading::Estimate;
use super::*;
use crate::ui::glass;
use egui::{vec2, ComboBox, Grid, ScrollArea, Stroke};

fn caption(m: Metric) -> Msg {
    match m {
        Metric::Coordination => Msg::LabCoord,
        Metric::MismatchPercent => Msg::LabMismatch,
        Metric::Distance => Msg::LabDistance,
        Metric::DistanceSd => Msg::LabSpread,
        Metric::AngleRms => Msg::LabAngleError,
        Metric::ShiftRms => Msg::LabShift,
        Metric::D2Min => Msg::LabResidual,
        Metric::Temperature => Msg::Temperature,
        Metric::EnergyPerSite => Msg::LabEnergy,
    }
}

fn stat_tile(ui: &mut Ui, label: &str, value: String, color: Color32) {
    egui::Frame::new()
        .fill(wash(12))
        .corner_radius(10)
        .inner_margin(11)
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.add(
                egui::Label::new(RichText::new(label).size(12.).color(text_secondary())).truncate(),
            )
            .on_hover_text(label);
            ui.label(RichText::new(value).strong().size(19.).color(color));
        });
}
fn uncertainty(s: Option<Estimate>) -> String {
    s.map_or_else(
        || "—".into(),
        |v| format!("{} ± {}", num(Some(v.mean)), num(v.sem)),
    )
}

impl Laboratory {
    pub(super) fn structure(&mut self, ui: &mut Ui, l: UiLang) {
        let cond = self
            .last
            .as_ref()
            .and_then(|s| s.conditions.get(self.case))
            .filter(|_| self.show_example);
        let obs = cond.map(|c| &c.example).or(self.frame.as_deref());
        let Some(obs) = obs else {
            if self.job.is_some() {
                ui.spinner();
            }
            return;
        };
        let m = &obs.map;
        let s = &m.stats;
        let axes = obs
            .plane
            .as_ref()
            .map_or(if m.is_3d { self.plan.axes } else { [0, 1] }, |v| v.axes);
        let axis = match axes {
            [0, 2] => "XZ",
            [1, 2] => "YZ",
            _ => "XY",
        };
        ui.horizontal_wrapped(|ui| {
            let label = if cond.is_some() {
                Msg::LabExample
            } else if self.captured {
                Msg::LabCurrent
            } else {
                Msg::LabReference
            };
            pill_badge(ui, l.tr(label), emerald(), emerald_dim());
            ui.label(
                RichText::new(format!(
                    "{} · N = {} · step {} · r < {}",
                    axis,
                    m.sites.len(),
                    m.step,
                    num(Some(m.probe.cutoff as f64))
                ))
                .monospace()
                .size(12.),
            );
            if let Some(c) = cond {
                ui.label(format!(
                    "{} · seed {}",
                    num(c.value.map(f64::from)),
                    c.trials[0].seed
                ));
            }
            if self.analysis_changed || self.model_changed {
                ui.colored_label(amber(), l.tr(Msg::LabChanged));
            }
            if cond.is_some() && self.model_changed {
                ui.colored_label(amber(), l.tr(Msg::LabModelOverride));
            }
        });
        ui.add_space(8.);
        ui.columns(4, |cols| {
            stat_tile(
                &mut cols[0],
                l.tr(Msg::LabCoord),
                num(Some(s.mean_coordination)),
                emerald(),
            );
            stat_tile(
                &mut cols[1],
                l.tr(Msg::LabMismatch),
                num(s.mismatches.map(|n| 100. * n as f64 / s.centers as f64)),
                amber(),
            );
            stat_tile(
                &mut cols[2],
                l.tr(Msg::LabDistance),
                num(s.mean_distance),
                strong(),
            );
            if s.angle_rms_deg.is_some() {
                stat_tile(
                    &mut cols[3],
                    l.tr(Msg::LabAngleError),
                    num(s.angle_rms_deg),
                    accent(),
                );
            } else {
                stat_tile(
                    &mut cols[3],
                    l.tr(Msg::LabSpread),
                    num(s.distance_sd),
                    accent(),
                );
            }
        });
        ui.add_space(8.);
        let colors: Vec<_> = self
            .cfg
            .particles
            .iter()
            .map(|sp| {
                let [r, g, b, _] = sp.def.color_rgba();
                Color32::from_rgb((255. * r) as u8, (255. * g) as u8, (255. * b) as u8)
            })
            .collect();
        let height = (ui.available_width() * 0.4).clamp(220., 430.);
        let obs_key = cache::ObsKey::new(self.obs_version, obs, self.show_example, self.case);
        ui.columns(2, |cols| {
            let left = &mut cols[0];
            left.horizontal(|ui| {
                ui.strong(l.tr(Msg::LabReal));
                let labels = [
                    (Paint::Species, Msg::Species),
                    (
                        Paint::Coordination,
                        if m.probe.target.is_some() {
                            Msg::LabLocalDeficit
                        } else {
                            Msg::LabCoord
                        },
                    ),
                    (Paint::Displacement, Msg::LabLocalShift),
                    (Paint::Nonaffinity, Msg::LabResidual),
                ];
                let current = labels.iter().find(|(v, _)| *v == self.mode).unwrap().1;
                let r = ComboBox::from_id_salt("map-paint")
                    .selected_text(l.tr(current))
                    .show_ui(ui, |ui| {
                        for (value, key) in labels {
                            ui.selectable_value(&mut self.mode, value, l.tr(key));
                        }
                    })
                    .response;
                glass::a11y_name(&r, l.tr(Msg::LabMode));
            });
            plots::MapView {
                map: m,
                axes,
                colors: &colors,
                mode: self.mode,
                ruler: &mut self.ruler,
                cache: &mut self.cache,
                obs_key,
            }
            .draw(left, height);
            left.horizontal_wrapped(|ui| {
                for (name, c) in m.species.iter().zip(&colors) {
                    ui.colored_label(*c, "●");
                    ui.small(name);
                }
                if self.mode == Paint::Species && m.probe.target.is_some() {
                    ui.colored_label(rose(), "○");
                    ui.small(format!(
                        "{} ≠ {}",
                        l.tr(Msg::LabCoord),
                        m.probe.target.unwrap_or_default()
                    ));
                }
            });
            let right = &mut cols[1];
            right.horizontal(|ui| {
                ui.set_min_height(ui.spacing().interact_size.y);
                ui.strong(l.tr(Msg::LabDiffraction));
                ui.label(RichText::new("S(k)").color(accent()).monospace());
            });
            if let Some(plane) = &obs.plane {
                plots::diffraction(right, plane, height, &mut self.cache, obs_key);
                let peaks = self
                    .cache
                    .ensure_diffraction_data(obs_key, plane)
                    .top_peaks();
                right.horizontal_wrapped(|ui| {
                    ui.small(l.tr(Msg::LabPeaks));
                    for peak in peaks {
                        ui.small(format!(
                            "({},{}) {:.2}",
                            peak.index[0], peak.index[1], peak.intensity
                        ));
                    }
                });
            } else {
                right.label(l.tr(Msg::LabNoPbc));
            }
        });
        ui.add_space(5.);
        card_frame(false).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.strong(l.tr(Msg::LabDegree));
                for (z, &count) in s.histogram.iter().enumerate().filter(|(_, n)| **n != 0) {
                    pill_badge(ui, &format!("z = {z}   × {count}"), accent(), accent_dim());
                }
                ui.label(format!(
                    "{}  {}/{}",
                    l.tr(Msg::LabFitted),
                    s.fitted,
                    s.centers
                ));
                ui.label(format!("D²min  {}", num(s.mean_d2_min)));
            });
            ui.separator();
            if let Some(site) = self.ruler.0.last().and_then(|&i| m.sites.get(i)) {
                self.ruler.show(ui, m, l);
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("#{}  {}", site.id, m.species[site.kind as usize]));
                    ui.monospace(format!(
                        "({:.3}, {:.3}, {:.3})",
                        site.position[0], site.position[1], site.position[2]
                    ));
                    ui.label(format!(
                        "z = {}     D²min = {}     det F − 1 = {}     |Δr| = {}",
                        num(site.neighbors.as_ref().map(|v| v.len() as f64)),
                        num(site.d2_min),
                        num(site.dilation),
                        num(site.shift)
                    ));
                    ui.label(format!(
                        "{}  {}",
                        l.tr(Msg::LabLost),
                        num(site.lost.map(|v| v as f64))
                    ));
                });
            } else {
                ui.weak(l.tr(Msg::LabFocus));
            }
        });
    }
}

impl Laboratory {
    pub(super) fn results(&mut self, ui: &mut Ui, l: UiLang, dirty: bool) -> Action {
        let mut action = Action::Stay;
        let Some(study) = self.last.clone() else {
            ui.add_space(22.);
            ui.heading(l.tr(Msg::LabCurve));
            ui.label(l.tr(Msg::LabEmpty));
            ui.add_space(22.);
            self.structure(ui, l);
            return action;
        };
        ui.horizontal_wrapped(|ui| {
            pill_badge(ui, l.tr(Msg::LabResults), emerald(), emerald_dim());
            ui.strong(&study.name);
            ui.small(format!(
                "{} × {} × {}  ·  {} {}",
                study.conditions.len(),
                study.plan.seeds.len(),
                study.plan.samples,
                l.tr(Msg::LabDuration),
                study.plan.steps
            ));
        });
        if let Some(peak) = study.peak_mismatch() {
            ui.colored_label(
                amber(),
                format!(
                    "{}  ·  {} {:.3}%",
                    l.tr(Msg::LabShellWarning),
                    l.tr(Msg::LabMismatch).trim_end_matches([' ', '%']),
                    peak
                ),
            );
        }
        ui.add_space(6.);
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new(
                    study
                        .plan
                        .parameter
                        .as_deref()
                        .unwrap_or(l.tr(Msg::LabSingle)),
                )
                .monospace()
                .color(accent()),
            );
            let r = ComboBox::from_id_salt("scan-metric")
                .width(160.)
                .selected_text(l.tr(caption(self.metric)))
                .show_ui(ui, |ui| {
                    for m in Metric::ALL {
                        ui.selectable_value(&mut self.metric, m, l.tr(caption(m)));
                    }
                })
                .response;
            glass::a11y_name(&r, l.tr(Msg::LabCurve));
            if ui
                .add_enabled(
                    self.job.is_none(),
                    egui::Button::new(l.tr(Msg::LabExport))
                        .fill(accent_dim())
                        .stroke(Stroke::new(1., accent())),
                )
                .clicked()
            {
                if let Err(e) = self.save(ui, Some(study.clone())) {
                    self.error = Some(e.to_string());
                }
            }
        });
        ui.add_space(5.);
        let prev = self.case;
        plots::response(ui, &study, self.metric, &mut self.case);
        ui.add_space(8.);
        ScrollArea::horizontal()
            .id_salt("lab-results-scroll")
            .show(ui, |ui| {
                Grid::new("lab-results")
                    .striped(true)
                    .spacing(vec2(24., 9.))
                    .min_col_width(88.)
                    .show(ui, |ui| {
                        ui.strong(l.tr(Msg::LabVariable));
                        ui.strong(l.tr(Msg::LabMeans));
                        ui.strong(l.tr(Msg::LabDelta));
                        for seed in &study.plan.seeds {
                            ui.strong(format!("{} {seed}", l.tr(Msg::LabSeed)));
                        }
                        ui.end_row();
                        for (index, c) in study.conditions.iter().enumerate() {
                            let label = c
                                .value
                                .map_or_else(|| l.tr(Msg::LabSingle).to_owned(), |x| x.to_string());
                            ui.selectable_value(&mut self.case, index, label);
                            ui.monospace(uncertainty(c.stats(self.metric)));
                            ui.monospace(uncertainty(c.paired(&study.conditions[0], self.metric)));
                            for t in &c.trials {
                                ui.monospace(num(t.mean(self.metric)));
                            }
                            ui.end_row();
                        }
                    });
            });
        if self.case != prev {
            self.ruler.0.clear();
        }
        ui.add_space(12.);
        let c = &study.conditions[self.case];
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::LabExample)).clicked() {
                self.show_example = true;
                self.model_changed = false;
                self.analysis_changed = false;
                self.scan = false;
                self.ruler.0.clear();
            }
            if ui
                .add_enabled(
                    !dirty && self.job.is_none(),
                    egui::Button::new(l.tr(Msg::LabApply)),
                )
                .clicked()
            {
                action = Action::Load(c.yaml.clone(), c.trials[0].seed);
            }
            ui.small(l.tr(if dirty {
                Msg::LabDirty
            } else {
                Msg::LabRebuild
            }));
        });
        ui.add_space(7.);
        ui.separator();
        ui.label(RichText::new(l.tr(Msg::LabSamples)).strong());
        ScrollArea::horizontal()
            .id_salt("lab-samples-scroll")
            .show(ui, |ui| {
                Grid::new("lab-samples")
                    .striped(true)
                    .spacing(vec2(24., 7.))
                    .min_col_width(88.)
                    .show(ui, |ui| {
                        ui.strong("step");
                        ui.strong("t");
                        for t in &c.trials {
                            ui.strong(format!("{} {}", l.tr(Msg::LabSeed), t.seed));
                        }
                        ui.end_row();
                        for (i, f) in c.trials[0].readings.iter().enumerate() {
                            ui.monospace(f.step.to_string());
                            ui.monospace(num(Some(f.time)));
                            for t in &c.trials {
                                ui.monospace(num(self.metric.value(&t.readings[i])));
                            }
                            ui.end_row();
                        }
                    });
            });
        action
    }
}
