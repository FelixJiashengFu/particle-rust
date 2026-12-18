use super::super::{reading::Estimate, study::Condition};
use super::*;
use crate::ui::glass;
use egui::{vec2, ComboBox, Grid, ScrollArea, Stroke};
use hive_analytics::{
    local::{LocalMap, ShellStats},
    scattering::ReciprocalPlane,
};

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
            let resp = ui.add(
                egui::Label::new(RichText::new(label).size(12.).color(text_secondary())).truncate(),
            );
            crate::ui::glass::accessible_popover_text(ui, &resp, label);
            ui.label(RichText::new(value).strong().size(19.).color(color));
        });
}

fn live_amber_notice(ui: &mut Ui, text: &str) {
    glass::a11y_live_region(&ui.colored_label(amber(), text), false, text);
}

fn uncertainty(s: Option<Estimate>) -> String {
    s.map_or_else(
        || "—".into(),
        |v| format!("{} ± {}", num(Some(v.mean)), num(v.sem)),
    )
}

fn structure_stats(ui: &mut Ui, l: UiLang, s: &ShellStats) {
    let mismatch = s
        .mismatches
        .and_then(|n| (s.centers > 0).then(|| 100. * n as f64 / s.centers as f64));
    let (fourth_msg, fourth_val) = if s.angle_rms_deg.is_some() {
        (Msg::LabAngleError, s.angle_rms_deg)
    } else {
        (Msg::LabSpread, s.distance_sd)
    };
    let tiles = [
        (Msg::LabCoord, num(Some(s.mean_coordination)), emerald()),
        (Msg::LabMismatch, num(mismatch), amber()),
        (Msg::LabDistance, num(s.mean_distance), strong()),
        (fourth_msg, num(fourth_val), accent()),
    ];
    ui.columns(4, |cols| {
        for (col, (msg, val, color)) in cols.iter_mut().zip(tiles) {
            stat_tile(col, l.tr(msg), val, color);
        }
    });
}

fn structure_diffraction(
    ui: &mut Ui,
    l: UiLang,
    plane: Option<&ReciprocalPlane>,
    height: f32,
    peak_cursor: &mut Option<usize>,
    cache: &mut cache::ViewCache,
    obs_key: cache::ObsKey,
) {
    ui.horizontal(|ui| {
        ui.set_min_height(ui.spacing().interact_size.y);
        ui.strong(l.tr(Msg::LabDiffraction));
        ui.label(RichText::new("S(k)").color(accent()).monospace());
    });
    if let Some(plane) = plane {
        plots::diffraction(ui, l, plane, height, peak_cursor, cache, obs_key);
        let peaks = cache.ensure_diffraction_data(obs_key, plane).top_peaks();
        ui.horizontal_wrapped(|ui| {
            ui.small(l.tr(Msg::LabPeaks));
            for peak in peaks {
                ui.small(format!(
                    "({},{}) {:.2}",
                    peak.index[0], peak.index[1], peak.intensity
                ));
            }
        });
    } else {
        ui.label(l.tr(Msg::LabNoPbc));
    }
}

impl Laboratory {
    pub(super) fn structure(&mut self, ui: &mut Ui, l: UiLang) {
        self.sync_cursors();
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
        let axes = obs
            .plane
            .as_ref()
            .map_or(if m.is_3d { self.plan.axes } else { [0, 1] }, |v| v.axes);
        let axis = match axes {
            [0, 2] => "XZ",
            [1, 2] => "YZ",
            _ => "XY",
        };
        self.structure_header(ui, l, m, axis, cond);
        ui.add_space(8.);
        structure_stats(ui, l, &m.stats);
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
            structure_real_space(
                &mut cols[0],
                l,
                m,
                axes,
                &colors,
                height,
                &mut self.mode,
                &mut self.ruler,
                &mut self.map_cursor,
                &mut self.cache,
                obs_key,
            );
            structure_diffraction(
                &mut cols[1],
                l,
                obs.plane.as_ref(),
                height,
                &mut self.peak_cursor,
                &mut self.cache,
                obs_key,
            );
        });
        ui.add_space(5.);
        structure_footer(ui, l, m, &mut self.ruler);
    }

    fn structure_header(
        &self,
        ui: &mut Ui,
        l: UiLang,
        m: &LocalMap,
        axis: &str,
        cond: Option<&Condition>,
    ) {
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
                    "{} · N = {} · {} {} · r < {}",
                    axis,
                    m.sites.len(),
                    l.tr(Msg::Step),
                    m.step,
                    num(Some(m.probe.cutoff as f64))
                ))
                .monospace()
                .size(12.),
            );
            if let Some(c) = cond {
                ui.label(format!(
                    "{} · {} {}",
                    num(c.value.map(f64::from)),
                    l.tr(Msg::LabSeed),
                    c.trials[0].seed
                ));
            }
            if self.analysis_changed || self.model_changed {
                live_amber_notice(ui, l.tr(Msg::LabChanged));
            }
            if cond.is_some() && self.model_changed {
                live_amber_notice(ui, l.tr(Msg::LabModelOverride));
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn structure_real_space(
    ui: &mut Ui,
    l: UiLang,
    m: &LocalMap,
    axes: [usize; 2],
    colors: &[Color32],
    height: f32,
    mode: &mut Paint,
    ruler: &mut ruler::Ruler,
    cursor: &mut Option<usize>,
    cache: &mut cache::ViewCache,
    obs_key: cache::ObsKey,
) {
    ui.horizontal(|ui| {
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
        let current = labels.iter().find(|(v, _)| *v == *mode).unwrap().1;
        let r = ComboBox::from_id_salt("map-paint")
            .selected_text(l.tr(current))
            .show_ui(ui, |ui| {
                for (value, key) in labels {
                    ui.selectable_value(mode, value, l.tr(key));
                }
            })
            .response;
        glass::a11y_name(&r, l.tr(Msg::LabMode));
    });
    plots::MapView {
        lang: l,
        map: m,
        axes,
        colors,
        mode: *mode,
        ruler,
        cursor,
        cache,
        obs_key,
    }
    .draw(ui, height);
    if matches!(*mode, Paint::Displacement | Paint::Nonaffinity) && !plots::has_paint_data(m, *mode)
    {
        live_amber_notice(ui, l.tr(Msg::LabNoReference));
    }
    ui.horizontal_wrapped(|ui| {
        for (name, c) in m.species.iter().zip(colors) {
            ui.colored_label(*c, "●");
            ui.small(name);
        }
        if *mode == Paint::Species && m.probe.target.is_some() {
            ui.colored_label(rose(), "○");
            ui.small(format!(
                "{} ≠ {}",
                l.tr(Msg::LabCoord),
                m.probe.target.unwrap_or_default()
            ));
        }
    });
}

fn structure_footer(ui: &mut Ui, l: UiLang, m: &LocalMap, ruler: &mut ruler::Ruler) {
    let s = &m.stats;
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
        if let Some(site) = ruler.0.last().and_then(|&i| m.sites.get(i)) {
            ruler.show(ui, m, l);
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

impl Laboratory {
    pub(super) fn results(&mut self, ui: &mut Ui, l: UiLang, dirty: bool) -> Action {
        let Some(study) = self.last.clone() else {
            ui.add_space(22.);
            ui.heading(l.tr(Msg::LabCurve));
            ui.label(l.tr(Msg::LabEmpty));
            ui.add_space(22.);
            self.structure(ui, l);
            return Action::Stay;
        };
        self.results_header(ui, l, &study);
        ui.add_space(5.);
        let prev = self.case;
        plots::response(ui, l, &study, self.metric, &mut self.case);
        ui.add_space(8.);
        self.results_summary_table(ui, l, &study);
        if self.case != prev {
            self.clear_selection();
        }
        ui.add_space(12.);
        let c = &study.conditions[self.case];
        let action = self.results_actions(ui, l, c, dirty);
        ui.add_space(7.);
        self.results_samples_table(ui, l, c);
        action
    }

    fn results_header(&mut self, ui: &mut Ui, l: UiLang, study: &Arc<Study>) {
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
            let text = format!(
                "{}  ·  {} {:.3}%",
                l.tr(Msg::LabShellWarning),
                l.tr(Msg::LabMismatch).trim_end_matches([' ', '%']),
                peak
            );
            live_amber_notice(ui, &text);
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
    }

    fn results_summary_table(&mut self, ui: &mut Ui, l: UiLang, study: &Study) {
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
                            ui.monospace(uncertainty(
                                c.paired(study.baseline_condition(), self.metric),
                            ));
                            for t in &c.trials {
                                ui.monospace(num(t.mean(self.metric)));
                            }
                            ui.end_row();
                        }
                    });
            });
    }

    fn results_actions(&mut self, ui: &mut Ui, l: UiLang, c: &Condition, dirty: bool) -> Action {
        let mut action = Action::Stay;
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::LabExample)).clicked() {
                self.show_example = true;
                self.model_changed = false;
                self.analysis_changed = false;
                self.scan = false;
                self.clear_selection();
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
            let note = l.tr(if dirty {
                Msg::LabDirty
            } else {
                Msg::LabRebuild
            });
            let resp = ui.small(note);
            if dirty {
                glass::a11y_live_region(&resp, false, note);
            }
        });
        action
    }

    fn results_samples_table(&self, ui: &mut Ui, l: UiLang, c: &Condition) {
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
                        ui.strong(l.tr(Msg::Step));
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_covers_all_metrics_and_uncertainty_formats_estimates() {
        let labels: Vec<_> = Metric::ALL
            .iter()
            .map(|&m| UiLang::En.tr(caption(m)))
            .collect();
        assert_eq!(labels.len(), Metric::ALL.len());
        assert!(labels.iter().all(|s| !s.is_empty()));

        assert_eq!(uncertainty(None), "—");
        assert_eq!(
            uncertainty(Some(Estimate {
                mean: 3.0,
                sem: None,
                seeds: 1,
                valid_seeds: 1,
                total_seeds: 1,
                valid_frames: 1,
                total_frames: 1,
            })),
            "3 ± —"
        );
        assert_eq!(
            uncertainty(Some(Estimate {
                mean: 1.5,
                sem: Some(0.25),
                seeds: 2,
                valid_seeds: 2,
                total_seeds: 2,
                valid_frames: 2,
                total_frames: 2,
            })),
            "1.5 ± 0.25"
        );
    }

    #[test]
    fn headless_structure_and_results_render_empty_and_populated_states() {
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, None, 42);
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let run_results = |lab: &mut Laboratory, dirty: bool| {
            let mut action = Action::Stay;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1024., 768.),
                )),
                ..Default::default()
            };
            let mut out = ctx.run_ui(input, |ui| {
                egui::CentralPanel::no_frame().show(ui, |ui| {
                    action = lab.results(ui, UiLang::En, dirty);
                });
            });
            out.textures_delta.clear();
            (action, out)
        };

        // Empty study state falls back cleanly without panicking.
        let (action, out) = run_results(&mut lab, false);
        assert!(matches!(action, Action::Stay));
        let empty_label = UiLang::En.tr(Msg::LabEmpty);
        assert!(out
            .platform_output
            .accesskit_update
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .any(|(_, n)| n.label() == Some(empty_label) || n.value() == Some(empty_label)));

        // Populate frame + study and render both structure (with ruler pick) and results.
        lab.plan.steps = 4;
        lab.plan.discard = 2;
        lab.plan.samples = 2;
        lab.plan.order = 5;
        lab.points = 2;
        lab.seeds = "13,27".into();
        let Output::Frame(frame) =
            worker::preview(&lab.cfg, &lab.plan, 42, 0, &|_, _| true).unwrap()
        else {
            panic!("expected frame")
        };
        let p = lab.scan_plan().unwrap();
        let Output::Run(study) =
            worker::experiment(&lab.cfg, p, Default::default(), &|_, _| true).unwrap()
        else {
            panic!("expected study")
        };
        lab.frame = Some(frame);
        lab.last = Some(study);
        lab.ruler.pick(Some(0));

        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1024., 768.),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                lab.structure(ui, UiLang::En);
            });
        });
        out.textures_delta.clear();

        let (_, out) = run_results(&mut lab, true);
        let dirty_hint = UiLang::En.tr(Msg::LabDirty);
        assert!(out
            .platform_output
            .accesskit_update
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .any(|(_, n)| n.label() == Some(dirty_hint) || n.value() == Some(dirty_hint)));
    }
}
