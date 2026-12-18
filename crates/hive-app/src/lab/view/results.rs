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

#[allow(clippy::too_many_arguments)]
fn structure_diffraction(
    ui: &mut Ui,
    l: UiLang,
    plane: Option<&ReciprocalPlane>,
    height: f32,
    peak_cursor: &mut Option<usize>,
    cache: &mut cache::ViewCache,
    obs_key: cache::ObsKey,
    viewport: &mut viewport::Viewport2D,
) {
    ui.horizontal(|ui| {
        ui.set_min_height(ui.spacing().interact_size.y);
        ui.strong(l.tr(Msg::LabDiffraction));
        ui.label(RichText::new("S(k)").color(accent()).monospace());
        if !viewport.is_default() && ui.small_button(l.tr(Msg::LabReset)).clicked() {
            viewport.reset();
        }
    });
    if let Some(plane) = plane {
        plots::diffraction(ui, l, plane, height, peak_cursor, cache, obs_key, viewport);
        let peaks = cache.ensure_diffraction_data(obs_key, plane).top_peaks();
        ui.horizontal_wrapped(|ui| {
            ui.small(l.tr(Msg::LabPeaks));
            for peak in peaks {
                let (k_mag, d_spacing) =
                    plots::wavevector_metrics(peak.index[0], peak.index[1], plane.spacing);
                ui.small(format!(
                    "({},{}) S={:.2} |k|={} d={}",
                    peak.index[0],
                    peak.index[1],
                    peak.intensity,
                    num(Some(k_mag)),
                    num(d_spacing),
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
        if self.show_example {
            self.ensure_selected_replayed(ui.ctx());
        }
        let replay_key = self
            .last
            .as_ref()
            .and_then(|s| s.conditions.get(self.case))
            .filter(|_| self.show_example)
            .filter(|c| !self.is_default_example(c))
            .map(|c| self.active_replay_key(c));
        let replayed_obs = replay_key.and_then(|k| self.replay_cache.get_arc(k));
        let cond = self
            .last
            .as_ref()
            .and_then(|s| s.conditions.get(self.case))
            .filter(|_| self.show_example);
        let active_seed = cond.map(|c| self.active_condition_seed(c));
        let obs = match cond {
            Some(c) if replay_key.is_none() => Some(&c.example),
            Some(_) => replayed_obs.as_deref(),
            None => self.frame.as_deref(),
        };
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
        self.structure_header(ui, l, m, axis, cond, active_seed);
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
                &mut self.map_viewport,
            );
            structure_diffraction(
                &mut cols[1],
                l,
                obs.plane.as_ref(),
                height,
                &mut self.peak_cursor,
                &mut self.cache,
                obs_key,
                &mut self.diff_viewport,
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
        active_seed: Option<u64>,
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
                let seed = active_seed.unwrap_or(c.trials[0].seed);
                ui.label(format!(
                    "{} · {} {seed}",
                    num(c.value.map(f64::from)),
                    l.tr(Msg::LabSeed),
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
    viewport: &mut viewport::Viewport2D,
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
        if !viewport.is_default() && ui.small_button(l.tr(Msg::LabReset)).clicked() {
            viewport.reset();
        }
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
        viewport,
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
        let mut clicked_frame: Option<(usize, u64, usize)> = None;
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
                            let active_seed = self.active_condition_seed(c);
                            for t in &c.trials {
                                let selected = self.case == index && active_seed == t.seed;
                                let text = RichText::new(num(t.mean(self.metric))).monospace();
                                if ui.selectable_label(selected, text).clicked() {
                                    let last_sample = t.readings.len().saturating_sub(1);
                                    clicked_frame = Some((index, t.seed, last_sample));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some((case, seed, sample_idx)) = clicked_frame {
            self.select_study_frame(ui.ctx(), case, seed, sample_idx);
        }
    }

    fn results_actions(&mut self, ui: &mut Ui, l: UiLang, c: &Condition, dirty: bool) -> Action {
        let mut action = Action::Stay;
        let active_seed = self.active_condition_seed(c);
        ui.horizontal_wrapped(|ui| {
            if ui.button(l.tr(Msg::LabExample)).clicked() {
                let trial = self.active_trial(c);
                let sample_idx = self.active_sample_index(trial);
                self.select_study_frame(ui.ctx(), self.case, active_seed, sample_idx);
            }
            if ui
                .add_enabled(
                    !dirty && self.job.is_none(),
                    egui::Button::new(l.tr(Msg::LabApply)),
                )
                .clicked()
            {
                action = Action::Load(c.yaml.clone(), active_seed);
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

    fn results_samples_table(&mut self, ui: &mut Ui, l: UiLang, c: &Condition) {
        let mut clicked_frame: Option<(u64, usize)> = None;
        let (active_seed, active_sample, _) = self.active_selection(c);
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
                                let selected = active_seed == t.seed && active_sample == i;
                                let text = RichText::new(num(self.metric.value(&t.readings[i])))
                                    .monospace();
                                if ui.selectable_label(selected, text).clicked() {
                                    clicked_frame = Some((t.seed, i));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some((seed, sample_idx)) = clicked_frame {
            self.select_study_frame(ui.ctx(), self.case, seed, sample_idx);
        }
    }
}

#[cfg(test)]
mod tests;
