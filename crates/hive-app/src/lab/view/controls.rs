use super::*;
use crate::ui::glass;
use egui::{vec2, ComboBox, DragValue, Slider};

fn species_choice(
    ui: &mut Ui,
    id: &str,
    label: &str,
    names: &[String],
    value: &mut Option<usize>,
    all: &str,
) -> bool {
    let prev = *value;
    ui.horizontal(|ui| {
        let name = ui.label(label);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let text = value.and_then(|i| names.get(i)).map_or(all, String::as_str);
            let response = ComboBox::from_id_salt(id)
                .width(118.)
                .selected_text(text)
                .show_ui(ui, |ui| {
                    ui.selectable_value(value, None, all);
                    for (i, n) in names.iter().enumerate() {
                        ui.selectable_value(value, Some(i), n);
                    }
                })
                .response;
            response.labelled_by(name.id);
        });
    });
    *value != prev
}

fn wide(ui: &mut Ui, label: &str, primary: bool) -> bool {
    let mut button = egui::Button::new(RichText::new(label).size(13.).strong()).corner_radius(9.);
    if primary {
        button = button
            .fill(accent_dim())
            .stroke(egui::Stroke::new(1., accent()));
    }
    ui.add_sized(vec2(ui.available_width(), 31.), button)
        .clicked()
}

impl Laboratory {
    pub(super) fn choose(&mut self, ui: &mut Ui, l: UiLang) {
        let title = self.title(l);
        let mut change = None;
        let r = ComboBox::from_id_salt("lab-model")
            .width(ui.available_width())
            .selected_text(title)
            .show_ui(ui, |ui| {
                for preset in builtin_presets()
                    .iter()
                    .filter(|p| p.id != "10_benchmark_100k")
                {
                    let title = preset_text(l, preset.id, preset.name, preset.summary).0;
                    if ui
                        .selectable_label(self.id.as_deref() == Some(preset.id), title)
                        .clicked()
                    {
                        change = Some(preset);
                    }
                }
            })
            .response;
        glass::a11y_name(&r, l.tr(Msg::LabChoose));
        if let Some(p) = change {
            match parse_yaml_config(p.yaml) {
                Ok(cfg) => {
                    *self = Self::new(cfg, Some(p.id.to_string()), None, self.seed);
                    self.preview(ui.ctx(), l);
                }
                Err(e) => self.error = Some(e.to_string()),
            }
        }
    }

    fn cell_controls(&mut self, ui: &mut Ui, l: UiLang) {
        if !self.can_edit_crystal() {
            return;
        }
        let old = self.edit.clone();
        let axes = if self.cfg.simulation.three_dimensions {
            3
        } else {
            2
        };
        let edit = &mut self.edit;
        ui.label(l.tr(Msg::LabTiles));
        ui.horizontal(|ui| {
            for (i, axis) in ["X", "Y", "Z"].iter().take(axes).enumerate() {
                let r = ui.add(
                    DragValue::new(&mut edit.tiles[i])
                        .range(1..=12)
                        .prefix(format!("{axis} ")),
                );
                glass::a11y_name(&r, format!("{} {axis}", l.tr(Msg::LabTiles)));
            }
        });
        ui.label(l.tr(Msg::LabStrain));
        ui.horizontal(|ui| {
            for (i, axis) in ["X", "Y", "Z"].iter().take(axes).enumerate() {
                let r = ui.add(
                    DragValue::new(&mut edit.strain_percent[i])
                        .range(-15.0..=15.0)
                        .speed(0.1)
                        .prefix(format!("{axis} ")),
                );
                glass::a11y_name(&r, format!("{} {axis}", l.tr(Msg::LabStrain)));
            }
        });
        labeled_row(ui, l.tr(Msg::LabCount), |ui, id| {
            ui.add(DragValue::new(&mut edit.edits).range(0..=4095))
                .labelled_by(id)
        });
        let names = self.cfg.species_names();
        if edit.edits > 0 {
            let from = edit.from.get_or_insert_with(|| names[0].clone());
            ui.horizontal(|ui| {
                let hdr = ui.label(l.tr(Msg::LabSource));
                ComboBox::from_id_salt("edit-from")
                    .width(110.)
                    .selected_text(from.as_str())
                    .show_ui(ui, |ui| {
                        for s in &names {
                            ui.selectable_value(from, s.clone(), s);
                        }
                    })
                    .response
                    .labelled_by(hdr.id);
            });
            if edit.to.as_ref() == Some(from) {
                edit.to = None;
            }
            let eligible: Vec<_> = names.iter().filter(|s| *s != from).cloned().collect();
            let mut to = eligible.iter().position(|s| Some(s) == edit.to.as_ref());
            species_choice(
                ui,
                "edit-to",
                l.tr(Msg::LabReplace),
                &eligible,
                &mut to,
                l.tr(Msg::LabVacancy),
            );
            edit.to = to.map(|i| eligible[i].clone());
            labeled_row(ui, l.tr(Msg::LabRandom), |ui, id| {
                ui.add(DragValue::new(&mut edit.seed)).labelled_by(id)
            });
        }
        self.model_changed |= self.edit != old;
    }

    fn probe_controls(&mut self, ui: &mut Ui, l: UiLang) {
        let names = self.cfg.species_names();
        let probe = &mut self.plan.probe;
        let prev = *probe;
        let all = l.tr(Msg::All);
        species_choice(
            ui,
            "centre",
            l.tr(Msg::LabCenter),
            &names,
            &mut probe.center,
            all,
        );
        species_choice(
            ui,
            "neighbour",
            l.tr(Msg::LabNeighbor),
            &names,
            &mut probe.neighbor,
            all,
        );
        labeled_row(ui, l.tr(Msg::LabCutoff), |ui, id| {
            ui.add(
                DragValue::new(&mut probe.cutoff)
                    .range(0.001..=10000.)
                    .speed(0.01),
            )
            .labelled_by(id)
        });
        let mut z = probe.target.unwrap_or_default();
        labeled_row(ui, l.tr(Msg::LabTarget), |ui, id| {
            ui.add(DragValue::new(&mut z).range(0..=96)).labelled_by(id)
        });
        probe.target = (z > 0).then_some(z);
        let mut angle = probe.angle_deg.unwrap_or_default();
        labeled_row(ui, l.tr(Msg::LabAngle), |ui, id| {
            ui.add(DragValue::new(&mut angle).range(0.0..=180.).speed(0.5))
                .labelled_by(id)
        });
        probe.angle_deg = (angle > 0.).then_some(angle);
        self.analysis_changed |= prev != *probe;
        if self.cfg.simulation.three_dimensions {
            ui.horizontal_wrapped(|ui| {
                ui.label(l.tr(Msg::LabPlane));
                for (name, axes) in [("XY", [0, 1]), ("XZ", [0, 2]), ("YZ", [1, 2])] {
                    self.analysis_changed |= ui
                        .selectable_value(&mut self.plan.axes, axes, name)
                        .changed();
                }
            });
        }
        if self.cfg.simulation.boundary == hive_core::BoundaryMode::Periodic {
            self.analysis_changed |= species_choice(
                ui,
                "section-atom",
                l.tr(Msg::LabDiffraction),
                &names,
                &mut self.plan.scatter_species,
                all,
            );
            self.analysis_changed |= ui
                .add(Slider::new(&mut self.plan.order, 4..=48).text("± h, k"))
                .changed();
        }
    }
}

impl Laboratory {
    fn scan_controls(&mut self, ui: &mut Ui, l: UiLang) {
        section_header(ui, l.tr(Msg::LabVariable));
        let specs = &self.cfg.live_params;
        let prev = self.variable;
        let selected = self.variable.map_or(l.tr(Msg::LabSingle), |i| {
            specs[i].path.trim_start_matches("interactions.")
        });
        let combo = ComboBox::from_id_salt("sweep-param")
            .width(ui.available_width())
            .selected_text(selected)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.variable, None, l.tr(Msg::LabSingle));
                for (i, s) in specs.iter().enumerate() {
                    ui.selectable_value(
                        &mut self.variable,
                        Some(i),
                        s.path.trim_start_matches("interactions."),
                    );
                }
            })
            .response;
        glass::a11y_name(&combo, l.tr(Msg::LabVariable));
        if let Some(i) = self.variable {
            let p = &specs[i];
            if prev != self.variable {
                self.range = [p.min, p.max];
            }
            ui.horizontal(|ui| {
                let t = ui.label(l.tr(Msg::LabRange));
                for x in &mut self.range {
                    ui.add(
                        DragValue::new(x)
                            .range(p.min..=p.max)
                            .speed((p.max - p.min) / 160.),
                    )
                    .labelled_by(t.id);
                }
            });
            ui.add(Slider::new(&mut self.points, 2..=9).text(l.tr(Msg::LabConditions)));
        }
        let r = ui.label(l.tr(Msg::LabReplicas));
        ui.add(egui::TextEdit::singleline(&mut self.seeds).desired_width(ui.available_width()))
            .labelled_by(r.id);
        let p = &mut self.plan;
        labeled_row(ui, l.tr(Msg::LabDuration), |ui, id| {
            ui.add(DragValue::new(&mut p.steps).range(1..=100000).speed(10.))
                .labelled_by(id)
        });
        p.discard = p.discard.min(p.steps - 1);
        labeled_row(ui, l.tr(Msg::LabDiscard), |ui, id| {
            ui.add(
                DragValue::new(&mut p.discard)
                    .range(0..=p.steps - 1)
                    .speed(10.),
            )
            .labelled_by(id)
        });
        let max = (p.steps - p.discard).min(64);
        p.samples = p.samples.min(max);
        labeled_row(ui, l.tr(Msg::LabSamples), |ui, id| {
            ui.add(DragValue::new(&mut p.samples).range(1..=max))
                .labelled_by(id)
        });
        if wide(ui, l.tr(Msg::LabRun), true) {
            self.launch(ui, Work::Study, l);
        }
        ui.small(l.tr(Msg::LabMeasured));
    }

    fn launch(&mut self, ui: &Ui, kind: Work, l: UiLang) {
        if let Err(e) = self.start(ui.ctx(), kind, l) {
            self.error = Some(e.to_string());
        }
    }

    pub(super) fn model_for_output(&self) -> Result<(String, u64)> {
        if self.show_example && !self.model_changed {
            let c = self
                .last
                .as_ref()
                .and_then(|study| study.conditions.get(self.case))
                .context("No selected condition")?;
            return Ok((c.yaml.clone(), c.trials[0].seed));
        }
        let cfg = self.prepared()?;
        let yaml = serialize_yaml_config(&cfg)?;
        ensure!(
            yaml.len() <= hive_core::MAX_YAML_BYTES,
            "YAML size limit exceeded"
        );
        Ok((yaml, self.seed))
    }

    pub(super) fn save(&mut self, ui: &Ui, study: Option<Arc<Study>>) -> Result<()> {
        let yaml = if study.is_none() {
            Some(self.model_for_output()?.0)
        } else {
            None
        };
        let job = Job::spawn(ui.ctx(), move |_| {
            if let Some(study) = study {
                let Some(handle) = pollster::block_on(rfd::AsyncFileDialog::new().pick_folder())
                else {
                    return Ok(Output::Saved(None));
                };
                let parent = handle.path().to_path_buf();
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_millis();
                let dir = parent.join(format!("Particle-Dance-lab-{now}"));
                super::super::export::write_study(&study, &dir)?;
                Ok(Output::Saved(Some(dir)))
            } else {
                let Some(handle) = pollster::block_on(
                    rfd::AsyncFileDialog::new()
                        .set_file_name("crystal.yml")
                        .add_filter("YAML", &["yml", "yaml"])
                        .save_file(),
                ) else {
                    return Ok(Output::Saved(None));
                };
                let path = handle.path().to_path_buf();
                std::fs::write(&path, yaml.context("Missing YAML")?)?;
                Ok(Output::Saved(Some(path)))
            }
        })?;
        self.error = None;
        self.status.clear();
        self.job = Some((Work::Save, job));
        Ok(())
    }

    pub(super) fn controls(&mut self, ui: &mut Ui, l: UiLang, dirty: bool) -> Action {
        let mut action = Action::Stay;
        ui.spacing_mut().item_spacing.y = 5.;
        ui.spacing_mut().slider_width = 105.;
        let was_idle = self.job.is_none();
        self.choose(ui, l);
        if was_idle && self.job.is_some() {
            return Action::Stay;
        }

        if self.scan {
            self.scan_controls(ui, l);
        } else {
            if self.can_edit_crystal() {
                section_header(ui, l.tr(Msg::LabEdit));
                self.cell_controls(ui, l);
            }
            labeled_row(ui, l.tr(Msg::LabSteps), |ui, id| {
                self.analysis_changed |= ui
                    .add(
                        DragValue::new(&mut self.preview_steps)
                            .range(0..=10000)
                            .speed(10.),
                    )
                    .labelled_by(id)
                    .changed();
            });
            labeled_row(ui, l.tr(Msg::LabSeed), |ui, id| {
                self.model_changed |= ui
                    .add(DragValue::new(&mut self.seed))
                    .labelled_by(id)
                    .changed();
            });
            if wide(ui, l.tr(Msg::LabPreview), true) {
                self.launch(ui, Work::Preview, l);
            }
            if self.live.is_some() && wide(ui, l.tr(Msg::LabCapture), false) {
                self.launch(ui, Work::Capture, l);
            }
        }
        ui.separator();
        egui::CollapsingHeader::new(RichText::new(l.tr(Msg::LabShell)).strong())
            .default_open(!self.scan)
            .show(ui, |ui| self.probe_controls(ui, l));
        if !self.scan {
            ui.separator();
            if wide(ui, l.tr(Msg::LabSaveYaml), false) {
                if let Err(e) = self.save(ui, None) {
                    self.error = Some(e.to_string());
                }
            }
            if ui
                .add_enabled_ui(!dirty, |ui| wide(ui, l.tr(Msg::LabApply), false))
                .inner
            {
                match self.model_for_output() {
                    Ok((y, seed)) => action = Action::Load(y, seed),
                    Err(e) => self.error = Some(e.to_string()),
                }
            }
            ui.small(l.tr(if dirty {
                Msg::LabDirty
            } else {
                Msg::LabRebuild
            }));
        }
        if ui.link(l.tr(Msg::LabReset)).clicked() {
            let scan = self.scan;
            let last = self.last.clone();
            *self = Self::new(self.cfg.clone(), self.id.clone(), self.live.clone(), 42);
            self.scan = scan;
            self.last = last;
            self.preview(ui.ctx(), l);
        }
        action
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_controls(ctx: &egui::Context, lab: &mut Laboratory, dirty: bool) -> Action {
        let mut action = Action::Stay;
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(340., 900.),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::no_frame().show(ui, |ui| {
                action = lab.controls(ui, UiLang::En, dirty);
            });
        });
        out.textures_delta.clear();
        action
    }

    #[test]
    fn scan_controls_clamp_discard_and_samples_and_cell_controls_init_species() {
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 42);
        let ctx = egui::Context::default();

        // Scan mode clamps discard < steps and samples <= (steps - discard).min(64).
        lab.scan = true;
        lab.plan.steps = 10;
        lab.plan.discard = 25;
        lab.plan.samples = 99;
        assert!(matches!(run_controls(&ctx, &mut lab, false), Action::Stay));
        assert_eq!(lab.plan.discard, 9);
        assert_eq!(lab.plan.samples, 1);

        // Structure mode initializes edit.from when edit.edits > 0 and clears matching edit.to.
        lab.scan = false;
        lab.edit.edits = 2;
        lab.edit.from = None;
        lab.edit.to = Some(lab.cfg.species_names()[0].clone());
        assert!(matches!(run_controls(&ctx, &mut lab, false), Action::Stay));
        assert_eq!(
            lab.edit.from.as_deref(),
            Some(lab.cfg.species_names()[0].as_str())
        );
        assert_eq!(lab.edit.to, None);
        assert!(lab.model_changed);
    }

    #[test]
    fn model_for_output_handles_prepared_and_missing_example_states() {
        let cfg = parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
        let mut lab = Laboratory::new(cfg, Some("21_graphene".into()), None, 77);

        let (yaml, seed) = lab.model_for_output().unwrap();
        assert_eq!(seed, 77);
        assert!(yaml.len() <= hive_core::MAX_YAML_BYTES);

        // When show_example is set without a backing study, model_for_output returns an error.
        lab.show_example = true;
        lab.model_changed = false;
        assert!(lab.model_for_output().is_err());

        // Overriding the model falls back to prepared() with lab.seed.
        lab.model_changed = true;
        let (_, seed) = lab.model_for_output().unwrap();
        assert_eq!(seed, 77);
    }
}
