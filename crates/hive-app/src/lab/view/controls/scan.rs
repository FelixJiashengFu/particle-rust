//! Parameter-scan and crystal-edit sweep controls for the Materials Lab.
use super::*;

impl Laboratory {
    fn sweep_axis_label(&self, l: UiLang, axis: &Option<SweepAxis>) -> String {
        match axis {
            None => l.tr(Msg::LabSingle).to_owned(),
            Some(SweepAxis::LiveParam(path)) => path.trim_start_matches("interactions.").to_owned(),
            Some(SweepAxis::StrainAxis(0)) => format!("{} X (%)", l.tr(Msg::LabStrain)),
            Some(SweepAxis::StrainAxis(1)) => format!("{} Y (%)", l.tr(Msg::LabStrain)),
            Some(SweepAxis::StrainAxis(2)) => format!("{} Z (%)", l.tr(Msg::LabStrain)),
            Some(SweepAxis::StrainAxis(i)) => format!("{} {i} (%)", l.tr(Msg::LabStrain)),
            Some(SweepAxis::IsotropicStrain) => format!("{} (XYZ %)", l.tr(Msg::LabStrain)),
            Some(SweepAxis::DefectCount) => l.tr(Msg::LabCount).to_owned(),
        }
    }

    pub(super) fn scan_controls(&mut self, ui: &mut Ui, l: UiLang) {
        section_header(ui, l.tr(Msg::LabVariable));
        let specs = self.cfg.live_params.clone();
        let can_crystal = self.can_edit_crystal();
        let is_3d = self.cfg.simulation.three_dimensions;
        let prev = self.sweep_axis.clone();
        let selected = self.sweep_axis_label(l, &self.sweep_axis);
        let combo = ComboBox::from_id_salt("sweep-param")
            .width(ui.available_width())
            .selected_text(selected)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.sweep_axis, None, l.tr(Msg::LabSingle));
                for s in &specs {
                    let axis = Some(SweepAxis::LiveParam(s.path.clone()));
                    let label = s.path.trim_start_matches("interactions.");
                    ui.selectable_value(&mut self.sweep_axis, axis, label);
                }
                if can_crystal {
                    let mut crystal_axes = vec![SweepAxis::StrainAxis(0), SweepAxis::StrainAxis(1)];
                    if is_3d {
                        crystal_axes.push(SweepAxis::StrainAxis(2));
                    }
                    crystal_axes.extend([SweepAxis::IsotropicStrain, SweepAxis::DefectCount]);
                    for axis in crystal_axes {
                        let opt = Some(axis);
                        let label = self.sweep_axis_label(l, &opt);
                        ui.selectable_value(&mut self.sweep_axis, opt, label);
                    }
                }
            })
            .response;
        glass::a11y_name(&combo, l.tr(Msg::LabVariable));
        if let Some(axis) = self.sweep_axis.clone() {
            let (lo, hi, speed, decimals) = match &axis {
                SweepAxis::LiveParam(path) => {
                    let p = specs.iter().find(|s| s.path == *path).unwrap_or(&specs[0]);
                    if prev != self.sweep_axis {
                        self.range = [p.min, p.max];
                    }
                    (p.min, p.max, (p.max - p.min) / 160., None)
                }
                SweepAxis::StrainAxis(_) | SweepAxis::IsotropicStrain => {
                    if prev != self.sweep_axis {
                        self.range = [-5.0, 5.0];
                    }
                    (-15.0, 15.0, 0.1, None)
                }
                SweepAxis::DefectCount => {
                    let max_d = self.cfg.simulation.count.saturating_sub(1).min(4095) as f32;
                    if prev != self.sweep_axis {
                        self.range = [0.0, 4.0_f32.min(max_d)];
                    }
                    (0.0, max_d, 1.0, Some(0))
                }
            };
            ui.horizontal(|ui| {
                let t = ui.label(l.tr(Msg::LabRange));
                for (x, bound) in self.range.iter_mut().zip([Msg::StatMin, Msg::StatMax]) {
                    let mut dv = DragValue::new(x).range(lo..=hi).speed(speed);
                    if let Some(d) = decimals {
                        dv = dv.fixed_decimals(d);
                    }
                    let r = ui.add(dv).labelled_by(t.id);
                    glass::a11y_name(&r, format!("{} {}", l.tr(Msg::LabRange), l.tr(bound)));
                }
            });
            ui.add(Slider::new(&mut self.points, 2..=9).text(l.tr(Msg::LabConditions)));
            if matches!(axis, SweepAxis::DefectCount) && can_crystal {
                self.scan_defect_controls(ui, l);
            }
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

    fn scan_defect_controls(&mut self, ui: &mut Ui, l: UiLang) {
        let names = self.cfg.species_names();
        let from = self.edit.from.get_or_insert_with(|| names[0].clone());
        ui.horizontal(|ui| {
            let hdr = ui.label(l.tr(Msg::LabSource));
            ComboBox::from_id_salt("sweep-defect-from")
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
        if self.edit.to.as_ref() == Some(from) {
            self.edit.to = None;
        }
        let eligible: Vec<_> = names.iter().filter(|s| *s != from).cloned().collect();
        let mut to = eligible
            .iter()
            .position(|s| Some(s) == self.edit.to.as_ref());
        species_choice(
            ui,
            "sweep-defect-to",
            l.tr(Msg::LabReplace),
            &eligible,
            &mut to,
            l.tr(Msg::LabVacancy),
        );
        self.edit.to = to.map(|i| eligible[i].clone());
        labeled_row(ui, l.tr(Msg::LabRandom), |ui, id| {
            ui.add(DragValue::new(&mut self.edit.seed)).labelled_by(id)
        });
    }
}
