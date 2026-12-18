//! Job progress, error and status banners for the Materials Lab controls pane.
use super::*;

impl Laboratory {
    pub(in crate::lab::view) fn show_banners(&self, ui: &mut Ui, l: UiLang) {
        if let Some((kind, job)) = &self.job {
            ui.horizontal(|ui| {
                if !matches!(*kind, Work::Save | Work::Load)
                    && ui.button(l.tr(Msg::LabStop)).clicked()
                {
                    job.cancel();
                }
                let text = l.tr(match *kind {
                    Work::Save => Msg::LabArchive,
                    Work::Load => Msg::LabLoading,
                    _ => Msg::LabBusy,
                });
                let frac = job.fraction();
                let resp = ui.add(egui::ProgressBar::new(frac).text(text).animate(true));
                let bucket = progress_bucket_percent(frac);
                glass::a11y_live_region(&resp, false, &format!("{text} {bucket}%"));
            });
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(35));
        }
        if let Some(e) = &self.error {
            glass::a11y_live_region(&ui.colored_label(rose(), e), true, e);
        }
        if !self.status.is_empty() {
            glass::a11y_live_region(
                &ui.colored_label(emerald(), &self.status),
                false,
                &self.status,
            );
        }
    }
}
