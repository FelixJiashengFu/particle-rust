use egui::{Grid, RichText, Role, ScrollArea, Ui};
use egui_plot::{Legend, Line, Plot, VLine};
use hive_analytics::mixing::MixingFrame;
use hive_analytics::MaterialMorphology;

use crate::analytics_worker::MixingResult;
use crate::app_state::UiChromeState;
use crate::ui::analytics_tab::{AnalyticsAction, AnalyticsCache};
use crate::ui::glass;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{accent, amber, card_frame, plot_series, text_muted};

pub(super) fn mixing_card(
    ui: &mut Ui,
    chrome: &mut UiChromeState,
    cache: &AnalyticsCache,
    material: &MaterialMorphology,
    measurement: &MixingResult,
    action: &mut AnalyticsAction,
) {
    let lang = chrome.lang;
    let readout = match measurement {
        Ok(r) if r.frame.step == material.step => r,
        Ok(_) => {
            if !cache.mixing_history.is_empty() {
                mixing_history_only_card(ui, lang, cache, action);
            }
            return;
        }
        Err(reason) => {
            ui.weak(format!("{} · {reason}", lang.tr(Msg::MixingUnavailable)));
            if !cache.mixing_history.is_empty() {
                mixing_history_only_card(ui, lang, cache, action);
            }
            return;
        }
    };
    let frame = &readout.frame;
    let a = material.options.species_a;
    let b = material.options.species_b;
    let pair = frame
        .pairs
        .iter()
        .find(|p| (p.a, p.b) == (a.min(b), a.max(b)));

    ui.add_space(4.0);
    card_frame(false).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(lang.tr(Msg::MixingAllSpecies));
            ui.small(format!(
                "r < {} · {} {}",
                material.options.cutoff,
                frame.contacts,
                lang.tr(Msg::ContactPairs)
            ));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(lang.tr(Msg::MixingUnlike));
            ui.label(
                RichText::new(fmt_pct(frame.unlike_fraction))
                    .strong()
                    .color(accent()),
            );
            ui.label(format!(
                "{}  {}",
                lang.tr(Msg::MixingRandom),
                fmt_pct(frame.random_unlike)
            ));
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "{}  {}",
                lang.tr(Msg::MixingRelative),
                fmt_ratio(frame.mixing_ratio)
            ));
            ui.label(format!(
                "{}  {}",
                lang.tr(Msg::MixingLargest),
                frame.largest_domain
            ));
        });
        if let Some(pair) = pair {
            ui.horizontal_wrapped(|ui| {
                ui.label(format!(
                    "{} · {}–{}  {}",
                    lang.tr(Msg::MixingEnrichment),
                    material.species_a_name,
                    material.species_b_name,
                    fmt_ratio(pair.enrichment)
                ));
            });
        }
        ui.small(lang.tr(Msg::MixingHint));

        if !cache.mixing_history.is_empty() {
            ui.add_space(4.0);
            mixing_history_plot(ui, lang, cache);
        }

        if !frame.pairs.is_empty() {
            ui.add_space(4.0);
            mixing_pairs_table(ui, lang, &readout.names, frame);
        }

        if !frame.largest_by_species.is_empty() {
            ui.add_space(4.0);
            mixing_species_domains_table(ui, lang, &readout.names, frame);
        }

        ui.add_space(4.0);
        mixing_action_buttons(ui, chrome, material, readout, action);
    });
}

fn mixing_action_buttons(
    ui: &mut Ui,
    chrome: &mut UiChromeState,
    material: &MaterialMorphology,
    readout: &crate::analytics_worker::MixingReadout,
    action: &mut AnalyticsAction,
) {
    let lang = chrome.lang;
    ui.horizontal_wrapped(|ui| {
        let copy_resp = ui.button(lang.tr(Msg::MixingCopyPairs));
        glass::a11y_label(&copy_resp, Role::Button, lang.tr(Msg::MixingCopyPairs));
        if copy_resp.clicked() {
            let mut csv = Vec::new();
            if crate::trajectory::mixing::pair_csv(
                &mut csv,
                &readout.names,
                f64::from(material.options.cutoff),
                &readout.frame,
                true,
            )
            .is_ok()
            {
                ui.ctx()
                    .copy_text(String::from_utf8_lossy(&csv).into_owned());
                chrome.notify(
                    lang.tr(Msg::MixingCopied),
                    crate::ui::toasts::ToastKind::Success,
                );
            }
        }

        let export_resp = ui.button(lang.tr(Msg::MixingExportCsv));
        glass::a11y_label(&export_resp, Role::Button, lang.tr(Msg::MixingExportCsv));
        if export_resp.clicked() {
            *action = AnalyticsAction::SaveMixingCsv;
        }
    });
}

pub(super) fn mixing_history_only_card(
    ui: &mut Ui,
    lang: UiLang,
    cache: &AnalyticsCache,
    action: &mut AnalyticsAction,
) {
    if cache.mixing_history.is_empty() {
        return;
    }
    ui.add_space(4.0);
    card_frame(false).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.strong(lang.tr(Msg::MixingAllSpecies));
            if let Some(last) = cache.mixing_history.last() {
                ui.small(format!("r < {}", last.cutoff));
            }
        });
        mixing_history_plot(ui, lang, cache);
        ui.add_space(4.0);
        let export_resp = ui.button(lang.tr(Msg::MixingExportCsv));
        glass::a11y_label(&export_resp, Role::Button, lang.tr(Msg::MixingExportCsv));
        if export_resp.clicked() {
            *action = AnalyticsAction::SaveMixingCsv;
        }
    });
}

fn mixing_history_plot(ui: &mut Ui, lang: UiLang, cache: &AnalyticsCache) {
    ui.label(
        RichText::new(lang.tr(Msg::MixingHistory))
            .small()
            .color(text_muted()),
    );
    let unlike_pts: Vec<[f64; 2]> = cache
        .mixing_history
        .iter()
        .filter_map(|p| p.unlike_fraction.map(|v| [p.time, v]))
        .collect();
    let ratio_pts: Vec<[f64; 2]> = cache
        .mixing_history
        .iter()
        .filter_map(|p| p.mixing_ratio.map(|v| [p.time, v]))
        .collect();

    let plot_resp = Plot::new("materials_mixing_history")
        .height(130.0)
        .allow_drag(false)
        .legend(Legend::default())
        .x_axis_label("t")
        .include_y(0.0)
        .show(ui, |plot| {
            if !unlike_pts.is_empty() {
                plot.line(
                    Line::new(lang.tr(Msg::MixingUnlike), unlike_pts)
                        .allow_band(false)
                        .color(plot_series(0)),
                );
            }
            if !ratio_pts.is_empty() {
                plot.line(
                    Line::new(lang.tr(Msg::MixingRelative), ratio_pts)
                        .allow_band(false)
                        .color(plot_series(1)),
                );
            }
            if let Some(t) = cache.active_sim_time {
                plot.vline(
                    VLine::new(lang.tr(Msg::Playhead), t).color(amber().gamma_multiply(0.75)),
                );
            }
        });
    glass::a11y_label(
        &plot_resp.response,
        Role::Image,
        lang.tr(Msg::MixingHistory),
    );
}

fn mixing_pairs_table(ui: &mut Ui, lang: UiLang, names: &[String], frame: &MixingFrame) {
    ui.label(
        RichText::new(lang.tr(Msg::MixingPairsTable))
            .small()
            .color(text_muted()),
    );
    let scroll = ScrollArea::vertical()
        .id_salt("mixing_pairs_table_scroll")
        .max_height(140.0)
        .show(ui, |ui| {
            Grid::new("mixing_pairs_grid")
                .striped(true)
                .spacing([8.0, 2.0])
                .show(ui, |ui| {
                    ui.strong(lang.tr(Msg::MixingPair));
                    ui.strong(lang.tr(Msg::MixingContacts));
                    ui.strong(lang.tr(Msg::MixingObserved));
                    ui.strong(lang.tr(Msg::MixingRandom));
                    ui.strong(lang.tr(Msg::MixingEnrichment));
                    ui.end_row();

                    for p in &frame.pairs {
                        let na = names
                            .get(p.a)
                            .map_or_else(|| p.a.to_string(), |s| s.clone());
                        let nb = names
                            .get(p.b)
                            .map_or_else(|| p.b.to_string(), |s| s.clone());
                        ui.label(format!("{na}–{nb}"));
                        ui.label(p.contacts.to_string());
                        ui.label(fmt_pct(p.fraction));
                        ui.label(fmt_pct(p.random_fraction));
                        ui.label(fmt_ratio(p.enrichment));
                        ui.end_row();
                    }
                });
        });
    let _ = scroll;
}

fn mixing_species_domains_table(ui: &mut Ui, lang: UiLang, names: &[String], frame: &MixingFrame) {
    ui.label(
        RichText::new(lang.tr(Msg::MixingSpeciesDomains))
            .small()
            .color(text_muted()),
    );
    Grid::new("mixing_species_domains_grid")
        .striped(true)
        .spacing([10.0, 2.0])
        .show(ui, |ui| {
            ui.strong(lang.tr(Msg::Species));
            ui.strong(lang.tr(Msg::MixingParticles));
            ui.strong(lang.tr(Msg::MixingLargest));
            ui.end_row();

            for (idx, &largest) in frame.largest_by_species.iter().enumerate() {
                let name = names
                    .get(idx)
                    .map_or_else(|| idx.to_string(), |s| s.clone());
                let count = frame.species_counts.get(idx).copied().unwrap_or(0);
                ui.label(name);
                ui.label(count.to_string());
                ui.label(largest.to_string());
                ui.end_row();
            }
        });
}

fn fmt_pct(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |n| format!("{:.2}%", 100.0 * n))
}

fn fmt_ratio(v: Option<f64>) -> String {
    v.map_or_else(|| "—".to_owned(), |n| format!("{n:.3}×"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hive_analytics::materials_morphology;
    use hive_analytics::mixing::mixing_snapshot;
    use hive_core::{find_preset, CpuSimulation};

    use crate::analytics_worker::MixingReadout;
    use crate::app_state::StudioState;
    use crate::export_helpers::MixingExportSnapshot;
    use crate::studio::analytics_controller::SelectionCounts;
    use crate::ui::analytics_tab::{AnalyticsAction, AnalyticsCache};
    use crate::ui::i18n::{Msg, UiLang};
    use crate::ui::materials_tab::materials_section;

    #[test]
    fn mixing_card_renders_history_pairs_species_and_export_a11y_labels() {
        let preset = find_preset("18_oled_host_guest").expect("oled preset");
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 7, UiLang::En).unwrap();
        let mut cfg = state.sim.effective_config().clone();
        cfg.simulation.count = 32;
        let sim = CpuSimulation::new(&cfg, 7);
        let snap = sim.snapshot();

        let opts = state.analytics_sim.materials;
        let morph = materials_morphology(&snap, opts).unwrap();
        let frame = mixing_snapshot(&snap, opts.cutoff).unwrap();
        let readout = Arc::new(MixingReadout {
            names: snap.species_names.clone(),
            frame: frame.clone(),
        });

        let mut cache = AnalyticsCache::new();
        cache.record_mixing_sample(&frame, opts.cutoff);
        let mut frame2 = frame.clone();
        frame2.step += 10;
        frame2.time += 1.0;
        cache.record_mixing_sample(&frame2, opts.cutoff);
        cache.materials = Some(morph);
        cache.mixing = Some(Ok(Arc::clone(&readout)));

        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut action = AnalyticsAction::None;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                materials_section(
                    ui,
                    &mut state.analytics_sim,
                    &state.sim,
                    &mut state.chrome,
                    &cache,
                    SelectionCounts::default(),
                    &mut action,
                );
            });
        });
        out.textures_delta.clear();

        let tree = out
            .platform_output
            .accesskit_update
            .as_ref()
            .expect("accesskit tree");
        let labels: Vec<&str> = tree
            .nodes
            .iter()
            .filter_map(|(_, node)| node.label())
            .collect();
        assert!(
            labels
                .iter()
                .any(|l| *l == UiLang::En.tr(Msg::MixingHistory)),
            "expected MixingHistory AccessKit label in {labels:?}"
        );
        assert!(
            labels
                .iter()
                .any(|l| *l == UiLang::En.tr(Msg::MixingExportCsv)),
            "expected MixingExportCsv AccessKit label in {labels:?}"
        );

        // Verify MixingExportSnapshot writes frames CSV when history is present
        let tmp = tempfile::tempdir().unwrap();
        let frames_path = tmp.path().join("frames.csv");
        let export = MixingExportSnapshot::from_cache(&cache, opts.cutoff).unwrap();
        export.write_csv(&frames_path).unwrap();
        let frames_csv = std::fs::read_to_string(&frames_path).unwrap();
        assert!(frames_csv.starts_with("step,time,cutoff,particles,contacts,unlike_contacts,"));
        assert_eq!(frames_csv.lines().count(), 3);

        // Verify MixingExportSnapshot falls back to pairs CSV when history is empty
        cache.clear_mixing_history();
        let pairs_path = tmp.path().join("pairs.csv");
        let export_pairs = MixingExportSnapshot::from_cache(&cache, opts.cutoff).unwrap();
        export_pairs.write_csv(&pairs_path).unwrap();
        let pairs_csv = std::fs::read_to_string(&pairs_path).unwrap();
        assert!(pairs_csv.starts_with("step,time,cutoff,species_a,species_b,"));
    }
}
