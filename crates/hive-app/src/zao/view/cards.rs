//! Left-hand sidebar cards for ZAO Workbench: Study Shelf, SMILES Input,
//! Conformers table (with Boltzmann % and Kabsch RMSD), and Embedding card
//! (with `egui_plot` histogram and pairwise shelf similarity).

use super::{mount_live_alert, Panel};
use crate::ui::{
    glass,
    i18n::{Msg, UiLang},
    theme::*,
};
use crate::zao::analysis::{
    boltzmann_weights_pct, cosine_similarity, euclidean_distance, kabsch_rmsd, EmbeddingStats,
};
use crate::zao::Study;
use egui::{Button, RichText, Ui};
use egui_plot::{Bar, BarChart, Plot};
use std::sync::Arc;

const HISTOGRAM_BINS: usize = 16;

pub(in crate::zao) struct ShelfEntry {
    pub id: u64,
    pub study: Arc<Study>,
    pub is_example: bool,
    pub boltzmann_pct: Vec<f64>,
    pub rmsds_angstrom: Vec<f64>,
    pub embedding_stats: Option<EmbeddingStats>,
}

impl ShelfEntry {
    pub(super) fn new(id: u64, study: Study, is_example: bool) -> Self {
        let rel_energies: Vec<f64> = study
            .ensemble
            .conformers
            .iter()
            .map(|c| c.relative_energy)
            .collect();
        let boltzmann_pct = boltzmann_weights_pct(&rel_energies);
        let rmsds_angstrom = if let Some(ref_mol) = study.molecules.first() {
            study
                .molecules
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    if i == 0 {
                        0.0
                    } else {
                        kabsch_rmsd(&m.positions, &ref_mol.positions)
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let embedding_stats = study
            .embedding
            .as_deref()
            .map(|v| EmbeddingStats::compute(v, HISTOGRAM_BINS));
        Self {
            id,
            study: Arc::new(study),
            is_example,
            boltzmann_pct,
            rmsds_angstrom,
            embedding_stats,
        }
    }

    pub(super) fn set_embedding(&mut self, values: Vec<f32>) {
        self.embedding_stats = Some(EmbeddingStats::compute(&values, HISTOGRAM_BINS));
        Arc::make_mut(&mut self.study).embedding = Some(values);
    }
}

pub(super) fn show_shelf_card(panel: &mut Panel, ui: &mut Ui, l: UiLang) {
    let count = panel.studies.len();
    let mut select_idx: Option<usize> = None;
    let mut delete_idx: Option<usize> = None;

    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.heading(l.tr(Msg::ZaoShelf));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak(format!("{count} {}", l.tr(Msg::ZaoSaved)));
            });
        });
        ui.add_space(4.);
        for (i, entry) in panel.studies.iter().enumerate() {
            let active = i == panel.active_study;
            let fill = if active {
                accent_dim().gamma_multiply(0.75)
            } else {
                egui::Color32::TRANSPARENT
            };
            let stroke = egui::Stroke::new(1.0, if active { accent() } else { border() });
            egui::Frame::new()
                .fill(fill)
                .stroke(stroke)
                .corner_radius(6.)
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let label = shelf_entry_label(entry);
                        let resp = ui
                            .selectable_label(active, RichText::new(label).monospace().size(12.0));
                        if resp.clicked() {
                            select_idx = Some(i);
                        }
                        if count > 1 {
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.small_button("×").clicked() {
                                        delete_idx = Some(i);
                                    }
                                },
                            );
                        }
                    });
                });
            ui.add_space(3.);
        }
    });

    if let Some(idx) = select_idx {
        panel.select_study(idx);
    } else if let Some(idx) = delete_idx {
        panel.remove_study(idx);
    }
}

fn shelf_entry_label(entry: &ShelfEntry) -> String {
    let smiles = &entry.study.ensemble.canonical;
    let short = if smiles.len() > 24 {
        format!("{}…", &smiles[..23])
    } else {
        smiles.clone()
    };
    let mut tags = Vec::new();
    if entry.is_example {
        tags.push("Aspirin".to_string());
    }
    if entry.study.embedding.is_some() {
        tags.push("2048-D".to_string());
    } else {
        tags.push(format!("{} conf", entry.study.molecules.len()));
    }
    format!("{short} ({})", tags.join(" · "))
}

pub(super) fn show_input_card(panel: &mut Panel, ui: &mut Ui, l: UiLang) -> bool {
    let busy = panel.busy();
    let active_query = panel.active_entry().study.query.clone();
    let mut generate = false;
    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.heading(l.tr(Msg::ZaoInput));
        ui.weak(l.tr(Msg::ZaoLocal));
        if panel.workbench_installed && !busy && ui.button(l.tr(Msg::ZaoLaunch)).clicked() {
            panel.start_launch(ui.ctx());
        }
        ui.add_space(8.);
        ui.add_enabled_ui(!busy, |ui| {
            let smiles_label = ui.label("SMILES");
            let smiles_resp = ui
                .add(
                    egui::TextEdit::singleline(&mut panel.input.smiles)
                        .font(egui::TextStyle::Monospace)
                        .char_limit(2048)
                        .desired_width(f32::INFINITY),
                )
                .labelled_by(smiles_label.id);
            glass::a11y_name(&smiles_resp, "SMILES");
            ui.horizontal_wrapped(|ui| {
                let count_text = l.tr(Msg::ZaoCount);
                let count_label = ui.label(count_text);
                let count_resp = ui
                    .add(egui::DragValue::new(&mut panel.input.count).range(1..=8))
                    .labelled_by(count_label.id);
                glass::a11y_name(&count_resp, count_text);
                ui.add_space(12.);
                let port_text = l.tr(Msg::ZaoPort);
                let port_label = ui.label(port_text);
                let port_resp = ui
                    .add(egui::DragValue::new(&mut panel.input.port).range(1..=65535))
                    .labelled_by(port_label.id);
                glass::a11y_name(&port_resp, port_text);
            });
            ui.add_space(5.);
            generate = ui
                .add_sized(
                    [ui.available_width(), 32.],
                    Button::new(RichText::new(l.tr(Msg::ZaoGenerate)).strong()).fill(accent_dim()),
                )
                .clicked();
        });
        let busy_msg = if busy { l.tr(Msg::ZaoWorking) } else { "" };
        glass::a11y_live_status(ui, ui.make_persistent_id("zao-busy-status"), busy_msg);
        if busy {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(busy_msg);
            });
        }
        let stale_msg = if panel.input != active_query && !busy {
            l.tr(Msg::ZaoStale)
        } else {
            ""
        };
        glass::a11y_live_status(ui, ui.make_persistent_id("zao-stale-status"), stale_msg);
        if !stale_msg.is_empty() {
            ui.colored_label(amber(), stale_msg);
        }
        mount_live_alert(ui, "zao-error-alert", panel.error.as_deref().unwrap_or(""));
        if let Some(e) = &panel.error {
            ui.colored_label(rose(), e);
        }
    });
    generate
}

pub(super) fn show_conformers_card(panel: &mut Panel, ui: &mut Ui, l: UiLang) {
    let entry = &panel.studies[panel.active_study];
    let e = &entry.study.ensemble;
    let boltz = &entry.boltzmann_pct;
    let rmsds = &entry.rmsds_angstrom;
    let mut active = panel.active;

    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.heading(l.tr(Msg::ZaoModels));
            pill_badge(ui, &e.method, emerald(), emerald_dim());
        });
        ui.weak(l.tr(Msg::ZaoUnits));
        ui.add_space(6.);
        egui::Grid::new("zao-energies")
            .spacing([10., 5.])
            .show(ui, |ui| {
                ui.weak("#");
                ui.weak("E");
                ui.weak("ΔE");
                ui.weak("Boltz %");
                ui.weak("RMSD Å");
                ui.end_row();
                for (i, c) in e.conformers.iter().enumerate() {
                    ui.selectable_value(&mut active, i, format!("{:02}", i + 1));
                    ui.monospace(format!("{:.2}", c.energy));
                    ui.monospace(format!("{:.2}", c.relative_energy));
                    let w = boltz.get(i).copied().unwrap_or(0.0);
                    let w_text = RichText::new(format!("{w:.1}")).monospace();
                    if i == 0 {
                        ui.label(w_text.color(emerald()));
                    } else {
                        ui.label(w_text);
                    }
                    let rmsd = rmsds.get(i).copied().unwrap_or(0.0);
                    ui.monospace(format!("{rmsd:.3}"));
                    if !c.converged {
                        ui.colored_label(amber(), l.tr(Msg::ZaoNotConverged));
                    }
                    ui.end_row();
                }
            });
        ui.add_space(4.);
        ui.checkbox(&mut panel.scene.overlay_ref, l.tr(Msg::ZaoOverlayRef));
        let stereo_msg = if e.unspecified_stereo > 0 {
            format!("{} · {}", l.tr(Msg::ZaoStereo), e.unspecified_stereo)
        } else {
            String::new()
        };
        mount_live_alert(ui, "zao-stereo-alert", &stereo_msg);
        if !stereo_msg.is_empty() {
            ui.colored_label(amber(), &stereo_msg);
        }
    });
    panel.active = active;
}

pub(super) fn show_embedding_card(panel: &mut Panel, ui: &mut Ui, l: UiLang) -> bool {
    let mut encode = false;
    let active_idx = panel.active_study;
    let active_id = panel.studies[active_idx].id;
    let has_embedding = panel.studies[active_idx].study.embedding.is_some();
    let other_encoded: Vec<(u64, String)> = panel
        .studies
        .iter()
        .filter(|e| e.id != active_id && e.study.embedding.is_some())
        .map(|e| (e.id, shelf_entry_label(e)))
        .collect();

    if let Some(cmp_id) = panel.compare_study_id {
        if !other_encoded.iter().any(|(id, _)| *id == cmp_id) {
            panel.compare_study_id = other_encoded.first().map(|(id, _)| *id);
        }
    } else {
        panel.compare_study_id = other_encoded.first().map(|(id, _)| *id);
    }

    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if has_embedding {
            show_embedding_stats_ui(panel, ui, l, &other_encoded);
        } else {
            ui.heading(l.tr(Msg::ZaoEmbedding));
            ui.weak(l.tr(Msg::ZaoNotice));
            ui.add_space(5.);
            let can_encode = !panel.busy()
                && panel.input == panel.studies[active_idx].study.query
                && !matches!(
                    panel.studies[active_idx].study.ensemble.method.as_str(),
                    "SDF" | "XYZ"
                );
            encode = ui
                .add_enabled(can_encode, Button::new(l.tr(Msg::ZaoEncode)))
                .clicked();
        }
    });
    encode
}

fn show_embedding_stats_ui(
    panel: &mut Panel,
    ui: &mut Ui,
    l: UiLang,
    other_encoded: &[(u64, String)],
) {
    let entry = &panel.studies[panel.active_study];
    let Some(stats) = entry.embedding_stats.as_ref() else {
        return;
    };
    ui.horizontal_wrapped(|ui| {
        ui.heading(l.tr(Msg::ZaoEmbedding));
        pill_badge(
            ui,
            &format!(
                "{} {} · L2 {:.4}",
                stats.dim,
                l.tr(Msg::ZaoDimensions),
                stats.l2_norm
            ),
            emerald(),
            emerald_dim(),
        );
    });
    ui.add_space(4.);

    let bars: Vec<Bar> = stats
        .bins
        .iter()
        .map(|b| Bar::new(b.center, b.count as f64).width(b.width))
        .collect();
    Plot::new(("zao_emb_hist", entry.id))
        .height(64.0)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .show_axes([false, false])
        .show_grid([false, false])
        .show(ui, |plot_ui| {
            plot_ui.bar_chart(BarChart::new("embedding", bars).color(accent()));
        });

    ui.add_space(4.);
    ui.monospace(format!(
        "min {:.3} · max {:.3} · mean {:.3} · σ {:.3}",
        stats.min, stats.max, stats.mean, stats.std_dev
    ));
    ui.weak(format!(
        "near-zero (|v|<1e-3): {} ({:.1}%)",
        stats.near_zero_count, stats.near_zero_pct
    ));

    if !other_encoded.is_empty() {
        ui.add_space(6.);
        let selected_label = panel
            .compare_study_id
            .and_then(|id| other_encoded.iter().find(|(oid, _)| *oid == id))
            .map(|(_, s)| s.as_str())
            .unwrap_or("—");
        egui::ComboBox::from_id_salt("zao_compare_combo")
            .width(ui.available_width())
            .selected_text(format!("{}: {selected_label}", l.tr(Msg::ZaoCompare)))
            .show_ui(ui, |ui| {
                for (id, label) in other_encoded {
                    ui.selectable_value(&mut panel.compare_study_id, Some(*id), label);
                }
            });
        if let (Some(cmp_id), Some(active_emb)) =
            (panel.compare_study_id, entry.study.embedding.as_deref())
        {
            if let Some(other_emb) = panel
                .studies
                .iter()
                .find(|e| e.id == cmp_id)
                .and_then(|e| e.study.embedding.as_deref())
            {
                if let (Some(cos), Some(euc)) = (
                    cosine_similarity(active_emb, other_emb),
                    euclidean_distance(active_emb, other_emb),
                ) {
                    ui.colored_label(
                        accent(),
                        RichText::new(format!("Cosine {cos:.3}  ·  Euclidean {euc:.2}"))
                            .monospace(),
                    );
                }
            }
        }
    }
}
