use egui::{RichText, Slider, Ui, Vec2};
use egui_plot::{Bar, BarChart, Plot};
use hive_analytics::ClusterResult;

use crate::app_state::{ActivePlotBrush, StudioState};
use crate::studio::analytics_controller::SelectionCounts;
use crate::ui::i18n::{Msg, UiLang};
use crate::ui::theme::{
    accent, accent_dim, amber, amber_dim, card_frame, emerald, emerald_dim, labeled_combo_box,
    labeled_compact_button_enabled, labeled_slider, pill_badge, section_header, text_muted,
    text_primary,
};

use super::brush::{
    brush_status_row, draw_brush_band, normalize_cluster_brush_range, read_horizontal_brush,
    BrushBarSpec, BrushKind,
};
use super::cache::AnalyticsCache;
use super::{csv_export_label, AnalyticsAction};

pub(super) fn clusters_section(
    ui: &mut Ui,
    state: &mut StudioState,
    cache: &AnalyticsCache,
    selection: SelectionCounts,
    action: &mut AnalyticsAction,
) {
    let lang = state.chrome.lang;
    section_header(ui, lang.tr(Msg::N5UniversalDbscanClustering));
    let selected_label = match state.analytics_sim.dbscan_species {
        None => lang.tr(Msg::AllSpecies).to_string(),
        Some(idx) => state
            .sim
            .effective_config
            .particles
            .get(idx)
            .map(|s| s.name.clone())
            .unwrap_or_else(|| format!("{} {idx}", lang.tr(Msg::Species))),
    };
    ui.horizontal_wrapped(|ui| {
        labeled_combo_box(
            ui,
            lang.tr(Msg::SpeciesFilter),
            "dbscan_species_combo",
            selected_label,
            Some(100.0),
            |ui| {
                ui.selectable_value(
                    &mut state.analytics_sim.dbscan_species,
                    None,
                    lang.tr(Msg::AllSpecies),
                );
                for (idx, sp) in state.sim.effective_config.particles.iter().enumerate() {
                    ui.selectable_value(
                        &mut state.analytics_sim.dbscan_species,
                        Some(idx),
                        &sp.name,
                    );
                }
            },
        );
    });
    ui.horizontal_wrapped(|ui| {
        labeled_slider(
            ui,
            lang.tr(Msg::ClusterRadius),
            Slider::new(&mut state.analytics_sim.dbscan_radius, 0.5..=20.0)
                .clamping(egui::SliderClamping::Never),
        );
        if !state.analytics_sim.dbscan_radius.is_finite() || state.analytics_sim.dbscan_radius < 0.1
        {
            state.analytics_sim.dbscan_radius = 0.1;
        }
    });
    ui.horizontal_wrapped(|ui| {
        let mut mp = state.analytics_sim.dbscan_min_points as u32;
        if labeled_slider(ui, lang.tr(Msg::MinPoints), Slider::new(&mut mp, 2..=20)).changed() {
            state.analytics_sim.dbscan_min_points = mp as usize;
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui
            .button(RichText::new(lang.tr(Msg::Calculate)).color(accent()))
            .clicked()
        {
            *action = AnalyticsAction::ComputeClusters;
        }
        ui.checkbox(&mut state.analytics_sim.dbscan_auto, lang.tr(Msg::Auto));
        let clusters_csv_label = csv_export_label(
            lang,
            Msg::SaveCsv,
            lang.tr(Msg::N5UniversalDbscanClustering),
        );
        if labeled_compact_button_enabled(
            ui,
            cache.clusters.is_some(),
            lang.tr(Msg::SaveCsv),
            &clusters_csv_label,
            Vec2::splat(24.0),
        )
        .clicked()
        {
            *action = AnalyticsAction::SaveClustersCsv;
        }
    });

    if let Some(cl) = &cache.clusters {
        cluster_summary_and_plot(ui, state, cl, selection);
    } else {
        ui.label(
            RichText::new(lang.tr(Msg::ClickCalculateClustersHint))
                .size(11.0)
                .color(text_muted()),
        );
    }
}

fn cluster_summary_and_plot(
    ui: &mut Ui,
    state: &mut StudioState,
    cl: &ClusterResult,
    selection: SelectionCounts,
) {
    let lang = state.chrome.lang;
    card_frame(false).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.vertical(|ui| {
            let cl_txt = match lang {
                UiLang::Zh => format!("{} 个簇", cl.num_clusters),
                UiLang::En => format!("{} clusters", cl.num_clusters),
                UiLang::Fr => format!("Amas : {}", cl.num_clusters),
                UiLang::De => format!("{} Cluster", cl.num_clusters),
                UiLang::Uk => format!("Кластерів: {}", cl.num_clusters),
            };
            let noise_txt = match lang {
                UiLang::Zh => format!("{} 噪声", cl.noise_count),
                UiLang::En => format!("{} noise", cl.noise_count),
                UiLang::Fr => format!("Bruit : {}", cl.noise_count),
                UiLang::De => format!("Rauschen: {}", cl.noise_count),
                UiLang::Uk => format!("Шумових точок: {}", cl.noise_count),
            };
            let max_txt = match lang {
                UiLang::Zh => format!("最大 {}", cl.largest_cluster),
                UiLang::En => format!("max {}", cl.largest_cluster),
                UiLang::Fr | UiLang::De => format!("max. {}", cl.largest_cluster),
                UiLang::Uk => format!("макс. {}", cl.largest_cluster),
            };
            pill_badge(ui, &cl_txt, accent(), accent_dim());
            pill_badge(ui, &noise_txt, amber(), amber_dim());
            pill_badge(ui, &max_txt, emerald(), emerald_dim());
        });
        let mean_txt = match lang {
            UiLang::Zh => format!("平均簇规模: {:.2}", cl.mean_size),
            UiLang::En => format!("Mean cluster size: {:.2}", cl.mean_size),
            UiLang::Fr => format!("Taille moyenne des amas : {:.2}", cl.mean_size),
            UiLang::De => format!("Mittlere Clustergröße: {:.2}", cl.mean_size),
            UiLang::Uk => format!("Середній розмір кластера: {:.2}", cl.mean_size),
        };
        ui.label(
            RichText::new(mean_txt)
                .size(11.0)
                .monospace()
                .color(text_primary()),
        );
    });

    let bars: Vec<Bar> = cl
        .size_histogram
        .iter()
        .map(|&(size, count)| Bar::new(size as f64, count as f64).width(0.75))
        .collect();
    let active_cl_brush = match state.analytics_sim.active_brush {
        Some(ActivePlotBrush::ClusterSize { min_size, max_size }) => {
            Some((min_size as f64, max_size as f64))
        }
        _ => None,
    };
    brush_status_row(
        ui,
        lang,
        BrushBarSpec {
            id_salt: "cluster_brush",
            kind: BrushKind::ClusterSize,
            active_label: active_cl_brush.map(|(lo, hi)| {
                format!(
                    "{} {:.0}–{:.0}",
                    lang.tr(Msg::Size),
                    lo.ceil().max(1.0),
                    hi.floor().max(1.0)
                )
            }),
            matched_count: active_cl_brush.map(|_| (selection.brushed, selection.total)),
        },
        &mut state.analytics_sim.cluster_brush_draft,
        &mut state.analytics_sim.active_brush,
    );
    let resp = Plot::new("cluster_hist_plot")
        .height(125.0)
        .allow_drag(false)
        .show(ui, |plot_ui| {
            plot_ui.bar_chart(BarChart::new(lang.tr(Msg::ClusterSizes), bars).color(accent()));
            if let Some((lo, hi)) = active_cl_brush {
                draw_brush_band(plot_ui, lo, hi);
            }
        });
    if let Some((lo, hi)) =
        read_horizontal_brush(&resp, 1, &mut state.analytics_sim.brush_drag_anchor, 0.45)
    {
        let (min_s, max_s) = if (hi - lo) <= 1.0 {
            let center = ((lo + hi) * 0.5).round().max(1.0);
            (center - 0.45, center + 0.45)
        } else {
            (lo, hi)
        };
        state.analytics_sim.cluster_brush_draft =
            normalize_cluster_brush_range(min_s.ceil().max(1.0), max_s.floor().max(1.0));
        state.analytics_sim.active_brush = Some(ActivePlotBrush::ClusterSize {
            min_size: min_s as f32,
            max_size: max_s as f32,
        });
    }
}
