use hive_core::{parse_yaml_config, serialize_yaml_config};

use crate::app_state::{LeftTab, RightTab, StudioState};
use crate::choices::ColorModeChoice;
use crate::studio::analytics_controller::AnalyticsController;
use crate::studio::SelectionCounts;
use crate::ui::analytics_tab::show_analytics_tab;
use crate::ui::annealing_tab::show_annealing_tab;
use crate::ui::appearance_tab::show_appearance_tab;
use crate::ui::glass;
use crate::ui::i18n::Msg;
use crate::ui::params_tab::show_params_tab;
use crate::ui::presets_tab::show_presets_tab;
use crate::ui::visuals_tab::{show_visuals_tab, LegendRange, VisualsTabCtx};
use crate::ui::yaml_tab::{show_yaml_tab, YamlAction};

use super::{PanelController, PanelEvents};

impl PanelController {
    /// The Workbench's contents: presets, live parameters, annealing and the YAML editor.
    pub(super) fn workbench_contents(
        ui: &mut egui::Ui,
        state: &mut StudioState,
        cur_step: u64,
        out: &mut PanelEvents,
    ) {
        let StudioState {
            chrome,
            runtime,
            sim,
            yaml,
            ..
        } = state;
        let lang = chrome.lang;
        let tabs = [
            (LeftTab::Presets, lang.tr(Msg::Presets)),
            (LeftTab::LiveParams, lang.tr(Msg::Params)),
            (LeftTab::Annealing, lang.tr(Msg::Anneal)),
            (LeftTab::YamlEditor, "YAML"),
        ];
        let mut selected = tabs
            .iter()
            .position(|(t, _)| *t == chrome.left_tab)
            .unwrap_or(0);
        let labels: Vec<&str> = tabs.iter().map(|(_, l)| *l).collect();
        if tab_bar(ui, "workbench_tabs", &labels, &mut selected) {
            chrome.left_tab = tabs[selected].0;
        }
        ui.add_space(6.0);
        match chrome.left_tab {
            LeftTab::Presets => {
                let key = if cfg!(target_os = "macos") {
                    "⌘ L"
                } else {
                    "Ctrl L"
                };
                let button = egui::Button::new(
                    egui::RichText::new(format!("{}     {key}", lang.tr(Msg::LabName)))
                        .size(13.)
                        .strong(),
                )
                .fill(crate::ui::theme::accent_dim())
                .corner_radius(9.);
                if ui.add_sized([ui.available_width(), 30.], button).clicked() {
                    runtime.lab_open = true;
                    ui.ctx().request_repaint();
                }
                if ui
                    .add_sized(
                        [ui.available_width(), 30.],
                        egui::Button::new(lang.tr(Msg::ZaoOpen)).corner_radius(9.),
                    )
                    .clicked()
                {
                    runtime.zao_open = true;
                    ui.ctx().request_repaint();
                }
                if let Some(p) = show_presets_tab(ui, lang, sim.active_preset_id.as_deref()) {
                    out.load_preset = Some(p);
                }
            }
            LeftTab::LiveParams => {
                if show_params_tab(ui, sim, chrome) {
                    out.sync_overrides = true;
                }
            }
            LeftTab::Annealing => {
                if show_annealing_tab(ui, sim, lang, cur_step) {
                    sim.annealing_stages_dirty = true;
                    out.sync_overrides = true;
                }
            }
            LeftTab::YamlEditor => match show_yaml_tab(ui, yaml, sim, chrome) {
                YamlAction::None => {}
                YamlAction::ApplyHotReload => {
                    if parse_yaml_config(&yaml.text).is_ok() {
                        out.hot_reload_yaml = true;
                    }
                }
                YamlAction::OpenFileDialog => out.open_yaml_dialog = true,
                YamlAction::SaveFileDialog => out.save_yaml_dialog = true,
                YamlAction::RevertToActive => {
                    if let Ok(text) = serialize_yaml_config(sim.base_config()) {
                        yaml.reset_to_text(text, sim.base_config());
                    }
                }
            },
        }
    }

    /// The Inspector's contents: visuals, analytics and appearance.
    pub(super) fn inspector_contents(
        ui: &mut egui::Ui,
        state: &mut StudioState,
        analytics: &mut AnalyticsController,
        legend: LegendRange,
        selection: SelectionCounts,
        out: &mut PanelEvents,
    ) {
        let StudioState {
            chrome,
            visuals,
            filters,
            timing,
            sim,
            analytics: analytics_ui,
            analytics_sim,
            appearance,
            ..
        } = state;
        let lang = chrome.lang;
        let tabs = [
            (RightTab::Visuals, lang.tr(Msg::Visuals)),
            (RightTab::Analytics, lang.tr(Msg::Analytics)),
            (RightTab::Appearance, lang.tr(Msg::Appearance)),
        ];
        let mut selected = tabs
            .iter()
            .position(|(t, _)| *t == chrome.right_tab)
            .unwrap_or(0);
        let labels: Vec<&str> = tabs.iter().map(|(_, l)| *l).collect();
        if tab_bar(ui, "inspector_tabs", &labels, &mut selected) {
            let next_tab = tabs[selected].0;
            if next_tab != chrome.right_tab && next_tab == RightTab::Analytics {
                out.analytics_became_visible = true;
            }
            chrome.right_tab = next_tab;
        }
        ui.add_space(6.0);
        match chrome.right_tab {
            RightTab::Visuals => {
                let prev_mode = visuals.color_mode;
                let prev_cluster_filter =
                    filters.hide_cluster_noise || filters.isolate_cluster_id.is_some();
                let prev_order_filter = filters.scalar_filter_mode
                    != hive_gpu::ScalarFilterMode::Off
                    && filters.scalar_filter_metric == ColorModeChoice::Order;
                show_visuals_tab(
                    ui,
                    visuals,
                    filters,
                    chrome,
                    timing,
                    VisualsTabCtx {
                        sim,
                        legend,
                        clusters: analytics.cache.clusters.as_ref(),
                        selection,
                    },
                );
                out.color_mode_changed |= visuals.color_mode != prev_mode;
                let now_cluster_filter =
                    filters.hide_cluster_noise || filters.isolate_cluster_id.is_some();
                let now_order_filter = filters.scalar_filter_mode
                    != hive_gpu::ScalarFilterMode::Off
                    && filters.scalar_filter_metric == ColorModeChoice::Order;
                out.filter_needs_clusters |= now_cluster_filter && !prev_cluster_filter;
                out.filter_needs_order |= now_order_filter && !prev_order_filter;
            }
            RightTab::Analytics => {
                out.analytics_action = show_analytics_tab(
                    ui,
                    analytics_ui,
                    analytics_sim,
                    sim,
                    chrome,
                    &mut analytics.cache,
                    selection,
                );
            }
            RightTab::Appearance => show_appearance_tab(ui, appearance, chrome),
        }
    }
}

/// A panel's tab bar: the travelling lens, no wider than 520 points on a wide panel.
fn tab_bar(ui: &mut egui::Ui, salt: &str, labels: &[&str], selected: &mut usize) -> bool {
    let w = ui.available_width().min(520.0);
    ui.allocate_ui_with_layout(
        egui::vec2(w, 30.0),
        egui::Layout::top_down(egui::Align::Min),
        |ui| glass::lens_tabs(ui, egui::Id::unique(salt), labels, selected),
    )
    .inner
}
