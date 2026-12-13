use crate::ui::i18n::Msg;
use std::sync::OnceLock;

use egui::{RichText, ScrollArea, Ui};
use hive_core::{builtin_presets, parse_yaml_config, PresetInfo};

use crate::ui::glass;
use crate::ui::i18n::{preset_text, UiLang};
use crate::ui::theme::{
    accent, accent_dim, amber, amber_dim, border, card_frame, emerald, emerald_dim, pill_badge,
    section_header, strong, text_muted, text_primary, text_secondary, wash,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PresetGroup {
    Frontier,
    Battery,
    Oled,
}

fn group_for(id: &str) -> Option<PresetGroup> {
    match id {
        "21_graphene" | "22_mos2" | "23_cspbbr3" | "24_cantor_alloy" | "25_cof_pores"
        | "26_kagome" | "27_hbn_sheet" | "28_diamond" | "29_fluorite" | "30_nial_b2" => {
            Some(PresetGroup::Frontier)
        }
        "15_electrolyte_dilute" | "16_electrolyte_concentrated" | "17_dynamic_ion_traps" => {
            Some(PresetGroup::Battery)
        }
        id if id.contains("_oled_") => Some(PresetGroup::Oled),
        _ => None,
    }
}

struct PresetCardMeta {
    preset: &'static PresetInfo,
    search_text: String,
    is_3d: bool,
    count: u32,
    species_count: usize,
    force_summary: String,
    has_anneal: bool,
    has_bonds: bool,
}

fn preset_meta_cache() -> &'static [PresetCardMeta] {
    static CACHE: OnceLock<Vec<PresetCardMeta>> = OnceLock::new();
    CACHE.get_or_init(|| {
        builtin_presets()
            .iter()
            .map(|preset| {
                if let Ok(cfg) = parse_yaml_config(preset.yaml) {
                    let mut kinds: Vec<&'static str> = Vec::new();
                    for rule in &cfg.pairwise {
                        let name = rule.kind.canonical_name();
                        if !kinds.contains(&name) {
                            kinds.push(name);
                        }
                    }
                    for rule in &cfg.three_body {
                        let name = rule.kind.canonical_name();
                        if !kinds.contains(&name) {
                            kinds.push(name);
                        }
                    }
                    for rule in &cfg.individual {
                        let name = rule.kind.canonical_name();
                        if !kinds.contains(&name) {
                            kinds.push(name);
                        }
                    }
                    let force_summary = if kinds.is_empty() {
                        "free gas".to_string()
                    } else {
                        kinds.join(" + ")
                    };
                    PresetCardMeta {
                        preset,
                        search_text: build_search_text(preset, &force_summary),
                        is_3d: cfg.simulation.three_dimensions,
                        count: cfg.simulation.count,
                        species_count: cfg.species_count(),
                        force_summary,
                        has_anneal: !cfg.annealing.is_empty(),
                        has_bonds: !cfg.bond_rules.is_empty(),
                    }
                } else {
                    PresetCardMeta {
                        preset,
                        search_text: build_search_text(preset, "yaml"),
                        is_3d: false,
                        count: 0,
                        species_count: 0,
                        force_summary: "yaml".to_string(),
                        has_anneal: false,
                        has_bonds: false,
                    }
                }
            })
            .collect()
    })
}

/// Cache all display languages so a language switch keeps search results stable.
fn build_search_text(preset: &PresetInfo, force_summary: &str) -> String {
    let mut text = format!("{} {force_summary}", preset.id);
    for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
        let (title, summary) = preset_text(lang, preset.id, preset.name, preset.summary);
        text.push_str(&format!(" {title} {summary}"));
    }
    match force_summary {
        "stillinger_weber" => text.push_str(" SW Stillinger-Weber"),
        "lennardJones" => text.push_str(" LJ Lennard-Jones"),
        _ => {}
    }
    match group_for(preset.id) {
        Some(PresetGroup::Frontier) => {
            text.push_str(" advanced materials frontier materials 前沿材料 新材料 нові матеріали");
            text.push_str(match preset.id {
                "21_graphene" => " carbon honeycomb 碳单层",
                "22_mos2" => " molybdenum disulfide TMD TMDC 1H 过渡金属硫族化合物",
                "23_cspbbr3" => " cesium lead bromide halide 溴化铅铯 溴铅铯",
                "24_cantor_alloy" => " HEA CrMnFeCoNi Cantor 坎托合金 康托合金",
                "25_cof_pores" => " porous adsorption 孔道 吸附",
                "26_kagome" => " kagomé 笼目 篮目",
                "27_hbn_sheet" => " hbn boron nitride 氮化硼",
                "28_diamond" => " diamond cubic sp3 钻石",
                "29_fluorite" => " CaF2 calcium fluoride 氟化钙",
                "30_nial_b2" => " CsCl ordered alloy nickel aluminum aluminium 金属间化合物",
                _ => "",
            });
        }
        Some(PresetGroup::Battery) => text.push_str(" battery batteries electrolyte lithium 电池 电解液 锂离子 батарея батареї акумулятор електроліт"),
        Some(PresetGroup::Oled) => text.push_str(" organic light-emitting diode organic semiconductor 有机发光二极管 有机半导体 органічний світлодіод"),
        None => {}
    }
    text.to_lowercase()
}

pub(super) fn preset_search_text(preset: &PresetInfo) -> &'static str {
    preset_meta_cache()
        .iter()
        .find(|meta| meta.preset.id == preset.id)
        .map(|meta| meta.search_text.as_str())
        .unwrap_or(preset.id)
}

fn query_terms(query: &str) -> Vec<String> {
    query.split_whitespace().map(str::to_lowercase).collect()
}

fn matches_query(meta: &PresetCardMeta, terms: &[String]) -> bool {
    terms.iter().all(|term| meta.search_text.contains(term))
}

fn preset_filter_controls(
    ui: &mut Ui,
    lang: UiLang,
    active_preset_id: Option<&str>,
    search_id: egui::Id,
    group_id: egui::Id,
) -> (String, Option<PresetGroup>) {
    let mut query = ui
        .ctx()
        .data_mut(|data| data.get_temp::<String>(search_id).unwrap_or_default());
    let width = ui.available_width();
    let search_label = lang.tr(Msg::SearchPresetsIdNameOrForce);
    ui.horizontal(|ui| {
        let clear_w = if query.is_empty() { 0.0 } else { 44.0 };
        let search = ui.add(
            egui::TextEdit::singleline(&mut query)
                .hint_text(search_label)
                .desired_width((width - clear_w).max(80.0)),
        );
        glass::a11y_name(&search, search_label);
        if search.changed() {
            ui.ctx()
                .data_mut(|data| data.insert_temp(search_id, query.clone()));
        }
        if !query.is_empty() && ui.link(lang.tr(Msg::Clear)).clicked() {
            query.clear();
            ui.ctx()
                .data_mut(|data| data.insert_temp(search_id, query.clone()));
        }
    });
    ui.add_space(4.0);
    let mut group = ui.ctx().data_mut(|data| {
        *data.get_temp_mut_or_insert_with(group_id, || {
            active_preset_id
                .and_then(group_for)
                .filter(|g| *g == PresetGroup::Frontier)
        })
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        for (value, label) in [
            (None, lang.tr(Msg::All)),
            (
                Some(PresetGroup::Frontier),
                lang.tr(Msg::PresetGroupFrontier),
            ),
            (Some(PresetGroup::Battery), lang.tr(Msg::PresetGroupBattery)),
            (Some(PresetGroup::Oled), "OLED"),
        ] {
            let response = ui.selectable_value(&mut group, value, RichText::new(label).size(12.0));
            glass::a11y_selected(&response, egui::Role::RadioButton, group == value, label);
            if response.changed() {
                ui.ctx().data_mut(|data| data.insert_temp(group_id, group));
            }
        }
    });
    (query, group)
}

/// Renders the Presets tab and returns the newly selected preset if clicked.
pub fn show_presets_tab(
    ui: &mut Ui,
    lang: UiLang,
    active_preset_id: Option<&str>,
) -> Option<&'static PresetInfo> {
    section_header(
        ui,
        &format!(
            "{} ({})",
            lang.tr(Msg::CuratedScientificPresets),
            builtin_presets().len()
        ),
    );
    ui.label(
        RichText::new(lang.tr(Msg::ClickAnyPresetCardToInitializeTheGpu))
            .size(11.5)
            .color(text_secondary()),
    );
    ui.add_space(4.0);

    let search_id = egui::Id::unique("builtin_preset_search");
    let group_id = egui::Id::unique("builtin_preset_group");
    let (mut query, mut group) =
        preset_filter_controls(ui, lang, active_preset_id, search_id, group_id);
    ui.add_space(4.0);
    let terms = query_terms(&query);
    let mut chosen: Option<&'static PresetInfo> = None;

    let mut any_visible = false;
    ScrollArea::vertical()
        .id_salt(("presets_scroll", group))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for meta in preset_meta_cache()
                .iter()
                .filter(|meta| group.is_none() || group == group_for(meta.preset.id))
                .filter(|meta| matches_query(meta, &terms))
            {
                any_visible = true;
                if preset_card(ui, lang, meta, active_preset_id == Some(meta.preset.id)) {
                    chosen = Some(meta.preset);
                }
                ui.add_space(4.0);
            }
            if !any_visible {
                ui.label(lang.tr(Msg::NoMatchingPresets));
                if (!query.is_empty() || group.is_some())
                    && ui.link(lang.tr(Msg::ResetAll)).clicked()
                {
                    query.clear();
                    group = None;
                    ui.ctx().data_mut(|data| {
                        data.insert_temp(search_id, query.clone());
                        data.insert_temp(group_id, group);
                    });
                }
            }
        });
    let empty_status = if any_visible {
        ""
    } else {
        lang.tr(Msg::NoMatchingPresets)
    };
    glass::a11y_live_status_debounced(
        ui,
        ui.make_persistent_id("presets_empty_status"),
        empty_status,
        glass::LIVE_STATUS_DEBOUNCE_SECS,
    );

    chosen
}

fn preset_card(ui: &mut Ui, lang: UiLang, meta: &PresetCardMeta, is_active: bool) -> bool {
    let (title, summary) = preset_text(lang, meta.preset.id, meta.preset.name, meta.preset.summary);
    let btn_label = if is_active {
        lang.tr(Msg::ActiveReload)
    } else {
        lang.tr(Msg::LoadPreset)
    };

    let resp = card_frame(is_active)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            preset_card_header(ui, lang, meta, title, is_active);

            ui.horizontal_wrapped(|ui| {
                let sp_unit = lang.tr(Msg::Sp);
                let bonds_tag = if meta.has_bonds {
                    lang.tr(Msg::Bonds)
                } else {
                    ""
                };
                let force = match meta.force_summary.as_str() {
                    "stillinger_weber" => "SW",
                    "lennardJones" => "LJ",
                    "free gas" => match lang {
                        UiLang::Zh => "自由气体",
                        UiLang::Uk => "вільний газ",
                        UiLang::En => "free gas",
                    },
                    "yaml" => "YAML",
                    _ => &meta.force_summary,
                };
                ui.label(
                    RichText::new(format!(
                        "N={} | {} {sp_unit} | {force}{bonds_tag}",
                        meta.count, meta.species_count
                    ))
                    .size(11.0)
                    .monospace()
                    .color(accent()),
                )
                .on_hover_text(&meta.force_summary);
            });

            ui.label(RichText::new(summary).size(11.5).color(text_secondary()));

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(meta.preset.id)
                        .size(10.0)
                        .monospace()
                        .color(text_muted()),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::Frame::new()
                        .fill(if is_active { accent_dim() } else { wash(18) })
                        .stroke(egui::Stroke::new(
                            1.0,
                            if is_active { accent() } else { border() },
                        ))
                        .corner_radius(egui::CornerRadius::same(7))
                        .inner_margin(egui::Margin::symmetric(8, 2))
                        .show(ui, |ui| {
                            ui.label(RichText::new(btn_label).size(11.5).color(if is_active {
                                strong()
                            } else {
                                accent()
                            }));
                        });
                });
            });
        })
        .response;

    let card_resp = resp
        .interact(egui::Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    glass::a11y_selected(
        &card_resp,
        egui::Role::Button,
        is_active,
        format!("{title} — {btn_label}"),
    );
    glass::paint_focus_ring_rect(ui.painter(), &card_resp, card_resp.rect, 14.0);
    card_resp.clicked()
}

fn preset_card_header(
    ui: &mut Ui,
    lang: UiLang,
    meta: &PresetCardMeta,
    title: &str,
    is_active: bool,
) {
    ui.horizontal(|ui| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if meta.is_3d {
                pill_badge(ui, "3D", accent(), accent_dim());
            } else {
                pill_badge(ui, "2D", emerald(), emerald_dim());
            }
            if meta.has_anneal {
                pill_badge(ui, lang.tr(Msg::AnnealBadge), amber(), amber_dim());
            }
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(title)
                            .strong()
                            .size(13.5)
                            .color(if is_active { accent() } else { text_primary() }),
                    )
                    .truncate(),
                )
                .on_hover_text(title);
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_metadata_and_search_cover_every_registered_model() {
        let cache = preset_meta_cache();
        assert_eq!(cache.len(), builtin_presets().len());
        for meta in cache {
            let cfg = parse_yaml_config(meta.preset.yaml).unwrap();
            assert_eq!(meta.count, cfg.simulation.count, "{}", meta.preset.id);
            assert_eq!(meta.species_count, cfg.species_count());
            assert_eq!(meta.is_3d, cfg.simulation.three_dimensions);
            assert_eq!(meta.has_anneal, !cfg.annealing.is_empty());
            assert_eq!(meta.has_bonds, !cfg.bond_rules.is_empty());
            assert!(matches_query(meta, &query_terms(meta.preset.id)));
            assert!(matches_query(meta, &query_terms("   ")));
            for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
                let (title, summary) =
                    preset_text(lang, meta.preset.id, meta.preset.name, meta.preset.summary);
                assert!(matches_query(meta, &query_terms(title)));
                assert!(matches_query(meta, &query_terms(summary)));
            }
        }
        for query in ["battery", "BATTERY", "电池", "батаре", "акумулятор"] {
            let ids: Vec<_> = cache
                .iter()
                .filter(|meta| matches_query(meta, &query_terms(query)))
                .map(|meta| meta.preset.id)
                .collect();
            assert_eq!(
                ids,
                [
                    "15_electrolyte_dilute",
                    "16_electrolyte_concentrated",
                    "17_dynamic_ion_traps"
                ]
            );
        }
        for query in [
            "OLED",
            "organic light-emitting diode",
            "有机发光二极管",
            "органічний світлодіод",
        ] {
            let ids: Vec<_> = cache
                .iter()
                .filter(|meta| matches_query(meta, &query_terms(query)))
                .map(|meta| meta.preset.id)
                .collect();
            assert_eq!(
                ids,
                [
                    "18_oled_host_guest",
                    "19_oled_bilayer_interface",
                    "20_oled_emitter_aggregation"
                ]
            );
        }
        let ids: Vec<_> = cache
            .iter()
            .filter(|meta| matches_query(meta, &query_terms("17 lithium")))
            .map(|meta| meta.preset.id)
            .collect();
        assert_eq!(ids, ["17_dynamic_ion_traps"]);
    }

    #[test]
    fn advanced_materials_filter_and_cross_language_search_agree() {
        let catalog = preset_meta_cache();
        let advanced: Vec<_> = catalog
            .iter()
            .filter(|meta| group_for(meta.preset.id) == Some(PresetGroup::Frontier))
            .collect();
        assert_eq!(advanced.len(), 10);
        for query in ["前沿材料", "Advanced materials", "Нові матеріали"] {
            let terms = query_terms(query);
            assert!(catalog.iter().all(|meta| matches_query(meta, &terms)
                == (group_for(meta.preset.id) == Some(PresetGroup::Frontier))));
        }
        for (query, number) in [
            ("石墨烯 SW", "21"),
            ("MoS2", "22"),
            ("钙钛矿", "23"),
            ("CrMnFeCoNi", "24"),
            ("COF", "25"),
            ("笼目", "26"),
            ("h-BN", "27"),
            ("diamond", "28"),
            ("CaF2", "29"),
            ("NiAl", "30"),
        ] {
            let found: Vec<_> = advanced
                .iter()
                .filter(|meta| matches_query(meta, &query_terms(query)))
                .map(|meta| meta.preset.id)
                .collect();
            assert_eq!(found, [hive_core::find_preset(number).unwrap().id]);
        }
    }

    #[test]
    fn frontier_filter_combines_with_search_and_survives_language_changes() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let count_cards = |lang| {
            let mut output = ctx.run_ui(Default::default(), |ui| {
                show_presets_tab(ui, lang, Some("21_graphene"));
            });
            output.textures_delta.clear();
            let update = output.platform_output.accesskit_update.unwrap();
            update
                .nodes
                .iter()
                .filter(|(_, n)| n.role() == egui::Role::Button)
                .count()
        };
        assert_eq!(count_cards(UiLang::Zh), 10);
        ctx.data_mut(|data| {
            data.insert_temp(
                egui::Id::unique("builtin_preset_search"),
                "钙钛矿".to_string(),
            )
        });
        assert_eq!(count_cards(UiLang::En), 1);
        ctx.data_mut(|data| {
            data.insert_temp(
                egui::Id::unique("builtin_preset_search"),
                "OLED".to_string(),
            )
        });
        assert_eq!(count_cards(UiLang::Uk), 0);
    }

    #[test]
    fn search_exposes_last_preset_as_a_focusable_localized_card() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let preset = builtin_presets().last().unwrap();
        let query = preset.id.to_string();
        ctx.data_mut(|d| d.insert_temp(egui::Id::unique("builtin_preset_search"), query.clone()));
        let mut out = ctx.run_ui(Default::default(), |ui| {
            show_presets_tab(ui, UiLang::Uk, Some(preset.id));
        });
        out.textures_delta.clear();
        let update = out.platform_output.accesskit_update.unwrap();
        let buttons: Vec<_> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Button)
            .collect();
        assert_eq!(buttons.len(), 1);
        let title = preset_text(UiLang::Uk, preset.id, preset.name, preset.summary).0;
        assert!(buttons[0].1.label().unwrap().contains(title));
        assert_eq!(buttons[0].1.toggled(), Some(egui::accesskit::Toggled::True));
        let mut next = ctx.run_ui(Default::default(), |ui| {
            show_presets_tab(ui, UiLang::En, Some(preset.id));
        });
        next.textures_delta.clear();
        assert_eq!(
            ctx.data_mut(|data| data.get_temp::<String>(egui::Id::unique("builtin_preset_search"))),
            Some(query)
        );
    }

    #[test]
    fn preset_cards_have_single_focusable_button_per_card_with_accesskit_labels() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let first_id = builtin_presets()[0].id;

        let mut out = ctx.run_ui(Default::default(), |ui| {
            let _ = show_presets_tab(ui, UiLang::En, Some(first_id));
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let buttons: Vec<_> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Button)
            .collect();
        // Exactly one button per built-in preset (no duplicate inner load button focus stop).
        assert_eq!(buttons.len(), builtin_presets().len());
        assert!(buttons.iter().any(|(_, n)| {
            n.label()
                .is_some_and(|l| l.contains(builtin_presets()[0].name) && l.contains("Active"))
                && n.toggled() == Some(egui::accesskit::Toggled::True)
        }));
        assert!(buttons
            .iter()
            .all(|(_, n)| n.label().is_some_and(|l| !l.is_empty())));
    }

    #[test]
    fn preset_search_input_emits_localized_accesskit_name() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        for (lang, expected) in [
            (UiLang::En, "Search presets (ID, name or force)"),
            (UiLang::Zh, "搜索预设（ID、名称或力场）"),
        ] {
            let mut out = ctx.run_ui(Default::default(), |ui| {
                let _ = show_presets_tab(ui, lang, None);
            });
            out.textures_delta.clear();
            let update = out
                .platform_output
                .accesskit_update
                .expect("accesskit update");
            let (_, search_node) = update
                .nodes
                .iter()
                .find(|(_, n)| n.role() == egui::Role::TextInput)
                .expect("preset search TextInput node");
            assert_eq!(search_node.label(), Some(expected));
        }
    }

    #[test]
    fn presets_empty_state_emits_debounced_polite_live_status_without_per_frame_duplicates() {
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let run_at = |time: f64, query: &str| {
            ctx.data_mut(|d| {
                d.insert_temp(egui::Id::unique("builtin_preset_search"), query.to_string());
            });
            let mut out = ctx.run_ui(
                egui::RawInput {
                    time: Some(time),
                    ..Default::default()
                },
                |ui| {
                    let _ = show_presets_tab(ui, UiLang::En, None);
                },
            );
            out.textures_delta.clear();
            let update = out
                .platform_output
                .accesskit_update
                .expect("accesskit update");
            update
                .nodes
                .iter()
                .find(|(_, n)| n.role() == egui::accesskit::Role::Status)
                .map(|(_, n)| n.clone())
                .expect("persistent Status live region")
        };

        // Mounted empty while presets match.
        let s0 = run_at(0.0, "");
        assert_eq!(s0.live(), Some(egui::accesskit::Live::Polite));
        assert!(s0.is_live_atomic());
        assert_eq!(s0.label(), Some(""));

        // Rapid typing within 250ms debounce window does not emit yet.
        let s1 = run_at(0.05, "zzzz_none_1");
        assert_eq!(s1.label(), Some(""));
        let s2 = run_at(0.15, "zzzz_none_12");
        assert_eq!(s2.label(), Some(""));

        // After 250ms settles, announces "No matching presets." politely.
        let s3 = run_at(0.35, "zzzz_none_12");
        assert_eq!(s3.live(), Some(egui::accesskit::Live::Polite));
        assert!(s3.is_live_atomic());
        assert_eq!(s3.label(), Some(UiLang::En.tr(Msg::NoMatchingPresets)));
    }
}
