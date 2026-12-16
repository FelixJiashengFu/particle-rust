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
        for lang in UiLang::ALL {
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
