use hive_analytics::{
    thermo_summary, ClusterResult, DensityProfile, Ensemble, MsdPoint, RdfResult, ThermoPoint,
    VelocityHistogram,
};
use hive_core::{IntegratorMode, ParticleSnapshot, ThermostatMode};

use crate::app_state::{ActivePlotBrush, StudioState};
use crate::ui::i18n::{Msg, UiLang};

use super::clusters::clusters_section;
use super::statistics::statistics_grid;
use super::*;

#[test]
fn heavy_analytics_threshold_and_bilingual_notices() {
    assert_eq!(HEAVY_ANALYTICS_LIMIT, 12_000);
    assert!(!heavy_analytics_paused(0));
    assert!(!heavy_analytics_paused(HEAVY_ANALYTICS_LIMIT));
    assert!(heavy_analytics_paused(HEAVY_ANALYTICS_LIMIT + 1));

    let en = heavy_analytics_notice_text(
        UiLang::En,
        Msg::RdfAndStructureFactor,
        Msg::ClickComputeRdfToRefreshManually,
    );
    assert!(en.contains("12000"));
    assert!(en.contains("paused"));
    assert!(en.contains("Compute RDF"));

    let zh = heavy_analytics_notice_text(
        UiLang::Zh,
        Msg::MetricOrderParameter,
        Msg::ClickComputeOrderToComputeManually,
    );
    assert!(zh.contains("12000"));
    assert!(zh.contains("暂停"));
    assert!(zh.contains("计算序参量"));
}

#[test]
fn robust_range_ignores_a_start_up_spike_only() {
    let mut energies: Vec<f64> = (0..200)
        .map(|i| -18_000.0 + (i as f64).sin() * 50.0)
        .collect();
    assert_eq!(robust_range(&energies), None, "no spike, no override");
    energies[0] = 2.9e20;
    let (lo, hi) = robust_range(&energies).expect("spike detected");
    assert!(lo > -18_200.0 && hi < -17_800.0, "{lo}..{hi}");
    assert_eq!(robust_range(&[1.0, f64::NAN]), None);
}

#[test]
fn a_short_history_still_hides_its_start_up_samples() {
    let mut e: Vec<f64> = (0..40).map(|i| -100.0 - i as f64 * 0.5).collect();
    e[0] = 2.0e5;
    e[1] = 6.0e4;
    e[2] = 1.5e4;
    let (lo, hi) = robust_range_series(&[e.clone()]).expect("spike hidden");
    assert!(lo > -130.0 && hi < -90.0, "{lo}..{hi}");
    let calm: Vec<f64> = (0..40).map(|i| (i as f64).sin()).collect();
    assert_eq!(robust_range_series(&[calm]), None);
}

#[test]
fn ensembles_and_error_formatting() {
    let mut cfg = hive_core::parse_yaml_config(hive_core::builtin_presets()[0].yaml).unwrap();
    cfg.simulation.integrator = IntegratorMode::VelocityVerlet;
    cfg.simulation.thermostat = ThermostatMode::None;
    assert_eq!(ensemble_of(&cfg, false), (Ensemble::Nve, true));
    assert_eq!(ensemble_of(&cfg, true), (Ensemble::Nvt, false));
    cfg.simulation.thermostat = ThermostatMode::Berendsen;
    assert_eq!(ensemble_of(&cfg, false), (Ensemble::Nvt, false));
    cfg.simulation.thermostat = ThermostatMode::Langevin;
    assert_eq!(ensemble_of(&cfg, false), (Ensemble::Nvt, true));
    assert_eq!(format_pm(1.23456, 0.012), "1.235 ± 0.012");
    assert_eq!(format_pm(-18000.0, 30.0), "-18000 ± 30");
    assert_eq!(format_pm(3.0e7, 1.0e4), "3.000 × 10^{7} ± 1.0 × 10^{4}");
    assert_eq!(format_pm(f64::NAN, 1.0), "—");
}

#[test]
fn plot_buffers_rebuild_only_when_their_data_changes() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("state");
    state.chrome.panels.inspector.open = true;
    state.chrome.right_tab = crate::app_state::RightTab::Analytics;
    let mut cache = AnalyticsCache::new();
    for i in 0..64 {
        cache.push_thermo(sample_thermo_point(i, false));
    }
    let ctx = egui::Context::default();
    let frame = |state: &mut StudioState, cache: &mut AnalyticsCache| {
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let _ = show_analytics_tab(ui, state, cache);
        });
        out.textures_delta.clear();
    };

    frame(&mut state, &mut cache);
    let after_first = cache.plot_buffers.rebuild_count();
    assert!(after_first > 0, "the first frame builds the thermo buffers");
    let ke = cache.plot_buffers.get(("thermo", 0));
    assert_eq!(ke.len(), 64);
    assert_eq!(ke[3].x, sample_thermo_point(3, false).time);
    assert_eq!(ke[3].y, sample_thermo_point(3, false).kinetic_energy as f64);

    frame(&mut state, &mut cache);
    assert_eq!(
        cache.plot_buffers.rebuild_count(),
        after_first,
        "an unchanged frame rebuilds nothing"
    );

    cache.push_thermo(sample_thermo_point(64, false));
    frame(&mut state, &mut cache);
    assert!(cache.plot_buffers.rebuild_count() > after_first);
    assert_eq!(cache.plot_buffers.get(("thermo", 0)).len(), 65);
}

fn sample_thermo_point(i: usize, spike: bool) -> ThermoPoint {
    let base = -100.0 - i as f32 * 0.5;
    let pe = if spike { 2.0e5 } else { base };
    let ke = 50.0 + (i as f32).sin() * 2.0;
    ThermoPoint {
        step: i as u64,
        time: i as f64 * 0.1,
        kinetic_energy: ke,
        potential_energy: pe,
        total_energy: ke + pe,
        temperature: 1.0 + (i as f32 * 0.3).cos() * 0.05,
        msqv: 2.0,
        pressure: 0.5 + (i as f32 * 0.2).sin() * 0.02,
        per_species_msqv: Vec::new(),
    }
}

fn sample_snapshot(time: f64, x_offset: f32) -> ParticleSnapshot {
    ParticleSnapshot {
        step: (time * 10.0) as u64,
        sim_time: time,
        box_size: [20.0, 20.0, 20.0],
        is_3d: false,
        boundary: hive_core::BoundaryMode::Periodic,
        positions: vec![[x_offset, 0.0, 0.0], [1.0 + x_offset * 1.5, 0.0, 0.0]],
        unwrapped_positions: vec![[x_offset, 0.0, 0.0], [1.0 + x_offset * 1.5, 0.0, 0.0]],
        velocities: vec![[1.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        forces: vec![[0.0, 0.0, 0.0]; 2],
        types: vec![0, 0],
        cluster_ids: None,
        species_names: vec!["A".into()].into(),
        species_masses: vec![1.0].into(),
        species_radii: vec![0.5].into(),
        orig_ids: vec![0, 1],
        potential_energies: vec![-1.0, -1.0],
        local_counts: vec![1.0, 1.0],
    }
}

#[test]
fn narrow_statistics_fit_inside_the_card_in_every_language() {
    let points: Vec<_> = (0..40).map(|i| sample_thermo_point(i, false)).collect();
    let mut summary = thermo_summary(&points, 200, false, Ensemble::Nvt, 0.2).unwrap();
    summary.pressure.drift = -1.03e-6;
    let ctx = egui::Context::default();
    crate::ui::theme::install_fonts(&ctx, Default::default());
    for lang in [UiLang::Zh, UiLang::En, UiLang::Uk] {
        let mut frame = ctx.run_ui(Default::default(), |ui| {
            ui.set_width(212.0);
            statistics_grid(ui, lang, &summary);
            assert!(
                ui.min_rect().width() <= 213.0,
                "{lang:?}: {:?}",
                ui.min_rect()
            );
        });
        frame.textures_delta.clear();
    }
}

#[test]
fn analytics_cache_hits_and_invalidates_thermo_derived_entries() {
    let mut cache = AnalyticsCache::new();
    for i in 0..40 {
        cache.push_thermo(sample_thermo_point(i, i < 3));
    }
    let gen0 = cache.thermo_gen;
    assert_eq!(gen0, 40);

    let r_pe = cache.robust_range(1 << 1);
    assert!(r_pe.is_some());
    assert_eq!(
        cache.cached_robust_range.map(|(k, _)| k),
        Some((gen0, 1 << 1))
    );
    assert_eq!(cache.robust_range(1 << 1), r_pe);
    assert_eq!(cache.robust_range(1 << 0), None);
    assert_eq!(
        cache.cached_robust_range.map(|(k, _)| k),
        Some((gen0, 1 << 0))
    );

    let sum_nvt = cache
        .thermo_summary(64, false, Ensemble::Nvt, 0.2)
        .expect("summary")
        .clone();
    assert_eq!(
        cache.thermo_summary(64, false, Ensemble::Nvt, 0.2),
        Some(&sum_nvt)
    );
    let sum_discard = cache
        .thermo_summary(64, false, Ensemble::Nvt, 0.5)
        .expect("summary with 0.5 discard")
        .clone();
    assert_ne!(sum_discard.temperature.n, sum_nvt.temperature.n);

    let sum_nve = cache
        .thermo_summary(64, false, Ensemble::Nve, 0.5)
        .expect("nve summary")
        .clone();
    assert_eq!(sum_nve.ensemble, Ensemble::Nve);

    cache.push_thermo(sample_thermo_point(40, false));
    assert_eq!(cache.thermo_gen, gen0 + 1);
    assert!(cache.cached_robust_range.is_none());
    assert!(cache.cached_thermo_summary.is_none());

    let _ = cache.thermo_summary(64, false, Ensemble::Nvt, 0.2);
    cache.clear_thermo();
    assert_eq!(cache.thermo_gen, gen0 + 2);
    assert!(cache.cached_robust_range.is_none());
    assert!(cache.cached_thermo_summary.is_none());
    assert!(cache
        .thermo_summary(64, false, Ensemble::Nvt, 0.2)
        .is_none());
}

#[test]
fn analytics_cache_hits_and_invalidates_msd_and_order() {
    let mut cache = AnalyticsCache::new();
    let snap0 = sample_snapshot(0.0, 0.0);
    cache.reset_msd(&snap0);
    let gen_after_reset = cache.msd_gen;
    for i in 1..=12 {
        let t = i as f64 * 0.5;
        let snap = sample_snapshot(t, (t as f32).sqrt());
        cache.sample_msd(&snap);
    }
    let gen1 = cache.msd_gen;
    assert_eq!(gen1, gen_after_reset + 12);

    let fit_20 = cache.diffusion_fit(false, 0.2).expect("fit at 0.2 skip");
    assert_eq!(cache.diffusion_fit(false, 0.2), Some(fit_20));
    let fit_50 = cache.diffusion_fit(false, 0.5).expect("fit at 0.5 skip");
    assert_ne!(fit_50.t_from, fit_20.t_from);
    let fit_3d = cache.diffusion_fit(true, 0.5).expect("3d fit");
    assert!((fit_3d.d * 3.0 - fit_50.d * 2.0).abs() < 1e-12);

    cache.push_msd_sample(MsdPoint {
        time: 6.5,
        msd: 6.5,
        diffusion_coeff: 0.25,
    });
    assert_eq!(cache.msd_gen, gen1 + 1);
    assert!(cache.cached_diffusion_fit.is_none());
    assert!(cache.diffusion_fit(false, 0.2).is_some());

    cache.reset_msd(&snap0);
    assert_eq!(cache.msd_gen, gen1 + 2);
    assert!(cache.cached_diffusion_fit.is_none());
    assert!(cache.diffusion_fit(false, 0.2).is_none());

    let ord_gen0 = cache.order_gen;
    let ord = hive_analytics::compute_order_metrics(&snap0, None);
    cache.set_order(ord.clone(), &snap0);
    assert_eq!(cache.order_gen, ord_gen0 + 1);
    cache.set_order_precomputed(
        ord,
        snap0.orig_ids.clone(),
        snap0.sim_time + 1.0,
        snap0.is_3d,
        true,
    );
    assert_eq!(cache.order_gen, ord_gen0 + 2);

    cache.clear_all();
    assert_eq!(cache.order_gen, ord_gen0 + 3);
    assert!(cache.cached_robust_range.is_none());
    assert!(cache.cached_thermo_summary.is_none());
    assert!(cache.cached_diffusion_fit.is_none());
}

fn populated_analytics_cache() -> AnalyticsCache {
    let mut cache = AnalyticsCache::new();
    cache.n_particles = 200;
    for i in 0..32 {
        cache.push_thermo(sample_thermo_point(i, false));
    }
    cache.set_velocity_hist(Some(VelocityHistogram {
        bin_centers: vec![0.5, 1.5, 2.5, 3.5],
        densities: vec![0.2, 0.5, 0.25, 0.05],
        maxwell_boltzmann: vec![0.18, 0.48, 0.26, 0.08],
        mean_speed: 1.6,
        rms_speed: 1.8,
    }));
    let snap0 = sample_snapshot(0.0, 0.0);
    cache.set_rdf(
        RdfResult {
            r_bins: vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            total_gr: vec![0.0, 2.5, 0.8, 1.2, 0.95, 1.0],
            pair_gr: vec![("A–A".into(), vec![0.0, 2.5, 0.8, 1.2, 0.95, 1.0])],
        },
        &snap0,
    );
    cache.reset_msd(&snap0);
    for i in 1..=8 {
        let t = i as f64 * 0.5;
        cache.sample_msd(&sample_snapshot(t, (t as f32).sqrt()));
    }
    let ord = hive_analytics::compute_order_metrics(&snap0, None);
    cache.set_order(ord.clone(), &snap0);
    cache.set_order_precomputed(ord, snap0.orig_ids.clone(), 1.0, snap0.is_3d, true);
    cache.set_clusters(Some(ClusterResult {
        assignments_by_orig_id: vec![0, 0, 1, -1],
        num_clusters: 2,
        noise_count: 1,
        largest_cluster: 2,
        mean_size: 1.5,
        sizes: vec![2, 1],
        size_histogram: vec![(1, 1), (2, 1)],
    }));
    cache.set_density_profile(Some(DensityProfile {
        axis: 0,
        centers: vec![2.5, 7.5, 12.5, 17.5],
        total: vec![0.4, 0.6, 0.5, 0.3],
        per_species: vec![
            ("A".into(), vec![0.3, 0.4, 0.2, 0.1]),
            ("B".into(), vec![0.1, 0.2, 0.3, 0.2]),
        ],
        segregation: 0.42,
    }));
    cache
}

#[test]
fn headless_analytics_plotting_sections_render_all_plots_and_buffers() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    state.analytics.rdf_show_pairs = true;
    state.analytics.active_brush = Some(ActivePlotBrush::Velocity { min: 0.5, max: 2.0 });
    let mut cache = populated_analytics_cache();

    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(420.0, 2200.0));
    let mut action = AnalyticsAction::None;
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            action = show_analytics_tab(ui, &mut state, &mut cache);
        },
    );
    out.textures_delta.clear();

    assert_eq!(action, AnalyticsAction::None);
    assert_eq!(cache.plot_buffers.get(("thermo", 0)).len(), 32);
    assert_eq!(cache.plot_buffers.get(("rdf_total", 0)).len(), 6);
    assert_eq!(cache.plot_buffers.get(("rdf_pair", 0)).len(), 6);
}

#[test]
fn headless_density_axis_mismatch_clears_stale_brush_and_heavy_notice_renders() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    state.analytics.density_axis = 1;
    state.analytics.materials.axis = 1;
    state.analytics.active_brush = Some(ActivePlotBrush::Density {
        axis: 0,
        min: 1.0,
        max: 5.0,
    });
    let mut cache = populated_analytics_cache();
    cache.n_particles = HEAVY_ANALYTICS_LIMIT + 1;

    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(420.0, 2200.0));
    let mut out = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |ui| {
            let _ = show_analytics_tab(ui, &mut state, &mut cache);
        },
    );
    out.textures_delta.clear();
    assert!(
        state.analytics.active_brush.is_none(),
        "stale density brush from another axis should clear on render"
    );
}

#[test]
fn dbscan_species_combo_links_accesskit_label() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, UiLang::En).expect("preset");
    let cache = AnalyticsCache::default();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();

    let mut action = AnalyticsAction::None;
    let mut out = ctx.run_ui(Default::default(), |ui| {
        clusters_section(ui, &mut state, &cache, &mut action);
    });
    out.textures_delta.clear();
    let update = out
        .platform_output
        .accesskit_update
        .expect("accesskit update");

    let combo_labels: Vec<String> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::Role::ComboBox)
        .filter_map(|(_, n)| {
            n.labelled_by().iter().find_map(|id| {
                update
                    .nodes
                    .iter()
                    .find(|(nid, _)| nid == id)
                    .and_then(|(_, l)| l.value().or_else(|| l.label()))
                    .map(ToOwned::to_owned)
            })
        })
        .collect();
    assert_eq!(combo_labels, vec!["Species".to_string()]);
}

#[test]
fn analytics_sliders_link_accesskit_labels_in_all_locales() {
    for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
        let preset = &hive_core::builtin_presets()[0];
        let mut state = StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("preset");
        let mut cache = populated_analytics_cache();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();

        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(480.0, 3600.0),
            )),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            let _ = show_analytics_tab(ui, &mut state, &mut cache);
        });
        out.textures_delta.clear();
        let update = out
            .platform_output
            .accesskit_update
            .expect("accesskit update");

        let slider_names: Vec<Option<String>> = update
            .nodes
            .iter()
            .filter(|(_, n)| n.role() == egui::Role::Slider)
            .map(|(_, n)| crate::ui::theme::accesskit_resolved_name(&update, n))
            .collect();

        assert!(
            slider_names.len() >= 8,
            "{lang:?}: expected at least 8 analytics sliders, got {}: {slider_names:?}",
            slider_names.len()
        );
        assert!(
            slider_names.iter().all(|n| n.is_some()),
            "{lang:?}: unlabeled Slider in analytics_tab: {slider_names:?}"
        );

        let resolved: Vec<&str> = slider_names.iter().filter_map(|n| n.as_deref()).collect();
        for msg in [
            Msg::ClusterRadius,
            Msg::MinPoints,
            Msg::Bins,
            Msg::CutoffRadius,
            Msg::FitSkipsFirst,
            Msg::StatisticsDiscardFirst,
            Msg::SlabsUnit,
        ] {
            let expected = lang.tr(msg);
            assert!(
                resolved.contains(&expected),
                "{lang:?}: missing analytics slider label `{expected}` in {resolved:?}"
            );
        }
        // Bins appears twice (velocity + RDF).
        let bins_count = resolved
            .iter()
            .filter(|&&n| n == lang.tr(Msg::Bins))
            .count();
        assert!(
            bins_count >= 2,
            "{lang:?}: expected at least 2 Bins sliders, got {bins_count} in {resolved:?}"
        );
    }
}

#[test]
fn analytics_content_stays_inside_narrow_viewports_in_all_languages() {
    for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
        for width in [260.0, 280.0, 320.0, 420.0] {
            let preset = hive_core::find_preset("18_oled_host_guest").unwrap();
            let mut state =
                StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, lang).unwrap();
            let mut cache = populated_analytics_cache();
            let snapshot =
                hive_core::CpuSimulation::new(&state.sim.effective_config, 42).snapshot();
            cache.materials = Some(
                hive_analytics::materials_morphology(&snapshot, state.analytics.materials).unwrap(),
            );
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let mut csv_buttons = 0;
            for _ in 0..3 {
                let mut out = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, 2400.0),
                        )),
                        ..Default::default()
                    },
                    |ui| {
                        show_analytics_tab(ui, &mut state, &mut cache);
                    },
                );
                if let Some(update) = &out.platform_output.accesskit_update {
                    for (_, node) in &update.nodes {
                        if node.role() == egui::Role::Button
                            && node.label().is_some_and(|l| {
                                l.starts_with(lang.tr(crate::ui::i18n::Msg::SaveCsv))
                            })
                        {
                            csv_buttons += 1;
                            let bounds = node.bounds().expect("CSV action bounds");
                            assert!(
                                bounds.x0 >= 0.0 && bounds.x1 <= width as f64 + 1.0,
                                "CSV clipped: {bounds:?} at {width}"
                            );
                        }
                    }
                }
                let (content, viewport) = ctx.data(|data| {
                    data.get_temp::<(egui::Rect, egui::Rect)>(egui::Id::unique(
                        "analytics_layout_bounds",
                    ))
                    .unwrap()
                });
                assert!(
                    content.width() <= viewport.width() + 1.0,
                    "{lang:?}/{width}: content {content:?} exceeds viewport {viewport:?}"
                );
                out.textures_delta.clear();
            }
            assert!(
                csv_buttons >= 2,
                "CSV controls must be exposed for layout checks"
            );
        }
    }
}

#[test]
fn thermo_plot_click_emits_seek_time_and_drag_is_ignored() {
    let preset = &hive_core::builtin_presets()[0];
    let mut state =
        StudioState::from_yaml(preset.yaml, Some(preset.id.into()), None, 1, UiLang::En).unwrap();
    let mut cache = populated_analytics_cache();
    cache.active_sim_time = Some(2.5);
    let ctx = egui::Context::default();
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(420.0, 900.0));

    let run = |events: Vec<egui::Event>,
               state: &mut StudioState,
               cache: &mut AnalyticsCache|
     -> (AnalyticsAction, egui::Rect) {
        let mut action = AnalyticsAction::None;
        let mut plot_rect = egui::Rect::NOTHING;
        let mut out = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ui| {
                let start_y = ui.cursor().top();
                action = show_analytics_tab(ui, state, cache);
                // The thermo plot sits near the top of the Analytics tab.
                plot_rect = egui::Rect::from_min_max(
                    egui::pos2(20.0, start_y + 150.0),
                    egui::pos2(380.0, start_y + 260.0),
                );
            },
        );
        out.textures_delta.clear();
        (action, plot_rect)
    };

    // Warm up plot layout bounds.
    let (_, plot_rect) = run(vec![], &mut state, &mut cache);
    let _ = run(vec![], &mut state, &mut cache);

    // Primary click inside thermo_plot emits SeekTime with a finite time.
    let click_pos = plot_rect.center();
    let _ = run(
        vec![egui::Event::PointerMoved(click_pos)],
        &mut state,
        &mut cache,
    );
    let _ = run(
        vec![egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    let (click_action, _) = run(
        vec![egui::Event::PointerButton {
            pos: click_pos,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    assert!(
        matches!(click_action, AnalyticsAction::SeekTime(t) if t.is_finite()),
        "expected SeekTime on plot primary click, got {click_action:?}"
    );

    // Dragging across thermo_plot (pan gesture) must not emit SeekTime.
    let drag_start = plot_rect.center() - egui::vec2(40.0, 0.0);
    let drag_end = plot_rect.center() + egui::vec2(40.0, 0.0);
    let _ = run(
        vec![egui::Event::PointerMoved(drag_start)],
        &mut state,
        &mut cache,
    );
    let _ = run(
        vec![egui::Event::PointerButton {
            pos: drag_start,
            button: egui::PointerButton::Primary,
            pressed: true,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    let _ = run(
        vec![egui::Event::PointerMoved(drag_end)],
        &mut state,
        &mut cache,
    );
    let (drag_action, _) = run(
        vec![egui::Event::PointerButton {
            pos: drag_end,
            button: egui::PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }],
        &mut state,
        &mut cache,
    );
    assert_eq!(
        drag_action,
        AnalyticsAction::None,
        "dragging to pan must not trigger SeekTime"
    );
}

#[test]
fn csv_export_buttons_meet_24px_target_size_and_unique_accesskit_labels_in_all_languages() {
    use std::collections::HashSet;

    let preset = &hive_core::builtin_presets()[0];
    for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("valid preset");
        let mut cache = AnalyticsCache::new();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::ui::theme::install_fonts(&ctx, Default::default());
        crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());

        let mut last_update = None;
        for _ in 0..2 {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(320.0, 4000.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    show_analytics_tab(ui, &mut state, &mut cache);
                },
            );
            last_update = out.platform_output.accesskit_update.take();
            out.textures_delta.clear();
        }

        let update = last_update.expect("accesskit update");
        let save_csv = lang.tr(Msg::SaveCsv);
        let order_csv = lang.tr(Msg::OrderCsv);

        // No bare generic Save CSV or Order CSV labels may remain.
        for (_, node) in &update.nodes {
            if node.role() == egui::Role::Button {
                assert_ne!(node.label(), Some(save_csv), "{lang:?}: bare Save CSV");
                assert_ne!(node.label(), Some(order_csv), "{lang:?}: bare Order CSV");
            }
        }

        let expected: Vec<(String, &str)> = vec![
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N1ThermodynamicsTimeSeries)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N2VelocityMaxwellBoltzmann)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N3RadialDistribution)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N4OrderParametersAndMsd)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::OrderCsv, lang.tr(Msg::N4OrderParametersAndMsd)),
                order_csv,
            ),
            (
                csv_export_label(
                    lang,
                    Msg::SaveCsv,
                    lang.tr(Msg::N5UniversalDbscanClustering),
                ),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N6StaticStructureFactor)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N7DensityProfile)),
                save_csv,
            ),
            (
                csv_export_label(lang, Msg::SaveCsv, lang.tr(Msg::N8MaterialMorphology)),
                save_csv,
            ),
        ];

        let mut seen = HashSet::new();
        for (expected_label, visible) in &expected {
            assert!(
                expected_label.contains(visible),
                "{lang:?}: Label in Name violated for {expected_label:?} (visible {visible:?})"
            );
            assert!(seen.insert(expected_label.clone()));
            let matches: Vec<_> = update
                .nodes
                .iter()
                .filter(|(_, n)| {
                    n.role() == egui::Role::Button && n.label() == Some(expected_label.as_str())
                })
                .collect();
            assert_eq!(
                matches.len(),
                1,
                "{lang:?}: expected exactly one CSV button labeled {expected_label:?}, found {}",
                matches.len()
            );
            let node = &matches[0].1;
            assert!(
                node.is_disabled(),
                "{lang:?}: empty-cache CSV button {expected_label:?} should report disabled state"
            );
            let bounds = node.bounds().expect("CSV button bounds");
            let w = bounds.x1 - bounds.x0;
            let h = bounds.y1 - bounds.y0;
            assert!(
                w >= 24.0 && h >= 24.0,
                "{lang:?}: CSV button {expected_label:?} too small: {w:.1}x{h:.1}"
            );
        }
    }
}

#[test]
fn density_and_materials_axis_selectables_emit_unique_labels_and_toggled_state() {
    let preset = &hive_core::builtin_presets()[0];
    for lang in [UiLang::En, UiLang::Zh, UiLang::Uk] {
        let mut state =
            StudioState::from_yaml(preset.yaml, None, None, 1, lang).expect("valid preset");
        state.sim.effective_config.simulation.three_dimensions = true;
        state.analytics.density_axis = 0; // x
        state.analytics.materials.axis = 2; // z
        let mut cache = AnalyticsCache::new();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        crate::ui::theme::apply_palette(&ctx, &crate::ui::themes::Palette::default());

        let run_and_get = |state: &mut StudioState, cache: &mut AnalyticsCache| {
            let mut out = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(320.0, 4000.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    show_analytics_tab(ui, state, cache);
                },
            );
            let update = out
                .platform_output
                .accesskit_update
                .take()
                .expect("accesskit update");
            out.textures_delta.clear();
            update
        };

        let _ = run_and_get(&mut state, &mut cache);
        let update = run_and_get(&mut state, &mut cache);

        for (k, axis) in ["x", "y", "z"].iter().enumerate() {
            let density_label = axis_selectable_label(lang, Msg::N7DensityProfile, Msg::Axis, axis);
            let materials_label =
                axis_selectable_label(lang, Msg::N8MaterialMorphology, Msg::ProfileAxis, axis);
            assert!(density_label.contains(axis));
            assert!(materials_label.contains(axis));
            assert_ne!(density_label, materials_label);

            let (_, d_node) = update
                .nodes
                .iter()
                .find(|(_, n)| n.label() == Some(density_label.as_str()))
                .unwrap_or_else(|| panic!("{lang:?}: missing density axis {density_label:?}"));
            assert_eq!(
                d_node.toggled(),
                Some(if k == 0 {
                    egui::accesskit::Toggled::True
                } else {
                    egui::accesskit::Toggled::False
                })
            );

            let (_, m_node) = update
                .nodes
                .iter()
                .find(|(_, n)| n.label() == Some(materials_label.as_str()))
                .unwrap_or_else(|| panic!("{lang:?}: missing materials axis {materials_label:?}"));
            assert_eq!(
                m_node.toggled(),
                Some(if k == 2 {
                    egui::accesskit::Toggled::True
                } else {
                    egui::accesskit::Toggled::False
                })
            );
        }

        // Toggle both axes and confirm AccessKit Toggled state updates accordingly.
        state.analytics.density_axis = 1;
        state.analytics.materials.axis = 0;
        let updated = run_and_get(&mut state, &mut cache);
        let d_y = axis_selectable_label(lang, Msg::N7DensityProfile, Msg::Axis, "y");
        let m_x = axis_selectable_label(lang, Msg::N8MaterialMorphology, Msg::ProfileAxis, "x");
        assert!(updated.nodes.iter().any(|(_, n)| {
            n.label() == Some(d_y.as_str()) && n.toggled() == Some(egui::accesskit::Toggled::True)
        }));
        assert!(updated.nodes.iter().any(|(_, n)| {
            n.label() == Some(m_x.as_str()) && n.toggled() == Some(egui::accesskit::Toggled::True)
        }));
    }
}

#[test]
fn brush_range_normalization_handles_swapped_and_cluster_integer_bounds() {
    use super::brush::{
        apply_brush_draft, cluster_brush_from_bounds, normalize_brush_range,
        normalize_cluster_brush_range,
    };

    assert_eq!(normalize_brush_range(3.0, 1.5), (1.5, 3.0));
    assert_eq!(normalize_brush_range(-4.0, -9.5), (-9.5, -4.0));
    assert_eq!(normalize_brush_range(f64::NAN, 2.0), (0.0, 2.0));
    let (min, max) = normalize_brush_range(f64::MIN, f64::MAX);
    assert_eq!((min as f32, max as f32), (f32::MIN, f32::MAX));

    assert_eq!(normalize_cluster_brush_range(5.0, 2.0), (2.0, 5.0));
    assert_eq!(normalize_cluster_brush_range(-3.0, 0.2), (1.0, 1.0));
    assert_eq!(normalize_cluster_brush_range(2.4, 4.6), (2.0, 5.0));

    assert_eq!(
        cluster_brush_from_bounds(3.0, 3.0),
        ActivePlotBrush::ClusterSize {
            min_size: 2.55,
            max_size: 3.45,
        }
    );
    assert_eq!(
        cluster_brush_from_bounds(6.0, 2.0),
        ActivePlotBrush::ClusterSize {
            min_size: 2.0,
            max_size: 6.0,
        }
    );

    let mut vel_draft = (3.0, 1.5);
    let mut active = None;
    apply_brush_draft(BrushKind::Velocity, &mut vel_draft, &mut active);
    assert_eq!(vel_draft, (1.5, 3.0));
    assert_eq!(
        active,
        Some(ActivePlotBrush::Velocity { min: 1.5, max: 3.0 })
    );

    let mut cl_draft = (0.2, 4.4);
    apply_brush_draft(BrushKind::ClusterSize, &mut cl_draft, &mut active);
    assert_eq!(cl_draft, (1.0, 4.0));
    assert_eq!(
        active,
        Some(ActivePlotBrush::ClusterSize {
            min_size: 1.0,
            max_size: 4.0,
        })
    );

    let mut dens_draft = (12.0, 4.0);
    apply_brush_draft(BrushKind::Density { axis: 2 }, &mut dens_draft, &mut active);
    assert_eq!(dens_draft, (4.0, 12.0));
    assert_eq!(
        active,
        Some(ActivePlotBrush::Density {
            axis: 2,
            min: 4.0,
            max: 12.0,
        })
    );
}

#[test]
fn headless_brush_status_row_applies_and_clears_without_dragging() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut draft = (3.0, 1.5);
    let mut active_brush: Option<ActivePlotBrush> = None;

    let run_frame = |events: Vec<egui::Event>,
                     draft: &mut (f64, f64),
                     active_brush: &mut Option<ActivePlotBrush>| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(360.0, 200.0),
            )),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                let active_label = match *active_brush {
                    Some(ActivePlotBrush::Velocity { min, max }) => {
                        Some(format!("Speed {min:.2}–{max:.2}"))
                    }
                    _ => None,
                };
                brush_status_row(
                    ui,
                    UiLang::En,
                    BrushBarSpec {
                        id_salt: "test_velocity_brush",
                        kind: BrushKind::Velocity,
                        active_label,
                    },
                    draft,
                    active_brush,
                );
            });
        });
        out.textures_delta.clear();
        out
    };

    let find_button = |out: &egui::FullOutput, label: &str| -> Option<(egui::Pos2, f32, f32)> {
        let update = out.platform_output.accesskit_update.as_ref()?;
        let ppp = out.pixels_per_point;
        for (_, node) in &update.nodes {
            if node.role() == egui::Role::Button && node.label() == Some(label) {
                if let Some(b) = node.bounds() {
                    let w = (b.x1 - b.x0) as f32 / ppp;
                    let h = (b.y1 - b.y0) as f32 / ppp;
                    let center = egui::pos2(
                        ((b.x0 + b.x1) * 0.5) as f32 / ppp,
                        ((b.y0 + b.y1) * 0.5) as f32 / ppp,
                    );
                    return Some((center, w, h));
                }
            }
        }
        None
    };

    let click_at = |pos: egui::Pos2| {
        vec![
            egui::Event::PointerMoved(pos),
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
            egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            },
        ]
    };

    // Warmup frames so AccessKit layout bounds settle.
    let _ = run_frame(vec![], &mut draft, &mut active_brush);
    let out = run_frame(vec![], &mut draft, &mut active_brush);
    let (apply_pos, apply_w, apply_h) = find_button(&out, "Apply").expect("Apply button");
    assert!(
        apply_w >= 24.0 && apply_h >= 24.0,
        "Apply button below 24x24 target: {apply_w}x{apply_h}"
    );

    // Activate Apply -> swapped draft (3.0, 1.5) normalizes to (1.5, 3.0) and sets active brush.
    let _ = run_frame(click_at(apply_pos), &mut draft, &mut active_brush);
    assert_eq!(draft, (1.5, 3.0));
    assert_eq!(
        active_brush,
        Some(ActivePlotBrush::Velocity { min: 1.5, max: 3.0 })
    );

    // Next frame exposes Clear brush button (>= 24x24); clicking it clears active_brush.
    let out_active = run_frame(vec![], &mut draft, &mut active_brush);
    let (clear_pos, clear_w, clear_h) =
        find_button(&out_active, "Clear brush").expect("Clear brush button");
    assert!(
        clear_w >= 24.0 && clear_h >= 24.0,
        "Clear brush button below 24x24 target: {clear_w}x{clear_h}"
    );
    let _ = run_frame(click_at(clear_pos), &mut draft, &mut active_brush);
    assert_eq!(active_brush, None);
}
