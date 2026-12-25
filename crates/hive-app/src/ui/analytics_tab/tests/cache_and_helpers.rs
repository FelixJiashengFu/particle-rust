#[allow(unused_imports)]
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
fn parse_percent_fraction_accepts_plain_and_percent_inputs() {
    assert_eq!(parse_percent_fraction("20%"), Some(0.2));
    assert_eq!(parse_percent_fraction(" 35 % "), Some(0.35));
    assert_eq!(parse_percent_fraction("50"), Some(0.5));
    assert_eq!(parse_percent_fraction("0"), Some(0.0));
    assert_eq!(parse_percent_fraction("NaN"), None);
    assert_eq!(parse_percent_fraction("inf"), None);
    assert_eq!(parse_percent_fraction("abc"), None);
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
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                cache,
                crate::studio::SelectionCounts::default(),
            );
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

#[test]
fn narrow_statistics_fit_inside_the_card_in_every_language() {
    let points: Vec<_> = (0..40).map(|i| sample_thermo_point(i, false)).collect();
    let mut summary = thermo_summary(&points, 200, false, Ensemble::Nvt, 0.2).unwrap();
    summary.pressure.drift = -1.03e-6;
    let ctx = egui::Context::default();
    crate::ui::theme::install_fonts(&ctx, Default::default());
    for lang in UiLang::ALL {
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
fn a_non_canonical_run_shows_the_reason_instead_of_a_heat_capacity() {
    let points: Vec<_> = (0..40).map(|i| sample_thermo_point(i, false)).collect();
    let mut summary = thermo_summary(&points, 200, false, Ensemble::Nvt, 0.2).unwrap();
    summary.cv_per_particle = Some(105.6);
    for lang in UiLang::ALL {
        for canonical in [true, false] {
            let ctx = egui::Context::default();
            ctx.enable_accesskit();
            let mut out = ctx.run_ui(Default::default(), |ui| {
                statistics_cv_row(ui, lang, Ensemble::Nvt, canonical, &summary);
            });
            out.textures_delta.clear();
            let nodes = out.platform_output.accesskit_update.expect("update").nodes;
            let shows = |text: &str| {
                nodes.iter().any(|(_, node)| {
                    let label = node.value().or_else(|| node.label());
                    label.is_some_and(|label| label.contains(text))
                })
            };
            assert_eq!(shows("105.6"), canonical, "{lang:?}");
            let reason = lang.tr(Msg::TheFluctuationsAreNotCanonical);
            assert_eq!(shows(reason), !canonical, "{lang:?}");
        }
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
fn order_cache_bounds_sparse_trajectory_ids_and_clears_stale_lookup() {
    let mut cache = AnalyticsCache::new();
    let mut snap = sample_snapshot(0.0, 0.0);
    snap.orig_ids = vec![1, u32::MAX];
    let mut ord = hive_analytics::compute_order_metrics(&snap, None);
    ord.per_particle_psi6 = vec![0.3, 0.4];
    let expected = ord.primary_by_orig_id(&snap);
    cache.set_order(ord, &snap);
    assert_eq!(cache.order_by_orig_id_slice().unwrap(), expected);
    assert_eq!(cache.order_value_for(1), Some(0.3));
    assert_eq!(cache.order_value_for(u32::MAX), None);
    cache.clear_stale_distributions(false, false);
    assert!(cache.order_by_orig_id.is_empty());
    assert!(cache.order_by_orig_id_slice().is_none());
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
        per_species_msd: Vec::new(),
        per_species_diffusion: Vec::new(),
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

#[test]
fn active_thermo_and_msd_track_active_sim_time_and_fallback_to_latest() {
    let mut cache = AnalyticsCache::new();
    assert!(cache.active_thermo().is_none());
    assert!(cache.active_msd().is_none());

    for i in 0..5 {
        cache.push_thermo(sample_thermo_point(i, false));
    }
    for i in 0..5 {
        let t = i as f64 * 0.5;
        cache.push_msd_sample(MsdPoint {
            time: t,
            msd: t as f32 * 2.0,
            diffusion_coeff: 0.5 + i as f32 * 0.1,
            per_species_msd: Vec::new(),
            per_species_diffusion: Vec::new(),
        });
    }

    // Without active_sim_time, both helpers fall back to latest().
    cache.active_sim_time = None;
    assert_eq!(cache.active_thermo().map(|p| p.step), Some(4));
    assert_eq!(cache.active_msd().map(|p| p.time), Some(2.0));

    // Exact replay timestamp selects the matching sample.
    cache.active_sim_time = Some(0.2);
    assert_eq!(cache.active_thermo().map(|p| p.step), Some(2));
    assert_eq!(cache.active_msd().map(|p| p.time), Some(0.0));

    // Intermediate timestamp selects the nearest sample in each series.
    cache.active_sim_time = Some(0.26);
    assert_eq!(cache.active_thermo().map(|p| p.step), Some(3));
    assert_eq!(cache.active_msd().map(|p| p.time), Some(0.5));

    // Out-of-range timestamps clamp to first / last retained sample.
    cache.active_sim_time = Some(-5.0);
    assert_eq!(cache.active_thermo().map(|p| p.step), Some(0));
    assert_eq!(cache.active_msd().map(|p| p.time), Some(0.0));

    cache.active_sim_time = Some(100.0);
    assert_eq!(cache.active_thermo().map(|p| p.step), Some(4));
    assert_eq!(cache.active_msd().map(|p| p.time), Some(2.0));

    // Non-finite active_sim_time falls back to latest().
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        cache.active_sim_time = Some(bad);
        assert_eq!(cache.active_thermo().map(|p| p.step), Some(4));
        assert_eq!(cache.active_msd().map(|p| p.time), Some(2.0));
    }
}
