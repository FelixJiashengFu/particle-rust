use std::time::{Duration, Instant};

use hive_analytics::{compute_rdf, compute_velocity_histogram};
use hive_core::{
    builtin_presets, parse_yaml_config, AuxParticleGpu, BoundaryMode, GpuStatsOut, ParticleGpu,
    ParticleSnapshot, SimulationConfig,
};

use crate::analytics_worker::{
    AnalyticsJob, AnalyticsJobOptions, AnalyticsWorker, AnalyticsWorkerPoll, TargetedFlags,
};
use crate::app_state::StudioState;
use crate::studio::analytics_controller::SelectionCounts;

use super::*;

fn preset_config(id: &str) -> SimulationConfig {
    let p = builtin_presets()
        .iter()
        .find(|p| p.id == id)
        .unwrap_or_else(|| panic!("missing preset {id}"));
    parse_yaml_config(p.yaml).expect("valid preset yaml")
}

fn two_species_snapshot(sim_time: f64, disp_a: f32, disp_b: f32) -> ParticleSnapshot {
    let mut positions = Vec::new();
    let mut unwrapped_positions = Vec::new();
    let mut velocities = Vec::new();
    let mut types = Vec::new();
    let mut orig_ids = Vec::new();
    let mut id = 0u32;
    for ix in 0..6 {
        for iy in 0..6 {
            let sp = (ix + iy) % 2;
            let disp = if sp == 0 { disp_a } else { disp_b };
            let x = 2.0 + ix as f32 * 2.5 + disp;
            let y = 2.0 + iy as f32 * 2.5;
            positions.push([x.rem_euclid(20.0), y, 0.0]);
            unwrapped_positions.push([x, y, 0.0]);
            let vscale = if sp == 0 { 2.0 } else { 0.8 };
            velocities.push([vscale * (0.5 + (ix % 3) as f32 * 0.2), vscale * 0.4, 0.0]);
            types.push(sp as u32);
            orig_ids.push(id);
            id += 1;
        }
    }
    let n = id as usize;
    ParticleSnapshot {
        positions,
        velocities,
        forces: vec![[0.0; 3]; n],
        potential_energies: vec![0.0; n],
        unwrapped_positions,
        types,
        orig_ids,
        local_counts: vec![0.0; n],
        cluster_ids: None,
        step: (sim_time * 100.0) as u64,
        sim_time,
        box_size: [20.0, 20.0, 20.0],
        is_3d: false,
        boundary: BoundaryMode::Periodic,
        species_names: vec!["Na".into(), "Cl".into()].into(),
        species_masses: vec![1.0, 4.0].into(),
        species_radii: vec![0.5, 0.6].into(),
    }
}

#[test]
fn cache_per_species_diffusion_fits_and_pair_rdf_sq() {
    let cfg = preset_config("07_ionic_nacl_crystal");
    let mut cache = AnalyticsCache::new();
    let snap0 = two_species_snapshot(0.0, 0.0, 0.0);
    cache.reset_msd(&snap0);
    for i in 1..=12 {
        let t = i as f64 * 0.5;
        let disp_a = (4.0 * 0.25 * t).sqrt() as f32;
        let disp_b = (4.0 * 0.05 * t).sqrt() as f32;
        cache.sample_msd(&two_species_snapshot(t, disp_a, disp_b));
    }
    let names = vec!["Na".to_string(), "Cl".to_string()];
    let fits = cache.per_species_diffusion_fits(&names, false, 0.2);
    assert_eq!(fits.len(), 2);
    assert!(fits["Na"].d > fits["Cl"].d * 2.0);
    assert!(fits["Na"].r2 > 0.99);

    let rdf = compute_rdf(&snap0, &cfg, 8.0, 40);
    cache.set_rdf(rdf, &snap0);
    assert_eq!(cache.pair_structure.len(), 3);
    assert!(!cache.pair_shells.is_empty());

    cache.clear_all();
    assert!(cache.pair_structure.is_empty());
    assert!(cache.pair_shells.is_empty());
}

#[test]
fn studio_analytics_tab_renders_multi_species_and_single_species() {
    let ctx = egui::Context::default();
    let nacl_cfg = preset_config("07_ionic_nacl_crystal");
    let mut state = StudioState::from_config(nacl_cfg.clone(), None, 1, UiLang::En).unwrap();
    state.analytics_sim.rdf_selected_pair = Some("Na-Cl".into());
    state.analytics_sim.sq_selected_pair = Some("Na-Cl".into());
    state.analytics_sim.order_species = Some(0);
    state.analytics_sim.order_cutoff_override = Some(2.5);
    state.analytics_sim.order_min_neighbors = 2;

    let mut cache = AnalyticsCache::new();
    let snap0 = two_species_snapshot(0.0, 0.0, 0.0);
    cache.n_particles = snap0.len();
    cache.set_velocity_hist(Some(compute_velocity_histogram(&snap0, 16)));
    cache.set_rdf(compute_rdf(&snap0, &nacl_cfg, 8.0, 32), &snap0);
    cache.reset_msd(&snap0);
    for i in 1..=8 {
        let t = i as f64 * 0.5;
        cache.sample_msd(&two_species_snapshot(
            t,
            (t as f32).sqrt(),
            0.4 * (t as f32).sqrt(),
        ));
    }
    let ord = hive_analytics::compute_order_metrics(&snap0, None);
    cache.set_order(ord, &snap0);

    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(420.0, 1400.0),
        )),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw.clone(), |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut state.analytics,
                &mut state.analytics_sim,
                &state.sim,
                &mut state.chrome,
                &mut cache,
                SelectionCounts::default(),
            );
        });
    });
    out.textures_delta.clear();

    // Single-species preset should also render cleanly without per-species selectors
    let mut single_state =
        StudioState::from_config(preset_config("14_argon_film"), None, 1, UiLang::En).unwrap();
    let mut single_cache = populated_analytics_cache();
    let mut out2 = ctx.run_ui(raw, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let _ = show_analytics_tab(
                ui,
                &mut single_state.analytics,
                &mut single_state.analytics_sim,
                &single_state.sim,
                &mut single_state.chrome,
                &mut single_cache,
                SelectionCounts::default(),
            );
        });
    });
    out2.textures_delta.clear();
}

#[test]
fn analytics_worker_populates_pair_rdf_sq_and_respects_order_options() {
    let cfg = preset_config("07_ionic_nacl_crystal");
    let snap = two_species_snapshot(0.1, 0.0, 0.0);
    let particles: Vec<ParticleGpu> = (0..snap.len())
        .map(|i| {
            let sp = snap.types[i] as usize;
            ParticleGpu {
                pos_radius: [
                    snap.positions[i][0],
                    snap.positions[i][1],
                    snap.positions[i][2],
                    snap.species_radii[sp],
                ],
                vel_inv_mass: [
                    snap.velocities[i][0],
                    snap.velocities[i][1],
                    snap.velocities[i][2],
                    1.0 / snap.species_masses[sp],
                ],
                force_pot: [0.0; 4],
                meta: [snap.types[i], snap.orig_ids[i], u32::MAX, 0],
            }
        })
        .collect();
    let aux: Vec<AuxParticleGpu> = snap
        .unwrapped_positions
        .iter()
        .map(|&p| AuxParticleGpu {
            unwrapped_local: [p[0], p[1], p[2], 0.0],
        })
        .collect();

    let worker = AnalyticsWorker::try_new().expect("spawn analytics worker");
    let options = AnalyticsJobOptions {
        analytics_visible: true,
        velocity_bins: 16,
        rdf_r_max: 8.0,
        rdf_bins: 32,
        density_axis: 0,
        density_bins: 12,
        need_order: true,
        dbscan_auto: false,
        dbscan_species: None,
        dbscan_radius: 3.0,
        dbscan_min_points: 3,
        order_cutoff: None,
        order_cutoff_override: Some(3.5),
        order_species: Some(0),
        order_min_neighbors: 2,
    };
    worker.submit(AnalyticsJob::FullSnapshot {
        sim_epoch: 1,
        step: 10,
        sim_time: 0.1,
        stats: GpuStatsOut::default(),
        particles,
        aux,
        config: cfg,
        options,
        extra_targets: TargetedFlags::default(),
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let res = loop {
        if let AnalyticsWorkerPoll::Result(r) = worker.try_recv() {
            break *r;
        }
        assert!(Instant::now() < deadline, "timed out waiting for worker");
        std::thread::sleep(Duration::from_millis(2));
    };

    let vh = res.velocity_hist.expect("velocity hist");
    assert_eq!(vh.per_species.len(), 2);

    let rdf_bundle = res.rdf.expect("rdf bundle");
    assert_eq!(rdf_bundle.pair_structure.len(), 3);
    assert!(!rdf_bundle.pair_shells.is_empty());

    let order_bundle = res.order.expect("order bundle");
    assert!(
        (order_bundle.order.cutoff_used - 3.5).abs() < 1e-4,
        "expected cutoff override 3.5, got {}",
        order_bundle.order.cutoff_used
    );
    assert!(order_bundle.order.psi6_global.is_finite());
}
