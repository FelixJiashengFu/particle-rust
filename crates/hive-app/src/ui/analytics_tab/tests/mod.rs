use hive_analytics::{
    thermo_summary, ClusterResult, DensityProfile, Ensemble, MsdPoint, RdfResult, ThermoPoint,
    VelocityHistogram,
};
use hive_core::{IntegratorMode, ParticleSnapshot, ThermostatMode};

use crate::app_state::{ActivePlotBrush, StudioState};
use crate::ui::i18n::{Msg, UiLang};

use super::clusters::clusters_section;
use super::statistics::{statistics_cv_row, statistics_grid};
use super::*;

mod cache_and_helpers;
mod interactions_and_brush;
mod layout_and_a11y;
mod per_species;

pub(super) fn sample_thermo_point(i: usize, spike: bool) -> ThermoPoint {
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
        per_species_counts: Vec::new(),
        volume: None,
    }
}

pub(super) fn sample_snapshot(time: f64, x_offset: f32) -> ParticleSnapshot {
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

pub(super) fn populated_analytics_cache() -> AnalyticsCache {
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
        per_species: Vec::new(),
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
        sparse_assignments: None,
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
