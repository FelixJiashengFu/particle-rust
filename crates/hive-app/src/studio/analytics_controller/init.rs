use hive_analytics::{
    compute_order_metrics, compute_rdf, compute_thermo, compute_velocity_histogram,
};
use hive_core::ParticleSnapshot;
use hive_gpu::GpuStatsOut;

use crate::app_state::StudioState;
use crate::choices::ColorModeChoice;
use crate::ui::analytics_tab::{heavy_analytics_paused, AnalyticsCache};

/// Initial analytics for a fresh simulation: thermo, MSD origin, velocity histogram, density
/// and, within the heavy-analytics limit, RDF, order parameters, and materials/mixing.
pub(super) fn populate_initial_analytics(
    cache: &mut AnalyticsCache,
    state: &StudioState,
    snap: &ParticleSnapshot,
    stats: GpuStatsOut,
) {
    cache.clear_all();
    cache.active_sim_time = Some(snap.sim_time);
    cache.push_thermo(compute_thermo(
        snap,
        state.sim.effective_config(),
        stats.sum_virial,
    ));
    cache.reset_msd(snap);
    cache.set_velocity_hist(Some(compute_velocity_histogram(
        snap,
        state.analytics.velocity_bins.max(8),
    )));
    cache.n_particles = snap.len();
    cache.set_density(
        snap,
        state.analytics_sim.density_axis,
        state.analytics.density_bins,
    );
    if !heavy_analytics_paused(snap.len()) {
        let rdf = compute_rdf(
            snap,
            state.sim.effective_config(),
            state.analytics_sim.rdf_r_max,
            state.analytics.rdf_bins,
        );
        cache.set_rdf(rdf, snap);
        if state.analytics.auto_order && state.visuals.color_mode != ColorModeChoice::Order {
            let ord = compute_order_metrics(snap, cache.rdf_order_cutoff());
            cache.set_order(ord, snap);
        }
        if let Ok(mat) =
            crate::analytics_worker::analyze_materials(snap, state.analytics_sim.materials)
        {
            if let Some(Ok(ref readout)) = mat.mixing {
                cache.record_mixing_sample(&readout.frame, mat.morphology.options.cutoff);
            }
            cache.materials = Some(mat.morphology);
            cache.mixing = mat.mixing;
            cache.materials_error = None;
        }
    }
}
