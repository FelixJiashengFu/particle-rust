use std::collections::BTreeMap;

use hive_analytics::{
    density_profile, diffusion_fit_with_origin, number_density, pair_rdf_shells,
    pair_structure_factors, per_species_diffusion_fits, rdf_shells, structure_factor,
    thermo_summary, ClusterResult, DensityProfile, DiffusionFit, Ensemble, HydratedTrajectory,
    MsdPoint, MsdTracker, OrderMetrics, RdfResult, RdfShells, StructureFactor, ThermoHistory,
    ThermoPoint, ThermoSummary, VelocityHistogram,
};
use hive_core::ParticleSnapshot;

use super::mixing_history::MixingHistoryPoint;
pub use super::plot_buffers::{PlotBufferCache, PlotBufferId};
use super::robust_range_series;

type RobustRangeKey = (u64, u8);
type ThermoSummaryKey = (u64, usize, bool, Ensemble, u64);
type DiffusionFitKey = (u64, bool, u64);
type PerSpeciesDiffusionKey = (u64, bool, u64, u64);
pub(super) type ThermoField = fn(&ThermoPoint) -> f32;

pub struct AnalyticsCache {
    pub thermo_history: ThermoHistory,
    pub kinetic_only_pressure_through_step: Option<u64>,
    pub velocity_hist: Option<VelocityHistogram>,
    pub rdf: Option<RdfResult>,
    pub msd_tracker: MsdTracker,
    pub order: Option<OrderMetrics>,
    /// `orig_id`s of the snapshot `order` was computed on, in its index order.
    pub order_orig_ids: Vec<u32>,
    /// Primary order parameter (`q6` in 3D, `psi6` in 2D) indexed by `orig_id`, matching GPU upload.
    pub order_by_orig_id: Vec<f32>,
    pub clusters: Option<ClusterResult>,
    pub materials: Option<hive_analytics::MaterialMorphology>,
    pub mixing: Option<crate::analytics_worker::MixingResult>,
    pub mixing_history: Vec<MixingHistoryPoint>,
    pub materials_pending: Option<u64>,
    pub materials_error: Option<String>,
    pub last_sample_step: u64,
    /// Total energy at the first sample after the last reset (for the NVE drift readout).
    pub energy_reference: Option<f64>,
    /// The first coordination shell of the current `g(r)`.
    pub shells: Option<RdfShells>,
    /// Per-pair first coordination shells derived from `rdf.pair_gr`.
    pub pair_shells: BTreeMap<String, RdfShells>,
    /// `S(q)` transformed from the current `g(r)`.
    pub structure: Option<StructureFactor>,
    /// Per-pair partial `S(q)` transformed from `rdf.pair_gr`.
    pub pair_structure: BTreeMap<String, StructureFactor>,
    pub density: Option<DensityProfile>,
    /// `(time, ψ₆ or q₆)` each time order parameters were computed.
    pub order_history: Vec<[f64; 2]>,
    /// Particles in the last sampled snapshot (for per-particle quantities).
    pub n_particles: usize,
    /// Simulation time of the snapshot currently shown in the viewport (drives plot playheads).
    pub active_sim_time: Option<f64>,
    /// Simulation step at which heavy/snapshot observables were last computed.
    pub last_heavy_step: Option<u64>,
    /// Generation counters bumped whenever underlying raw histories change.
    pub thermo_gen: u64,
    pub msd_gen: u64,
    pub order_gen: u64,
    pub velocity_gen: u64,
    pub rdf_gen: u64,
    pub density_gen: u64,
    pub cluster_gen: u64,
    pub mixing_gen: u64,
    /// Plot point buffers derived from the series above, rebuilt only when their key changes.
    pub plot_buffers: PlotBufferCache,
    pub(super) cached_robust_range: Option<(RobustRangeKey, Option<(f64, f64)>)>,
    pub(super) cached_thermo_summary: Option<(ThermoSummaryKey, Option<ThermoSummary>)>,
    pub(super) cached_diffusion_fit: Option<(DiffusionFitKey, Option<DiffusionFit>)>,
    pub(super) cached_per_species_diffusion_fits:
        Option<(PerSpeciesDiffusionKey, BTreeMap<String, DiffusionFit>)>,
}

impl Default for AnalyticsCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalyticsCache {
    pub fn new() -> Self {
        Self {
            thermo_history: ThermoHistory::new(2048),
            kinetic_only_pressure_through_step: None,
            velocity_hist: None,
            rdf: None,
            msd_tracker: MsdTracker::new(),
            order: None,
            order_orig_ids: Vec::new(),
            order_by_orig_id: Vec::new(),
            clusters: None,
            materials: None,
            mixing: None,
            mixing_history: Vec::new(),
            materials_pending: None,
            materials_error: None,
            last_sample_step: 0,
            energy_reference: None,
            shells: None,
            pair_shells: BTreeMap::new(),
            structure: None,
            pair_structure: BTreeMap::new(),
            density: None,
            order_history: Vec::new(),
            n_particles: 0,
            active_sim_time: None,
            last_heavy_step: None,
            thermo_gen: 0,
            msd_gen: 0,
            order_gen: 0,
            velocity_gen: 0,
            rdf_gen: 0,
            density_gen: 0,
            cluster_gen: 0,
            mixing_gen: 0,
            plot_buffers: PlotBufferCache::default(),
            cached_robust_range: None,
            cached_thermo_summary: None,
            cached_diffusion_fit: None,
            cached_per_species_diffusion_fits: None,
        }
    }

    /// Returns the thermodynamic sample nearest to `active_sim_time`, falling back to `latest()`.
    pub fn active_thermo(&self) -> Option<&ThermoPoint> {
        self.active_sim_time
            .and_then(|t| self.thermo_history.at_time(t))
            .or_else(|| self.thermo_history.latest())
    }

    /// Returns the MSD sample nearest to `active_sim_time`, falling back to `latest()`.
    pub fn active_msd(&self) -> Option<&MsdPoint> {
        self.active_sim_time
            .and_then(|t| self.msd_tracker.at_time(t))
            .or_else(|| self.msd_tracker.latest())
    }

    fn invalidate_thermo_cache(&mut self) {
        self.thermo_gen = self.thermo_gen.wrapping_add(1);
        self.cached_robust_range = None;
        self.cached_thermo_summary = None;
    }

    fn invalidate_msd_cache(&mut self) {
        self.msd_gen = self.msd_gen.wrapping_add(1);
        self.cached_diffusion_fit = None;
        self.cached_per_species_diffusion_fits = None;
    }

    /// Appends a thermodynamic sample monotonically and invalidates derived thermo caches.
    /// Out-of-order or duplicate samples are ignored; explicit resets call `clear_thermo`
    /// or `clear_all`.
    pub fn push_thermo(&mut self, point: ThermoPoint) {
        if !self.thermo_history.push_monotonic(point) {
            return;
        }
        if self.kinetic_only_pressure_through_step.is_some_and(|step| {
            self.thermo_history
                .points()
                .first()
                .is_some_and(|p| p.step > step)
        }) {
            self.kinetic_only_pressure_through_step = None;
        }
        self.invalidate_thermo_cache();
    }

    /// Clears the thermodynamic history and invalidates derived thermo caches.
    pub fn clear_thermo(&mut self) {
        self.thermo_history.clear();
        self.kinetic_only_pressure_through_step = None;
        self.energy_reference = None;
        self.invalidate_thermo_cache();
    }

    /// Drops thermodynamic samples after `max_step` (branching live from a historical frame)
    /// and invalidates derived thermo caches. The NVE energy reference is kept: a branch
    /// continues the same run.
    pub fn truncate_thermo_after_step(&mut self, max_step: u64) {
        self.thermo_history.truncate_after_step(max_step);
        self.kinetic_only_pressure_through_step =
            self.kinetic_only_pressure_through_step.and_then(|step| {
                self.thermo_history
                    .points()
                    .iter()
                    .rev()
                    .find(|p| p.step <= step)
                    .map(|p| p.step)
            });
        self.invalidate_thermo_cache();
    }

    /// Samples MSD from `snapshot` and invalidates the cached diffusion fit.
    pub fn sample_msd(&mut self, snapshot: &ParticleSnapshot) -> MsdPoint {
        let pt = self.msd_tracker.sample(snapshot);
        self.invalidate_msd_cache();
        pt
    }

    /// Appends a precomputed MSD sample from the background worker and invalidates the cached
    /// diffusion fit.
    pub fn push_msd_sample(&mut self, point: MsdPoint) {
        self.msd_tracker.push_sample(point);
        self.invalidate_msd_cache();
    }

    /// Resets the MSD reference frame to `snapshot` and invalidates the cached diffusion fit.
    pub fn reset_msd(&mut self, snapshot: &ParticleSnapshot) {
        self.msd_tracker.reset(snapshot);
        self.invalidate_msd_cache();
    }

    /// Replaces the MSD tracker with a precomputed tracker (e.g. hydrated on a background
    /// trajectory load) and invalidates the cached diffusion fit.
    pub fn replace_msd_tracker(&mut self, tracker: MsdTracker) {
        self.msd_tracker = tracker;
        self.invalidate_msd_cache();
    }

    /// Cached robust y-range for the enabled thermodynamic series bitmask.
    pub fn robust_range(&mut self, series_mask: u8) -> Option<(f64, f64)> {
        let key = (self.thermo_gen, series_mask);
        if let Some((cached_key, cached_val)) = self.cached_robust_range {
            if cached_key == key {
                return cached_val;
            }
        }
        let pts = self.thermo_history.points();
        let extractors: [(u8, ThermoField); 6] = [
            (1 << 0, |p| p.kinetic_energy),
            (1 << 1, |p| p.potential_energy),
            (1 << 2, |p| p.total_energy),
            (1 << 3, |p| p.temperature),
            (1 << 4, |p| p.msqv),
            (1 << 5, |p| p.pressure),
        ];
        let mut series = Vec::new();
        for (bit, f) in extractors {
            if series_mask & bit != 0 {
                series.push(pts.iter().map(|p| f(p) as f64).collect());
            }
        }
        let val = robust_range_series(&series);
        self.cached_robust_range = Some((key, val));
        val
    }

    /// Cached thermodynamic statistics summary keyed by history generation and parameters.
    pub fn thermo_summary(
        &mut self,
        n_particles: usize,
        is_3d: bool,
        ensemble: Ensemble,
        stats_discard: f64,
    ) -> Option<&ThermoSummary> {
        let key = (
            self.thermo_gen,
            n_particles,
            is_3d,
            ensemble,
            stats_discard.to_bits(),
        );
        let hit = self
            .cached_thermo_summary
            .as_ref()
            .is_some_and(|(k, _)| *k == key);
        if !hit {
            let computed = thermo_summary(
                self.thermo_history.points(),
                n_particles,
                is_3d,
                ensemble,
                stats_discard,
            );
            self.cached_thermo_summary = Some((key, computed));
        }
        self.cached_thermo_summary
            .as_ref()
            .and_then(|(_, v)| v.as_ref())
    }

    /// Cached Einstein diffusion fit keyed by MSD generation and fit parameters.
    pub fn diffusion_fit(&mut self, is_3d: bool, msd_fit_skip: f64) -> Option<DiffusionFit> {
        let key = (self.msd_gen, is_3d, msd_fit_skip.to_bits());
        if let Some((cached_key, cached_val)) = self.cached_diffusion_fit {
            if cached_key == key {
                return cached_val;
            }
        }
        let val = diffusion_fit_with_origin(
            self.msd_tracker.history(),
            is_3d,
            msd_fit_skip,
            Some(self.msd_tracker.origin_time()),
        );
        self.cached_diffusion_fit = Some((key, val));
        val
    }

    /// Cached per-species Einstein diffusion fits keyed by MSD generation, names, and fit params.
    pub fn per_species_diffusion_fits(
        &mut self,
        species_names: &[String],
        is_3d: bool,
        msd_fit_skip: f64,
    ) -> &BTreeMap<String, DiffusionFit> {
        let names_hash = PlotBufferCache::key(species_names);
        let key = (self.msd_gen, is_3d, msd_fit_skip.to_bits(), names_hash);
        let hit = self
            .cached_per_species_diffusion_fits
            .as_ref()
            .is_some_and(|(k, _)| *k == key);
        if !hit {
            let computed = per_species_diffusion_fits(
                self.msd_tracker.history(),
                species_names,
                is_3d,
                msd_fit_skip,
                Some(self.msd_tracker.origin_time()),
            );
            self.cached_per_species_diffusion_fits = Some((key, computed));
        }
        &self
            .cached_per_species_diffusion_fits
            .as_ref()
            .expect("cached per-species diffusion fits populated")
            .1
    }

    /// Stores order metrics with the ids of the snapshot they belong to, and records the
    /// global order (ψ₆ in 2D, q₆ in 3D) over time.
    pub fn set_order(&mut self, order: OrderMetrics, snapshot: &ParticleSnapshot) {
        self.set_order_precomputed(
            order,
            snapshot.orig_ids.clone(),
            snapshot.sim_time,
            snapshot.is_3d,
            true,
        );
    }

    /// Stores precomputed order metrics from the background analytics worker.
    pub fn set_order_precomputed(
        &mut self,
        order: OrderMetrics,
        orig_ids: Vec<u32>,
        sim_time: f64,
        is_3d: bool,
        record_history: bool,
    ) {
        if record_history {
            let value = if is_3d {
                order.q6_global
            } else {
                order.psi6_global
            } as f64;
            if self.order_history.last().is_some_and(|p| sim_time < p[0]) {
                // Time went back: a reset or a new preset.
                self.order_history.clear();
            }
            if value.is_finite() && self.order_history.last().is_none_or(|p| sim_time > p[0]) {
                self.order_history.push([sim_time, value]);
                if self.order_history.len() > 1024 {
                    self.order_history.drain(0..self.order_history.len() - 1024);
                }
            }
        }
        let primary = if is_3d {
            &order.per_particle_q6
        } else {
            &order.per_particle_psi6
        };
        let by_oid = OrderMetrics::values_by_ids(&orig_ids, primary);
        self.order = Some(order);
        self.order_orig_ids = orig_ids;
        self.order_by_orig_id = by_oid;
        self.order_gen = self.order_gen.wrapping_add(1);
    }

    /// Returns the dense per-`orig_id` primary order parameter slice if order metrics are cached.
    pub fn order_by_orig_id_slice(&self) -> Option<&[f32]> {
        self.order
            .as_ref()
            .map(|_| self.order_by_orig_id.as_slice())
    }

    /// Looks up the cached primary order parameter (`q6` in 3D, `psi6` in 2D) for `orig_id`.
    pub fn order_value_for(&self, orig_id: u32) -> Option<f32> {
        self.order_by_orig_id_slice()?
            .get(orig_id as usize)
            .copied()
    }

    /// Drops order-history samples strictly after `max_time` (used when resuming live from a
    /// historical frame).
    pub fn truncate_order_after_time(&mut self, max_time: f64) {
        self.order_history.retain(|p| p[0] <= max_time);
        self.order_gen = self.order_gen.wrapping_add(1);
    }

    /// Stores a fresh `g(r)` and what follows from it: the first shells and `S(q)` curves.
    pub fn set_rdf(&mut self, rdf: RdfResult, snapshot: &ParticleSnapshot) {
        let rho = number_density(snapshot);
        let shells = rdf_shells(&rdf.r_bins, &rdf.total_gr, rho, snapshot.is_3d);
        let pair_shells = pair_rdf_shells(&rdf, snapshot, None);
        let structure = structure_factor(&rdf.r_bins, &rdf.total_gr, rho, snapshot.is_3d, 140);
        let pair_structure = pair_structure_factors(&rdf, snapshot, None, 140);
        self.set_rdf_precomputed(rdf, shells, pair_shells, structure, pair_structure);
    }

    /// Stores precomputed `g(r)`, coordination shells, and `S(q)` from the background worker.
    pub fn set_rdf_precomputed(
        &mut self,
        rdf: RdfResult,
        shells: Option<RdfShells>,
        pair_shells: BTreeMap<String, RdfShells>,
        structure: Option<StructureFactor>,
        pair_structure: BTreeMap<String, StructureFactor>,
    ) {
        self.shells = shells;
        self.pair_shells = pair_shells;
        self.structure = structure;
        self.pair_structure = pair_structure;
        self.rdf = Some(rdf);
        self.rdf_gen = self.rdf_gen.wrapping_add(1);
    }

    /// Replaces the speed histogram (and invalidates its plot buffers).
    pub fn set_velocity_hist(&mut self, hist: Option<VelocityHistogram>) {
        self.velocity_hist = hist;
        self.velocity_gen = self.velocity_gen.wrapping_add(1);
    }

    /// Replaces the density profile (and invalidates its plot buffers).
    pub fn set_density_profile(&mut self, density: Option<DensityProfile>) {
        self.density = density;
        self.density_gen = self.density_gen.wrapping_add(1);
    }

    /// Replaces the DBSCAN clusters (and invalidates derived views).
    pub fn set_clusters(&mut self, clusters: Option<ClusterResult>) {
        self.clusters = clusters;
        self.cluster_gen = self.cluster_gen.wrapping_add(1);
    }

    /// Returns the RDF first-shell minimum radius for order-parameter neighbor cutoff, if available.
    pub fn rdf_order_cutoff(&self) -> Option<f32> {
        self.shells
            .and_then(|sh| sh.first_min_r)
            .map(|r| r as f32)
            .filter(|r| r.is_finite() && *r > 0.0)
    }

    pub fn set_density(&mut self, snapshot: &ParticleSnapshot, axis: usize, bins: usize) {
        self.set_density_profile(density_profile(snapshot, axis, bins));
    }

    /// Relative drift of the total energy since the reference sample, if there is one and the
    /// reference is not too close to zero to divide by.
    pub fn energy_drift(&self) -> Option<f64> {
        let e0 = self.energy_reference?;
        let e = self.thermo_history.latest()?.total_energy as f64;
        if !e.is_finite() || !e0.is_finite() || e0.abs() < 1e-6 {
            return None;
        }
        Some((e - e0) / e0.abs())
    }

    /// Replaces thermo, MSD, and order histories with hydrated trajectory series, invalidates
    /// derived caches, and returns the retained trajectory frames.
    pub fn apply_hydrated_trajectory(
        &mut self,
        hydrated: HydratedTrajectory,
    ) -> Vec<std::sync::Arc<ParticleSnapshot>> {
        self.thermo_history = hydrated.thermo_history;
        self.kinetic_only_pressure_through_step = hydrated.kinetic_only_pressure_through_step;
        self.energy_reference = None;
        self.invalidate_thermo_cache();
        self.replace_msd_tracker(hydrated.msd_tracker);
        if !hydrated.order_history.is_empty() {
            self.order_history = hydrated.order_history;
            self.order_gen = self.order_gen.wrapping_add(1);
        }
        self.replace_mixing_history(&hydrated.mixing_history, hydrated.mixing_cutoff);
        if hydrated.first_order_complete {
            if let (Some(ord), Some(first_frame)) = (hydrated.first_order, hydrated.frames.first())
            {
                self.set_order_precomputed(
                    ord,
                    first_frame.orig_ids.clone(),
                    first_frame.sim_time,
                    first_frame.is_3d,
                    false,
                );
            }
        }
        hydrated.frames
    }

    pub fn clear_all(&mut self) {
        self.thermo_history.clear();
        self.kinetic_only_pressure_through_step = None;
        self.msd_tracker.clear();
        self.mixing_history.clear();
        self.last_sample_step = 0;
        self.energy_reference = None;
        self.order_history.clear();
        self.active_sim_time = None;
        self.last_heavy_step = None;
        self.invalidate_thermo_cache();
        self.invalidate_msd_cache();
        self.mixing_gen = self.mixing_gen.wrapping_add(1);
        self.clear_stale_distributions(false, false);
    }

    /// Clears single-frame distribution/observable caches when the active snapshot changes
    /// while the Analytics tab is hidden, preserving trajectory time-series histories.
    pub fn clear_stale_distributions(&mut self, keep_order: bool, keep_clusters: bool) {
        self.velocity_hist = None;
        self.rdf = None;
        self.shells = None;
        self.pair_shells.clear();
        self.structure = None;
        self.pair_structure.clear();
        self.density = None;
        self.materials = None;
        self.mixing = None;
        self.materials_pending = None;
        self.materials_error = None;
        self.velocity_gen = self.velocity_gen.wrapping_add(1);
        self.rdf_gen = self.rdf_gen.wrapping_add(1);
        self.density_gen = self.density_gen.wrapping_add(1);
        if !keep_order {
            self.order = None;
            self.order_orig_ids.clear();
            self.order_by_orig_id.clear();
            self.order_gen = self.order_gen.wrapping_add(1);
        }
        if !keep_clusters {
            self.clusters = None;
            self.cluster_gen = self.cluster_gen.wrapping_add(1);
        }
    }
}
