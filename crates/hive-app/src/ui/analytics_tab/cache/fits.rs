//! Cached statistical fits derived from the thermo and MSD histories.

use std::collections::BTreeMap;

use hive_analytics::{
    diffusion_fit_with_origin, per_species_diffusion_fits, thermo_summary, DiffusionFit, Ensemble,
    ThermoSummary,
};

use super::super::robust_range_series;
use super::{AnalyticsCache, PlotBufferCache, ThermoField};

impl AnalyticsCache {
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
}
