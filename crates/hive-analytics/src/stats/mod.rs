//! Statistics on top of the raw observables: means with honest error bars (block averaging and
//! autocorrelation), drifts, heat capacity from energy fluctuations, the diffusion coefficient
//! from the slope of the MSD, the structure of `g(r)` (peaks, coordination number), the static
//! structure factor `S(q)` and density profiles. Reduced units with `k_B = 1` throughout.

mod hypothesis;
mod rhat;
mod series;
mod special;
mod structure;
mod thermo_diffusion;

#[cfg(test)]
mod tests;

pub use hypothesis::{
    benjamini_hochberg_fdr, ensemble_stats, holm_bonferroni, paired_t_ci95, sign_test,
    strict_ensemble_stats, student_t_two_sided_p_value, t_critical_95, welch_satterthwaite_df,
    EnsembleStats, StrictEnsembleStats,
};
pub use rhat::{rhat_limit, split_rhat, typical_effective_samples, SplitRhat, MIN_RHAT_SAMPLES};
pub use series::{blocked_sem, linear_fit, series_stats, SeriesStats, MIN_EFFECTIVE_SAMPLES};
pub(crate) use series::{inefficiency, linear_trend};
pub use special::{bessel_j0, regularized_incomplete_beta};
pub use structure::{
    density_profile, number_density, rdf_shells, structure_factor, DensityProfile, RdfShells,
    StructureFactor,
};
pub use thermo_diffusion::{
    diffusion_fit, diffusion_fit_with_origin, per_species_diffusion_fits, thermo_summary,
    DiffusionFit, Ensemble, ThermoSummary,
};
