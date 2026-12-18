//! Thermodynamic and statistical sections of the summary report.

use std::collections::BTreeMap;

use crate::velocity::VelocityHistogram;

use super::super::summary_types::{SummarySpeciesVelocity, SummaryVelocityHistogram};
use super::{SummaryPeak, SummaryReportInputs, SummaryStatistics, SummaryThermodynamics};

pub(super) fn summarize_thermodynamics<'a>(
    ctx: &SummaryReportInputs<'a>,
) -> SummaryThermodynamics<'a> {
    let latest_thermo = ctx.latest_thermo;
    let thermo_history = ctx.thermo_history;
    let species_names = ctx.config.species_names();
    let first_thermo = thermo_history.points().first().unwrap_or(latest_thermo);
    let count_len = latest_thermo
        .per_species_counts
        .len()
        .max(first_thermo.per_species_counts.len());
    let mut per_species_count_deltas = Vec::with_capacity(count_len);
    let mut species_counts = BTreeMap::new();
    let mut species_count_deltas = BTreeMap::new();
    for s in 0..count_len {
        let initial = first_thermo.per_species_counts.get(s).copied().unwrap_or(0);
        let latest_c = latest_thermo
            .per_species_counts
            .get(s)
            .copied()
            .unwrap_or(0);
        let delta = latest_c as i64 - initial as i64;
        per_species_count_deltas.push(delta);
        let name = species_names
            .get(s)
            .filter(|n| !n.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| format!("species_{s}"));
        species_counts.insert(name.clone(), latest_c);
        species_count_deltas.insert(name, delta);
    }

    SummaryThermodynamics {
        kinetic_energy: latest_thermo.kinetic_energy,
        potential_energy: latest_thermo.potential_energy,
        total_energy: latest_thermo.total_energy,
        temperature: latest_thermo.temperature,
        msqv: latest_thermo.msqv,
        pressure: latest_thermo.pressure,
        per_species_msqv: &latest_thermo.per_species_msqv,
        per_species_counts: &latest_thermo.per_species_counts,
        per_species_count_deltas,
        species_counts,
        species_count_deltas,
        samples_recorded: thermo_history.len(),
    }
}

pub(super) fn summarize_statistics<'a>(
    ctx: &SummaryReportInputs<'a>,
    sq_peak: Option<(f64, f64)>,
) -> SummaryStatistics<'a> {
    SummaryStatistics {
        equilibration_discard: ctx.params.stats_discard,
        msd_fit_skip: ctx.params.msd_fit_skip,
        number_density: ctx.rho,
        ensemble: ctx.ensemble,
        canonical_fluctuations: ctx.canonical,
        thermo: ctx.thermo_stats,
        diffusion: ctx.diffusion,
        per_species_diffusion: ctx.per_species_diffusion,
        rdf_shells: ctx.shells,
        pair_rdf_shells: ctx.pair_rdf_shells,
        structure_factor_peak: sq_peak.map(|(q, s)| SummaryPeak { q, s }),
        pair_structure_factor_peaks: super::collect_pair_sq_peaks(ctx.pair_structure_factors),
    }
}

pub(super) fn summarize_velocity(hist: &VelocityHistogram) -> SummaryVelocityHistogram {
    let per_species = if hist.per_species.len() > 1 {
        hist.per_species
            .iter()
            .map(|sp| {
                (
                    sp.species_name.clone(),
                    SummarySpeciesVelocity {
                        count: sp.count,
                        mass: sp.mass,
                        mean_speed: sp.mean_speed,
                        rms_speed: sp.rms_speed,
                    },
                )
            })
            .collect()
    } else {
        BTreeMap::new()
    };
    SummaryVelocityHistogram {
        mean_speed: hist.mean_speed,
        rms_speed: hist.rms_speed,
        bins: hist.bin_centers.len(),
        per_species,
    }
}
