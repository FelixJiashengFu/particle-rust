use std::collections::BTreeMap;

use serde_json::Value;

use crate::caveats::DriftSignificance;
use crate::export::to_finite_json_value;
use crate::health::RunHealth;
use crate::msd::MsdPoint;
use crate::stats::{
    density_profile, diffusion_fit_with_origin, per_species_diffusion_fits, thermo_summary,
    DensityProfile, DiffusionFit, Ensemble, ThermoSummary,
};
use crate::thermo::{compute_thermo, compute_thermo_kinetic_only, ThermoHistory, ThermoPoint};
use crate::velocity::{compute_velocity_histogram, VelocityHistogram};

use super::bundle::AnalyticsExportBundle;
use super::config::{
    ensemble_of, non_canonical_reason, AnalyticsExportInput, AnalyticsParams, ExportCaveats,
    RunProvenance, ANALYTICS_SCHEMA_VERSION,
};
use super::guard::append_subset_omissions;
use super::heavy::compute_heavy_observables;
use super::summary::{build_summary_report, SummaryReportInputs};

struct LightweightObservables {
    thermo_history: ThermoHistory,
    latest_thermo: ThermoPoint,
    velocity_hist: VelocityHistogram,
    density_prof: Option<DensityProfile>,
}

struct SummaryStatisticsStage {
    per_species_diffusion: BTreeMap<String, DiffusionFit>,
    msd_history: Vec<MsdPoint>,
    diffusion: Option<DiffusionFit>,
    ensemble: Ensemble,
    canonical: bool,
    thermo_stats: Option<ThermoSummary>,
    caveats: ExportCaveats,
}

fn compute_lightweight_observables(
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    cache_is_fresh: bool,
    is_subset: bool,
) -> LightweightObservables {
    let snap = input.snapshot;
    let cfg = input.config;
    let is_3d = snap.is_3d;

    // Subset exports compute instantaneous thermodynamics directly from the filtered snapshot
    // with kinetic-only pressure (excluding full-system history and full-system interaction virial).
    let (thermo_history, latest_thermo) = if is_subset {
        let point = compute_thermo_kinetic_only(snap, cfg);
        let mut history = ThermoHistory::new(1);
        history.push(point.clone());
        (history, point)
    } else {
        let virial = input.virial.unwrap_or(0.0);
        let mut history = input
            .thermo_history
            .cloned()
            .unwrap_or_else(|| ThermoHistory::new(1));
        if history.is_empty() {
            history.push(compute_thermo(snap, cfg, virial));
        }
        let latest = history
            .latest()
            .cloned()
            .unwrap_or_else(|| compute_thermo(snap, cfg, virial));
        (history, latest)
    };

    // O(N) observables are always fast and safe to compute.
    let velocity_hist = if cache_is_fresh {
        input
            .cached
            .velocity_hist
            .filter(|vh| vh.bin_centers.len() == params.velocity_bins)
            .cloned()
            .unwrap_or_else(|| compute_velocity_histogram(snap, params.velocity_bins))
    } else {
        compute_velocity_histogram(snap, params.velocity_bins)
    };

    let density_prof = if cache_is_fresh {
        input
            .cached
            .density_profile
            .filter(|dp| {
                dp.axis == params.density_axis.min(if is_3d { 2 } else { 1 })
                    && dp.centers.len() == params.density_bins
            })
            .cloned()
            .or_else(|| density_profile(snap, params.density_axis, params.density_bins))
    } else {
        density_profile(snap, params.density_axis, params.density_bins)
    };

    LightweightObservables {
        thermo_history,
        latest_thermo,
        velocity_hist,
        density_prof,
    }
}

fn compute_summary_statistics(
    input: &AnalyticsExportInput<'_>,
    params: &AnalyticsParams,
    provenance: &RunProvenance,
    thermo_history: &ThermoHistory,
    mut omitted_reason: Option<String>,
    mut omitted_observables: Vec<String>,
    is_subset: bool,
) -> SummaryStatisticsStage {
    let snap = input.snapshot;
    let cfg = input.config;
    let is_3d = snap.is_3d;

    let (msd_history, diffusion, per_species_diffusion) = if is_subset {
        (Vec::new(), None, BTreeMap::new())
    } else {
        let msd_history: Vec<MsdPoint> = input.msd_history.map(|m| m.to_vec()).unwrap_or_default();
        let diffusion = (!msd_history.is_empty())
            .then(|| {
                diffusion_fit_with_origin(
                    &msd_history,
                    is_3d,
                    params.msd_fit_skip,
                    input.msd_origin_time,
                )
            })
            .flatten();

        let species_names = cfg.species_names();
        let per_species_diffusion = if !msd_history.is_empty() {
            per_species_diffusion_fits(
                &msd_history,
                &species_names,
                is_3d,
                params.msd_fit_skip,
                input.msd_origin_time,
            )
        } else {
            BTreeMap::new()
        };
        (msd_history, diffusion, per_species_diffusion)
    };

    let (ensemble, canonical) = ensemble_of(cfg, provenance.annealing);
    let nc_reason = non_canonical_reason(cfg, provenance.annealing);
    let mut thermo_stats = if is_subset {
        None
    } else {
        thermo_summary(
            thermo_history.points(),
            snap.len(),
            is_3d,
            ensemble,
            params.stats_discard,
        )
    };
    if let (Some(sum), Some(reason)) = (&mut thermo_stats, &nc_reason) {
        // More samples would not help, so this reason replaces that of a short or drifting run.
        if sum.cv_per_particle.take().is_some() || sum.cv_omitted_reason.is_some() {
            sum.cv_omitted_reason = Some(reason.clone());
        }
    }
    let drift_significant = thermo_stats.as_ref().and_then(|stats| {
        DriftSignificance::tested(stats, thermo_history.points(), params.stats_discard)
    });

    if is_subset {
        append_subset_omissions(&mut omitted_observables, &mut omitted_reason);
    }

    let caveats = ExportCaveats {
        canonical_fluctuations: canonical,
        non_canonical_reason: nc_reason,
        drift_significant,
        omitted_reason,
        omitted_observables,
        health: RunHealth::of(
            thermo_history,
            cfg,
            provenance.annealing,
            params.stats_discard,
        ),
    };

    SummaryStatisticsStage {
        per_species_diffusion,
        msd_history,
        diffusion,
        ensemble,
        canonical,
        thermo_stats,
        caveats,
    }
}

/// Shared pipeline that computes missing or stale observables under a single parameter set
/// and assembles versioned JSON/CSV export bundles.
pub struct AnalyticsExportPipeline;

impl AnalyticsExportPipeline {
    pub fn build(input: &AnalyticsExportInput<'_>) -> AnalyticsExportBundle {
        let params = input.export_config.params.sanitized();
        let mut export_config = input.export_config.clone();
        export_config.params = params.clone();

        let snap = input.snapshot;
        let is_subset = input.is_subset_export();

        let mut provenance = input.provenance.clone();
        provenance.schema_version = ANALYTICS_SCHEMA_VERSION.to_string();
        provenance.analytics_params = params.clone();
        if is_subset || input.virial.is_none() {
            provenance.kinetic_only_pressure_through_step = Some(
                provenance
                    .kinetic_only_pressure_through_step
                    .map_or(snap.step, |prev| prev.max(snap.step)),
            );
        }

        let cache_is_fresh =
            !is_subset && !input.force_recompute && input.cached.step == Some(snap.step);

        let light = compute_lightweight_observables(input, &params, cache_is_fresh, is_subset);
        let heavy = compute_heavy_observables(input, &params, cache_is_fresh, is_subset);
        let stats = compute_summary_statistics(
            input,
            &params,
            &provenance,
            &light.thermo_history,
            heavy.omitted_reason,
            heavy.omitted_observables,
            is_subset,
        );

        let report = build_summary_report(&SummaryReportInputs {
            config: input.config,
            pair_rdf_shells: &heavy.pair_rdf_shells,
            pair_structure_factors: &heavy.pair_structure_factors,
            per_species_diffusion: &stats.per_species_diffusion,
            materials_pairs: &heavy.materials_pairs,
            bonds: heavy.bonds.as_ref(),
            order_stats: heavy.order_stats,
            snapshot: snap,
            wall_secs: input.wall_secs,
            params: &params,
            include_curves: export_config.include_curves,
            provenance: &provenance,
            caveats: &stats.caveats,
            thermo_history: &light.thermo_history,
            latest_thermo: &light.latest_thermo,
            velocity_hist: &light.velocity_hist,
            rdf: heavy.rdf.as_ref(),
            shells: heavy.shells.as_ref(),
            structure_factor: heavy.structure_factor.as_ref(),
            msd_history: &stats.msd_history,
            diffusion: stats.diffusion.as_ref(),
            order: heavy.order.as_ref(),
            order_history: &heavy.order_history,
            density_profile: light.density_prof.as_ref(),
            clusters: heavy.clusters.as_ref(),
            materials: heavy.materials.as_ref(),
            mixing: heavy.mixing.as_ref(),
            thermo_stats: stats.thermo_stats.as_ref(),
            rho: heavy.rho,
            ensemble: stats.ensemble,
            canonical: stats.canonical,
        });

        let (summary_json, summary_validation_error) = match to_finite_json_value(&report) {
            Ok(val) => (val, None),
            Err(err) => (Value::Null, Some(err.to_string())),
        };

        AnalyticsExportBundle {
            thermo_history: light.thermo_history,
            pair_rdf_shells: heavy.pair_rdf_shells,
            pair_structure_factors: heavy.pair_structure_factors,
            per_species_diffusion: stats.per_species_diffusion,
            materials_pairs: heavy.materials_pairs,
            bonds: heavy.bonds,
            velocity_hist: light.velocity_hist,
            rdf: heavy.rdf,
            rdf_shells: heavy.shells,
            structure_factor: heavy.structure_factor,
            msd_history: stats.msd_history,
            diffusion: stats.diffusion,
            order: heavy.order,
            order_history: heavy.order_history,
            density_profile: light.density_prof,
            clusters: heavy.clusters,
            materials: heavy.materials,
            mixing: heavy.mixing,
            thermo_stats: stats.thermo_stats,
            provenance,
            caveats: stats.caveats,
            export_config,
            summary_json,
            species_names: input.config.species_names(),
            is_3d: snap.is_3d,
            summary_validation_error,
        }
    }
}
