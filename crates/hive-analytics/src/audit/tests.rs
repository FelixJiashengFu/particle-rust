//! Unit tests for `hive_analytics::audit`.

use std::collections::BTreeSet;

use hive_core::RuntimeOverrides;
use serde_json::{json, Value};

use crate::materials::MaterialsOptions;
use crate::pipeline::{
    AnalyticsParams, DriftSignificance, ExportCaveats, RunProvenance, RunProvenanceInit,
};

use super::*;

fn default_params() -> AnalyticsParams {
    AnalyticsParams {
        stats_discard: 0.2,
        msd_fit_skip: 0.3,
        rdf_r_max: 12.0,
        rdf_bins: 80,
        sq_q_points: 140,
        density_axis: 0,
        density_bins: 40,
        velocity_bins: 32,
        dbscan_radius: 3.5,
        dbscan_min_points: 3,
        dbscan_species_filter: Some(vec![0, 1]),
        max_heavy_particles: 20_000,
        materials: Some(MaterialsOptions {
            species_a: 0,
            species_b: 1,
            cutoff: 2.5,
            axis: 1,
            bins: 24,
        }),
        materials_pairs: vec![MaterialsOptions {
            species_a: 0,
            species_b: 1,
            cutoff: 2.5,
            axis: 1,
            bins: 24,
        }],
    }
}

fn clean_caveats() -> ExportCaveats {
    ExportCaveats {
        canonical_fluctuations: true,
        non_canonical_reason: None,
        drift_significant: Some(DriftSignificance {
            temperature: false,
            kinetic: false,
            potential: false,
            total: false,
            pressure: false,
        }),
        omitted_reason: None,
        omitted_observables: Vec::new(),
    }
}

fn make_provenance(params: AnalyticsParams, kinetic_step: Option<u64>) -> RunProvenance {
    let mut prov = RunProvenance::new(RunProvenanceInit {
        app_version: "0.1.0".to_string(),
        seed: 1,
        preset_id: Some("01_morse_liquids".to_string()),
        config_path: None,
        dt: 0.002,
        backend: "cpu".to_string(),
        annealing: false,
        overrides: RuntimeOverrides::default(),
        analytics_params: params,
    });
    prov.kinetic_only_pressure_through_step = kinetic_step;
    prov
}

fn make_summary_json(
    params: AnalyticsParams,
    caveats: Option<ExportCaveats>,
    kinetic_step: Option<u64>,
) -> Value {
    let prov = make_provenance(params, kinetic_step);
    let mut obj = json!({
        "schema_version": "2.0.0",
        "provenance": prov,
        "thermodynamics": { "temperature": 1.0, "pressure": 0.5 },
    });
    if let Some(c) = caveats {
        obj["caveats"] = serde_json::to_value(c).unwrap();
    }
    obj
}

fn make_meta(
    params: AnalyticsParams,
    caveats: Option<ExportCaveats>,
    kinetic_step: Option<u64>,
) -> RunMetadata {
    RunMetadata::from_summary(&make_summary_json(params, caveats, kinetic_step))
}

#[test]
fn clean_matching_ensembles_produce_zero_diagnostics() {
    let b1 = make_meta(default_params(), Some(clean_caveats()), None);
    let b2 = make_meta(default_params(), Some(clean_caveats()), None);
    let c1 = make_meta(default_params(), Some(clean_caveats()), None);
    let c2 = make_meta(default_params(), Some(clean_caveats()), None);

    let diag = audit_comparison(&[b1, b2], &[c1, c2]);
    assert!(diag.compatibility_warnings.is_empty(), "{diag:?}");
    assert!(diag.caveat_warnings.is_empty(), "{diag:?}");
    assert!(!diag.has_issues());
    assert!(diag.diagnostics_summary().is_empty());
}

#[test]
fn all_14_analytics_params_fields_detected_within_and_cross_ensemble() {
    let base = default_params();
    type ParamCase<'a> = (&'a str, &'a str, fn(&mut AnalyticsParams));
    let cases: Vec<ParamCase<'_>> = vec![
        ("stats_discard", "stats_discard_mismatch", |p| {
            p.stats_discard = 0.4;
        }),
        ("msd_fit_skip", "msd_fit_skip_mismatch", |p| {
            p.msd_fit_skip = 0.5;
        }),
        ("rdf_r_max", "rdf_r_max_mismatch", |p| p.rdf_r_max = 18.0),
        ("rdf_bins", "rdf_bins_mismatch", |p| p.rdf_bins = 120),
        ("sq_q_points", "sq_q_points_mismatch", |p| {
            p.sq_q_points = 200;
        }),
        ("density_axis", "density_axis_mismatch", |p| {
            p.density_axis = 2;
        }),
        ("density_bins", "density_bins_mismatch", |p| {
            p.density_bins = 64;
        }),
        ("velocity_bins", "velocity_bins_mismatch", |p| {
            p.velocity_bins = 48;
        }),
        ("dbscan_radius", "dbscan_radius_mismatch", |p| {
            p.dbscan_radius = 5.0;
        }),
        ("dbscan_min_points", "dbscan_min_points_mismatch", |p| {
            p.dbscan_min_points = 6;
        }),
        (
            "dbscan_species_filter",
            "dbscan_species_filter_mismatch",
            |p| p.dbscan_species_filter = Some(vec![0]),
        ),
        ("max_heavy_particles", "max_heavy_particles_mismatch", |p| {
            p.max_heavy_particles = 5_000;
        }),
        ("materials.cutoff", "materials_cutoff_mismatch", |p| {
            p.materials.as_mut().unwrap().cutoff = 4.25;
        }),
        ("materials.species", "materials_species_mismatch", |p| {
            p.materials.as_mut().unwrap().species_b = 2;
        }),
        ("materials.axis", "materials_axis_mismatch", |p| {
            p.materials.as_mut().unwrap().axis = 2;
        }),
        ("materials.bins", "materials_bins_mismatch", |p| {
            p.materials.as_mut().unwrap().bins = 32;
        }),
        ("materials_pairs", "materials_pairs_mismatch", |p| {
            p.materials_pairs.push(MaterialsOptions {
                species_a: 0,
                species_b: 2,
                cutoff: 2.5,
                axis: 1,
                bins: 24,
            });
        }),
    ];

    for (field, cross_code, mutate) in cases {
        let mut altered = base.clone();
        mutate(&mut altered);
        assert!(
            analytics_params_differ(&base, &altered),
            "analytics_params_differ must detect change to `{field}`"
        );

        // Cross-ensemble check
        let b_meta = make_meta(base.clone(), Some(clean_caveats()), None);
        let c_meta = make_meta(altered.clone(), Some(clean_caveats()), None);
        let cross_warnings =
            check_compatibility(std::slice::from_ref(&b_meta), std::slice::from_ref(&c_meta));
        let cross_codes: BTreeSet<&str> = cross_warnings.iter().map(|w| w.code.as_str()).collect();
        assert!(
            cross_codes.contains(cross_code),
            "expected cross warning `{cross_code}` for `{field}`, got {cross_warnings:?}"
        );

        // Within-ensemble check
        let mut het_warnings = Vec::new();
        check_within_ensemble_heterogeneity(&[b_meta, c_meta], "baseline", &mut het_warnings);
        let het_fields: BTreeSet<&str> = het_warnings
            .iter()
            .filter(|w| w.code == "within_ensemble_heterogeneity")
            .map(|w| w.field.as_str())
            .collect();
        assert!(
            het_fields.contains(field),
            "expected within-ensemble warning on `{field}`, got {het_warnings:?}"
        );
    }
}

#[test]
fn float_tolerance_accepts_sub_epsilon_noise_and_rejects_real_deltas() {
    let base = default_params();
    let mut noisy = base.clone();
    noisy.stats_discard += 1e-9;
    noisy.msd_fit_skip += 1e-9;
    noisy.rdf_r_max += 1e-7;
    noisy.dbscan_radius += 1e-7;
    noisy.materials.as_mut().unwrap().cutoff += 1e-7;
    assert!(!analytics_params_differ(&base, &noisy));

    let b = make_meta(base, Some(clean_caveats()), None);
    let c = make_meta(noisy, Some(clean_caveats()), None);
    assert!(check_compatibility(&[b], &[c]).is_empty());
}

#[test]
fn kinetic_only_pressure_flags_caveat_and_within_and_cross_mismatches() {
    let live = make_meta(default_params(), Some(clean_caveats()), None);
    let hydrated = make_meta(default_params(), Some(clean_caveats()), Some(500));

    // Cross-ensemble: live vs hydrated
    let diag = audit_comparison(std::slice::from_ref(&live), std::slice::from_ref(&hydrated));
    assert!(
        diag.compatibility_warnings
            .iter()
            .any(|w| w.code == "kinetic_only_pressure_mismatch"),
        "missing kinetic_only_pressure_mismatch: {:?}",
        diag.compatibility_warnings
    );
    assert!(
        diag.caveat_warnings
            .iter()
            .any(|m| m.contains("kinetic-only pressure") && m.contains("500")),
        "missing kinetic-only pressure caveat warning: {:?}",
        diag.caveat_warnings
    );

    // Within-ensemble: mixed live + hydrated
    let mut het = Vec::new();
    check_within_ensemble_heterogeneity(&[live, hydrated.clone()], "baseline", &mut het);
    assert!(
        het.iter().any(|w| {
            w.code == "within_ensemble_heterogeneity"
                && w.field == "kinetic_only_pressure_through_step"
        }),
        "missing within-ensemble kinetic_only_pressure warning: {het:?}"
    );

    // Both hydrated: no cross mismatch, but caveat warning still triggers
    let both_hydrated = audit_comparison(
        std::slice::from_ref(&hydrated),
        std::slice::from_ref(&hydrated),
    );
    assert!(both_hydrated.compatibility_warnings.is_empty());
    assert_eq!(both_hydrated.caveat_warnings.len(), 2);
}

#[test]
fn omitted_observables_and_missing_caveats_emit_explicit_caveat_warnings() {
    let mut omitted = clean_caveats();
    omitted.omitted_observables = vec!["rdf".to_string(), "clusters".to_string()];
    omitted.omitted_reason = Some("particle count exceeded max_heavy_particles".to_string());

    let b = make_meta(default_params(), Some(omitted), None);
    let c = make_meta(default_params(), None, None);

    let diag = audit_comparison(&[b], &[c]);
    assert!(
        diag.caveat_warnings.iter().any(|w| {
            w.contains("omitted observables")
                && w.contains("rdf")
                && w.contains("clusters")
                && w.contains("particle count exceeded max_heavy_particles")
        }),
        "missing omitted_observables warning: {:?}",
        diag.caveat_warnings
    );
    assert!(
        diag.caveat_warnings
            .iter()
            .any(|w| w.contains("omit `caveats` metadata")),
        "missing missing_caveats_runs warning: {:?}",
        diag.caveat_warnings
    );
    assert!(diag.has_issues());
}

#[test]
fn legacy_summary_without_provenance_or_caveats_parses_cleanly_with_warnings() {
    let legacy = json!({
        "thermodynamics": { "temperature": 1.25 }
    });
    let meta = RunMetadata::from_summary(&legacy);
    assert!(meta.provenance.is_none());
    assert!(meta.caveats.is_none());
    let diag = audit_comparison(std::slice::from_ref(&meta), std::slice::from_ref(&meta));
    assert!(diag
        .compatibility_warnings
        .iter()
        .any(|w| w.code == "unverified_provenance"));
    assert!(diag
        .caveat_warnings
        .iter()
        .any(|w| w.contains("omit `caveats` metadata")));
}

#[test]
fn audit_paired_runs_catches_kinetic_only_pressure_missing_caveats_and_analytics_mismatch() {
    let clean = PairedRunAuditInput {
        condition_index: 0,
        seed: 1,
        file: "run_c000_s1.json".to_string(),
        metadata: make_meta(default_params(), Some(clean_caveats()), None),
    };
    let hydrated = PairedRunAuditInput {
        condition_index: 1,
        seed: 2,
        file: "run_c001_s2.json".to_string(),
        metadata: make_meta(default_params(), Some(clean_caveats()), Some(250)),
    };
    let mut bad_params = default_params();
    bad_params.dbscan_radius = 9.0;
    let mismatched = PairedRunAuditInput {
        condition_index: 1,
        seed: 3,
        file: "run_c001_s3.json".to_string(),
        metadata: make_meta(bad_params, None, None),
    };

    let report = audit_paired_runs(&[&clean, &hydrated, &mismatched]);
    assert!(report.has_caveats);
    assert_eq!(report.kinetic_only_pressure_runs, 1);
    assert_eq!(report.kinetic_only_pressure_seeds, vec![2]);
    assert_eq!(report.summary.missing_caveats_runs, 1);
    assert_eq!(report.missing_caveats_seeds, vec![3]);
    assert!(report.analytics_params_mismatch);
    assert_eq!(report.analytics_params_mismatch_seeds, vec![3]);
    assert_eq!(report.flagged_runs.len(), 2);
    assert!(report.flagged_runs[0]
        .reasons
        .iter()
        .any(|r| r.contains("kinetic_only_pressure")));
}
