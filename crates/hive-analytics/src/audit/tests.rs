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
        order_species_filter: None,
        order_min_neighbors: None,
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
            density: false,
        }),
        omitted_reason: None,
        omitted_observables: Vec::new(),
        health: Default::default(),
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

fn audit(base: &[RunMetadata], cand: &[RunMetadata]) -> ComparisonDiagnostics {
    audit_comparison(base, cand, false, Default::default())
}

#[test]
fn clean_matching_ensembles_produce_zero_diagnostics() {
    let b1 = make_meta(default_params(), Some(clean_caveats()), None);
    let b2 = make_meta(default_params(), Some(clean_caveats()), None);
    let c1 = make_meta(default_params(), Some(clean_caveats()), None);
    let c2 = make_meta(default_params(), Some(clean_caveats()), None);

    let diag = audit(&[b1, b2], &[c1, c2]);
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
        let cross_warnings = check_compatibility(
            std::slice::from_ref(&b_meta),
            std::slice::from_ref(&c_meta),
            false,
        );
        let cross_codes: BTreeSet<&str> = cross_warnings.iter().map(|w| w.code.as_str()).collect();
        assert!(
            cross_codes.contains(cross_code),
            "expected cross warning `{cross_code}` for `{field}`, got {cross_warnings:?}"
        );

        // Within-ensemble check
        let mut het_warnings = Vec::new();
        check_within_ensemble_heterogeneity(
            &[b_meta, c_meta],
            "baseline",
            false,
            &mut het_warnings,
        );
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
    assert!(check_compatibility(&[b], &[c], false).is_empty());
}

#[test]
fn kinetic_only_pressure_flags_caveat_and_within_and_cross_mismatches() {
    let live = make_meta(default_params(), Some(clean_caveats()), None);
    let hydrated = make_meta(default_params(), Some(clean_caveats()), Some(500));

    // Cross-ensemble: live vs hydrated
    let diag = audit(std::slice::from_ref(&live), std::slice::from_ref(&hydrated));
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
    check_within_ensemble_heterogeneity(&[live, hydrated.clone()], "baseline", false, &mut het);
    assert!(
        het.iter().any(|w| {
            w.code == "within_ensemble_heterogeneity"
                && w.field == "kinetic_only_pressure_through_step"
        }),
        "missing within-ensemble kinetic_only_pressure warning: {het:?}"
    );

    // Both hydrated: no cross mismatch, but caveat warning still triggers
    let both_hydrated = audit(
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

    let diag = audit(&[b], &[c]);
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
    let diag = audit(std::slice::from_ref(&meta), std::slice::from_ref(&meta));
    assert!(diag
        .compatibility_warnings
        .iter()
        .any(|w| w.code == "unverified_provenance"));
    assert!(diag
        .caveat_warnings
        .iter()
        .any(|w| w.contains("omit `caveats` metadata")));
}

/// A run of condition `target` as the program writes it.
fn protocol_run(seed: u64, steps: u64, target: Option<f32>, backend: &str) -> RunMetadata {
    let mut summary = make_summary_json(default_params(), Some(clean_caveats()), None);
    summary["step"] = json!(steps);
    summary["provenance"]["seed"] = json!(seed);
    summary["provenance"]["backend"] = json!(backend);
    if let Some(target) = target {
        summary["provenance"]["overrides"]["params"]["simulation.targetVelocity"] = json!(target);
    }
    RunMetadata::from_summary(&summary)
}

fn protocol_warnings(runs: &[RunMetadata], pool_conditions: bool) -> Vec<(String, String)> {
    let mut warnings = Vec::new();
    check_within_ensemble_heterogeneity(runs, "baseline", pool_conditions, &mut warnings);
    warnings.into_iter().map(|w| (w.field, w.message)).collect()
}

#[test]
fn pooled_runs_must_share_overrides_steps_and_backend() {
    let run = protocol_run;
    let same = [run(1, 200, Some(1.0), "cpu"), run(2, 200, Some(1.0), "cpu")];
    assert!(protocol_warnings(&same, false).is_empty());

    // Condition 0 of two sweeps whose axes were given in another order.
    let mixed = [
        run(1, 200, Some(1.0), "cpu"),
        run(3, 200, Some(5.0), "cpu"),
        run(4, 200, None, "cpu"),
    ];
    let found = protocol_warnings(&mixed, false);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, "overrides");
    assert_eq!(
        found[0].1,
        "baseline runs disagree on `overrides`: simulation.targetVelocity is 1 or 5 or not set"
    );
    assert!(protocol_warnings(&mixed, true).is_empty());

    let shorter = [run(1, 2000, None, "cpu"), run(2, 500, None, "gpu")];
    for pool_conditions in [false, true] {
        let found = protocol_warnings(&shorter, pool_conditions);
        let fields: Vec<&str> = found.iter().map(|w| w.0.as_str()).collect();
        assert_eq!(fields, ["steps", "backend"]);
        assert!(found[0].1.ends_with("500, 2000"), "{}", found[0].1);
    }
}

#[test]
fn a_seed_counts_once_per_condition_and_length() {
    let run = |seed, steps, target| protocol_run(seed, steps, Some(target), "cpu");
    let copied = [run(1, 200, 1.0), run(2, 200, 1.0), run(1, 200, 1.0)];
    for pool_conditions in [false, true] {
        let mut warnings = Vec::new();
        check_within_ensemble_heterogeneity(&copied, "candidate", pool_conditions, &mut warnings);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert_eq!(warnings[0].code, "duplicate_seed");
        assert!(warnings[0].message.contains("overrides and steps: 1;"));
    }
    // The same seeds in every pooled condition are the normal design of a sweep.
    let grid = [run(1, 200, 1.0), run(1, 200, 2.0), run(2, 200, 1.0)];
    assert!(protocol_warnings(&grid, true).is_empty());
    let strict = audit(&copied, &grid[..1]);
    assert!(strict.has_issues());
    assert!(strict.strict_failure_reasons()[0].starts_with("[duplicate_seed]"));
}

/// Three runs of 300 steps from different frames of one trajectory. The file holds the final step.
#[test]
fn runs_from_saved_frames_are_compared_by_their_own_length() {
    let run = |frame: u64, steps: u64| {
        let mut summary = make_summary_json(default_params(), Some(clean_caveats()), None);
        let start_step = 1000 * frame;
        summary["step"] = json!(start_step + steps);
        summary["provenance"]["start_frame"] =
            json!({ "path": "t.xyz", "sha256": "ab", "frame": frame, "step": start_step });
        RunMetadata::from_summary(&summary)
    };
    assert!(protocol_warnings(&[run(1, 300), run(2, 300), run(5, 300)], false).is_empty());
    let shorter = protocol_warnings(&[run(1, 300), run(2, 200)], false);
    assert_eq!(shorter.len(), 1, "{shorter:?}");
    assert!(shorter[0].1.ends_with("`steps`: 200, 300"), "{shorter:?}");
    let twice = protocol_warnings(&[run(1, 300), run(1, 300)], false);
    assert_eq!(twice[0].0, "seed");
}

/// `analyze` writes seed 0 unless it is told the seed of the trajectory.
#[test]
fn trajectories_of_unknown_seed_are_not_called_duplicates() {
    let analysis = |seed| protocol_run(seed, 200, None, "trajectory");
    assert!(protocol_warnings(&[analysis(0), analysis(0)], false).is_empty());
    let found = protocol_warnings(&[analysis(7), analysis(7)], false);
    assert_eq!(found[0].0, "seed");
}

#[test]
fn unreliable_runs_and_unconverged_conditions_fail_the_strict_gate() {
    let clean = [make_meta(default_params(), Some(clean_caveats()), None)];
    let mut caveats = clean_caveats();
    caveats.health.instability = Some(crate::health::Instability {
        checked: 100,
        capped: 50,
        non_finite: 1,
        first_step: 5,
    });
    caveats.health.temperature_off_target = true;
    caveats.drift_significant = None;
    let exploded = make_meta(default_params(), Some(caveats), None);
    let diagnostics = audit(&clean, &[exploded]);
    let found = &diagnostics.caveat_warnings;
    assert_eq!(found.len(), 3, "{found:?}");
    assert!(found[0].starts_with("candidate: 1/1 run(s) are unstable"));
    assert!(found[1].contains("misses the thermostat target in 1/1 run(s)"));
    assert!(found[2].contains("drift was not tested in 1/1 run(s)"));

    let unconverged = [Vec::new(), vec!["potential".to_string()]];
    let diagnostics = audit_comparison(&clean, &clean, false, unconverged);
    assert_eq!(
        diagnostics.strict_failure_reasons(),
        ["[caveat] candidate: too few independent samples, or replicas that disagree, for [potential] (raise --steps or --equilibration-discard)"]
    );
    assert_eq!(
        diagnostics.candidate_caveats.unconverged_observables,
        ["potential"]
    );
}
