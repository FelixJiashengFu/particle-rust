use serde_json::json;

use super::*;

#[test]
fn extract_numeric_observables_skips_metadata_and_non_finite() {
    let summary = json!({
        "thermodynamics": {
            "temperature": 1.25,
            "pressure": 0.5,
            "per_species_counts": [10, 20],
            "per_species_count_deltas": [0, 0]
        },
        "density_profile": { "axis": 0, "bins": 32, "species_count": 2, "segregation": 0.4 },
        "order_history": { "samples_recorded": 10, "latest": { "time": 2.0, "value": 0.65 } },
        "statistics": { "equilibration_discard": 0.2, "msd_fit_skip": 0.3, "number_density": 0.8 },
        "ignored_section": { "value": 99.0 }
    });
    let obs = extract_numeric_observables(&summary);
    assert_eq!(obs.get("thermodynamics.temperature"), Some(&1.25));
    assert_eq!(obs.get("density_profile.segregation"), Some(&0.4));
    assert_eq!(obs.get("order_history.latest.value"), Some(&0.65));
    assert_eq!(obs.get("statistics.number_density"), Some(&0.8));
    assert!(!obs.contains_key("density_profile.axis"));
    assert!(!obs.contains_key("density_profile.bins"));
    assert!(!obs.contains_key("order_history.latest.time"));
    assert!(!obs.contains_key("statistics.equilibration_discard"));
    assert!(!obs.contains_key("ignored_section.value"));
    assert!(
        !obs.keys()
            .any(|k| k.contains("per_species_counts") || k.contains("per_species_count_deltas")),
        "generic arrays must remain ignored: {:?}",
        obs.keys().collect::<Vec<_>>()
    );
}

#[test]
fn extract_numeric_observables_extracts_bonds_and_per_pair() {
    let summary = json!({
        "bonds": {
            "total_bonds": 192,
            "periodic_wrapping_bonds": 24,
            "mean_length": 1.61,
            "min_length": 1.52,
            "max_length": 1.73,
            "std_length": null,
            "per_pair": [
                {
                    "pair": "Pb-Br",
                    "count": 192,
                    "mean_length": 1.61,
                    "min_length": 1.52,
                    "max_length": 1.73,
                    "std_length": 0.04
                },
                {
                    "pair": "Pb-Br",
                    "count": 12,
                    "mean_length": 1.85,
                    "min_length": 1.80,
                    "max_length": 1.90,
                    "std_length": 0.02
                },
                {
                    "pair": "  ",
                    "count": 5,
                    "mean_length": 2.10,
                    "min_length": 2.00,
                    "max_length": 2.20,
                    "std_length": 0.05
                }
            ]
        }
    });

    let obs = extract_numeric_observables(&summary);
    assert_eq!(obs.get("bonds.total_bonds"), Some(&192.0));
    assert_eq!(obs.get("bonds.periodic_wrapping_bonds"), Some(&24.0));
    assert_eq!(obs.get("bonds.mean_length"), Some(&1.61));
    assert_eq!(obs.get("bonds.min_length"), Some(&1.52));
    assert_eq!(obs.get("bonds.max_length"), Some(&1.73));
    assert!(!obs.contains_key("bonds.std_length"));

    assert_eq!(obs.get("bonds.per_pair.Pb-Br.count"), Some(&192.0));
    assert_eq!(obs.get("bonds.per_pair.Pb-Br.mean_length"), Some(&1.61));
    assert_eq!(obs.get("bonds.per_pair.Pb-Br.std_length"), Some(&0.04));

    assert_eq!(obs.get("bonds.per_pair.Pb-Br#2.count"), Some(&12.0));
    assert_eq!(obs.get("bonds.per_pair.Pb-Br#2.mean_length"), Some(&1.85));

    assert_eq!(obs.get("bonds.per_pair.pair_2.count"), Some(&5.0));
    assert_eq!(obs.get("bonds.per_pair.pair_2.mean_length"), Some(&2.10));
}

#[test]
fn extract_numeric_observables_extracts_materials_pairs_with_fallbacks_and_dedup() {
    let summary = json!({
        "materials_pairs": [
            {
                "species_a_id": 0,
                "species_b_id": 1,
                "species_a": 0,
                "species_b": 1,
                "species_a_name": "Cs",
                "species_b_name": "Pb",
                "axis_name": "x",
                "cutoff": 3.0,
                "axis": 0,
                "bins": 40,
                "axis_min": 0.0,
                "axis_length": 12.8,
                "count_a": 64,
                "count_b": 64,
                "pair_count": 320,
                "coordination_a": 5.0,
                "coordination_b": 5.0,
                "aggregate_count": 1,
                "largest_aggregate": 64,
                "overlap": 0.85
            },
            {
                "species_a_id": 0,
                "species_b_id": 1,
                "species_a_name": "Cs",
                "species_b_name": "Pb",
                "cutoff": 4.0,
                "axis": 1,
                "bins": 40,
                "count_a": 64,
                "count_b": 64,
                "pair_count": 512,
                "coordination_a": 8.0,
                "overlap": null
            },
            {
                "species_a_id": 1,
                "species_b_id": 2,
                "species_a_name": "",
                "species_b_name": "   ",
                "pair_count": 384,
                "coordination_a": 6.0
            },
            {
                "species_a": 0,
                "species_b": 2,
                "pair_count": 768,
                "coordination_b": 4.0
            },
            {
                "pair_count": 10
            }
        ]
    });

    let obs = extract_numeric_observables(&summary);
    assert_eq!(obs.get("materials_pairs.Cs-Pb.count_a"), Some(&64.0));
    assert_eq!(obs.get("materials_pairs.Cs-Pb.pair_count"), Some(&320.0));
    assert_eq!(obs.get("materials_pairs.Cs-Pb.coordination_a"), Some(&5.0));
    assert_eq!(obs.get("materials_pairs.Cs-Pb.overlap"), Some(&0.85));
    // Metadata keys must be skipped.
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.species_a_id"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.species_b_id"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.species_a"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.species_b"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.cutoff"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.axis"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.bins"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.axis_min"));
    assert!(!obs.contains_key("materials_pairs.Cs-Pb.axis_length"));

    // Duplicate Cs-Pb pair gets deterministic suffix instead of overwriting.
    assert_eq!(obs.get("materials_pairs.Cs-Pb#2.pair_count"), Some(&512.0));
    assert_eq!(
        obs.get("materials_pairs.Cs-Pb#2.coordination_a"),
        Some(&8.0)
    );
    assert!(!obs.contains_key("materials_pairs.Cs-Pb#2.overlap"));

    // Blank names fall back to species_a_id / species_b_id.
    assert_eq!(obs.get("materials_pairs.1-2.pair_count"), Some(&384.0));
    assert_eq!(obs.get("materials_pairs.1-2.coordination_a"), Some(&6.0));

    // Missing names and *_id fall back to species_a / species_b.
    assert_eq!(obs.get("materials_pairs.0-2.pair_count"), Some(&768.0));
    assert_eq!(obs.get("materials_pairs.0-2.coordination_b"), Some(&4.0));

    // Completely unnamed entry falls back to positional pair index.
    assert_eq!(obs.get("materials_pairs.pair_4.pair_count"), Some(&10.0));
}

#[test]
fn classify_observable_tier_covers_per_species_order_bonds_and_pairs() {
    // Per-species diffusion: d, alpha, slope are EquilibratedMean; rest are Diagnostic.
    assert_eq!(
        classify_observable_tier("statistics.per_species_diffusion.Cs.d"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("statistics.per_species_diffusion.Pb.alpha"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("statistics.per_species_diffusion.Br.slope"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("statistics.per_species_diffusion.Cs.r2"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("statistics.per_species_diffusion.Cs.intercept"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("statistics.per_species_diffusion.Cs.t_from"),
        ObservableTier::Diagnostic
    );

    // Order history: stats.mean is EquilibratedMean, other stats.* are Diagnostic, latest.* is InstantaneousFinalFrame.
    assert_eq!(
        classify_observable_tier("order_history.stats.mean"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("order_history.stats.std"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("order_history.stats.sem"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("order_history.stats.drift"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("order_history.latest.value"),
        ObservableTier::InstantaneousFinalFrame
    );

    // Pair RDF shells, bonds, and materials_pairs are InstantaneousFinalFrame.
    assert_eq!(
        classify_observable_tier("statistics.pair_rdf_shells.Pb-Br.first_peak_r"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("statistics.pair_rdf_shells.Pb-Br.coordination"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("bonds.total_bonds"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("bonds.per_pair.Pb-Br.mean_length"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("materials_pairs.Cs-Br.coordination_a"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("materials_pairs.Pb-Br.pair_count"),
        ObservableTier::InstantaneousFinalFrame
    );

    // Existing tiers remain intact.
    assert_eq!(
        classify_observable_tier("statistics.thermo.temperature.mean"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("statistics.thermo.temperature.sem"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("statistics.diffusion.d"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("statistics.diffusion.r2"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("statistics.rdf_shells.first_peak_r"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("materials.pair_count"),
        ObservableTier::InstantaneousFinalFrame
    );
    assert_eq!(
        classify_observable_tier("statistics.number_density"),
        ObservableTier::Diagnostic
    );
    assert_eq!(
        classify_observable_tier("order_parameters.cutoff_used"),
        ObservableTier::Diagnostic
    );
}

#[test]
fn extract_blocked_thermo_sems_filters_negative_and_missing_means() {
    let summary = json!({
        "statistics": {
            "thermo": {
                "temperature": { "mean": 1.0, "sem": 0.03 },
                "pressure": { "mean": 0.5, "sem": -0.01 },
                "energy": { "mean": 2.0, "sem": 0.0 },
                "missing_mean": { "sem": 0.05 }
            }
        }
    });
    let sems = extract_blocked_thermo_sems(&summary);
    assert_eq!(sems.get("statistics.thermo.temperature.mean"), Some(&0.03));
    assert_eq!(sems.get("statistics.thermo.energy.mean"), Some(&0.0));
    assert!(!sems.contains_key("statistics.thermo.pressure.mean"));
    assert!(!sems.contains_key("statistics.thermo.missing_mean.mean"));
}

#[test]
fn compare_ensembles_handles_ensemble_blocked_mixed_and_zero_baseline() {
    let mut base_obs = BTreeMap::new();
    base_obs.insert("temp".to_string(), vec![1.0]);
    base_obs.insert("zero".to_string(), vec![0.0, 0.0]);
    base_obs.insert("only_base".to_string(), vec![5.0]);

    let mut cand_obs = BTreeMap::new();
    cand_obs.insert("temp".to_string(), vec![1.4, 1.8]);
    cand_obs.insert("zero".to_string(), vec![1.0, 1.0]);

    let mut base_blocked = BTreeMap::new();
    base_blocked.insert("temp".to_string(), vec![0.03]);
    let cand_blocked = BTreeMap::new();

    let rows =
        compare_ensembles(&base_obs, &base_blocked, &cand_obs, &cand_blocked).expect("compare");
    assert_eq!(rows.len(), 2);

    let temp = rows.iter().find(|r| r.observable == "temp").unwrap();
    assert_eq!(temp.baseline_sem_source, SemSource::BlockedSingleRun);
    assert_eq!(temp.candidate_sem_source, SemSource::Ensemble);
    assert_eq!(temp.sem_source(), "mixed");
    assert!((temp.delta - 0.6).abs() < 1e-12);
    assert!((temp.rel_delta.unwrap() - 0.6).abs() < 1e-12);
    let expected_comb = 0.03_f64.hypot(0.2);
    assert!((temp.combined_sem.unwrap() - expected_comb).abs() < 1e-12);
    assert!((temp.z_score.unwrap() - 0.6 / expected_comb).abs() < 1e-12);

    let zero = rows.iter().find(|r| r.observable == "zero").unwrap();
    assert_eq!(zero.sem_source(), "ensemble");
    assert!(zero.rel_delta.is_none());
    assert_eq!(zero.combined_sem, Some(0.0));
    assert!(zero.z_score.is_none());
}

#[test]
fn compare_ensembles_rejects_overflowing_statistics() {
    let mut base_obs = BTreeMap::new();
    base_obs.insert("huge".to_string(), vec![-f64::MAX]);
    let mut cand_obs = BTreeMap::new();
    cand_obs.insert("huge".to_string(), vec![f64::MAX]);

    let err =
        compare_ensembles(&base_obs, &BTreeMap::new(), &cand_obs, &BTreeMap::new()).unwrap_err();
    assert!(err.to_string().contains("overflow"));
}

#[test]
fn extract_and_classify_trajectory_observables() {
    let summary = json!({
        "thermodynamics": { "temperature": 1.0 },
        "trajectory": {
            "structure_factor": { "k_peak": 2.4, "s_k_peak": 3.1 },
            "mixing": {
                "mean_mixing_ratio": 0.85,
                "final_mixing_ratio": 0.80,
                "final_largest_domain": 12.0
            }
        }
    });
    let obs = extract_numeric_observables(&summary);
    assert_eq!(obs.get("trajectory.structure_factor.s_k_peak"), Some(&3.1));
    assert_eq!(obs.get("trajectory.structure_factor.k_peak"), Some(&2.4));
    assert_eq!(obs.get("trajectory.mixing.mean_mixing_ratio"), Some(&0.85));
    assert_eq!(obs.get("trajectory.mixing.final_mixing_ratio"), Some(&0.80));
    assert_eq!(
        classify_observable_tier("trajectory.structure_factor.s_k_peak"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("trajectory.mixing.mean_mixing_ratio"),
        ObservableTier::EquilibratedMean
    );
    assert_eq!(
        classify_observable_tier("trajectory.mixing.final_mixing_ratio"),
        ObservableTier::InstantaneousFinalFrame
    );
}
