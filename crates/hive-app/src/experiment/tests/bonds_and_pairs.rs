use super::super::*;

#[test]
fn sweep_and_compare_retain_bonds_materials_pairs_and_tiers_on_bonded_multi_species() {
    let tmp_dir = tempfile::tempdir().unwrap();
    let sweep_dir = tmp_dir.path().join("sweep");
    let diff_json = tmp_dir.path().join("diff.json");
    let diff_csv = tmp_dir.path().join("diff.csv");

    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("23_cspbbr3".to_string()),
        },
        params: vec!["interactions.harmonic.Cs-Br.k=5.0,10.0".to_string()],
        linspace: vec![],
        set: vec![],
        seeds: Some(vec![1, 2]),
        seed_count: None,
        seed_start: 1,
        steps: 25,
        backend: BackendChoice::Cpu,
        out_dir: sweep_dir.clone(),
        out_materials: false,
        include_curves: false,
        out_bundles: false,
        out_xyz: false,
        xyz_every: None,
        xyz_include_analytics: false,
        materials: Default::default(),
        analytics: Default::default(),
        analysis: AnalysisWindowArgs {
            order_every: Some(5),
            ..AnalysisWindowArgs::default()
        },
        ..Default::default()
    })
    .expect("23_cspbbr3 sweep");

    let summary_val: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap())
            .unwrap();
    let cond0_obs = summary_val["conditions"][0]["observables"]
        .as_object()
        .expect("condition 0 observables");

    for expected_key in [
        "bonds.total_bonds",
        "bonds.periodic_wrapping_bonds",
        "bonds.mean_length",
        "bonds.per_pair.Pb-Br.count",
        "bonds.per_pair.Pb-Br.mean_length",
        "materials_pairs.Cs-Pb.pair_count",
        "materials_pairs.Cs-Br.pair_count",
        "materials_pairs.Pb-Br.pair_count",
        "materials_pairs.Pb-Br.coordination_a",
        "order_history.latest.value",
        "order_history.stats.mean",
        "order_history.stats.std",
    ] {
        assert!(
            cond0_obs.contains_key(expected_key),
            "sweep_summary.json missing `{expected_key}`"
        );
    }

    let csv_text = fs::read_to_string(sweep_dir.join("sweep_table.csv")).unwrap();
    let header = csv_text.lines().next().unwrap();
    for expected_col in [
        "bonds.total_bonds_mean",
        "bonds.per_pair.Pb-Br.mean_length_mean",
        "materials_pairs.Pb-Br.pair_count_mean",
    ] {
        assert!(
            header.contains(expected_col),
            "sweep_table.csv header missing `{expected_col}`"
        );
    }

    cmd_compare(CompareArgs {
        baseline: vec![sweep_dir.clone()],
        against: vec![sweep_dir.clone()],
        baseline_condition: Some(0),
        against_condition: Some(1),
        pool_conditions: false,
        all_conditions: false,
        filter: vec![],
        sort_by: CompareSortBy::Name,
        top: None,
        out_json: Some(diff_json.clone()),
        out_csv: Some(diff_csv.clone()),
        out_md: None,
        strict: false,
    })
    .expect("23_cspbbr3 compare");

    let cmp_val: Value = serde_json::from_str(&fs::read_to_string(&diff_json).unwrap()).unwrap();
    let rows = cmp_val["observables"]
        .as_array()
        .expect("observables array");
    let tier_by_key: BTreeMap<&str, &str> = rows
        .iter()
        .filter_map(|row| {
            Some((
                row["observable"].as_str()?,
                row["observable_tier"].as_str()?,
            ))
        })
        .collect();

    for (key, expected_tier) in [
        ("bonds.total_bonds", "instantaneous_final_frame"),
        ("bonds.mean_length", "instantaneous_final_frame"),
        ("bonds.per_pair.Pb-Br.count", "instantaneous_final_frame"),
        (
            "bonds.per_pair.Pb-Br.mean_length",
            "instantaneous_final_frame",
        ),
        (
            "materials_pairs.Cs-Pb.pair_count",
            "instantaneous_final_frame",
        ),
        (
            "materials_pairs.Cs-Br.pair_count",
            "instantaneous_final_frame",
        ),
        (
            "materials_pairs.Pb-Br.pair_count",
            "instantaneous_final_frame",
        ),
        ("order_history.latest.value", "instantaneous_final_frame"),
        ("order_history.stats.mean", "equilibrated_mean"),
        ("order_history.stats.std", "diagnostic"),
    ] {
        assert_eq!(
            tier_by_key.get(key).copied(),
            Some(expected_tier),
            "unexpected tier for `{key}`"
        );
    }

    // Verify per-species diffusion and pair RDF shell tiers when present.
    let mut saw_per_species_d = false;
    let mut saw_pair_rdf_shell = false;
    for (&key, &tier) in &tier_by_key {
        if let Some(rest) = key.strip_prefix("statistics.per_species_diffusion.") {
            let expected = if rest
                .rsplit_once('.')
                .is_some_and(|(_, field)| matches!(field, "d" | "alpha" | "slope"))
            {
                if key.ends_with(".d") {
                    saw_per_species_d = true;
                }
                "equilibrated_mean"
            } else {
                "diagnostic"
            };
            assert_eq!(tier, expected, "unexpected tier for `{key}`");
        } else if key.starts_with("statistics.pair_rdf_shells.") {
            saw_pair_rdf_shell = true;
            assert_eq!(
                tier, "instantaneous_final_frame",
                "unexpected tier for `{key}`"
            );
        }
    }
    assert!(
        saw_per_species_d,
        "expected statistics.per_species_diffusion.*.d in 23_cspbbr3 compare output"
    );
    assert!(
        saw_pair_rdf_shell,
        "expected statistics.pair_rdf_shells.* in 23_cspbbr3 compare output"
    );

    let diff_csv_text = fs::read_to_string(&diff_csv).unwrap();
    assert!(diff_csv_text.contains("bonds.per_pair.Pb-Br.mean_length"));
    assert!(diff_csv_text.contains("materials_pairs.Pb-Br.pair_count"));
}
