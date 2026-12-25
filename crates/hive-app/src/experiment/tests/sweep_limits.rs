//! Limits of a sweep and condition numbers with gaps.

use super::super::*;

/// A mixture in which all species interact, so that every pair has its own statistics.
fn mixture(species: usize) -> String {
    let names: Vec<String> = (0..species).map(|i| format!("species{i:02}")).collect();
    let mut yaml = String::from(
        "simulation: { count: 160, size: { width: 60, height: 60 }, minGridSize: 5 }\nparticles:\n",
    );
    for name in &names {
        let share = 1.0 / species as f64;
        yaml.push_str(&format!(
            "  {name}: {{ mass: 1, radius: 1, charge: 1, distribution: {share} }}\n"
        ));
    }
    yaml.push_str("interactions:\n  lennardJones:\n");
    for (i, a) in names.iter().enumerate() {
        for b in &names[i..] {
            yaml.push_str(&format!("    {a}-{b}: {{ sigma: 1, epsilon: 1 }}\n"));
        }
    }
    yaml
}

/// The limit rests on an estimate, which must not fall behind when a sweep gains statistics.
#[test]
fn a_condition_takes_less_space_than_the_limit_assumes() {
    let dir = tempfile::tempdir().unwrap();
    for species in [1, 3, 8] {
        let config = dir.path().join(format!("{species}.yml"));
        fs::write(&config, mixture(species)).unwrap();
        let out_dir = dir.path().join(format!("sweep{species}"));
        cmd_sweep(SweepArgs {
            source: crate::cli::ConfigSourceArgs {
                config: Some(config),
                preset: None,
            },
            seeds: Some(vec![1, 2]),
            steps: 20,
            out_dir: out_dir.clone(),
            out_materials: true,
            include_curves: true,
            ..Default::default()
        })
        .unwrap();
        let text = fs::read_to_string(out_dir.join(SWEEP_SUMMARY_FILENAME)).unwrap();
        let summary: Value = serde_json::from_str(&text).unwrap();
        let size = summary["conditions"][0].to_string().len();
        let assumed = condition_bytes(species);
        assert!(size <= assumed, "{species} species: {size} > {assumed}");
        assert!(size * 2 > assumed, "{species} species: {size}, {assumed}");
    }
}

#[test]
fn a_grid_must_fit_in_a_readable_summary() {
    let check = |species: usize, conditions: usize| {
        let config = hive_core::parse_yaml_config(&mixture(species)).unwrap();
        let point = BTreeMap::from([("simulation.targetVelocity".to_string(), 1.0)]);
        let grid = vec![point; conditions];
        checked_conditions(&config, &Default::default(), grid, &SweepArgs::default())
            .map(|conditions| conditions.len())
            .map_err(|error| error.to_string())
    };
    assert_eq!(max_conditions(1), MAX_SWEEP_CONDITIONS);
    assert_eq!(max_conditions(3), MAX_SWEEP_CONDITIONS);
    let allowed = max_conditions(8);
    assert!(allowed < MAX_SWEEP_CONDITIONS, "{allowed}");
    assert_eq!(check(8, allowed), Ok(allowed));
    let error = check(8, allowed + 1).unwrap_err();
    assert!(error.contains("with 8 species"), "{error}");
    assert!(error.contains("Split the grid"), "{error}");
    let error = check(1, MAX_SWEEP_CONDITIONS + 1).unwrap_err();
    assert!(error.contains("At most 10000 "), "{error}");
}

#[test]
fn the_table_keeps_condition_numbers_when_a_condition_is_missing() {
    let condition = |index: usize, temperature: f64| ManifestCondition {
        condition_index: index,
        steps: None,
        params: BTreeMap::from([("simulation.targetVelocity".to_string(), json!(temperature))]),
        n_seeds: 2,
        run_files: Vec::new(),
        xyz_files: None,
        caveats: None,
        observables: BTreeMap::new(),
    };
    let manifest: SweepManifest = serde_json::from_value(json!({
        "axes": [{ "path": "simulation.targetVelocity", "values": [1.0, 2.0, 3.0] }],
        "conditions": [condition(0, 1.0), condition(2, 3.0)],
        "failed_runs": [{ "condition_index": 1, "seed": 5, "error": "particles overlap" }],
    }))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sweep_table.csv");
    write_sweep_table_csv_from_manifest(&path, &manifest).unwrap();
    let table = fs::read_to_string(&path).unwrap();
    let starts: Vec<_> = table.lines().skip(1).map(|line| &line[..4]).collect();
    assert_eq!(starts, ["0,1,", "2,3,"]);
}

/// Two conditions were planned, so the one that is left must not pass for the whole sweep.
#[test]
fn the_last_condition_of_a_sweep_is_not_used_unasked() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("run_c001_s5.json"), "{}").unwrap();
    let summary = json!({
        "conditions": [{ "condition_index": 1, "n_seeds": 1, "run_files": ["run_c001_s5.json"] }],
        "failed_runs": [{ "condition_index": 0, "seed": 5, "error": "particles overlap" }],
    });
    fs::write(dir.path().join(SWEEP_SUMMARY_FILENAME), summary.to_string()).unwrap();
    let resolve = |condition, pool| {
        let paths = [dir.path().to_path_buf()];
        resolve_summary_json_files(&paths, "baseline", condition, pool).map(|files| files.len())
    };
    let error = resolve(None, false).unwrap_err().to_string();
    assert!(error.contains("multi-condition sweep"), "{error}");
    assert!(error.contains("Available conditions: [1]"), "{error}");
    assert_eq!(resolve(Some(1), false).unwrap(), 1);
    assert_eq!(resolve(None, true).unwrap(), 1);
}
