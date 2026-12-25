use super::super::*;

#[test]
fn the_table_encodes_axis_and_observable_headers() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sweep_table.csv");
    let manifest: SweepManifest = serde_json::from_value(json!({
        "axes": [
            { "path": "particles.a,+1+1.radius", "values": [-1.5] },
            { "path": "=evil\"axis\nline2", "values": [2.0] },
        ],
        "conditions": [{
            "condition_index": 0,
            "params": { "particles.a,+1+1.radius": -1.5, "=evil\"axis\nline2": 2.0 },
            "n_seeds": 1,
            "observables": {
                "thermodynamics.temperature": ensemble_stats(&[1.0]),
                "=obs,1": ensemble_stats(&[-2.5]),
            },
        }],
    }))
    .unwrap();
    write_sweep_table_csv_from_manifest(&path, &manifest).unwrap();
    let text = fs::read_to_string(&path).unwrap();

    // Untrusted axis paths and observable headers are quoted and formula-neutralized.
    assert!(!text.contains(",particles.a,+1+1.radius,"));
    assert!(text.contains(",\"particles.a,+1+1.radius\","));
    assert!(text.contains(",\"'=evil\"\"axis\nline2\","));
    assert!(text.contains(",\"'=obs,1_mean\",\"'=obs,1_std\",\"'=obs,1_sem\""));
    assert!(text.contains(",thermodynamics.temperature_mean,thermodynamics.temperature_std,thermodynamics.temperature_sem"));
    // Negative numeric cells remain unprefixed.
    assert!(text.contains("\n0,-1.5,2,1,-2.50000000,,,1.00000000,"));
}

/// Condition 1 is missing, condition 7 has a pressure in three of four runs, condition 3 in none.
#[test]
fn table_rows_keep_their_condition_index_and_show_the_interval_and_its_seeds() {
    let pressure = |values: &[f64]| json!({ "thermodynamics.pressure": ensemble_stats(values) });
    let mut caveats = summarize_caveats([]);
    caveats.total_runs = 4;
    caveats.unstable_runs = 3;
    caveats.temperature_off_target_runs = 2;
    caveats.drift_untested_runs = 1;
    caveats.unconverged_observables = vec!["potential".to_string(), "pressure".to_string()];
    let manifest: SweepManifest = serde_json::from_value(json!({
        "axes": [{ "path": "simulation.targetVelocity", "values": [1.0, 2.0, 5.0] }],
        "conditions": [
            {
                "condition_index": 7,
                "params": { "simulation.targetVelocity": 5.0 },
                "n_seeds": 4,
                "caveats": caveats,
                "observables": pressure(&[1.0, 2.0, 6.0]),
            },
            {
                "condition_index": 0,
                "params": { "simulation.targetVelocity": 1.0 },
                "n_seeds": 4,
                "observables": pressure(&[0.5]),
            },
            {
                "condition_index": 3,
                "params": { "simulation.targetVelocity": 2.0 },
                "n_seeds": 4,
            },
        ],
    }))
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sweep_table.csv");
    write_sweep_table_csv_from_manifest(&path, &manifest).unwrap();
    let text = fs::read_to_string(&path).unwrap();
    // t(0.975, 2) = 4.302653 times the standard error sqrt(7/3) = 1.527525, around the mean 3.
    let expected = [
        "condition_index,simulation.targetVelocity,n_seeds,thermodynamics.pressure_mean,thermodynamics.pressure_std,thermodynamics.pressure_sem,canonical_fluctuations,any_drift_significant,unstable_runs,temperature_off_target_runs,drift_untested_runs,unconverged_observables,thermodynamics.pressure_n,thermodynamics.pressure_ci95_low,thermodynamics.pressure_ci95_high",
        "0,1,4,0.50000000,,,false,false,0,0,0,,1,,",
        "3,2,4,,,,false,false,0,0,0,,,,",
        "7,5,4,3.00000000,2.64575131,1.52752523,false,false,3,2,1,potential; pressure,3,-3.57241061,9.57241061",
    ];
    assert_eq!(text.lines().collect::<Vec<_>>(), expected);
}
