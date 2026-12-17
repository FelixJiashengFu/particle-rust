use std::collections::BTreeMap;
use std::fs;

use serde_json::{json, Value};
use tempfile::TempDir;

use super::tests::write_fixture_sweep;
use super::{run, Args, PAdjustMethod};

#[test]
fn kinetic_only_pressure_flagged_and_caught_by_fail_on_caveats() {
    let dir = TempDir::new().unwrap();
    write_fixture_sweep(dir.path(), &BTreeMap::new(), &BTreeMap::new());

    // Patch one run file to record trajectory-hydration kinetic-only pressure provenance.
    let run_path = dir.path().join("run_c001_s42.json");
    let mut run_json: Value =
        serde_json::from_str(&fs::read_to_string(&run_path).unwrap()).unwrap();
    run_json["provenance"]["kinetic_only_pressure_through_step"] = json!(30);
    fs::write(&run_path, serde_json::to_string(&run_json).unwrap()).unwrap();

    let out_file = dir.path().join("kinetic_pressure_report.json");
    let args = Args {
        folder: dir.path().to_path_buf(),
        baseline: 0,
        candidate: vec![1],
        all_conditions: false,
        metric: vec!["metrics.m1".into()],
        all_metrics: false,
        out: Some(out_file.clone()),
        out_csv: None,
        out_md: None,
        fail_on_caveats: true,
        p_adjust: PAdjustMethod::Holm,
    };
    let err = run(args).unwrap_err();
    assert!(err.to_string().contains("caveats detected"));

    let report: Value = serde_json::from_str(&fs::read_to_string(&out_file).unwrap()).unwrap();
    let caveats = &report["caveats"];
    assert_eq!(caveats["has_caveats"], json!(true));
    assert_eq!(caveats["kinetic_only_pressure_runs"], json!(1));
    assert_eq!(caveats["kinetic_only_pressure_seeds"], json!([42]));
    let flagged = caveats["flagged_runs"].as_array().unwrap();
    assert_eq!(flagged.len(), 1);
    assert_eq!(flagged[0]["condition_index"], json!(1));
    assert_eq!(flagged[0]["seed"], json!(42));
    assert_eq!(
        flagged[0]["reasons"],
        json!(["kinetic_only_pressure: through step 30"])
    );
}
