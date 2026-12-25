use super::super::*;

fn assert_sealed_report(sweep_dir: &Path) {
    let report_path = sweep_dir.join("index.html");
    assert!(
        report_path.is_file(),
        "expected offline sweep report at {}",
        report_path.display()
    );

    let html = fs::read_to_string(&report_path).expect("read index.html");
    assert!(html.contains("default-src 'none'"));
    assert!(html.contains("base-uri 'none'"));
    assert!(html.contains("form-action 'none'"));
    assert!(!html.contains("http://"));
    assert!(!html.contains("https://"));
    assert!(html.contains("sweep_summary.json"));
    assert!(html.contains("sweep_table.csv"));

    let manifest: Value =
        serde_json::from_str(&fs::read_to_string(sweep_dir.join("manifest.json")).unwrap())
            .expect("parse manifest.json");
    assert_eq!(manifest["artifacts"]["report_html"], "index.html");

    let ro_crate = fs::read_to_string(sweep_dir.join("ro-crate-metadata.json")).unwrap();
    assert!(
        ro_crate.contains("\"index.html\""),
        "expected index.html in ro-crate-metadata.json"
    );

    let expected_hash = sha256_file(&report_path).expect("hash index.html");
    let sums = fs::read_to_string(sweep_dir.join("SHA256SUMS.txt")).unwrap();
    assert!(
        sums.lines()
            .any(|line| line == format!("{expected_hash}  index.html")),
        "expected sealed SHA-256 entry for index.html in SHA256SUMS.txt"
    );
}

#[test]
fn cmd_sweep_1d_writes_and_seals_offline_html_report() {
    let tmp = tempfile::tempdir().unwrap();
    let sweep_dir = tmp.path().join("sweep_1d");

    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec!["simulation.targetVelocity=1.0,2.0".to_string()],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![17, 42]),
        seed_count: None,
        seed_start: 1,
        steps: 10,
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
        analysis: AnalysisWindowArgs::default(),
        ..Default::default()
    })
    .expect("1D sweep");

    assert_sealed_report(&sweep_dir);
    let html = fs::read_to_string(sweep_dir.join("index.html")).unwrap();
    assert!(html.contains("simulation.targetVelocity"));
    assert!(html.contains("run_c000_s17.json"));
    assert!(html.contains("run_c001_s42_thermo.csv"));
}

#[test]
fn cmd_sweep_2d_writes_and_seals_offline_html_report() {
    let tmp = tempfile::tempdir().unwrap();
    let sweep_dir = tmp.path().join("sweep_2d");

    cmd_sweep(SweepArgs {
        source: crate::cli::ConfigSourceArgs {
            config: None,
            preset: Some("01_morse_liquids".to_string()),
        },
        params: vec![
            "simulation.targetVelocity=1.0,2.0".to_string(),
            "simulation.dt=0.005,0.01".to_string(),
        ],
        linspace: vec![],
        set: vec!["simulation.count=32".to_string()],
        seeds: Some(vec![7, 19]),
        seed_count: None,
        seed_start: 1,
        steps: 10,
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
        analysis: AnalysisWindowArgs::default(),
        ..Default::default()
    })
    .expect("2D sweep");

    assert_sealed_report(&sweep_dir);
    let html = fs::read_to_string(sweep_dir.join("index.html")).unwrap();
    assert!(html.contains("simulation.targetVelocity"));
    assert!(html.contains("simulation.dT"));
    assert!(html.contains("run_c003_s19.json"));
}
