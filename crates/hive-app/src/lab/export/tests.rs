use super::*;
use crate::lab::study::{run, Plan};

#[test]
fn write_study_creates_valid_sha256sums_and_extended_summary_csv() {
    let cfg = hive_core::parse_yaml_config(hive_core::find_preset("21").unwrap().yaml).unwrap();
    let mut p = Plan::new(&cfg);
    p.parameter = Some(cfg.live_params[0].path.clone());
    p.values = vec![4., 28., 65.];
    p.baseline = 1;
    p.seeds = vec![17, 42, 73];
    p.steps = 32;
    p.discard = 8;
    p.samples = 3;
    p.order = 6;
    let study = run(&cfg, p, |_, _| true).unwrap();

    let parent = tempfile::tempdir().unwrap();
    let out = parent.path().join("study-out");
    write_study(&study, &out).unwrap();

    assert!(
        !out.join("SHA256SUMS").exists(),
        "legacy duplicate SHA256SUMS file must not be written"
    );
    let sums = fs::read_to_string(out.join("SHA256SUMS.txt")).unwrap();
    let mut listed = Vec::new();
    for line in sums.lines() {
        let (digest, name) = line.split_once("  ").expect("expected two-space separator");
        let actual = sha256_file(&out.join(name)).unwrap();
        assert_eq!(digest, actual, "checksum mismatch for {name}");
        listed.push(name.to_owned());
    }
    for expected in [
        "condition-00.yml",
        "condition-01.yml",
        "condition-02.yml",
        "index.html",
        "manifest.json",
        "modes.csv",
        "ro-crate-metadata.json",
        "samples.csv",
        "sites.csv",
        "study.json",
        "summary.csv",
        "thermo_trace.csv",
    ] {
        assert!(
            listed.iter().any(|n| n == expected),
            "SHA256SUMS.txt missing {expected}"
        );
    }

    let csv = fs::read_to_string(out.join("summary.csv")).unwrap();
    let header = csv.lines().next().unwrap();
    assert!(
        header.starts_with("condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,")
    );
    assert!(header.ends_with(",equilibrated,equilibration_warnings,equilibration_status"));
    let first_row = csv.lines().nth(1).unwrap();
    assert!(first_row.ends_with(",inconclusive") || first_row.ends_with(",not_equilibrated"));
}
use crate::study_bundle::sha256_file;
use hive_core::{find_preset, parse_yaml_config};

#[test]
fn write_study_emits_manifest_ro_crate_and_checksums() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut plan = Plan::new(&cfg);
    plan.parameter = Some(cfg.live_params[0].path.clone());
    plan.values = vec![4.0, 28.0];
    plan.seeds = vec![17, 42];
    plan.steps = 8;
    plan.discard = 2;
    plan.samples = 2;
    plan.order = 4;

    let study = run(&cfg, plan, |_, _| true).expect("lab study run");

    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("lab_bundle");
    write_study(&study, &out).expect("write_study");

    let manifest: StudyManifestV2 =
        serde_json::from_slice(&fs::read(out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest.schema, STUDY_SCHEMA_V2);
    assert_eq!(manifest.study_kind, StudyKind::Lab);
    assert_eq!(manifest.backend, "cpu");
    assert_eq!(manifest.seeds, vec![17, 42]);
    assert_eq!(manifest.steps, 8);
    assert_eq!(manifest.conditions.len(), 2);
    assert_eq!(manifest.diagnostics.status, "available");
    assert_eq!(
        manifest.diagnostics.file.as_deref(),
        Some(DIAGNOSTICS_FILENAME)
    );
    assert_eq!(
        manifest.diagnostics.column.as_deref(),
        Some("potential_per_site")
    );
    assert_eq!(
        manifest.artifacts.diagnostics.as_deref(),
        Some(DIAGNOSTICS_FILENAME)
    );
    assert!(out.join(DIAGNOSTICS_FILENAME).is_file());
    assert_eq!(
        manifest.artifacts.thermo_trace_csv.as_deref(),
        Some("thermo_trace.csv")
    );
    assert!(out.join("ro-crate-metadata.json").is_file());

    let sums = fs::read_to_string(out.join("SHA256SUMS.txt")).unwrap();
    let mut count = 0usize;
    for line in sums.lines() {
        let (digest, name) = line.split_once("  ").expect("checksum line");
        assert_eq!(digest, sha256_file(&out.join(name)).unwrap());
        count += 1;
    }
    assert!(count >= 10);
}
fn sample_study() -> Study {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut plan = Plan::new(&cfg);
    plan.parameter = Some(cfg.live_params[0].path.clone());
    plan.values = vec![4.0, 65.0];
    plan.seeds = vec![17, 42];
    plan.steps = 6;
    plan.discard = 2;
    plan.samples = 2;
    plan.order = 4;
    run(&cfg, plan, |_, _| true).expect("run sample study")
}

#[test]
fn csv_formatters_emit_expected_headers_and_row_counts() {
    let study = sample_study();

    let summary = format_summary_csv(&study).expect("summary csv");
    let summary_lines: Vec<&str> = summary.lines().collect();
    assert!(summary_lines[0]
        .starts_with("condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"));
    assert_eq!(
        summary_lines.len(),
        1 + study.conditions.len() * Metric::ALL.len()
    );

    let samples = format_samples_csv(&study).expect("samples csv");
    let sample_lines: Vec<&str> = samples.lines().collect();
    assert!(sample_lines[0].starts_with("condition,value,seed,step,time,centers,fitted,"));
    assert_eq!(
        sample_lines.len(),
        1 + study.conditions.len() * study.plan.seeds.len() * (study.plan.samples as usize)
    );

    let thermo_trace = format_thermo_trace_csv(&study).expect("thermo trace csv");
    let trace_lines: Vec<&str> = thermo_trace.lines().collect();
    assert_eq!(
        trace_lines[0],
        "condition,value,seed,step,time,temperature,potential_per_site"
    );
    let expected_trace_rows: usize = study
        .conditions
        .iter()
        .flat_map(|c| &c.trials)
        .map(|t| t.thermo_trace.len())
        .sum();
    assert_eq!(trace_lines.len(), 1 + expected_trace_rows);

    let export_frames = resolve_export_frames(&study, ExportTarget::default()).unwrap();
    let sites = format_sites_csv(&export_frames).expect("sites csv");
    let site_lines: Vec<&str> = sites.lines().collect();
    assert_eq!(
        site_lines[0],
        "condition,seed,step,id,type,x,y,z,coordination,mean_distance,shift,d2_min,dilation,lost"
    );
    let expected_sites: usize = study
        .conditions
        .iter()
        .map(|c| c.example.map.sites.len())
        .sum();
    assert_eq!(site_lines.len(), 1 + expected_sites);

    let modes = format_modes_csv(&export_frames).expect("modes csv");
    let mode_lines: Vec<&str> = modes.lines().collect();
    assert_eq!(mode_lines[0], "condition,seed,step,h,k,l,kx,ky,kz,s_k");
    let expected_modes: usize = study
        .conditions
        .iter()
        .filter_map(|c| c.example.plane.as_ref().map(|p| p.points.len()))
        .sum();
    assert!(expected_modes > 0);
    assert_eq!(mode_lines.len(), 1 + expected_modes);
}

#[test]
fn write_study_creates_all_artifacts_and_enforces_noclobber() {
    let study = sample_study();
    let parent = tempfile::tempdir().expect("tempdir");
    let out = parent.path().join("study_export");

    write_study(&study, &out).expect("write study");

    for file in [
        "summary.csv",
        "samples.csv",
        "thermo_trace.csv",
        "sites.csv",
        "modes.csv",
        "condition-00.yml",
        "condition-01.yml",
        "index.html",
        "study.json",
    ] {
        let path = out.join(file);
        assert!(path.is_file(), "expected artifact {file}");
        assert!(
            fs::metadata(&path).unwrap().len() > 0,
            "artifact {file} should be non-empty"
        );
    }

    let json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out.join("study.json")).unwrap())
            .expect("valid study.json");
    assert_eq!(json["name"], study.name);
    assert_eq!(json["conditions"].as_array().unwrap().len(), 2);

    let html = fs::read_to_string(out.join("index.html")).unwrap();
    assert!(html.contains("<html") || html.contains("<!DOCTYPE html>"));

    let cond0 = fs::read_to_string(out.join("condition-00.yml")).unwrap();
    assert!(parse_yaml_config(&cond0).is_ok());

    // Existing output directory must not be overwritten.
    let err = write_study(&study, &out).expect_err("must reject existing output directory");
    assert!(err.to_string().contains("Output already exists"));
}

#[test]
fn write_study_with_target_replays_selected_seed_and_step() {
    let study = sample_study();
    let parent = tempfile::tempdir().expect("tempdir");
    let out = parent.path().join("custom_target");
    let target = ExportTarget {
        seed: Some(42),
        step: Some(4),
    };
    write_study_with_target(&study, &out, target).expect("write targeted study");

    let sites = fs::read_to_string(out.join("sites.csv")).unwrap();
    let first_data = sites.lines().nth(1).unwrap();
    assert!(first_data.starts_with("0,42,4,"), "got {first_data}");

    let modes = fs::read_to_string(out.join("modes.csv")).unwrap();
    let first_mode = modes.lines().nth(1).unwrap();
    assert!(first_mode.starts_with("0,42,4,"), "got {first_mode}");

    // Invalid seed or step must fail without creating output folder.
    let bad_seed_out = parent.path().join("bad_seed");
    assert!(write_study_with_target(
        &study,
        &bad_seed_out,
        ExportTarget {
            seed: Some(999),
            step: None,
        }
    )
    .is_err());
    assert!(!bad_seed_out.exists());

    let bad_step_out = parent.path().join("bad_step");
    assert!(write_study_with_target(
        &study,
        &bad_step_out,
        ExportTarget {
            seed: None,
            step: Some(999),
        }
    )
    .is_err());
    assert!(!bad_step_out.exists());
}

#[test]
fn write_lab_diagnostics_matches_study_equilibration_rhat_on_thermo_trace() {
    let cfg = parse_yaml_config(find_preset("21").unwrap().yaml).unwrap();
    let mut plan = Plan::new(&cfg);
    plan.parameter = Some(cfg.live_params[0].path.clone());
    plan.values = vec![4.0, 65.0];
    plan.seeds = vec![17, 42, 73];
    plan.steps = 600;
    plan.discard = 300;
    plan.samples = 8;
    plan.order = 4;

    let study = run(&cfg, plan, |_, _| true).expect("run default-like lab study");
    let parent = tempfile::tempdir().expect("tempdir");
    let out = parent.path().join("native_lab_default");
    write_study(&study, &out).expect("write study");

    let study_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("study.json")).unwrap()).unwrap();
    let diag_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join(DIAGNOSTICS_FILENAME)).unwrap()).unwrap();

    let study_conds = study_doc["conditions"].as_array().unwrap();
    let diag_conds = diag_doc["conditions"].as_array().unwrap();
    assert_eq!(study_conds.len(), diag_conds.len());

    for (sc, dc) in study_conds.iter().zip(diag_conds.iter()) {
        for run in dc["runs"].as_array().unwrap() {
            assert_eq!(run["file"].as_str(), Some("thermo_trace.csv"));
            assert_eq!(run["n"].as_u64(), Some(18));
        }
        let s_rhat_bulk = sc["equilibration"]["potential_per_site"]["rhat_bulk"]
            .as_f64()
            .unwrap();
        let d_rhat_bulk = dc["replicas"]["rhat_bulk"].as_f64().unwrap();
        assert!(
            (s_rhat_bulk - d_rhat_bulk).abs() < 1e-12,
            "rhat_bulk mismatch: study={s_rhat_bulk} diag={d_rhat_bulk}"
        );
        let s_rhat_folded = sc["equilibration"]["potential_per_site"]["rhat_folded"]
            .as_f64()
            .unwrap();
        let d_rhat_folded = dc["replicas"]["rhat_folded"].as_f64().unwrap();
        assert!(
            (s_rhat_folded - d_rhat_folded).abs() < 1e-12,
            "rhat_folded mismatch: study={s_rhat_folded} diag={d_rhat_folded}"
        );
    }
}

#[test]
fn write_lab_diagnostics_falls_back_to_samples_csv_when_thermo_trace_empty() {
    let mut study = sample_study();
    for cond in &mut study.conditions {
        for trial in &mut cond.trials {
            trial.thermo_trace.clear();
        }
    }
    let tmp = tempfile::tempdir().expect("tempdir");
    write_lab_diagnostics(tmp.path(), &study).expect("write fallback diagnostics");
    let diag_doc: serde_json::Value =
        serde_json::from_slice(&fs::read(tmp.path().join(DIAGNOSTICS_FILENAME)).unwrap()).unwrap();
    for dc in diag_doc["conditions"].as_array().unwrap() {
        for run in dc["runs"].as_array().unwrap() {
            assert_eq!(run["file"].as_str(), Some("samples.csv"));
        }
    }
}

#[test]
fn write_study_emits_per_condition_observables_and_skips_incomplete_metrics() {
    let mut study = sample_study();
    let parent = tempfile::tempdir().expect("tempdir");

    // 1. Clean study emits potential_per_site, temperature, and finite structural metrics.
    let clean_out = parent.path().join("clean_lab");
    write_study(&study, &clean_out).expect("write clean study");
    let clean_diag: serde_json::Value =
        serde_json::from_slice(&fs::read(clean_out.join(DIAGNOSTICS_FILENAME)).unwrap()).unwrap();
    assert_eq!(clean_diag["schema"], "hive-diagnostics/2");
    assert_eq!(clean_diag["column"], "potential_per_site");
    let clean_conds = clean_diag["conditions"].as_array().unwrap();
    assert_eq!(clean_conds.len(), 2);
    for cond in clean_conds {
        let obs = cond["observables"]
            .as_object()
            .expect("condition observables map");
        assert!(obs.contains_key("potential_per_site"));
        assert!(obs.contains_key("temperature"));
        assert!(obs.contains_key("coordination"));
        assert_eq!(obs["temperature"]["runs"].as_array().unwrap().len(), 2);
        assert!(obs["temperature"]["replicas"].is_object());
    }

    // 2. Missing/non-finite structural metric is skipped gracefully with an explicit warning.
    study.conditions[0].trials[0].readings[0].shell.mean_d2_min = None;
    study.conditions[1].trials[0].readings[0]
        .shell
        .mean_coordination = f64::NAN;
    let warn_out = parent.path().join("warn_lab");
    write_study(&study, &warn_out).expect("write study with incomplete metrics");
    let warn_diag: serde_json::Value =
        serde_json::from_slice(&fs::read(warn_out.join(DIAGNOSTICS_FILENAME)).unwrap()).unwrap();
    let warnings = warn_diag["warnings"].as_array().expect("warnings array");
    assert!(warnings
        .iter()
        .any(|w| w.as_str() == Some("skipped_incomplete_metric")));
    let c0_obs = warn_diag["conditions"][0]["observables"]
        .as_object()
        .unwrap();
    assert!(!c0_obs.contains_key("d2_min"));
    assert!(c0_obs.contains_key("potential_per_site"));
    assert!(c0_obs.contains_key("temperature"));
    let c1_obs = warn_diag["conditions"][1]["observables"]
        .as_object()
        .unwrap();
    assert!(!c1_obs.contains_key("coordination"));
    assert!(c1_obs.contains_key("potential_per_site"));
}
