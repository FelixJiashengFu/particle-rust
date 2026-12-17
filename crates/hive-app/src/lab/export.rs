use super::{reading::Metric, study::Study};
use crate::export_helpers::APP_VERSION;
use crate::study_bundle::{
    build_native_diagnostics, publish_staged_dir, seal_bundle, validate_output_dir,
    write_diagnostics_json, write_manifest_json, ConditionDiagnosticInput, ConditionRef,
    DiagnosticSeriesInput, DiagnosticsStatus, ParameterAxisRef, StudyArtifacts, StudyKind,
    StudyManifestV2, DIAGNOSTICS_FILENAME, STUDY_SCHEMA_V2,
};
use anyhow::Result;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::{fs, path::Path};

fn field(n: Option<f64>) -> String {
    n.map(|v| v.to_string()).unwrap_or_default()
}

fn format_summary_csv(study: &Study) -> Result<String> {
    let mut summary = "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n".to_owned();
    let baseline = study.baseline_condition();
    let baseline_idx = study.plan.baseline;
    for (index, c) in study.conditions.iter().enumerate() {
        let value = c.value.map(|x| x.to_string()).unwrap_or_default();
        let eq_warnings = hive_analytics::format_csv_field(&c.equilibration.warnings.join(";"));
        for metric in Metric::ALL {
            let ms = c.metric_summary(metric);
            let s = ms.and_then(|m| m.stats).or_else(|| c.stats(metric));
            let diff = ms
                .and_then(|m| m.paired.estimate)
                .or_else(|| c.paired(baseline, metric));
            let (valid_frames, total_frames) = ms.map_or_else(
                || c.frame_counts(metric),
                |m| (m.valid_frames, m.total_frames),
            );
            let valid_seeds = ms.map_or_else(|| c.valid_seed_count(metric), |m| m.valid_seeds);
            let total_seeds = ms.map_or(c.trials.len(), |m| m.total_seeds);
            let ci95 = ms.and_then(|m| m.paired.ci95);
            let sign_p = ms.and_then(|m| m.paired.sign_test_p);
            let holm_p = ms.and_then(|m| m.paired.holm_p);
            writeln!(
                summary,
                "{index},{value},{},{},{},{},{},{},{baseline_idx},{valid_seeds},{total_seeds},{valid_frames},{total_frames},{},{},{},{},{},{eq_warnings}",
                metric.key(),
                c.trials.len(),
                field(s.map(|s| s.mean)),
                field(s.and_then(|s| s.sem)),
                field(diff.map(|s| s.mean)),
                field(diff.and_then(|s| s.sem)),
                field(ci95.map(|c| c[0])),
                field(ci95.map(|c| c[1])),
                field(sign_p),
                field(holm_p),
                c.equilibration.equilibrated,
            )?;
        }
    }
    Ok(summary)
}

fn format_samples_csv(study: &Study) -> Result<String> {
    let mut frames = "condition,value,seed,step,time,centers,fitted".to_owned();
    for m in Metric::ALL {
        write!(frames, ",{}", m.key())?;
    }
    frames.push('\n');
    for (index, c) in study.conditions.iter().enumerate() {
        let value = c.value.map(|x| x.to_string()).unwrap_or_default();
        for trial in &c.trials {
            for r in &trial.readings {
                write!(
                    frames,
                    "{index},{value},{},{},{},{},{}",
                    trial.seed, r.step, r.time, r.shell.centers, r.shell.fitted
                )?;
                for m in Metric::ALL {
                    write!(frames, ",{}", field(m.value(r)))?;
                }
                frames.push('\n');
            }
        }
    }
    Ok(frames)
}

fn format_sites_csv(study: &Study) -> Result<String> {
    let mut sites =
        "condition,seed,step,id,type,x,y,z,coordination,mean_distance,shift,d2_min,dilation,lost\n"
            .to_owned();
    for (index, c) in study.conditions.iter().enumerate() {
        let map = &c.example.map;
        let seed = c.trials[0].seed;
        let step = map.step;
        for p in &map.sites {
            let [x, y, z] = p.position;
            writeln!(
                sites,
                "{index},{seed},{step},{},{},{x},{y},{z},{},{},{},{},{},{}",
                p.id,
                p.kind,
                field(p.neighbors.as_ref().map(|v| v.len() as f64)),
                field(p.mean_distance),
                field(p.shift),
                field(p.d2_min),
                field(p.dilation),
                field(p.lost.map(|x| x as f64))
            )?;
        }
    }
    Ok(sites)
}

fn format_modes_csv(study: &Study) -> Result<String> {
    let mut modes = "condition,seed,step,h,k,l,kx,ky,kz,s_k\n".to_owned();
    for (index, c) in study.conditions.iter().enumerate() {
        let seed = c.trials[0].seed;
        let step = c.example.map.step;
        if let Some(plane) = &c.example.plane {
            for p in &plane.points {
                let mut idx = [0; 3];
                let mut k = [0.; 3];
                for (i, &a) in plane.axes.iter().enumerate() {
                    idx[a] = p.index[i];
                    k[a] = idx[a] as f64 * plane.spacing[i];
                }
                writeln!(
                    modes,
                    "{index},{seed},{step},{},{},{},{},{},{},{}",
                    idx[0], idx[1], idx[2], k[0], k[1], k[2], p.intensity
                )?;
            }
        }
    }
    Ok(modes)
}

fn write_lab_diagnostics(dir: &Path, study: &Study) -> Result<()> {
    let diag_conditions: Vec<ConditionDiagnosticInput> = study
        .conditions
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let mut params = BTreeMap::new();
            if let (Some(path), Some(val)) = (&study.plan.parameter, c.value) {
                params.insert(path.clone(), val as f64);
            }
            let series = c
                .trials
                .iter()
                .map(|trial| DiagnosticSeriesInput {
                    seed: trial.seed,
                    file: "samples.csv".to_string(),
                    steps: trial.readings.iter().map(|r| r.step).collect(),
                    times: trial.readings.iter().map(|r| r.time).collect(),
                    values: trial
                        .readings
                        .iter()
                        .map(|r| r.potential_per_site)
                        .collect(),
                    discard: 0.0,
                })
                .collect();
            ConditionDiagnosticInput {
                condition_index: index,
                params,
                series,
            }
        })
        .collect();
    let diagnostics_doc =
        build_native_diagnostics(StudyKind::Lab, "potential_per_site", &diag_conditions);
    write_diagnostics_json(dir, &diagnostics_doc)
}

/// Write to a sibling staging directory so a failed export never leaves half a report.
pub fn write_study(study: &Study, out: &Path) -> Result<()> {
    validate_output_dir(out, false)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let dir = tmp.path();

    for (index, c) in study.conditions.iter().enumerate() {
        fs::write(
            dir.join(format!("condition-{index:02}.yml")),
            c.yaml.as_bytes(),
        )?;
    }
    let summary = format_summary_csv(study)?;
    let frames = format_samples_csv(study)?;
    let sites = format_sites_csv(study)?;
    let modes = format_modes_csv(study)?;
    for (name, content) in [
        ("summary.csv", summary),
        ("samples.csv", frames),
        ("sites.csv", sites),
        ("modes.csv", modes),
    ] {
        fs::write(dir.join(name), content.as_bytes())?;
    }
    let html = super::report::render(study)?;
    fs::write(dir.join("index.html"), html.as_bytes())?;
    let json_bytes = serde_json::to_vec(study)?;
    fs::write(dir.join("study.json"), &json_bytes)?;

    let parameter_axes = match &study.plan.parameter {
        Some(path) => vec![ParameterAxisRef {
            path: path.clone(),
            values: study.plan.values.iter().map(|&v| v as f64).collect(),
        }],
        None => Vec::new(),
    };
    let conditions = study
        .conditions
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let mut params = BTreeMap::new();
            if let (Some(path), Some(val)) = (&study.plan.parameter, c.value) {
                params.insert(path.clone(), val as f64);
            }
            ConditionRef {
                condition_index: index,
                params,
                run_files: None,
                thermo_files: None,
                xyz_files: None,
                config_file: Some(format!("condition-{index:02}.yml")),
            }
        })
        .collect();
    write_lab_diagnostics(dir, study)?;

    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Lab,
        name: study.name.clone(),
        preset: study.provenance.source_preset.clone(),
        backend: "cpu".to_string(),
        seeds: study.plan.seeds.clone(),
        steps: study.plan.steps as u64,
        units: "reduced".to_string(),
        length_unit: None,
        energy_unit: None,
        binary_version: APP_VERSION.to_string(),
        config_sha256: Some(study.provenance.input_config_sha256.clone()),
        parameter_axes,
        conditions,
        artifacts: StudyArtifacts {
            study_json: Some("study.json".to_string()),
            summary_csv: Some("summary.csv".to_string()),
            samples_csv: Some("samples.csv".to_string()),
            sites_csv: Some("sites.csv".to_string()),
            modes_csv: Some("modes.csv".to_string()),
            report_html: Some("index.html".to_string()),
            diagnostics: Some(DIAGNOSTICS_FILENAME.to_string()),
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::available("potential_per_site"),
        openmm_passed: None,
    };
    write_manifest_json(dir, &manifest)?;
    seal_bundle(
        dir,
        &study.name,
        "Materials Lab study with shell measurements, local deformation, and reciprocal modes.",
    )?;
    publish_staged_dir(dir, out, false)?;
    Ok(())
}

#[cfg(test)]
mod tests {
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
        ] {
            assert!(
                listed.iter().any(|n| n == expected),
                "SHA256SUMS.txt missing {expected}"
            );
        }

        let csv = fs::read_to_string(out.join("summary.csv")).unwrap();
        let header = csv.lines().next().unwrap();
        assert!(header
            .starts_with("condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,"));
        assert!(header.contains("baseline_condition"));
        assert!(header.contains("valid_frames"));
        assert!(header.contains("sign_test_p"));
        assert!(header.contains("holm_p"));
        assert!(header.contains("equilibrated"));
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

        let sites = format_sites_csv(&study).expect("sites csv");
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

        let modes = format_modes_csv(&study).expect("modes csv");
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
}
