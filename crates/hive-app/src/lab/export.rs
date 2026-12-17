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
    let mut summary = "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings,equilibration_status\n".to_owned();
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
                "{index},{value},{},{},{},{},{},{},{baseline_idx},{valid_seeds},{total_seeds},{valid_frames},{total_frames},{},{},{},{},{},{eq_warnings},{}",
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
                c.equilibration.status.as_str(),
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

fn format_thermo_trace_csv(study: &Study) -> Result<String> {
    let mut trace = "condition,value,seed,step,time,temperature,potential_per_site\n".to_owned();
    for (index, c) in study.conditions.iter().enumerate() {
        let value = c.value.map(|x| x.to_string()).unwrap_or_default();
        for trial in &c.trials {
            for s in &trial.thermo_trace {
                writeln!(
                    trace,
                    "{index},{value},{},{},{},{},{}",
                    trial.seed, s.step, s.time, s.temperature, s.potential_per_site
                )?;
            }
        }
    }
    Ok(trace)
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
    let thermo_trace = format_thermo_trace_csv(study)?;
    let sites = format_sites_csv(study)?;
    let modes = format_modes_csv(study)?;
    for (name, content) in [
        ("summary.csv", summary),
        ("samples.csv", frames),
        ("thermo_trace.csv", thermo_trace),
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
            thermo_trace_csv: Some("thermo_trace.csv".to_string()),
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
mod tests;
