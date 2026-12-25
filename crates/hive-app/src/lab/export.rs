use super::{
    reading::Metric,
    study::{Observation, Study},
};
use crate::export_helpers::APP_VERSION;
use crate::study_bundle::{
    build_native_diagnostics_with_warnings, publish_staged_dir, seal_bundle, validate_output_dir,
    write_diagnostics_json, write_manifest_json, ConditionDiagnosticInput, ConditionRef,
    DiagnosticSeriesInput, DiagnosticsStatus, ParameterAxisRef, StudyArtifacts, StudyKind,
    StudyManifestV2, DIAGNOSTICS_FILENAME, STUDY_SCHEMA_V2,
};
use anyhow::{ensure, Result};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::{fs, path::Path};

/// Optional seed and sampled step override for `sites.csv` and `modes.csv` exports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExportTarget {
    pub seed: Option<u64>,
    pub step: Option<u64>,
}

enum ResolvedObs<'a> {
    Borrowed(&'a Observation),
    Owned(Box<Observation>),
}

impl ResolvedObs<'_> {
    fn as_ref(&self) -> &Observation {
        match self {
            Self::Borrowed(obs) => obs,
            Self::Owned(obs) => obs,
        }
    }
}

fn resolve_export_frames<'a>(
    study: &'a Study,
    target: ExportTarget,
) -> Result<Vec<(u64, ResolvedObs<'a>)>> {
    if let Some(seed) = target.seed {
        ensure!(
            study.plan.seeds.contains(&seed),
            "Requested export seed {seed} is not in study seeds {:?}",
            study.plan.seeds
        );
    }
    if let Some(step) = target.step {
        let valid_step = study.conditions.first().is_some_and(|c| {
            c.trials
                .first()
                .is_some_and(|t| t.readings.iter().any(|r| r.step == step))
        });
        ensure!(
            valid_step,
            "Requested export step {step} is not a sampled step in this study"
        );
    }
    let mut frames = Vec::with_capacity(study.conditions.len());
    for c in &study.conditions {
        let default_seed = c.trials[0].seed;
        let default_step = c.example.map.step;
        let seed = target.seed.unwrap_or(default_seed);
        let step = target.step.unwrap_or(default_step);
        let obs = if seed == default_seed && step == default_step {
            ResolvedObs::Borrowed(&c.example)
        } else {
            let replayed =
                super::worker::replay_observation(&c.yaml, &study.plan, seed, step, &|_, _| true)?;
            ResolvedObs::Owned(Box::new(replayed))
        };
        frames.push((seed, obs));
    }
    Ok(frames)
}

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

fn format_sites_csv(frames: &[(u64, ResolvedObs<'_>)]) -> Result<String> {
    let mut sites =
        "condition,seed,step,id,type,x,y,z,coordination,mean_distance,shift,d2_min,dilation,lost\n"
            .to_owned();
    for (index, (seed, obs)) in frames.iter().enumerate() {
        let map = &obs.as_ref().map;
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

fn format_modes_csv(frames: &[(u64, ResolvedObs<'_>)]) -> Result<String> {
    let mut modes = "condition,seed,step,h,k,l,kx,ky,kz,s_k\n".to_owned();
    for (index, (seed, obs)) in frames.iter().enumerate() {
        let obs = obs.as_ref();
        let step = obs.map.step;
        if let Some(plane) = &obs.plane {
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

fn lab_metric_series(
    trials: &[super::reading::Trial],
    metric: Metric,
    require_all_finite: bool,
) -> Option<Vec<DiagnosticSeriesInput>> {
    let mut series = Vec::with_capacity(trials.len());
    for trial in trials {
        let use_trace = matches!(metric, Metric::EnergyPerSite | Metric::Temperature)
            && !trial.thermo_trace.is_empty();
        if use_trace {
            let mut values = Vec::with_capacity(trial.thermo_trace.len());
            for s in &trial.thermo_trace {
                let v = match metric {
                    Metric::Temperature => s.temperature,
                    Metric::EnergyPerSite => s.potential_per_site,
                    _ => unreachable!(),
                };
                if require_all_finite && !v.is_finite() {
                    return None;
                }
                values.push(v);
            }
            series.push(DiagnosticSeriesInput {
                seed: trial.seed,
                file: "thermo_trace.csv".to_string(),
                steps: trial.thermo_trace.iter().map(|s| s.step).collect(),
                times: trial.thermo_trace.iter().map(|s| s.time).collect(),
                values,
                discard: 0.0,
            });
        } else {
            let mut values = Vec::with_capacity(trial.readings.len());
            for r in &trial.readings {
                match metric.value(r) {
                    Some(v) if !require_all_finite || v.is_finite() => values.push(v),
                    _ => return None,
                }
            }
            series.push(DiagnosticSeriesInput {
                seed: trial.seed,
                file: "samples.csv".to_string(),
                steps: trial.readings.iter().map(|r| r.step).collect(),
                times: trial.readings.iter().map(|r| r.time).collect(),
                values,
                discard: 0.0,
            });
        }
    }
    Some(series)
}

fn write_lab_diagnostics(dir: &Path, study: &Study) -> Result<()> {
    let mut skipped_incomplete = false;
    let diag_conditions: Vec<ConditionDiagnosticInput> = study
        .conditions
        .iter()
        .enumerate()
        .map(|(index, c)| {
            let mut params = BTreeMap::new();
            if let (Some(path), Some(val)) = (&study.plan.parameter, c.value) {
                params.insert(path.clone(), val as f64);
            }
            let primary =
                lab_metric_series(&c.trials, Metric::EnergyPerSite, false).unwrap_or_default();
            let mut observables = BTreeMap::new();
            for metric in Metric::ALL {
                let require_all_finite =
                    !matches!(metric, Metric::EnergyPerSite | Metric::Temperature);
                if let Some(series) = lab_metric_series(&c.trials, metric, require_all_finite) {
                    observables.insert(metric.key().to_string(), series);
                } else {
                    skipped_incomplete = true;
                }
            }
            ConditionDiagnosticInput {
                condition_index: index,
                params,
                series: primary,
                observables,
            }
        })
        .collect();
    let warnings = if skipped_incomplete {
        vec!["skipped_incomplete_metric".to_string()]
    } else {
        Vec::new()
    };
    let diagnostics_doc = build_native_diagnostics_with_warnings(
        StudyKind::Lab,
        "potential_per_site",
        &diag_conditions,
        warnings,
    );
    write_diagnostics_json(dir, &diagnostics_doc)
}

/// Writes per-condition YAML inputs and the CSV tables into the staging directory.
fn write_condition_and_csv_files(
    dir: &Path,
    study: &Study,
    export_frames: &[(u64, ResolvedObs<'_>)],
) -> Result<()> {
    for (index, c) in study.conditions.iter().enumerate() {
        fs::write(
            dir.join(format!("condition-{index:02}.yml")),
            c.yaml.as_bytes(),
        )?;
    }
    let summary = format_summary_csv(study)?;
    let frames = format_samples_csv(study)?;
    let thermo_trace = format_thermo_trace_csv(study)?;
    let sites = format_sites_csv(export_frames)?;
    let modes = format_modes_csv(export_frames)?;
    for (name, content) in [
        ("summary.csv", summary),
        ("samples.csv", frames),
        ("thermo_trace.csv", thermo_trace),
        ("sites.csv", sites),
        ("modes.csv", modes),
    ] {
        fs::write(dir.join(name), content.as_bytes())?;
    }
    Ok(())
}

/// Write to a sibling staging directory so a failed export never leaves half a report.
#[cfg(test)]
pub fn write_study(study: &Study, out: &Path) -> Result<()> {
    write_study_with_target(study, out, ExportTarget::default())
}

/// Write a study bundle, optionally exporting `sites.csv` and `modes.csv` for a chosen seed/step.
pub fn write_study_with_target(study: &Study, out: &Path, target: ExportTarget) -> Result<()> {
    validate_output_dir(out, false)?;
    let export_frames = resolve_export_frames(study, target)?;
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let dir = tmp.path();

    write_condition_and_csv_files(dir, study, &export_frames)?;
    let html = super::report::render(study)?;
    fs::write(dir.join("index.html"), html.as_bytes())?;
    let json_bytes = serde_json::to_vec(study)?;
    fs::write(dir.join("study.json"), &json_bytes)?;

    let axis_key: Option<Cow<'_, str>> = study
        .plan
        .parameter
        .as_deref()
        .map(Cow::Borrowed)
        .or_else(|| study.plan.effective_axis().map(|a| Cow::Owned(a.key())));
    let parameter_axes = match &axis_key {
        Some(path) => vec![ParameterAxisRef {
            path: path.as_ref().to_owned(),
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
            if let (Some(path), Some(val)) = (&axis_key, c.value) {
                params.insert(path.as_ref().to_owned(), val as f64);
            }
            ConditionRef {
                condition_index: index,
                steps: None,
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
        failed_runs: Vec::new(),
        execution: None,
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

mod trajectory;
pub use trajectory::{write_trajectory_bundle, TrajectoryExportInput};

#[cfg(test)]
mod tests;
