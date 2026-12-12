use super::{reading::Metric, study::Study};
use crate::export_helpers::APP_VERSION;
use crate::study_bundle::{
    publish_staged_dir, seal_bundle, validate_output_dir, write_manifest_json, ConditionRef,
    DiagnosticsStatus, ParameterAxisRef, StudyArtifacts, StudyKind, StudyManifestV2,
    STUDY_SCHEMA_V2,
};
use anyhow::Result;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::{fs, path::Path};

fn field(n: Option<f64>) -> String {
    n.map(|v| v.to_string()).unwrap_or_default()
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
    let mut summary =
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem\n".to_owned();
    let mut frames = "condition,value,seed,step,time,centers,fitted".to_owned();
    for m in Metric::ALL {
        write!(frames, ",{}", m.key())?;
    }
    frames.push('\n');
    let mut sites =
        "condition,seed,step,id,type,x,y,z,coordination,mean_distance,shift,d2_min,dilation,lost\n"
            .to_owned();
    let mut modes = "condition,seed,step,h,k,l,kx,ky,kz,s_k\n".to_owned();
    for (index, c) in study.conditions.iter().enumerate() {
        fs::write(dir.join(format!("condition-{index:02}.yml")), &c.yaml)?;
        let value = c.value.map(|x| x.to_string()).unwrap_or_default();
        for metric in Metric::ALL {
            let s = c.stats(metric);
            let diff = c.paired(&study.conditions[0], metric);
            writeln!(
                summary,
                "{index},{value},{},{},{},{},{},{}",
                metric.key(),
                c.trials.len(),
                field(s.map(|s| s.mean)),
                field(s.and_then(|s| s.sem)),
                field(diff.map(|s| s.mean)),
                field(diff.and_then(|s| s.sem))
            )?;
        }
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
    for (name, content) in [
        ("summary.csv", summary),
        ("samples.csv", frames),
        ("sites.csv", sites),
        ("modes.csv", modes),
    ] {
        fs::write(dir.join(name), content)?;
    }
    fs::write(dir.join("index.html"), super::report::render(study)?)?;
    fs::write(dir.join("study.json"), serde_json::to_vec(study)?)?;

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
                config_file: Some(format!("condition-{index:02}.yml")),
            }
        })
        .collect();
    let manifest = StudyManifestV2 {
        schema: STUDY_SCHEMA_V2.to_string(),
        study_kind: StudyKind::Lab,
        name: study.name.clone(),
        preset: None,
        backend: "cpu".to_string(),
        seeds: study.plan.seeds.clone(),
        steps: study.plan.steps as u64,
        units: "reduced".to_string(),
        binary_version: APP_VERSION.to_string(),
        config_sha256: None,
        parameter_axes,
        conditions,
        artifacts: StudyArtifacts {
            study_json: Some("study.json".to_string()),
            summary_csv: Some("summary.csv".to_string()),
            samples_csv: Some("samples.csv".to_string()),
            sites_csv: Some("sites.csv".to_string()),
            modes_csv: Some("modes.csv".to_string()),
            report_html: Some("index.html".to_string()),
            diagnostics: None,
            ro_crate: "ro-crate-metadata.json".to_string(),
            ..Default::default()
        },
        diagnostics: DiagnosticsStatus::unavailable(),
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
        assert_eq!(manifest.diagnostics.status, "unavailable");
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
}
