use super::{reading::Metric, study::Study};
use anyhow::{ensure, Context, Result};
use std::fmt::Write;
use std::{fs, path::Path};

fn field(n: Option<f64>) -> String {
    n.map(|v| v.to_string()).unwrap_or_default()
}

fn format_summary_csv(study: &Study) -> Result<String> {
    let mut summary =
        "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem\n".to_owned();
    for (index, c) in study.conditions.iter().enumerate() {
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

/// Write to a sibling staging directory so a failed export never leaves half a report.
pub fn write_study(study: &Study, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "Output already exists: {}", out.display());
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::tempdir_in(parent)?;
    let dir = tmp.path();
    for (index, c) in study.conditions.iter().enumerate() {
        fs::write(dir.join(format!("condition-{index:02}.yml")), &c.yaml)?;
    }
    for (name, content) in [
        ("summary.csv", format_summary_csv(study)?),
        ("samples.csv", format_samples_csv(study)?),
        ("sites.csv", format_sites_csv(study)?),
        ("modes.csv", format_modes_csv(study)?),
    ] {
        fs::write(dir.join(name), content)?;
    }
    fs::write(dir.join("index.html"), super::report::render(study)?)?;
    fs::write(dir.join("study.json"), serde_json::to_vec(study)?)?;
    ensure!(!out.exists(), "Output path appeared during export");
    fs::rename(dir, out).context("Could not finalize study folder")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lab::study::{run, Plan};
    use hive_core::{find_preset, parse_yaml_config};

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
        assert_eq!(
            summary_lines[0],
            "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem"
        );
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
