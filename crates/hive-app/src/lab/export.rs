use super::{provenance::sha256_hex, reading::Metric, study::Study};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::{fs, path::Path};

fn field(n: Option<f64>) -> String {
    n.map(|v| v.to_string()).unwrap_or_default()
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
    let mut manifests: BTreeMap<String, String> = BTreeMap::new();
    let mut write_tracked = |name: String, bytes: &[u8]| -> Result<()> {
        fs::write(dir.join(&name), bytes)?;
        manifests.insert(name, sha256_hex(bytes));
        Ok(())
    };

    let mut summary = "condition,value,metric,seeds,mean,sem,paired_delta_vs_0,paired_sem,baseline_condition,valid_seeds,total_seeds,valid_frames,total_frames,paired_ci95_low,paired_ci95_high,sign_test_p,holm_p,equilibrated,equilibration_warnings\n".to_owned();
    let mut frames = "condition,value,seed,step,time,centers,fitted".to_owned();
    for m in Metric::ALL {
        write!(frames, ",{}", m.key())?;
    }
    frames.push('\n');
    let mut sites =
        "condition,seed,step,id,type,x,y,z,coordination,mean_distance,shift,d2_min,dilation,lost\n"
            .to_owned();
    let mut modes = "condition,seed,step,h,k,l,kx,ky,kz,s_k\n".to_owned();
    let baseline = study.baseline_condition();
    let baseline_idx = study.plan.baseline;
    for (index, c) in study.conditions.iter().enumerate() {
        write_tracked(format!("condition-{index:02}.yml"), c.yaml.as_bytes())?;
        let value = c.value.map(|x| x.to_string()).unwrap_or_default();
        let eq_warnings = c.equilibration.warnings.join(";");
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
        write_tracked(name.to_owned(), content.as_bytes())?;
    }
    let html = super::report::render(study)?;
    write_tracked("index.html".to_owned(), html.as_bytes())?;
    let json_bytes = serde_json::to_vec(study)?;
    write_tracked("study.json".to_owned(), &json_bytes)?;

    let mut checksums = String::new();
    for (name, digest) in &manifests {
        writeln!(checksums, "{digest}  {name}")?;
    }
    fs::write(dir.join("SHA256SUMS"), checksums)?;

    ensure!(!out.exists(), "Output path appeared during export");
    fs::rename(dir, out).context("Could not finalize study folder")?;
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

        let sums = fs::read_to_string(out.join("SHA256SUMS")).unwrap();
        let mut listed = Vec::new();
        for line in sums.lines() {
            let (digest, name) = line.split_once("  ").expect("expected two-space separator");
            let actual = sha256_hex(&fs::read(out.join(name)).unwrap());
            assert_eq!(digest, actual, "checksum mismatch for {name}");
            listed.push(name.to_owned());
        }
        for expected in [
            "condition-00.yml",
            "condition-01.yml",
            "condition-02.yml",
            "index.html",
            "modes.csv",
            "samples.csv",
            "sites.csv",
            "study.json",
            "summary.csv",
        ] {
            assert!(
                listed.iter().any(|n| n == expected),
                "SHA256SUMS missing {expected}"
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
}
