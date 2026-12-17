use std::fs;
use std::path::Path;

use anyhow::bail;
use tempfile::TempDir;

use super::{run, write_output, Analysis, OutputFormat, Window};

fn write_minimal_2d_ions(path: &Path) {
    let mut s = String::new();
    for t in 0..4 {
        s.push_str("2\n");
        s.push_str(&format!(
            "Lattice=\"10 0 0 0 10 0 0 0 1\" pbc=\"T T F\" Properties=id:I:1:species:S:1:pos:R:3:unwrapped_pos:R:3:velo:R:3 Step={t} Time={}\n",
            t as f64 * 0.5
        ));
        let ax = 9.5 - (t % 2) as f64 * 0.8;
        let ux = ax + t as f64 * 0.4;
        s.push_str(&format!("9 A {ax} 0 0 {ux} 0 0 1 0 0\n"));
        s.push_str(&format!(
            "2 B 0.5 0 0 {} 0 0 -0.5 0 0\n",
            0.5 - t as f64 * 0.1
        ));
    }
    fs::write(path, s).unwrap();
}

fn dir_entries(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn write_output_drops_temp_file_and_preserves_existing_file_on_write_error() {
    let dir = TempDir::new().unwrap();
    let existing = dir.path().join("existing.csv");
    let sentinel = b"original,bytes\n1,2\n";
    fs::write(&existing, sentinel).unwrap();

    let err = write_output(Some(&existing), |out| {
        writeln!(out, "partial,output")?;
        bail!("simulated staging failure");
    })
    .unwrap_err();
    assert!(err.to_string().contains("simulated staging failure"));
    assert_eq!(fs::read(&existing).unwrap(), sentinel);
    assert_eq!(dir_entries(dir.path()), vec!["existing.csv"]);

    let missing = dir.path().join("missing.csv");
    let err = write_output(Some(&missing), |out| {
        writeln!(out, "partial,output")?;
        bail!("simulated staging failure");
    })
    .unwrap_err();
    assert!(err.to_string().contains("simulated staging failure"));
    assert!(!missing.exists());
    assert_eq!(dir_entries(dir.path()), vec!["existing.csv"]);
}

#[test]
fn write_output_creates_parent_dirs_and_replaces_existing_file_atomically() {
    let dir = TempDir::new().unwrap();
    let nested = dir.path().join("deep").join("sub").join("out.csv");

    write_output(Some(&nested), |out| {
        writeln!(out, "first")?;
        Ok(())
    })
    .unwrap();
    assert_eq!(fs::read_to_string(&nested).unwrap(), "first\n");
    assert_eq!(dir_entries(nested.parent().unwrap()), vec!["out.csv"]);

    write_output(Some(&nested), |out| {
        writeln!(out, "second")?;
        Ok(())
    })
    .unwrap();
    assert_eq!(fs::read_to_string(&nested).unwrap(), "second\n");
    assert_eq!(dir_entries(nested.parent().unwrap()), vec!["out.csv"]);
}

#[test]
fn structure_factor_radial_average_failure_leaves_no_partial_or_provenance_file() {
    let dir = TempDir::new().unwrap();
    let traj = dir.path().join("ions.xyz");
    write_minimal_2d_ions(&traj);

    // 1. Existing output file must remain byte-for-byte intact.
    let existing_dir = dir.path().join("existing");
    fs::create_dir_all(&existing_dir).unwrap();
    let existing = existing_dir.join("sf.csv");
    let sentinel = b"keep-me-intact\n";
    fs::write(&existing, sentinel).unwrap();

    let err = run(Analysis::StructureFactor {
        window: Window {
            trajectories: vec![traj.clone()],
            sweep_dir: None,
            start_step: 0,
            stop_step: None,
            out: Some(existing.clone()),
            format: OutputFormat::Csv,
            with_provenance: true,
            omit_curves: false,
        },
        species: None,
        k_max: Some(3.0),
        bins: 0,
        per_mode: false,
    })
    .unwrap_err();
    assert!(err.to_string().contains("bins must be in 1..=65536"));
    assert_eq!(fs::read(&existing).unwrap(), sentinel);
    assert_eq!(dir_entries(&existing_dir), vec!["sf.csv"]);

    // 2. Non-existent output in a non-existent parent dir must create neither file nor dir.
    let absent_parent = dir.path().join("unused_parent");
    let absent = absent_parent.join("sf.csv");
    let err = run(Analysis::StructureFactor {
        window: Window {
            trajectories: vec![traj],
            sweep_dir: None,
            start_step: 0,
            stop_step: None,
            out: Some(absent.clone()),
            format: OutputFormat::Csv,
            with_provenance: true,
            omit_curves: false,
        },
        species: None,
        k_max: Some(3.0),
        bins: 0,
        per_mode: false,
    })
    .unwrap_err();
    assert!(err.to_string().contains("bins must be in 1..=65536"));
    assert!(!absent.exists());
    assert!(!absent_parent.exists());
}
