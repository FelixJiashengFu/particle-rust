//! Output paths are checked before a run, and no error at its end hides the other results.

use std::fs;
use std::path::Path;

use hive_analytics::read_extended_xyz;
use hive_core::parse_yaml_config;

use super::super::driver::{drive_session, HeadlessDriverOutput, SamplingPlan, Session};
use super::super::progress::Progress;
use super::{cpu_run_args, tiny_yaml_config};
use crate::cli::BackendChoice;
use crate::headless::{cmd_run, HeadlessDriverOptions, SimBackend};

fn folder() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("in.yml"), tiny_yaml_config()).unwrap();
    dir
}

#[test]
fn wrong_paths_are_all_reported_before_the_first_step() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    fs::write(path("file"), "text").unwrap();
    fs::create_dir(path("directory")).unwrap();
    // This many steps would take days.
    let mut args = cpu_run_args(path("in.yml"), u64::MAX, path("new/fine.json"));
    args.out_csv = Some(path("file/thermo.csv"));
    args.out_xyz = Some(path("directory"));
    args.out_dir = Some(path("file/bundle"));
    let error = cmd_run(args).unwrap_err().to_string();
    assert!(error.contains("3 outputs"), "{error}");
    for flag in ["--out-csv", "--out-xyz", "--out-dir"] {
        assert!(error.contains(flag), "{error}");
    }
    assert!(!error.contains("fine.json"), "{error}");
    assert!(!path("new/fine.json").exists(), "a leftover of the check");
    assert_eq!(fs::read_to_string(path("file")).unwrap(), "text");
}

#[test]
fn run_outputs_cannot_replace_one_another_or_the_input() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    for (name, flag) in [
        ("in.yml", "CONFIG_YML"),
        ("run.json", "--out-json"),
        ("sub/../run.xyz", "--out-xyz"),
        ("run.ckpt", "--checkpoint"),
        ("run.ckpt.new", "--checkpoint"),
        ("run.ckpt.previous", "--checkpoint"),
        ("run.ckpt.lock", "--checkpoint"),
        ("run.ckpt/results.csv", "--checkpoint"),
    ] {
        let mut args = cpu_run_args(path("in.yml"), 2, path("run.json"));
        args.restart.checkpoint = Some(path("run.ckpt"));
        args.restart.overwrite = true;
        args.out_xyz = Some(path("run.xyz"));
        args.out_csv = Some(path(name));
        let error = format!("{:#}", cmd_run(args).unwrap_err());
        assert!(
            error.contains("--out-csv") && error.contains(flag),
            "{name}: {error}"
        );
        assert_eq!(
            fs::read_to_string(path("in.yml")).unwrap(),
            tiny_yaml_config()
        );
        assert_eq!(dir.path().read_dir().unwrap().count(), 1, "{name}");
    }
}

#[test]
fn bundle_exports_cannot_overwrite_a_checkpoint_or_trajectory() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    for flag in ["--checkpoint", "--out-xyz", "--out-csv"] {
        let mut args = cpu_run_args(path("in.yml"), 2, path("run.json"));
        args.out_dir = Some(path("bundle"));
        if flag == "--checkpoint" {
            args.restart.checkpoint = Some(path("bundle/summary.json"));
        } else if flag == "--out-csv" {
            args.out_csv = Some(path("bundle/summary.json"));
        } else {
            args.out_xyz = Some(path("bundle/msd.csv"));
        }
        let error = format!("{:#}", cmd_run(args).unwrap_err());
        assert!(
            error.contains("--out-dir") && error.contains(flag),
            "{error}"
        );
        assert!(!path("bundle").exists());
    }
}

#[test]
fn conflicting_export_does_not_rewind_a_resumed_trajectory() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    let mut args = cpu_run_args(path("in.yml"), 7, path("run.json"));
    args.out_xyz = Some(path("run.xyz"));
    args.xyz_every = Some(5);
    args.restart.checkpoint = Some(path("run.ckpt"));
    cmd_run(args.clone()).unwrap();
    let frames = fs::read(path("run.xyz")).unwrap();
    let checkpoint = fs::read(path("run.ckpt")).unwrap();
    args.restart.resume = true;
    args.steps = 10;
    args.out_csv = Some(path("run.xyz"));
    let error = format!("{:#}", cmd_run(args.clone()).unwrap_err());
    assert!(
        error.contains("--out-csv") && error.contains("--out-xyz"),
        "{error}"
    );
    assert_eq!(fs::read(path("run.xyz")).unwrap(), frames);
    assert_eq!(fs::read(path("run.ckpt")).unwrap(), checkpoint);
    args.out_csv = Some(path("run.csv"));
    cmd_run(args).unwrap();
    assert_eq!(read_extended_xyz(&path("run.xyz")).unwrap().len(), 3);
}

/// The check creates files for a moment and must not take away what was there before.
#[cfg(unix)]
#[test]
fn a_link_to_a_new_file_survives_the_check() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    std::os::unix::fs::symlink(path("target.csv"), path("link.csv")).unwrap();
    let mut args = cpu_run_args(path("in.yml"), 2, path("run.json"));
    args.out_csv = Some(path("link.csv"));
    cmd_run(args).unwrap();
    assert!(path("link.csv").is_symlink());
    assert!(fs::metadata(path("target.csv")).unwrap().len() > 0);
}

#[test]
fn standalone_export_cannot_use_a_bundle_file_as_a_directory() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    let mut args = cpu_run_args(path("in.yml"), 20, path("run.json"));
    args.out_dir = Some(path("bundle"));
    args.out_csv = Some(path("bundle/summary.json/thermo.csv"));
    let error = format!("{:#}", cmd_run(args).unwrap_err());
    assert!(
        error.contains("--out-csv") && error.contains("--out-dir"),
        "{error}"
    );
    assert!(!path("bundle").exists());
    assert!(!path("run.json").exists());
}

#[test]
fn one_failed_export_does_not_stop_the_others() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    let mut args = cpu_run_args(path("in.yml"), 20, path("run.json"));
    // The bundle directory is writable, but an existing directory blocks one
    // internal file. This exercises an actual write failure after preflight.
    fs::create_dir_all(path("bundle/summary.json")).unwrap();
    args.out_dir = Some(path("bundle"));
    args.out_csv = Some(path("thermo.csv"));
    args.out_msd = Some(path("msd.csv"));
    args.restart.checkpoint = Some(path("run.ckpt"));
    let error = format!("{:#}", cmd_run(args).unwrap_err());
    for part in ["cannot write", "bundle", "--resume"] {
        assert!(error.contains(part), "{error}");
    }
    for written in ["thermo.csv", "run.json", "msd.csv", "run.ckpt"] {
        assert!(fs::metadata(path(written)).unwrap().len() > 0, "{written}");
    }
}

#[test]
fn a_trajectory_is_replaced_only_on_request() {
    let dir = folder();
    let path = |name: &str| dir.path().join(name);
    let args = |steps| {
        let mut args = cpu_run_args(path("in.yml"), steps, path("run.json"));
        args.out_xyz = Some(path("run.xyz"));
        args.xyz_every = Some(5);
        args
    };
    let frames = || read_extended_xyz(&path("run.xyz")).unwrap().len();
    // An empty file holds nothing of value.
    fs::write(path("run.xyz"), "").unwrap();
    cmd_run(args(20)).unwrap();
    assert_eq!(frames(), 5);

    let error = cmd_run(args(10)).unwrap_err().to_string();
    assert!(
        error.contains("run.xyz") && error.contains("--overwrite"),
        "{error}"
    );
    assert_eq!(frames(), 5);

    let mut replacing = args(10);
    replacing.restart.overwrite = true;
    cmd_run(replacing).unwrap();
    assert_eq!(frames(), 3);

    // Without its checkpoint, the run that wrote these frames cannot be resumed.
    let mut resumed = args(10);
    resumed.restart.checkpoint = Some(path("missing.ckpt"));
    resumed.restart.resume = true;
    let error = cmd_run(resumed).unwrap_err().to_string();
    assert!(error.contains("no checkpoint"), "{error}");
    assert_eq!(frames(), 3);
}

fn thermo_options(steps: u64, thermo_every: u64) -> HeadlessDriverOptions<'static> {
    HeadlessDriverOptions {
        steps,
        thermo_every: Some(thermo_every),
        order_every: None,
        need_thermo: true,
        need_msd: false,
        record_order_history: false,
        max_heavy_particles: 100,
        out_xyz: None,
        xyz_stride: Some(5),
        xyz_clusters: None,
    }
}

#[test]
fn very_dense_sampling_warns_about_its_memory() {
    let cfg = parse_yaml_config(tiny_yaml_config()).unwrap();
    let warning = |thermo_every, need_msd| {
        let options = HeadlessDriverOptions {
            need_msd,
            ..thermo_options(20_000_000, thermo_every)
        };
        SamplingPlan::new(&cfg, &options).memory_warning(1, &options)
    };
    // 20 million samples of 151 bytes, or of 635 with the displacements.
    let text = warning(1, false).expect("3 GB");
    assert!(
        text.contains("3.0 GB") && text.contains("--thermo-every"),
        "{text}"
    );
    assert!(warning(1, true).expect("13 GB").contains("12.7 GB"));
    assert_eq!(warning(100, true), None);
}

/// Runs 20 steps with a trajectory that cannot be written.
pub(in crate::headless) fn drive_without_disk(
    dir: &Path,
    session: Session,
) -> anyhow::Result<HeadlessDriverOutput> {
    let cfg = parse_yaml_config(tiny_yaml_config()).unwrap();
    let mut sim = SimBackend::try_new(&cfg, BackendChoice::Cpu, 1, &Default::default()).unwrap();
    let options = HeadlessDriverOptions {
        out_xyz: Some(dir),
        ..thermo_options(20, 2)
    };
    drive_session(&mut sim, &cfg, &options, session)
}

#[test]
fn a_run_without_checkpoints_goes_on_when_its_trajectory_fails() {
    let dir = folder();
    let session = Session {
        progress: Progress::new(20, 0),
        checkpoints: None,
        start: None,
    };
    let run = drive_without_disk(dir.path(), session).unwrap();
    assert_eq!(run.history.len(), 11);
    assert_eq!(run.last_xyz_step, None);
    let error = format!("{:#}", run.xyz_error.expect("the reason"));
    assert!(error.contains("the frame of step 0"), "{error}");
}
