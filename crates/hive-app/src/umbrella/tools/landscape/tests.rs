use super::super::{runner, Event, Settings};
use super::*;
use crate::cli::{Cli, Command as Action};
use clap::Parser;
use std::time::Duration;

fn run(settings: &Settings, task: Task) -> runner::Outcome {
    let mut s = settings.clone();
    s.task = task;
    let job = runner::Job::start(&egui::Context::default(), s, None, None, (0., 1., 2)).unwrap();
    let out = job
        .rx
        .recv_timeout(Duration::from_secs(120))
        .unwrap()
        .unwrap();
    assert!(out.ok, "{:?}: {}", task, out.log);
    out
}

#[test]
fn coverage_uses_current_binary_and_independent_parameters() {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = Command::new("unused");
    let s = Surface {
        seeds: 3,
        study_frames: 2000,
        bootstrap: 50,
        ..Surface::default()
    };
    let report = s.command(Task::Coverage, &mut cmd, dir.path()).unwrap();
    assert_eq!(report, dir.path().join("coverage/coverage.json"));
    let args = cmd.get_args().collect::<Vec<_>>();
    assert_eq!(args[3], std::env::current_exe().unwrap().as_os_str());
    assert_eq!(
        &args[6..],
        &["--seeds", "3", "--frames", "2000", "--bootstrap", "50"]
    );
}

#[test]
fn dashboard_routes_and_rejects_missing_inputs() {
    let mut tools = Tools::new();
    for (select, task) in [
        (Tools::choose_check as fn(&mut Tools), Task::SurfaceCheck),
        (Tools::choose_frames, Task::Frames),
        (Tools::choose_trajectory, Task::External),
    ] {
        select(&mut tools);
        assert_eq!(tools.options.task, task);
        assert!(tools.is_landscape());
        assert!(!tools.busy());
        let mut cmd = Command::new("unused");
        assert!(tools
            .options
            .surface
            .command(task, &mut cmd, Path::new("."))
            .is_err());
    }
}

#[test]
fn bundled_files_are_exclusive_and_have_index_time_only() {
    let dir = tempfile::tempdir().unwrap();
    let s = Surface {
        bundled: true,
        interval: "0.002".into(),
        pbc: true,
        ..Surface::default()
    };
    let mut cmd = Command::new("unused");
    s.command(Task::External, &mut cmd, dir.path()).unwrap();
    let args = cmd.get_args().collect::<Vec<_>>();
    assert!(args.windows(2).any(|pair| pair == ["--frame-ps", "1"]));
    assert!(!args.contains(&std::ffi::OsStr::new("--pbc")));
    let pdb = dir.path().join("rotors.pdb");
    assert_eq!(std::fs::read(&pdb).unwrap(), BUNDLED_PDB);
    assert_eq!(
        std::fs::read(dir.path().join("rotors.xtc")).unwrap(),
        BUNDLED_XTC
    );
    assert!(s.command(Task::External, &mut cmd, dir.path()).is_err());
    assert_eq!(std::fs::read(&pdb).unwrap(), BUNDLED_PDB);
}

#[test]
fn python_bundled_rotors_if_configured() {
    let Ok(python) = std::env::var("HIVE_GUI_PYTHON") else {
        return;
    };
    let root = tempfile::tempdir().unwrap();
    let mut s = Settings {
        python,
        folder: root.path().to_string_lossy().into_owned(),
        surface: Surface {
            bundled: true,
            ..Surface::default()
        },
        ..Settings::default()
    };
    let external = run(&s, Task::External);
    assert_eq!(external.summary["time_kind"], "index");
    assert_eq!(external.summary["frames"], 36000);
    let native = root.path().join("native");
    let cli = Cli::try_parse_from([
        "particle-dance",
        "landscape",
        "--example",
        "--out",
        native.to_str().unwrap(),
    ])
    .unwrap();
    let Some(Action::Landscape(args)) = cli.command else {
        panic!("expected landscape command")
    };
    crate::landscape::run(*args).unwrap();
    s.surface.profile = Some(native.join("landscape.json"));
    let out = run(&s, Task::Frames);
    assert_eq!(
        out.summary["topology_sha256"],
        external.summary["topology_sha256"]
    );
    assert_eq!(
        out.summary["trajectory_sha256"],
        external.summary["trajectory_sha256"]
    );
    assert_eq!(out.summary["frames"]["a"]["pdb"], "A.pdb");
    assert_eq!(out.summary["frames"]["b"]["pdb"], "B.pdb");
}

#[test]
fn python_landscape_roundtrip_if_configured() {
    let Ok(python) = std::env::var("HIVE_GUI_PYTHON") else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let mut s = Settings {
        python,
        folder: dir.path().to_string_lossy().into_owned(),
        ..Settings::default()
    };
    let generation = run(&s, Task::Rotors);
    let Some(Event::Landscape(csv)) = generation.event else {
        panic!("expected rotor CSV")
    };
    s.surface.use_generated(&csv);
    s.surface.interval = "1".into();
    let reimport = run(&s, Task::External);
    assert_eq!(
        generation.summary["csv_sha256"],
        reimport.summary["csv_sha256"]
    );
    let folder = dir.path().join("native");
    let cli = Cli::try_parse_from([
        "particle-dance",
        "landscape",
        csv.to_str().unwrap(),
        "--out",
        folder.to_str().unwrap(),
    ])
    .unwrap();
    let Some(Action::Landscape(args)) = cli.command else {
        panic!("expected landscape command")
    };
    crate::landscape::run(*args).unwrap();
    s.surface.profile = Some(folder.join("landscape.json"));
    let check = run(&s, Task::SurfaceCheck);
    assert!(matches!(check.event,Some(Event::SurfaceCheck(file)) if file.is_file()));
    assert_eq!(check.summary["passed"], true);
    let result = run(&s, Task::Frames);
    let file = result.path.unwrap();
    assert!(file.with_file_name("A.pdb").is_file() && file.with_file_name("B.pdb").is_file());
    assert_ne!(
        result.summary["frames"]["a"]["frame"],
        result.summary["frames"]["b"]["frame"]
    );
}
