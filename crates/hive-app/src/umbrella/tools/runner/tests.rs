use super::*;
use crate::umbrella::{self, Args};
use std::fs;

const GRID: (f64, f64, usize) = (-2., 2., 80);

fn configured(dir: &Path) -> Option<Settings> {
    let python = std::env::var("HIVE_GUI_PYTHON").ok()?;
    assert!(
        Path::new(&python).is_absolute(),
        "Set HIVE_GUI_PYTHON to an absolute path"
    );
    Some(Settings {
        python,
        folder: dir.to_str().unwrap().to_owned(),
        ..Settings::default()
    })
}

fn run(options: &Settings, task: Task, input: Option<&Path>, profile: Option<&Path>) -> Outcome {
    let mut settings = options.clone();
    settings.task = task;
    let job = Job::start(&egui::Context::default(), settings, input, profile, GRID).unwrap();
    let out = job
        .rx
        .recv_timeout(Duration::from_secs(120))
        .unwrap()
        .unwrap();
    assert!(!out.cancelled);
    out
}

#[test]
fn no_shell_or_implicit_interpreter() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "python.cmd",
        "python.bat",
        "python3 ; echo",
        "ruby.exe",
        "sh",
    ] {
        let path = dir.path().join(name);
        File::create(&path).unwrap();
        assert!(interpreter(path.to_str().unwrap()).is_err());
    }
    assert!(interpreter("python").is_err());
    let executable = dir.path().join(if cfg!(windows) {
        "python.exe"
    } else {
        "python3.12"
    });
    File::create(&executable).unwrap();
    let mut cmd = interpreter(executable.to_str().unwrap()).unwrap();
    let manifest = dir.path().join("space & other ; 输入.json");
    File::create(&manifest).unwrap();
    let request = Request {
        settings: Settings {
            task: Task::Plumed,
            manifest: manifest.to_str().unwrap().into(),
            ..Settings::default()
        },
        input: None,
        profile: None,
        grid: GRID,
    };
    request.configure(&mut cmd, dir.path()).unwrap();
    assert_eq!(cmd.get_program(), executable);
    let args = cmd.get_args().collect::<Vec<_>>();
    assert_eq!(
        &args[..7],
        &["-I", "-X", "utf8", "-u", "-m", "umbrella_windows", "plumed"]
    );
    assert_eq!(args[7], manifest.as_os_str());
    assert_eq!(args.len(), 10);
}

#[test]
fn study_uses_current_binary_and_separate_destination() {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = Command::new("unused");
    let request = Request {
        settings: Settings {
            task: Task::Study,
            reuse: true,
            saved: dir.path().to_str().unwrap().into(),
            case: Some("pair-half"),
            ..Settings::default()
        },
        input: None,
        profile: None,
        grid: GRID,
    };
    let path = request.configure(&mut cmd, dir.path()).unwrap().unwrap();
    assert_eq!(path, dir.path().join("study/study.json"));
    let args = cmd.get_args().collect::<Vec<_>>();
    assert_eq!(args[3], std::env::current_exe().unwrap().as_os_str());
    assert_eq!(args[5], dir.path().join("study").as_os_str());
    assert_eq!(args[7], dir.path().as_os_str());
    assert_eq!(args[9], "pair-half");
}

#[test]
fn python_roundtrip_if_configured() {
    let root = tempfile::tempdir().unwrap();
    let Some(mut settings) = configured(root.path()) else {
        return;
    };
    let env = run(&settings, Task::Check, None, None);
    assert!(env.ok, "{}", env.log);
    assert!(env.log.contains("particle-hive-tools"));
    let sample = run(&settings, Task::Well, None, None);
    assert!(sample.ok, "{}", sample.log);
    let Some(Event::Csv(input)) = sample.event else {
        panic!("expected window CSV")
    };
    assert!(input.is_file());
    let dir = root.path().join("native");
    umbrella::run(Args {
        input: input.clone(),
        min: GRID.0,
        max: GRID.1,
        bins: GRID.2,
        unit: "nm".into(),
        tolerance: 1e-9,
        max_iterations: 20000,
        bootstrap: None,
        block_size: None,
        seed: 42,
        out: dir.clone(),
    })
    .unwrap();
    let profile = dir.join("profile.json");
    let benchmark = run(&settings, Task::Benchmark, Some(&input), Some(&profile));
    assert!(
        benchmark.ok,
        "{} {}",
        benchmark.log, benchmark.summary["failures"]
    );
    assert!(matches!(benchmark.event,Some(Event::Benchmark(path)) if path.is_file()));
    let reference = run(&settings, Task::Mbar, Some(&input), Some(&profile));
    assert!(reference.ok, "{}", reference.log);
    assert!(matches!(reference.event,Some(Event::Mbar(path)) if path.is_file()));
    assert!(
        reference.summary["comparison"]["rmse_kbt"]
            .as_f64()
            .unwrap()
            < 0.05
    );
    // A completed check that misses a limit must retain the result for inspection.
    settings.analytic_rmse = 0.;
    let failed = run(&settings, Task::Benchmark, Some(&input), Some(&profile));
    assert!(!failed.ok);
    assert!(matches!(failed.event, Some(Event::Benchmark(_))));
    assert_eq!(failed.summary["passed"], false);
    let thinned = run(&settings, Task::Thin, Some(&input), Some(&profile));
    assert!(thinned.ok, "{}", thinned.log);
    assert!(matches!(thinned.event,Some(Event::Thinned(path)) if path.is_file() && path!=input));

    settings.simulation[1].samples = 20;
    settings.simulation[1].half = true;
    let pair = run(&settings, Task::Pair, None, None);
    assert!(pair.ok, "{}", pair.log);
    assert_eq!(pair.summary["model"], "confined-lj-dimer");
    assert_eq!(pair.summary["dt"], 0.001);
    assert!(matches!(pair.event,Some(Event::Csv(path)) if path.is_file() && path!=input));
}

#[test]
fn python_import_if_configured() {
    let dir = tempfile::tempdir().unwrap();
    let Some(mut settings) = configured(dir.path()) else {
        return;
    };
    settings.trajectory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/phase-gallery/frames/silicon-cycle.xyz.gz")
        .to_str()
        .unwrap()
        .to_owned();
    settings.nm = "0.1".into();
    settings.ps = "1.0".into();
    let distance = run(&settings, Task::Distance, None, None);
    assert!(distance.ok, "{}", distance.log);
    assert_eq!(distance.summary["frames"], 3);
    assert!(distance.path.unwrap().is_file());

    fs::write(dir.path().join("a"), "#! FIELDS time d\n0 0.3\n0.02 0.31\n").unwrap();
    fs::write(
        dir.path().join("b"),
        "#! FIELDS time d\n0 0.31\n0.02 0.35\n",
    )
    .unwrap();
    let path = dir.path().join("PLUMED & 伞形采样.json");
    fs::write(
        &path,
        r#"{"cv":"d","cv_unit":"nm","time_unit":"ps","dt":0.002,"temperature_k":300,
        "energy_unit":"kJ/mol","windows":[{"label":"a","file":"a","center":0.30,"kappa":1000},
        {"label":"b","file":"b","center":0.35,"kappa":1000}]}"#,
    )
    .unwrap();
    settings.manifest = path.to_str().unwrap().to_owned();
    let imported = run(&settings, Task::Plumed, None, None);
    assert!(imported.ok, "{}", imported.log);
    assert!(matches!(imported.event,Some(Event::Csv(path)) if path.is_file()));
    assert_eq!(imported.summary["source"], "PLUMED COLVAR");
}

#[test]
fn python_cancel_if_configured() {
    let dir = tempfile::tempdir().unwrap();
    let Some(mut settings) = configured(dir.path()) else {
        return;
    };
    settings.simulation[0].samples = 10000;
    let job = Job::start(&egui::Context::default(), settings, None, None, GRID).unwrap();
    job.stop();
    let out = job
        .rx
        .recv_timeout(Duration::from_secs(30))
        .unwrap()
        .unwrap();
    assert!(out.cancelled && !out.ok && out.event.is_none());
}
