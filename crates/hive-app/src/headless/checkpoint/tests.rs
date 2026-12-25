use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hive_core::find_preset;

use super::*;
use crate::cli::{BackendChoice, RunArgs};
use crate::headless::cmd_run;
use crate::headless::driver::Session;
use crate::headless::progress::Progress;
use crate::headless::tests::cpu_run_args;
use crate::headless::tests::outputs::drive_without_disk;

mod files;

const FLUID: &str = r"
name: Checkpoint test
simulation:
  count: 125
  threeDimensions: true
  boundary: periodic
  initialLattice: true
  initTemperature: 1.2
  minGridSize: 2.5
  dT: 0.004
  integrator: velocityVerlet
  thermostat: none
  langevinGamma: 1.0
  targetVelocity: 3.6
  targetVelocityStrength: 2.0
  targetPressure: 1.0
  compressibility: 0.5
  barostatTau: 0.5
  barostatEvery: 5
  size: { width: 6, height: 6, depth: 6 }
particles:
  A: { mass: 1, distribution: 2 }
  B: { mass: 2, distribution: 1 }
interactions:
  lennardJones:
    A-A: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
    A-B: { epsilon: 1.0, sigma: 0.9, shiftedForceCutoff: 2.5 }
    B-B: { epsilon: 0.8, sigma: 0.9, shiftedForceCutoff: 2.5 }
";

/// A folder with `in.yml` and the outputs of the runs made there.
struct Folder(tempfile::TempDir);

impl Folder {
    fn new(yaml: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("in.yml"), yaml).unwrap();
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    /// A run with every kind of sampling, whose outputs all go to the folder `name`.
    fn args(&self, name: &str, steps: u64) -> RunArgs {
        let out = |file: &str| self.path(name).join(file);
        let mut args = cpu_run_args(self.path("in.yml"), steps, out("run.json"));
        args.include_curves = true;
        args.analysis.thermo_every = Some(4);
        args.analysis.order_every = Some(4);
        args.out_csv = Some(out("thermo.csv"));
        args.out_msd = Some(out("msd.csv"));
        args.out_dir = Some(out("bundle"));
        args.out_xyz = Some(out("run.xyz"));
        args.xyz_every = Some(10);
        args.restart.checkpoint = Some(self.path(&format!("{name}.ckpt")));
        args
    }

    fn resumed(&self, name: &str, steps: u64) -> RunArgs {
        let mut args = self.args(name, steps);
        args.restart.resume = true;
        args
    }

    fn files(&self, name: &str) -> Vec<(PathBuf, Vec<u8>)> {
        let mut found = Vec::new();
        collect_files(&self.path(name), Path::new(""), &mut found);
        found.sort();
        found
    }
}

/// All files below `dir`. The line with the wall time is the only one that may differ.
fn collect_files(dir: &Path, below: &Path, found: &mut Vec<(PathBuf, Vec<u8>)>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = below.join(path.file_name().unwrap());
        if path.is_dir() {
            collect_files(&path, &name, found);
            continue;
        }
        let mut bytes = std::fs::read(&path).unwrap();
        if name.extension().is_some_and(|ext| ext == "json") {
            let text = String::from_utf8(bytes).unwrap();
            let timeless = text.lines().filter(|line| !line.contains("wall_seconds"));
            bytes = timeless.collect::<Vec<_>>().join("\n").into_bytes();
        }
        found.push((name, bytes));
    }
}

fn assert_same_files(folder: &Folder, a: &str, b: &str, label: &str) {
    let (a, b) = (folder.files(a), folder.files(b));
    assert!(a.len() >= 8, "{label}: only {} files", a.len());
    assert_eq!(a.len(), b.len(), "{label}");
    for ((name, left), (other, right)) in a.iter().zip(&b) {
        assert_eq!(name, other, "{label}");
        assert!(left == right, "{label}: {} differs", name.display());
    }
}

fn step_of(path: &Path) -> u64 {
    load(path).unwrap().0.run_step()
}

fn configurations() -> Vec<(&'static str, String)> {
    let fluid = |from: &str, to: &str| {
        assert!(FLUID.contains(from));
        FLUID.replace(from, to)
    };
    let preset = |id: &str| find_preset(id).unwrap().yaml.to_string();
    vec![
        ("NVE", FLUID.to_string()),
        // Its report says that particles sat at the force cap.
        ("unstable", fluid("dT: 0.004", "maxForce: 20\n  dT: 0.01")),
        ("Langevin", fluid("velocityVerlet", "langevin")),
        (
            "Berendsen",
            fluid("thermostat: none", "thermostat: berendsen"),
        ),
        (
            "Nose-Hoover",
            fluid("thermostat: none", "thermostat: noseHoover"),
        ),
        (
            "constant pressure",
            fluid("velocityVerlet", "langevin\n  barostat: CellRescale"),
        ),
        ("reactions", preset("09_catalytic_reaction")),
        ("Stillinger-Weber", preset("06_stillinger_weber_3d")),
    ]
}

/// The first run ends at step 26, between two samples. Its last checkpoint is one of a run in
/// progress, because it is written before the final samples are added.
#[test]
fn a_run_in_two_pieces_writes_the_files_of_one_run_in_every_ensemble() {
    for (label, yaml) in configurations() {
        let folder = Folder::new(&yaml);
        let mut whole = folder.args("whole", 47);
        whole.restart = Default::default();
        cmd_run(whole).unwrap();
        cmd_run(folder.args("pieces", 26)).unwrap();
        assert_eq!(step_of(&folder.path("pieces.ckpt")), 26);
        cmd_run(folder.resumed("pieces", 47)).unwrap();
        assert_same_files(&folder, "whole", "pieces", label);
        // Once more from the end: only the exports are repeated.
        cmd_run(folder.resumed("pieces", 47)).unwrap();
        assert_same_files(&folder, "whole", "pieces", label);
    }
}

#[test]
fn a_gpu_run_in_two_pieces_writes_the_files_of_one_run() {
    let cfg = hive_core::parse_yaml_config(FLUID).unwrap();
    if SimBackend::try_new(&cfg, BackendChoice::Gpu, 1, &Default::default()).is_err() {
        eprintln!("Skipping the GPU checkpoint test: no adapter");
        return;
    }
    let on_gpu = |mut args: RunArgs| {
        args.backend = BackendChoice::Gpu;
        args
    };
    for (label, yaml) in configurations() {
        let folder = Folder::new(&yaml);
        cmd_run(on_gpu(folder.args("whole", 47))).unwrap();
        cmd_run(on_gpu(folder.args("pieces", 26))).unwrap();
        cmd_run(on_gpu(folder.resumed("pieces", 47))).unwrap();
        assert_same_files(&folder, "whole", "pieces", label);
    }
}

/// The engine then counts its steps from the frame, and the run from zero.
#[test]
fn a_run_from_a_saved_frame_can_be_resumed_too() {
    let folder = Folder::new(FLUID);
    let mut source = folder.args("source", 30);
    source.restart = Default::default();
    cmd_run(source).unwrap();
    let frames = folder.path("source/run.xyz");
    let branch = |mut args: RunArgs| {
        args.start_from = Some(frames.clone());
        args
    };
    let mut whole = branch(folder.args("whole", 47));
    whole.restart = Default::default();
    cmd_run(whole).unwrap();
    cmd_run(branch(folder.args("pieces", 26))).unwrap();
    let (interrupted, _) = load(&folder.path("pieces.ckpt")).unwrap();
    assert_eq!((interrupted.run_step(), interrupted.engine.step), (26, 56));
    cmd_run(branch(folder.resumed("pieces", 47))).unwrap();
    assert_same_files(&folder, "whole", "pieces", "from a frame");

    let error = error_of(folder.resumed("pieces", 47));
    assert!(error.contains("start_frame"), "{error}");
}

#[test]
fn checkpoints_of_one_step_are_equal_except_for_the_wall_time() {
    let folder = Folder::new(FLUID);
    for (name, stops) in [
        ("often", vec![(5, 40)]),
        ("rarely", vec![(9, 22), (13, 40)]),
    ] {
        for (every, steps) in stops {
            let mut args = folder.resumed(name, steps);
            args.restart.checkpoint_every = Some(every);
            cmd_run(args).unwrap();
        }
    }
    let [often, rarely] = ["often", "rarely"].map(|name| {
        let (mut checkpoint, _) = load(&folder.path(&format!("{name}.ckpt"))).unwrap();
        assert!(checkpoint.record.wall_secs > 0.0);
        checkpoint.record.wall_secs = 0.0;
        checkpoint.head.out_xyz = None;
        encode(&checkpoint.head, &checkpoint.record, &checkpoint.engine)
    });
    assert!(often == rarely);
}

fn error_of(args: RunArgs) -> String {
    format!("{:#}", cmd_run(args).unwrap_err())
}

#[test]
fn another_run_is_refused_and_the_message_names_the_difference() {
    let folder = Folder::new(FLUID);
    cmd_run(folder.args("run", 20)).unwrap();
    let ckpt = folder.path("run.ckpt");
    let (saved, frames) = (
        std::fs::read(&ckpt),
        std::fs::read(folder.path("run/run.xyz")),
    );

    let mut other = folder.resumed("run", 40);
    other.seed = 43;
    assert!(error_of(other).contains("seed: 42 in the checkpoint, 43 now"));
    let mut other = folder.resumed("run", 40);
    other.set = vec!["simulation.dT=0.002".into()];
    let error = error_of(other);
    let expected = "configuration.simulation.dt: 0.004 in the checkpoint, 0.002 now";
    assert!(error.contains(expected), "{error}");
    let mut other = folder.resumed("run", 40);
    other.backend = BackendChoice::Gpu;
    let error = error_of(other);
    assert!(
        error.contains("backend: \"cpu\" in the checkpoint, \"gpu\" now"),
        "{error}"
    );
    let mut other = folder.resumed("run", 40);
    other.analysis.thermo_every = None;
    let error = error_of(other);
    assert!(
        error.contains("sampling.thermo_every: 4 in the checkpoint, 1 now"),
        "{error}"
    );
    assert!(error_of(folder.resumed("run", 10)).contains("at step 20, beyond --steps 10"));

    // A checkpoint of another program version, and one in another format.
    let edited = |from: &str, to: &str| {
        let (mut checkpoint, _) = load(&ckpt).unwrap();
        assert!(checkpoint.head.identity.contains(from));
        checkpoint.head.identity = checkpoint.head.identity.replace(from, to);
        let content = encode(&checkpoint.head, &checkpoint.record, &checkpoint.engine);
        [first_line(&content).as_bytes(), &content].concat()
    };
    let version = format!("\"program_version\":\"{}\"", env!("CARGO_PKG_VERSION"));
    std::fs::write(&ckpt, edited(&version, "\"program_version\":\"0.1.0\"")).unwrap();
    let error = error_of(folder.resumed("run", 40));
    assert!(
        error.contains("program_version: \"0.1.0\" in the checkpoint"),
        "{error}"
    );
    let mut foreign = saved.as_ref().unwrap().clone();
    foreign[MAGIC.len() + 1] = b'9';
    std::fs::write(&ckpt, foreign).unwrap();
    std::fs::remove_file(previous_file(&ckpt)).unwrap();
    assert!(error_of(folder.resumed("run", 40)).contains("format 9"));

    // None of this touched the frames.
    assert_eq!(
        std::fs::read(folder.path("run/run.xyz")).unwrap(),
        frames.unwrap()
    );
}

fn checkpointer(path: PathBuf, every: u64) -> Checkpointer {
    Checkpointer {
        path,
        every: Some(every),
        identity: String::new(),
        planned_steps: 1000,
        out_xyz: None,
        has_trajectory: false,
        last: None,
    }
}

/// Otherwise a resumed run would lack the frames that could not be written.
#[test]
fn a_run_with_checkpoints_stops_when_its_trajectory_fails() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("run.ckpt");
    let session = Session {
        progress: Progress::new(20, 0),
        checkpoints: Some(checkpointer(path.clone(), 1)),
        start: None,
    };
    let result = drive_without_disk(dir.path(), session);
    let error = format!("{:#}", result.err().expect("no trajectory"));
    assert!(
        error.contains("--resume") && error.contains("the frame of step 0"),
        "{error}"
    );
    assert_eq!(step_of(&path), 0);
}

#[test]
fn checkpoints_come_at_the_start_in_between_and_at_the_end() {
    let mut checkpointer = checkpointer(PathBuf::new(), 50);
    let due = |checkpointer: &Checkpointer, steps: &[u64]| -> Vec<u64> {
        let due = |step: &u64| checkpointer.is_due(*step, *step == 1000);
        steps.iter().copied().filter(due).collect()
    };
    assert_eq!(due(&checkpointer, &[0, 7]), [0, 7]);
    let steps = [0, 7, 50, 99, 100, 1000];
    checkpointer.last = Some((0, Instant::now()));
    assert_eq!(due(&checkpointer, &steps), [50, 100, 1000]);
    checkpointer.last = Some((1000, Instant::now()));
    assert!(due(&checkpointer, &[1000]).is_empty());
    // Without a number of steps, the clock decides.
    checkpointer.every = None;
    checkpointer.last = Some((0, Instant::now()));
    assert_eq!(due(&checkpointer, &steps), [1000]);
    let earlier = Instant::now().checked_sub(DEFAULT_INTERVAL + Duration::from_secs(1));
    if let Some(earlier) = earlier {
        checkpointer.last = Some((0, earlier));
        assert_eq!(due(&checkpointer, &steps), [7, 50, 99, 100, 1000]);
    }
}
