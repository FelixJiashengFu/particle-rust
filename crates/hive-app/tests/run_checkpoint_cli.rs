//! A run from the command line that is killed twice gives the files of an uninterrupted one.

use std::fs;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const CONFIG: &str = r"
name: Killed run
simulation:
  count: 216
  threeDimensions: true
  boundary: periodic
  initialLattice: true
  initTemperature: 1.2
  minGridSize: 2.5
  dT: 0.004
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: 3.6
  barostat: CellRescale
  targetPressure: 1.0
  compressibility: 0.5
  barostatTau: 0.5
  barostatEvery: 7
  size: { width: 7, height: 7, depth: 7 }
particles:
  A: { mass: 1, distribution: 1 }
interactions:
  lennardJones:
    A-A: { epsilon: 1.0, sigma: 1.0, shiftedForceCutoff: 2.5 }
";
const STEPS: &str = "1200";
const OUTPUTS: [&str; 4] = ["run.xyz.gz", "run.csv", "run.json", "msd.csv"];

/// Starts a run in `dir`. The number of threads must not matter either.
fn start(dir: &Path, threads: &str, extra: &[&str]) -> Child {
    Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"))
        .current_dir(dir)
        .env("RAYON_NUM_THREADS", threads)
        .args(["run", "../in.yml", "--backend", "cpu", "--steps", STEPS])
        .args(["--xyz-every", "20", "--thermo-every", "10"])
        .args(["--out-xyz", OUTPUTS[0], "--out-csv", OUTPUTS[1]])
        .args(["--out-json", OUTPUTS[2], "--out-msd", OUTPUTS[3]])
        .args(extra)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the run")
}

fn finish(child: Child) -> (bool, String) {
    let output = child.wait_with_output().expect("wait");
    let text = [output.stdout, output.stderr].concat();
    (output.status.success(), String::from_utf8(text).unwrap())
}

fn size(path: &Path) -> u64 {
    fs::metadata(path).map_or(0, |meta| meta.len())
}

/// Kills the run once its trajectory has grown by `bytes`.
fn kill_later(mut child: Child, trajectory: &Path, bytes: u64) -> String {
    let target = size(trajectory) + bytes;
    let start = Instant::now();
    while size(trajectory) < target {
        assert!(start.elapsed() < Duration::from_secs(120), "no progress");
        assert_eq!(child.try_wait().unwrap(), None, "finished too early");
        std::thread::sleep(Duration::from_millis(2));
    }
    child.kill().expect("kill");
    let (success, text) = finish(child);
    assert!(!success, "finished too early");
    text
}

#[test]
fn a_run_killed_twice_gives_the_files_of_an_uninterrupted_one() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join("in.yml"), CONFIG).unwrap();
    let [whole, killed] = ["whole", "killed"].map(|name| {
        let dir = root.path().join(name);
        fs::create_dir(&dir).unwrap();
        dir
    });
    let (success, text) = finish(start(&whole, "2", &[]));
    assert!(success, "{text}");
    let trajectory = killed.join(OUTPUTS[0]);
    let total = size(&whole.join(OUTPUTS[0]));

    let options = [
        "--checkpoint",
        "run.ckpt",
        "--checkpoint-every",
        "50",
        "--resume",
    ];
    let first = start(&killed, "3", &options);
    let text = kill_later(first, &trajectory, total / 5);
    assert!(!text.contains("Continuing"), "{text}");
    for unfinished in &OUTPUTS[1..] {
        assert!(!killed.join(unfinished).exists());
    }

    // The same command without --resume must not destroy what is there.
    let before = fs::read(&trajectory).unwrap();
    let (success, text) = finish(start(&killed, "1", &options[..4]));
    assert!(!success && text.contains("--resume"), "{text}");
    assert_eq!(fs::read(&trajectory).unwrap(), before);

    let second = start(&killed, "1", &options);
    let text = kill_later(second, &trajectory, total / 5);
    assert!(text.contains("Continuing after step"), "{text}");
    let (success, text) = finish(start(&killed, "2", &options));
    assert!(success && text.contains("Continuing after step"), "{text}");

    let read = |dir: &Path, name: &str| fs::read(dir.join(name)).unwrap();
    for name in OUTPUTS {
        let (mut a, mut b) = (read(&whole, name), read(&killed, name));
        if name == "run.json" {
            [a, b] = [a, b].map(|bytes| {
                let text = String::from_utf8(bytes).unwrap();
                assert!(text.contains("wall_seconds"));
                let timeless = text.lines().filter(|line| !line.contains("wall_seconds"));
                timeless.collect::<Vec<_>>().join("\n").into_bytes()
            });
        }
        assert!(a == b, "{name} differs");
    }
}
