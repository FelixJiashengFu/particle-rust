//! Runs the `sweep` command in a temporary directory.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

pub const LJ: &str = r#"
simulation:
  count: 64
  dT: 0.004
  size: { width: 4.6, height: 4.6, depth: 4.6 }
  threeDimensions: true
  boundary: periodic
  integrator: langevin
  langevinGamma: 1.0
  targetVelocity: 3.0
  minGridSize: 2.2
  initialLattice: true
particles:
  Ar: { color: "4fc3f7", mass: 1.0, radius: 0.5 }
interactions:
  lennardJones:
    Ar-Ar: { sigma: 1.0, epsilon: 1.0, shiftedForceCutoff: 2.2 }
"#;

pub struct Lab {
    dir: tempfile::TempDir,
}

impl Lab {
    pub fn new() -> Self {
        let dir = tempfile::tempdir().expect("temporary directory");
        fs::write(dir.path().join("lj.yml"), LJ).expect("write configuration");
        Self { dir }
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    pub fn command(&self, out: &str, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_particle-hive-rs"));
        command.current_dir(self.dir.path());
        command
            .args(["sweep", "lj.yml", "--out-dir", out])
            .args(args);
        command
    }

    pub fn sweep(&self, out: &str, args: &[&str]) -> Output {
        self.command(out, args).output().expect("run sweep")
    }

    pub fn sweep_ok(&self, out: &str, args: &[&str]) -> String {
        let output = self.sweep(out, args);
        assert!(output.status.success(), "{}", text(&output));
        String::from_utf8(output.stdout).expect("UTF-8")
    }

    pub fn sweep_err(&self, out: &str, args: &[&str]) -> String {
        let output = self.sweep(out, args);
        assert!(!output.status.success(), "{}", text(&output));
        assert!(!self.path(out).exists(), "a failed sweep must not publish");
        String::from_utf8(output.stderr).expect("UTF-8")
    }

    pub fn json(&self, name: &str) -> Value {
        let text = fs::read_to_string(self.path(name)).expect(name);
        serde_json::from_str(&text).expect(name)
    }
}

pub fn text(output: &Output) -> String {
    format!(
        "{:?}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// A JSON document without the times at which it was computed.
fn without_times(text: &str) -> Value {
    fn clean(value: &mut Value) {
        match value {
            Value::Object(map) => {
                map.retain(|key, _| key != "wall_seconds" && key != "timestamp_utc");
                map.values_mut().for_each(clean);
            }
            Value::Array(items) => items.iter_mut().for_each(clean),
            _ => {}
        }
    }
    let mut value = serde_json::from_str(text).expect("JSON");
    clean(&mut value);
    value
}

/// Contents of a study without the times at which it was computed.
fn contents(dir: &Path) -> BTreeMap<String, String> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir).expect("study directory") {
        let path = entry.expect("entry").path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        // These repeat the other files or their checksums.
        if ["SHA256SUMS.txt", "ro-crate-metadata.json", "index.html"].contains(&name.as_str()) {
            continue;
        }
        let mut text = String::from_utf8_lossy(&fs::read(&path).expect("file")).into_owned();
        if name.ends_with(".json") {
            text = without_times(&text).to_string();
        } else if name == "sweep_runs.jsonl" {
            let run = |line: &str| line.split("\"files\"").next().unwrap().to_string();
            text = text.lines().map(run).collect::<Vec<_>>().join("\n");
        }
        files.insert(name, text);
    }
    files
}

pub fn assert_same_study(a: &Path, b: &Path) {
    let (a, b) = (contents(a), contents(b));
    assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>());
    for (name, text) in &a {
        assert!(*text == b[name], "{name} differs");
    }
}
