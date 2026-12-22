//! Freeze the selected CSV and its sidecar for the lifetime of an analysis.
//! A rerun or cross-check must never silently consume a changed external file.
use super::super::{compute, Args, Input};
use crate::study_bundle::sha256_file;
use anyhow::{ensure, Context, Result};
use flate2::read::GzDecoder;
use serde_json::Value;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{atomic::AtomicBool, Arc},
};
use tempfile::TempDir;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Well,
    Pair,
    File(PathBuf),
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Settings {
    pub min: f64,
    pub max: f64,
    pub bins: usize,
    pub unit: &'static str,
    pub bootstrap: bool,
    pub block: usize,
    pub draws: u32,
    pub seed: u64,
    pub tolerance: f64,
    pub iterations: usize,
}

pub(super) const UNITS: [&str; 4] = ["nm", "angstrom", "1", "reduced"];

impl Default for Settings {
    fn default() -> Self {
        Self {
            min: -2.0,
            max: 2.0,
            bins: 80,
            unit: "nm",
            bootstrap: false,
            block: 20,
            draws: 200,
            seed: 42,
            tolerance: 1e-9,
            iterations: 20000,
        }
    }
}

pub(super) struct Dataset {
    pub source: Source,
    pub csv: PathBuf,
    pub meta: Option<PathBuf>,
    pub settings: Settings,
    _storage: TempDir,
}

fn bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    ensure!(path.is_file(), "Expected regular file: {}", path.display());
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{} exceeds {} bytes",
        path.display(),
        limit
    );
    Ok(bytes)
}

fn example(compressed: &[u8], sidecar: &[u8]) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
    let mut data = Vec::new();
    GzDecoder::new(compressed).read_to_end(&mut data)?;
    Ok((data, Some(sidecar.to_vec())))
}

fn snapshot(source: &Source) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
    macro_rules! sample {
        ($name:literal) => {
            example(
                include_bytes!(concat!(
                    "../../../../../tools/examples/umbrella/",
                    $name,
                    ".csv.gz"
                )),
                include_bytes!(concat!(
                    "../../../../../tools/examples/umbrella/",
                    $name,
                    ".csv.json"
                )),
            )
        };
    }
    match source {
        Source::Well => sample!("well"),
        Source::Pair => sample!("pair"),
        Source::File(path) => {
            let raw = bounded(path, 64 * 1024 * 1024)?;
            let mut sidecar = path.as_os_str().to_owned();
            sidecar.push(".json");
            let sidecar = Path::new(&sidecar);
            let metadata = sidecar
                .try_exists()?
                .then(|| bounded(sidecar, 1024 * 1024))
                .transpose()?;
            Ok((raw, metadata))
        }
    }
}

fn initial_grid(input: &Input, metadata: Option<&Value>) -> Result<Settings> {
    let mut s = Settings::default();
    if let Some(meta) = metadata {
        ensure!(
            meta["csv_sha256"].as_str() == Some(&input.sha256),
            "Sidecar digest mismatch"
        );
        s.unit = UNITS
            .into_iter()
            .find(|&u| Some(u) == meta["cv_unit"].as_str())
            .context("Unknown CV unit")?;
    } else {
        s.unit = "reduced";
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for x in input.windows.iter().flat_map(|w| &w.samples) {
        lo = lo.min(*x);
        hi = hi.max(*x);
    }
    match metadata.and_then(|v| v["model"].as_str()) {
        Some("double-well") if lo >= -2.0 && hi <= 2.0 => {}
        Some("confined-lj-dimer" | "lj-dimer") if lo >= 0.2 && hi <= 1.5 => {
            s.min = 0.2;
            s.max = 1.5;
            s.bins = 130;
        }
        _ => {
            ensure!(
                lo < hi && (hi - lo).is_finite(),
                "Expected a nonconstant CV with finite span"
            );
            s.min = lo;
            s.max = hi;
        }
    }
    Ok(s)
}

impl Dataset {
    pub fn load(source: Source) -> Result<Self> {
        let (raw, meta) = snapshot(&source)?;
        let input = Input::read(raw.as_slice())?;
        let data: Option<Value> = meta.as_deref().map(serde_json::from_slice).transpose()?;
        let settings = initial_grid(&input, data.as_ref())?;
        let storage = tempfile::tempdir()?;
        let csv = storage.path().join("windows.csv");
        fs::write(&csv, raw)?;
        let meta = if let Some(bytes) = meta {
            let path = storage.path().join("windows.csv.json");
            fs::write(&path, bytes)?;
            Some(path)
        } else {
            None
        };
        Ok(Self {
            source,
            csv,
            meta,
            settings,
            _storage: storage,
        })
    }

    pub fn analyze(&self, s: Settings, cancel: &AtomicBool) -> Result<Study> {
        let storage = tempfile::tempdir()?;
        let out = storage.path().join("wham");
        let args = Args {
            input: self.csv.clone(),
            min: s.min,
            max: s.max,
            bins: s.bins,
            unit: s.unit.into(),
            tolerance: s.tolerance,
            max_iterations: s.iterations,
            bootstrap: s.bootstrap.then_some(s.draws),
            block_size: s.bootstrap.then_some(s.block),
            seed: s.seed,
            out: out.clone(),
        };
        compute(&args, cancel, false)?;
        let path = out.join("profile.json");
        let profile = serde_json::from_slice(&fs::read(&path)?)?;
        Ok(Study {
            path,
            profile,
            settings: s,
            _storage: storage,
        })
    }
}

pub(super) struct Study {
    pub path: PathBuf,
    pub profile: Value,
    pub settings: Settings,
    _storage: TempDir,
}

#[derive(Default, Clone)]
pub(super) struct Checks {
    pub mbar: Option<Arc<Value>>,
    pub analytic: Option<Arc<Value>>,
}

impl Checks {
    pub fn attach(&mut self, study: &Study, path: &Path, analytic: bool) -> Result<()> {
        let doc: Value = serde_json::from_slice(&bounded(path, 32 * 1024 * 1024)?)?;
        let p = &study.profile;
        if analytic {
            ensure!(
                doc["schema"] == "particle-umbrella-benchmark/1"
                    && doc["csv_sha256"] == p["sha256"]
                    && doc["profile_sha256"] == sha256_file(&study.path)?
                    && doc["bins"].is_array(),
                "Benchmark does not match the displayed WHAM profile"
            );
            self.analytic = Some(Arc::new(doc));
        } else {
            ensure!(
                doc["schema"] == "particle-umbrella-mbar/1"
                    && doc["sha256"] == p["sha256"]
                    && doc["min"] == p["min"]
                    && doc["max"] == p["max"]
                    && doc["comparison"].is_object()
                    && doc["bins"].as_array().map(Vec::len) == Some(study.settings.bins),
                "MBAR comparison does not match the displayed input and grid"
            );
            self.mbar = Some(Arc::new(doc));
        }
        Ok(())
    }
}

pub(super) fn save(
    parent: &Path,
    data: &Dataset,
    study: &Study,
    checks: &Checks,
) -> Result<PathBuf> {
    let tmp = tempfile::tempdir_in(parent)?;
    let stage = tmp.path().join("report");
    fs::create_dir(&stage)?;
    let source = study.path.parent().context("Missing results directory")?;
    for name in ["index.html", "profile.csv", "overlap.csv", "profile.json"] {
        fs::copy(source.join(name), stage.join(name))?;
    }
    fs::copy(&data.csv, stage.join("windows.csv"))?;
    if let Some(meta) = &data.meta {
        fs::copy(meta, stage.join("windows.csv.json"))?;
    }
    for (name, doc) in [
        ("mbar.json", &checks.mbar),
        ("analytic.json", &checks.analytic),
    ] {
        if let Some(v) = doc {
            fs::write(stage.join(name), serde_json::to_vec_pretty(v.as_ref())?)?;
        }
    }
    let mut manifest = String::new();
    let mut paths = fs::read_dir(&stage)?
        .map(|entry| entry.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.sort();
    for path in paths {
        let name = path
            .file_name()
            .context("Missing report name")?
            .to_string_lossy();
        manifest.push_str(&format!("{}  {name}\n", sha256_file(&path)?));
    }
    fs::write(stage.join("SHA256SUMS.txt"), manifest)?;
    for i in 1..=10000 {
        let out = parent.join(format!("free-energy-{i:03}"));
        if out.symlink_metadata().is_err() {
            fs::rename(&stage, &out)?;
            return Ok(out.join("index.html"));
        }
    }
    anyhow::bail!("Please choose a new export folder")
}
