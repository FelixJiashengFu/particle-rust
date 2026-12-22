//! Read paired coordinates as a single, regularly sampled series. The full
//! source is retained so exports can be replayed without touching the original.
use crate::study_bundle::sha256_hex;
use anyhow::{ensure, Context, Result};
use flate2::read::GzDecoder;
use hive_analytics::landscape::{Axis, Observation, MAX_SAMPLES};
use serde_json::{json, Value};
use std::{fs::File, io::Read, path::Path};

pub(super) struct Series {
    pub raw: Vec<u8>,
    pub sidecar: Option<Vec<u8>>,
    pub sha256: String,
    pub metadata: Value,
    pub observations: Vec<Observation>,
    pub first_frame: u64,
    pub stride: u64,
    pub times: Vec<f64>,
    pub example: bool,
}

pub(super) fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>> {
    ensure!(
        path.is_file(),
        "Expected a regular file: {}",
        path.display()
    );
    let mut buf = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut buf)?;
    ensure!(buf.len() as u64 <= limit, "Input exceeds {limit} bytes");
    Ok(buf)
}

fn row(line: &str) -> Result<(u64, f64, Observation)> {
    ensure!(line.len() <= 1024, "line exceeds 1024 bytes");
    let mut fields = line.split(',');
    let mut next = || fields.next().context("expected frame,time_ps,x,y,weight");
    let f = next()?;
    ensure!(f.bytes().all(|b| b.is_ascii_digit()), "invalid frame index");
    let frame = f.parse::<u64>()?;
    let time = next()?.parse::<f64>()?;
    let x = next()?.parse::<f64>()?;
    let y = next()?.parse::<f64>()?;
    let weight = next()?.parse::<f64>()?;
    ensure!(fields.next().is_none(), "expected exactly five columns");
    ensure!(
        [time, x, y, weight].into_iter().all(f64::is_finite) && weight >= 0.,
        "expected finite time, coordinates and nonnegative weight"
    );
    Ok((frame, time, Observation { x, y, weight }))
}

fn check_times(times: &[f64]) -> Result<()> {
    let dt = (times[times.len() - 1] - times[0]) / (times.len() - 1) as f64;
    ensure!(dt.is_finite() && dt > 0., "timestamps must increase");
    for (i, t) in times.windows(2).enumerate() {
        let step = t[1] - t[0];
        let tol = 1e-6 * dt + 4. * f64::EPSILON * t[1].abs();
        ensure!(
            step > 0. && (step - dt).abs() <= tol,
            "nonuniform time at data row {}",
            i + 2
        );
    }
    Ok(())
}

fn metadata(bytes: Option<&[u8]>, hash: &str) -> Result<Value> {
    let Some(bytes) = bytes else {
        return Ok(
            json!({"schema":"particle-landscape-input/1","csv_sha256":hash,"source":"CSV",
            "x":{"label":"X","unit":"1","periodic":false},"y":{"label":"Y","unit":"1","periodic":false}}),
        );
    };
    let value: Value = serde_json::from_slice(bytes)?;
    ensure!(
        value["schema"] == "particle-landscape-input/1" && value["csv_sha256"] == hash,
        "Incompatible sidecar schema or CSV digest mismatch"
    );
    for key in ["x", "y"] {
        let a = &value[key];
        ensure!(
            a["label"].as_str().is_some_and(|s| !s.is_empty()
                && s.len() <= 160
                && !s.chars().any(char::is_control))
                && matches!(
                    a["unit"].as_str(),
                    Some("nm" | "deg" | "1" | "angstrom" | "rad")
                )
                && a["periodic"].is_boolean(),
            "invalid {key} coordinate metadata"
        );
    }
    Ok(value)
}

impl Series {
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let (raw, sidecar) = if let Some(path) = path {
            let mut companion = path.as_os_str().to_owned();
            companion.push(".json");
            let p = Path::new(&companion);
            (
                read_limited(path, 128 * 1024 * 1024)?,
                p.try_exists()?
                    .then(|| read_limited(p, 1024 * 1024))
                    .transpose()?,
            )
        } else {
            let mut raw = Vec::new();
            let csv = include_bytes!("../../../../tools/examples/landscape/rotors.csv.gz");
            GzDecoder::new(&csv[..]).read_to_end(&mut raw)?;
            (
                raw,
                Some(
                    include_bytes!("../../../../tools/examples/landscape/rotors.csv.json").to_vec(),
                ),
            )
        };
        Self::parse(raw, sidecar, path.is_none())
    }
    pub(super) fn parse(raw: Vec<u8>, sidecar: Option<Vec<u8>>, example: bool) -> Result<Self> {
        let sha256 = sha256_hex(&raw);
        let metadata = metadata(sidecar.as_deref(), &sha256)?;
        let mut lines = std::str::from_utf8(&raw)?.lines();
        ensure!(
            lines.next() == Some("frame,time_ps,x,y,weight"),
            "Expected header frame,time_ps,x,y,weight"
        );
        let mut times = Vec::new();
        let mut observations = Vec::new();
        let (mut first_frame, mut stride, mut previous) = (0, 0, 0);
        for (i, line) in lines.enumerate() {
            ensure!(i < MAX_SAMPLES, "More than {MAX_SAMPLES} input rows");
            let (frame, time, obs) = row(line).with_context(|| format!("CSV line {}", i + 2))?;
            if i == 0 {
                first_frame = frame;
            } else {
                ensure!(
                    frame > previous,
                    "Frame index must increase at line {}",
                    i + 2
                );
                if i == 1 {
                    stride = frame - previous;
                }
                ensure!(
                    frame - previous == stride,
                    "Irregular frame stride at line {}",
                    i + 2
                );
            }
            previous = frame;
            observations.push(obs);
            times.push(time);
        }
        ensure!(
            observations.len() >= 2,
            "At least two paired observations required"
        );
        check_times(&times)?;
        for (key, expected) in [
            ("first_frame", first_frame),
            ("last_frame", previous),
            ("stride", stride),
            ("frames", times.len() as u64),
        ] {
            if let Some(value) = metadata.get(key) {
                ensure!(value.as_u64() == Some(expected), "Sidecar {key} mismatch");
            }
        }
        Ok(Self {
            raw,
            sidecar,
            sha256,
            metadata,
            observations,
            first_frame,
            stride,
            times,
            example,
        })
    }
    pub fn frame(&self, row: usize) -> u64 {
        self.first_frame + self.stride * row as u64
    }
    pub fn axis(&self, key: &str) -> Axis {
        let meta = &self.metadata[key];
        let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
        let periodic = meta["periodic"] == true;
        match (periodic, meta["unit"].as_str()) {
            (true, Some("deg")) => (min, max) = (-180., 180.),
            (true, Some("rad")) => (min, max) = (-std::f64::consts::PI, std::f64::consts::PI),
            _ => {
                for obs in &self.observations {
                    let v = if key == "x" { obs.x } else { obs.y };
                    min = min.min(v);
                    max = max.max(v);
                }
                if min == max {
                    min -= 0.5;
                    max += 0.5;
                }
            }
        }
        Axis {
            min,
            max,
            bins: 36,
            periodic,
        }
    }

    pub fn validate_axis(&self, key: &str, axis: Axis) -> Result<()> {
        let meta = &self.metadata[key];
        if self.sidecar.is_some() {
            ensure!(
                (meta["periodic"] == true) == axis.periodic,
                "Periodicity conflicts with {key} metadata"
            );
        }
        if axis.periodic {
            let period = match meta["unit"].as_str() {
                Some("deg") => 360.,
                Some("rad") => std::f64::consts::TAU,
                _ => {
                    ensure!(
                        self.sidecar.is_none(),
                        "A metadata-defined periodic axis must use deg or rad"
                    );
                    return Ok(());
                }
            };
            ensure!(
                ((axis.max - axis.min) - period).abs() < 1e-10,
                "{key} must span one full angular period"
            );
        }
        Ok(())
    }
}
