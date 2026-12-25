//! What a run is, so that a checkpoint cannot be continued as another run.

use std::collections::BTreeSet;

use anyhow::{ensure, Result};
use hive_analytics::ClusterOptions;
use hive_core::{RuntimeOverrides, SimulationConfig};
use serde::Serialize;
use serde_json::{json, Value};

use crate::export_helpers::APP_VERSION;

/// Most differences that one message lists.
const MAX_LISTED: usize = 8;

/// Everything that decides how the particles move and what is sampled on the way. The number of
/// steps is not part of it, because a longer run begins in the same way.
#[derive(Serialize)]
pub(in crate::headless) struct RunIdentity<'a> {
    pub backend: &'a str,
    pub seed: u64,
    /// SHA-256, frame index and step of the frame that the run started from.
    pub start_frame: Option<(&'a str, usize, u64)>,
    pub overrides: &'a RuntimeOverrides,
    pub configuration: &'a SimulationConfig,
    pub sampling: Sampling<'a>,
}

/// Steps between two samples of each kind, as resolved from the options.
#[derive(Serialize)]
pub(in crate::headless) struct Sampling<'a> {
    pub thermo_every: Option<u64>,
    pub msd_every: Option<u64>,
    pub order_every: Option<u64>,
    pub xyz_every: Option<u64>,
    pub max_heavy_particles: usize,
    pub xyz_clusters: Option<&'a ClusterOptions>,
}

impl RunIdentity<'_> {
    /// Text that two runs share if and only if they are the same run.
    pub(in crate::headless) fn to_text(&self) -> Result<String> {
        // Through text, so that numbers read as they were given and not as their f64 neighbors.
        let mut identity: Value = serde_json::from_str(&serde_json::to_string(self)?)?;
        identity["program_version"] = json!(APP_VERSION);
        Ok(identity.to_string())
    }
}

/// Refuses to continue the run `saved` as the run `now` and names what differs.
pub(super) fn ensure_same_run(saved: &str, now: &str) -> Result<()> {
    if saved == now {
        return Ok(());
    }
    let mut differences = Vec::new();
    compare(
        "",
        &serde_json::from_str(saved)?,
        &serde_json::from_str(now)?,
        &mut differences,
    );
    let hidden = differences.len().saturating_sub(MAX_LISTED);
    differences.truncate(MAX_LISTED);
    if hidden > 0 {
        differences.push(format!("and {hidden} more"));
    }
    ensure!(
        differences.is_empty(),
        "the checkpoint belongs to another run:\n  {}\nRepeat the original settings to continue it, or start over with --overwrite instead of --resume.",
        differences.join("\n  ")
    );
    Ok(())
}

fn compare(path: &str, saved: &Value, now: &Value, differences: &mut Vec<String>) {
    let mut child = |key: &str, saved: &Value, now: &Value| {
        let dot = if path.is_empty() { "" } else { "." };
        compare(&format!("{path}{dot}{key}"), saved, now, differences);
    };
    match (saved, now) {
        (Value::Object(a), Value::Object(b)) => {
            let keys: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for key in keys {
                let value = |map: &serde_json::Map<String, Value>| map.get(key).cloned();
                child(
                    key,
                    &value(a).unwrap_or_default(),
                    &value(b).unwrap_or_default(),
                );
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                child(&i.to_string(), a, b);
            }
        }
        _ if saved != now => differences.push(format!(
            "{path}: {} in the checkpoint, {} now",
            short(saved),
            short(now)
        )),
        _ => {}
    }
}

fn short(value: &Value) -> String {
    let text = match value {
        Value::Null => return "not set".to_string(),
        value => value.to_string(),
    };
    match text.char_indices().nth(60) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text,
    }
}
