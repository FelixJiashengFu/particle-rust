//! Offline electrochemistry. Studio and the native CLI share a single analysis path.
mod battery;
mod command;
mod export;
mod her;
mod hydrogen;
#[cfg(test)]
mod tests;
mod transport;
mod view;

use anyhow::{ensure, Context, Result};
pub use command::{run, Command};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;
pub use view::Panel;

use crate::study_bundle::sha256_hex;
use crate::ui::i18n::{Msg, UiLang};

pub const SHORTCUT: &str = if cfg!(target_os = "macos") {
    "⇧⌘ E"
} else {
    "Ctrl+Shift+E"
};
const MAX_BYTES: u64 = 32 * 1024 * 1024;
const MAX_ROWS: usize = 200_000;
type Row = BTreeMap<String, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, clap::ValueEnum)]
pub enum Mode {
    Hydrogen,
    Her,
    Battery,
    Transport,
}

impl Mode {
    const ALL: [Self; 4] = [Self::Hydrogen, Self::Her, Self::Battery, Self::Transport];

    fn id(self) -> &'static str {
        match self {
            Self::Hydrogen => "hydrogen",
            Self::Her => "her",
            Self::Battery => "battery",
            Self::Transport => "transport",
        }
    }
    fn title(self) -> Msg {
        match self {
            Self::Hydrogen => Msg::EnergyHydrogen,
            Self::Her => Msg::EnergySites,
            Self::Battery => Msg::EnergyBattery,
            Self::Transport => Msg::EnergyTransport,
        }
    }
    fn table(self) -> &'static str {
        match self {
            Self::Hydrogen => "runs",
            Self::Her => "sites",
            Self::Battery => "cells",
            Self::Transport => "fits",
        }
    }
    fn example(self) -> &'static str {
        macro_rules! sample {
            ($file:literal) => {
                include_str!(concat!("../../../../tools/examples/energy/", $file, ".csv"))
            };
        }
        match self {
            Self::Hydrogen => sample!("hydrogen"),
            Self::Her => sample!("her"),
            Self::Battery => sample!("battery"),
            Self::Transport => sample!("transport"),
        }
    }
    fn headers(self) -> &'static str {
        self.example().lines().next().expect("Embedded CSV header")
    }
    fn optional(self) -> Option<&'static str> {
        match self {
            Self::Hydrogen => Some("cumulative_h2_mmol"),
            Self::Battery => Some("charge_ah"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Settings {
    cells: u32,
    eol_pct: f64,
    project: bool,
    start: f64,
    stop: f64,
    synthetic: bool,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            cells: 1,
            eol_pct: 80.,
            project: false,
            start: 1.,
            stop: 4.,
            synthetic: false,
        }
    }
}
impl Settings {
    fn options(self, mode: Mode) -> Value {
        match mode {
            Mode::Hydrogen => json!({"cells":self.cells}),
            Mode::Battery => json!({"eol_pct":self.eol_pct,"project":self.project}),
            Mode::Her => json!({}),
            Mode::Transport => json!({"start":self.start,"stop":self.stop}),
        }
    }
}

fn read_csv(mode: Mode, mut input: &str) -> Result<Vec<Row>> {
    if mode == Mode::Transport {
        while input.starts_with("# ") {
            input = input.split_once('\n').map_or("", |(_, rest)| rest);
        }
    }
    // csv::Reader ignores blank lines. Never silently discard incomplete observations.
    ensure!(
        !input.lines().any(|line| line.trim().is_empty()),
        "Blank CSV record"
    );
    let mut reader = csv::ReaderBuilder::new().from_reader(input.as_bytes());
    let header = reader.headers()?.clone();
    let expected: BTreeSet<_> = mode.headers().split(',').collect();
    let actual: BTreeSet<_> = header.iter().collect();
    ensure!(
        actual.len() == header.len()
            && actual.is_subset(&expected)
            && expected
                .difference(&actual)
                .all(|key| Some(*key) == mode.optional()),
        "Expected unique CSV columns: {} (optional: {})",
        mode.headers(),
        mode.optional().unwrap_or("—")
    );
    let mut rows = Vec::new();
    for record in reader.records() {
        ensure!(rows.len() < MAX_ROWS, "More than {MAX_ROWS} input records");
        let record = record?;
        let row = header
            .iter()
            .zip(record.iter())
            .map(|(key, value)| (key.to_owned(), value.trim().to_owned()))
            .collect();
        rows.push(row);
    }
    ensure!(!rows.is_empty(), "Empty data table");
    Ok(rows)
}

fn file_bytes(path: &Path) -> Result<Vec<u8>> {
    ensure!(path.is_file(), "Expected a regular CSV file");
    let mut buf = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut buf)?;
    ensure!(buf.len() as u64 <= MAX_BYTES, "CSV exceeds 32 MiB");
    Ok(buf)
}

fn analyze(mode: Mode, source: Option<&Path>, settings: Settings, lang: UiLang) -> Result<Value> {
    let (name, bytes) = if let Some(path) = source {
        let name = path
            .file_name()
            .context("Missing filename")?
            .to_string_lossy()
            .into_owned();
        (name, file_bytes(path)?)
    } else {
        (
            format!("{}.csv", mode.id()),
            mode.example().as_bytes().to_vec(),
        )
    };
    let text = std::str::from_utf8(&bytes).context("Expected UTF-8 CSV")?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    ensure!(!text.contains('\0'), "NUL in CSV");
    let rows = read_csv(mode, text)?;
    let synthetic = settings.synthetic || text.trim().lines().eq(mode.example().trim().lines());
    let mut data = match mode {
        Mode::Hydrogen => hydrogen::analyze(&rows, &settings)?,
        Mode::Battery => battery::analyze(&rows, &settings)?,
        Mode::Her => her::analyze(&rows, &settings)?,
        Mode::Transport => transport::analyze(&rows, &settings)?,
    };
    data["schema"] = json!("particle-energy/1");
    data["source_name"] = json!(name);
    data["source_sha256"] = json!(sha256_hex(&bytes));
    data["mode"] = json!(mode.id());
    data["lang"] = json!(if lang == UiLang::Zh { "zh" } else { "en" });
    data["input_rows"] = json!(rows.len());
    data["options"] = settings.options(mode);
    data["synthetic"] = json!(synthetic);
    Ok(data)
}
