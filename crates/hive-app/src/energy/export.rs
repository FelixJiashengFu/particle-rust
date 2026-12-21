use super::Mode;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const TEMPLATE: &str = include_str!("../../../../tools/energy_lab/report.html");

fn cell(value: &Value) -> String {
    let text = match value {
        Value::Null => return String::new(),
        Value::Array(v) => v
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" | "),
        Value::String(s) => s.to_owned(),
        _ => return value.to_string(),
    };
    if text.trim_start().starts_with(['=', '+', '-', '@']) {
        format!("'{text}")
    } else {
        text
    }
}

fn write_table(path: &Path, records: &[Value]) -> Result<()> {
    let columns: BTreeSet<_> = records
        .iter()
        .filter_map(Value::as_object)
        .flat_map(|row| row.keys().map(String::as_str))
        .filter(|k| *k != "series")
        .collect();
    let mut bytes = vec![0xef, 0xbb, 0xbf];
    {
        let mut csv = csv::Writer::from_writer(&mut bytes);
        csv.write_record(&columns)?;
        for row in records {
            csv.write_record(columns.iter().map(|key| cell(&row[*key])))?;
        }
        csv.flush()?;
    }
    fs::write(path, bytes)?;
    Ok(())
}

fn tables(stage: &Path, mode: Mode, data: &Value) -> Result<()> {
    let rows = data[mode.table()].as_array().context("Missing results")?;
    write_table(&stage.join("summary.csv"), rows)?;
    let path = stage.join("conditions.csv");
    if mode == Mode::Transport {
        let mut record = json!({});
        for key in [
            "dimensions",
            "cell_measure",
            "kbt",
            "charged_particles",
            "start",
            "stop",
            "haven_ratio",
        ] {
            record[key] = data[key].clone();
        }
        write_table(&path, &[record])
    } else {
        write_table(
            &path,
            data["conditions"].as_array().context("Missing groups")?,
        )
    }
}

pub(super) fn write(out: &Path, mode: Mode, data: &Value, lang: super::UiLang) -> Result<()> {
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    ensure!(
        out.symlink_metadata().is_err(),
        "Output already exists: {}",
        out.display()
    );
    let tmp = tempfile::tempdir_in(parent)?;
    let stage = tmp.path().join("study");
    fs::create_dir(&stage)?;
    tables(&stage, mode, data)?;
    let mut fields: BTreeMap<_, _> = data
        .as_object()
        .context("Invalid report")?
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let locale = json!(if lang == super::UiLang::Zh {
        "zh"
    } else {
        "en"
    });
    fields.insert("lang", &locale);
    let payload = serde_json::to_string(&fields)?;
    let html = TEMPLATE.replace("__ENERGY_DATA__", &payload.replace('<', "\\u003c"));
    fs::write(stage.join("results.json"), payload)?;
    fs::write(stage.join("index.html"), html)?;
    let mut checks = String::new();
    for file in [
        "index.html",
        "summary.csv",
        "conditions.csv",
        "results.json",
    ] {
        let hash = crate::study_bundle::sha256_file(&stage.join(file))?;
        checks.push_str(&format!("{hash}  {file}\n"));
    }
    fs::write(stage.join("SHA256SUMS.txt"), checks)?;
    ensure!(
        out.symlink_metadata().is_err(),
        "Output already exists: {}",
        out.display()
    );
    fs::rename(stage, out)?;
    Ok(())
}

pub(super) fn export_new(
    parent: &Path,
    mode: Mode,
    data: &Value,
    lang: super::UiLang,
) -> Result<PathBuf> {
    for i in 1..=10000 {
        let suffix = if i == 1 {
            String::new()
        } else {
            format!("-{i}")
        };
        let path = parent.join(format!("energy-{}{suffix}", mode.id()));
        if path.symlink_metadata().is_err() {
            write(&path, mode, data, lang)?;
            return Ok(path);
        }
    }
    anyhow::bail!("Please choose another folder")
}
